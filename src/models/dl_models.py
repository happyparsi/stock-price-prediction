"""
Deep learning models: LSTM, GRU, BiLSTM, CNN-LSTM, Transformer.

All models:
  • Accept (batch, seq_len, n_features) input
  • Return (batch, 1) output (next-day price)
  • Expose a consistent fit / predict / save / load interface
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    BiLSTMConfig,
    CNNLSTMConfig,
    GRUConfig,
    LSTMConfig,
    TrainingConfig,
    TransformerConfig,
    cfg,
)
from src.logger import log


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────

def _make_loader(
    X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool = True
) -> DataLoader:
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)
    ds = TensorDataset(X_t, y_t)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def _get_scheduler(optimizer, scheduler_name: str, n_epochs: int, warmup: int):
    if scheduler_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=n_epochs - warmup, eta_min=1e-6
        )
    elif scheduler_name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    else:  # plateau
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=5, factor=0.5
        )


# ──────────────────────────────────────────────────────────────────────
# Base DL wrapper
# ──────────────────────────────────────────────────────────────────────
class BaseDLModel:
    """Provides training loop, early stopping, save/load for all DL models."""

    name: str = "base_dl"

    def __init__(self, train_cfg: Optional[TrainingConfig] = None) -> None:
        self.train_cfg = train_cfg or cfg.training
        self.device = torch.device(self.train_cfg.device)
        self.network: Optional[nn.Module] = None
        self.history: dict = {"train_loss": [], "val_loss": []}

    # ── Training loop ────────────────────────────────────────────────
    def _train_loop(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
        lr: float,
        patience: int,
        weight_decay: float,
    ) -> "BaseDLModel":
        self.network.to(self.device)
        criterion = nn.MSELoss()
        optimizer = torch.optim.AdamW(
            self.network.parameters(), lr=lr, weight_decay=weight_decay
        )
        scheduler = _get_scheduler(
            optimizer,
            self.train_cfg.scheduler,
            epochs,
            self.train_cfg.warmup_epochs,
        )

        best_val_loss = float("inf")
        patience_counter = 0
        best_state = None

        for epoch in range(1, epochs + 1):
            # Train
            self.network.train()
            train_losses: List[float] = []
            for Xb, yb in train_loader:
                Xb, yb = Xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                out = self.network(Xb)
                loss = criterion(out, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.network.parameters(), self.train_cfg.gradient_clip
                )
                optimizer.step()
                train_losses.append(loss.item())

            # Validate
            self.network.eval()
            val_losses: List[float] = []
            with torch.no_grad():
                for Xb, yb in val_loader:
                    Xb, yb = Xb.to(self.device), yb.to(self.device)
                    out = self.network(Xb)
                    val_losses.append(criterion(out, yb).item())

            tl = float(np.mean(train_losses))
            vl = float(np.mean(val_losses))
            self.history["train_loss"].append(tl)
            self.history["val_loss"].append(vl)

            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(vl)
            elif epoch >= self.train_cfg.warmup_epochs:
                scheduler.step()

            if epoch % 10 == 0 or epoch == 1:
                log.info(
                    f"[{self.name}] Epoch {epoch:3d}/{epochs}  "
                    f"train={tl:.6f}  val={vl:.6f}"
                )

            # Early stopping
            if vl < best_val_loss - 1e-6:
                best_val_loss = vl
                patience_counter = 0
                best_state = {k: v.clone() for k, v in self.network.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    log.info(f"[{self.name}] Early stopping at epoch {epoch}.")
                    break

        if best_state is not None:
            self.network.load_state_dict(best_state)
        log.info(f"[{self.name}] Training complete. Best val_loss={best_val_loss:.6f}")
        return self

    # ── Predict ──────────────────────────────────────────────────────
    def predict(self, X: np.ndarray) -> np.ndarray:
        self.network.eval()
        X_t = torch.tensor(X, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            preds = self.network(X_t).cpu().numpy().ravel()
        return preds

    # ── Persistence ──────────────────────────────────────────────────
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"model_state": self.network.state_dict(), "history": self.history},
            path,
        )
        log.info(f"[{self.name}] Model saved → {path}")

    def load(self, path: Path) -> "BaseDLModel":
        ckpt = torch.load(path, map_location=self.device)
        self.network.load_state_dict(ckpt["model_state"])
        self.history = ckpt.get("history", {})
        log.info(f"[{self.name}] Model loaded ← {path}")
        return self


# ──────────────────────────────────────────────────────────────────────
# LSTM
# ──────────────────────────────────────────────────────────────────────
class _LSTMNet(nn.Module):
    def __init__(self, n_features, hidden_size, num_layers, dropout, bidirectional=False):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=bidirectional,
        )
        directions = 2 if bidirectional else 1
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * directions, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class LSTMModel(BaseDLModel):
    name = "lstm"

    def __init__(
        self,
        n_features: int = 1,
        model_cfg: Optional[LSTMConfig] = None,
        train_cfg: Optional[TrainingConfig] = None,
    ) -> None:
        super().__init__(train_cfg)
        self.model_cfg = model_cfg or cfg.lstm
        self.n_features = n_features
        self.network = _LSTMNet(
            n_features=n_features,
            hidden_size=self.model_cfg.hidden_size,
            num_layers=self.model_cfg.num_layers,
            dropout=self.model_cfg.dropout,
        )

    def fit(self, X_train, y_train, X_val=None, y_val=None) -> "LSTMModel":
        log.info(f"[{self.name}] Training on {len(X_train)} sequences …")
        tl = _make_loader(X_train, y_train, self.model_cfg.batch_size)
        vl = _make_loader(X_val, y_val, self.model_cfg.batch_size, shuffle=False)
        return self._train_loop(
            tl, vl,
            self.model_cfg.epochs,
            self.model_cfg.learning_rate,
            self.model_cfg.patience,
            self.model_cfg.weight_decay,
        )


# ──────────────────────────────────────────────────────────────────────
# GRU
# ──────────────────────────────────────────────────────────────────────
class _GRUNet(nn.Module):
    def __init__(self, n_features, hidden_size, num_layers, dropout):
        super().__init__()
        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])


class GRUModel(BaseDLModel):
    name = "gru"

    def __init__(
        self,
        n_features: int = 1,
        model_cfg: Optional[GRUConfig] = None,
        train_cfg: Optional[TrainingConfig] = None,
    ) -> None:
        super().__init__(train_cfg)
        self.model_cfg = model_cfg or cfg.gru
        self.n_features = n_features
        self.network = _GRUNet(
            n_features=n_features,
            hidden_size=self.model_cfg.hidden_size,
            num_layers=self.model_cfg.num_layers,
            dropout=self.model_cfg.dropout,
        )

    def fit(self, X_train, y_train, X_val=None, y_val=None) -> "GRUModel":
        log.info(f"[{self.name}] Training on {len(X_train)} sequences …")
        tl = _make_loader(X_train, y_train, self.model_cfg.batch_size)
        vl = _make_loader(X_val, y_val, self.model_cfg.batch_size, shuffle=False)
        return self._train_loop(
            tl, vl,
            self.model_cfg.epochs,
            self.model_cfg.learning_rate,
            self.model_cfg.patience,
            self.model_cfg.weight_decay,
        )


# ──────────────────────────────────────────────────────────────────────
# BiLSTM
# ──────────────────────────────────────────────────────────────────────
class BiLSTMModel(BaseDLModel):
    name = "bilstm"

    def __init__(
        self,
        n_features: int = 1,
        model_cfg: Optional[BiLSTMConfig] = None,
        train_cfg: Optional[TrainingConfig] = None,
    ) -> None:
        super().__init__(train_cfg)
        self.model_cfg = model_cfg or cfg.bilstm
        self.n_features = n_features
        self.network = _LSTMNet(
            n_features=n_features,
            hidden_size=self.model_cfg.hidden_size,
            num_layers=self.model_cfg.num_layers,
            dropout=self.model_cfg.dropout,
            bidirectional=True,
        )

    def fit(self, X_train, y_train, X_val=None, y_val=None) -> "BiLSTMModel":
        log.info(f"[{self.name}] Training on {len(X_train)} sequences …")
        tl = _make_loader(X_train, y_train, self.model_cfg.batch_size)
        vl = _make_loader(X_val, y_val, self.model_cfg.batch_size, shuffle=False)
        return self._train_loop(
            tl, vl,
            self.model_cfg.epochs,
            self.model_cfg.learning_rate,
            self.model_cfg.patience,
            self.model_cfg.weight_decay,
        )


# ──────────────────────────────────────────────────────────────────────
# CNN-LSTM
# ──────────────────────────────────────────────────────────────────────
class _CNNLSTMNet(nn.Module):
    def __init__(self, n_features, conv_channels, kernel_size, lstm_hidden, lstm_layers, dropout):
        super().__init__()
        cnn_layers = []
        in_ch = n_features
        for out_ch in conv_channels:
            cnn_layers += [
                nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            in_ch = out_ch
        self.cnn = nn.Sequential(*cnn_layers)
        self.lstm = nn.LSTM(
            input_size=in_ch,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            dropout=dropout if lstm_layers > 1 else 0.0,
            batch_first=True,
        )
        self.fc = nn.Sequential(
            nn.Linear(lstm_hidden, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        # x: (batch, seq, features) → (batch, features, seq) for Conv1d
        x = x.permute(0, 2, 1)
        x = self.cnn(x)
        x = x.permute(0, 2, 1)  # back to (batch, seq, channels)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class CNNLSTMModel(BaseDLModel):
    name = "cnn_lstm"

    def __init__(
        self,
        n_features: int = 1,
        model_cfg: Optional[CNNLSTMConfig] = None,
        train_cfg: Optional[TrainingConfig] = None,
    ) -> None:
        super().__init__(train_cfg)
        self.model_cfg = model_cfg or cfg.cnn_lstm
        self.n_features = n_features
        self.network = _CNNLSTMNet(
            n_features=n_features,
            conv_channels=self.model_cfg.conv_channels,
            kernel_size=self.model_cfg.kernel_size,
            lstm_hidden=self.model_cfg.lstm_hidden,
            lstm_layers=self.model_cfg.lstm_layers,
            dropout=self.model_cfg.dropout,
        )

    def fit(self, X_train, y_train, X_val=None, y_val=None) -> "CNNLSTMModel":
        log.info(f"[{self.name}] Training on {len(X_train)} sequences …")
        tl = _make_loader(X_train, y_train, self.model_cfg.batch_size)
        vl = _make_loader(X_val, y_val, self.model_cfg.batch_size, shuffle=False)
        return self._train_loop(
            tl, vl,
            self.model_cfg.epochs,
            self.model_cfg.learning_rate,
            self.model_cfg.patience,
            self.model_cfg.weight_decay,
        )


# ──────────────────────────────────────────────────────────────────────
# Transformer
# ──────────────────────────────────────────────────────────────────────
class _PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class _TransformerNet(nn.Module):
    def __init__(
        self, n_features, d_model, nhead, num_encoder_layers, dim_feedforward, dropout
    ):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_enc = _PositionalEncoding(d_model, dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        self.fc = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        x = self.input_proj(x)
        x = self.pos_enc(x)
        x = self.encoder(x)
        return self.fc(x[:, -1, :])


class TransformerModel(BaseDLModel):
    name = "transformer"

    def __init__(
        self,
        n_features: int = 1,
        model_cfg: Optional[TransformerConfig] = None,
        train_cfg: Optional[TrainingConfig] = None,
    ) -> None:
        super().__init__(train_cfg)
        self.model_cfg = model_cfg or cfg.transformer
        self.n_features = n_features
        self.network = _TransformerNet(
            n_features=n_features,
            d_model=self.model_cfg.d_model,
            nhead=self.model_cfg.nhead,
            num_encoder_layers=self.model_cfg.num_encoder_layers,
            dim_feedforward=self.model_cfg.dim_feedforward,
            dropout=self.model_cfg.dropout,
        )

    def fit(self, X_train, y_train, X_val=None, y_val=None) -> "TransformerModel":
        log.info(f"[{self.name}] Training on {len(X_train)} sequences …")
        tl = _make_loader(X_train, y_train, self.model_cfg.batch_size)
        vl = _make_loader(X_val, y_val, self.model_cfg.batch_size, shuffle=False)
        return self._train_loop(
            tl, vl,
            self.model_cfg.epochs,
            self.model_cfg.learning_rate,
            self.model_cfg.patience,
            self.model_cfg.weight_decay,
        )
