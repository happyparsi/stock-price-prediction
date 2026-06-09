"""
Central configuration for the Stock Price Prediction project.
All parameters are defined here for reproducibility and easy modification.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ─────────────────────────────────────────────
# Project Paths
# ─────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"
LOGS_DIR = ROOT_DIR / "logs"

# Create directories if they don't exist
for _dir in [RAW_DIR, PROCESSED_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR, TABLES_DIR, LOGS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
# Data Configuration
# ─────────────────────────────────────────────
@dataclass
class DataConfig:
    ticker: str = "AAPL"
    start_date: str = "2015-01-01"
    end_date: str = "2024-12-31"
    interval: str = "1d"
    target_col: str = "Close"
    test_size: float = 0.15
    val_size: float = 0.15
    n_splits: int = 5                   # TimeSeriesSplit folds
    sequence_length: int = 60           # lookback window for DL models
    prediction_horizon: int = 1         # days ahead to predict
    random_seed: int = 42


# ─────────────────────────────────────────────
# Feature Engineering Configuration
# ─────────────────────────────────────────────
@dataclass
class FeatureConfig:
    sma_windows: List[int] = field(default_factory=lambda: [5, 10, 20, 50, 100])
    ema_windows: List[int] = field(default_factory=lambda: [5, 10, 20, 50])
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bb_window: int = 20
    bb_std: float = 2.0
    atr_period: int = 14
    lag_periods: List[int] = field(default_factory=lambda: [1, 3, 5, 10])
    rolling_vol_window: int = 20
    drop_na: bool = True


# ─────────────────────────────────────────────
# Model Configuration
# ─────────────────────────────────────────────
@dataclass
class LinearConfig:
    fit_intercept: bool = True
    normalize: bool = False


@dataclass
class RandomForestConfig:
    n_estimators: int = 300
    max_depth: Optional[int] = None
    min_samples_split: int = 2
    min_samples_leaf: int = 1
    n_jobs: int = -1
    random_state: int = 42


@dataclass
class XGBoostConfig:
    n_estimators: int = 500
    learning_rate: float = 0.05
    max_depth: int = 6
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_alpha: float = 0.1
    reg_lambda: float = 1.0
    random_state: int = 42
    n_jobs: int = -1
    early_stopping_rounds: int = 50


@dataclass
class LightGBMConfig:
    n_estimators: int = 500
    learning_rate: float = 0.05
    max_depth: int = -1
    num_leaves: int = 31
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_alpha: float = 0.1
    reg_lambda: float = 1.0
    random_state: int = 42
    n_jobs: int = -1
    early_stopping_rounds: int = 50
    verbose: int = -1


@dataclass
class CatBoostConfig:
    iterations: int = 500
    learning_rate: float = 0.05
    depth: int = 6
    l2_leaf_reg: float = 3.0
    random_seed: int = 42
    verbose: bool = False
    early_stopping_rounds: int = 50


@dataclass
class LSTMConfig:
    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.2
    bidirectional: bool = False
    batch_size: int = 64
    epochs: int = 100
    learning_rate: float = 0.001
    patience: int = 15
    weight_decay: float = 1e-5


@dataclass
class GRUConfig:
    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.2
    batch_size: int = 64
    epochs: int = 100
    learning_rate: float = 0.001
    patience: int = 15
    weight_decay: float = 1e-5


@dataclass
class BiLSTMConfig:
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    batch_size: int = 64
    epochs: int = 100
    learning_rate: float = 0.001
    patience: int = 15
    weight_decay: float = 1e-5


@dataclass
class CNNLSTMConfig:
    conv_channels: List[int] = field(default_factory=lambda: [32, 64])
    kernel_size: int = 3
    lstm_hidden: int = 128
    lstm_layers: int = 2
    dropout: float = 0.2
    batch_size: int = 64
    epochs: int = 100
    learning_rate: float = 0.001
    patience: int = 15
    weight_decay: float = 1e-5


@dataclass
class TransformerConfig:
    d_model: int = 64
    nhead: int = 4
    num_encoder_layers: int = 3
    dim_feedforward: int = 256
    dropout: float = 0.1
    batch_size: int = 64
    epochs: int = 100
    learning_rate: float = 0.0005
    patience: int = 15
    weight_decay: float = 1e-5


# ─────────────────────────────────────────────
# Optuna Hyperparameter Optimization
# ─────────────────────────────────────────────
@dataclass
class OptunaConfig:
    n_trials: int = 50
    timeout: Optional[int] = 3600       # seconds
    direction: str = "minimize"         # minimize RMSE
    study_name: str = "stock_prediction_hpo"
    storage: Optional[str] = None       # SQLite path set at runtime
    n_jobs: int = 1
    show_progress_bar: bool = True


# ─────────────────────────────────────────────
# Training Configuration
# ─────────────────────────────────────────────
@dataclass
class TrainingConfig:
    device: str = "auto"                # auto | cpu | cuda | mps
    mixed_precision: bool = False
    gradient_clip: float = 1.0
    scheduler: str = "cosine"           # cosine | step | plateau
    warmup_epochs: int = 5
    checkpoint_dir: Path = field(default_factory=lambda: MODELS_DIR / "checkpoints")

    def __post_init__(self) -> None:
        import torch
        if self.device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
# Evaluation Configuration
# ─────────────────────────────────────────────
@dataclass
class EvalConfig:
    risk_free_rate: float = 0.04        # annualised, for Sharpe/Sortino
    trading_days: int = 252
    confidence_level: float = 0.95


# ─────────────────────────────────────────────
# Visualization Configuration
# ─────────────────────────────────────────────
@dataclass
class VizConfig:
    style: str = "seaborn-v0_8-whitegrid"
    figsize: Tuple[int, int] = (14, 7)
    dpi: int = 150
    palette: str = "tab10"
    save_png: bool = True
    save_svg: bool = True
    interactive: bool = True            # generate Plotly HTML too


# ─────────────────────────────────────────────
# Report Configuration
# ─────────────────────────────────────────────
@dataclass
class ReportConfig:
    title: str = "Stock Price Prediction — Research Report"
    author: str = "Quantitative Research Team"
    generate_pdf: bool = True
    generate_html: bool = True


# ─────────────────────────────────────────────
# Master Config
# ─────────────────────────────────────────────
@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    linear: LinearConfig = field(default_factory=LinearConfig)
    random_forest: RandomForestConfig = field(default_factory=RandomForestConfig)
    xgboost: XGBoostConfig = field(default_factory=XGBoostConfig)
    lightgbm: LightGBMConfig = field(default_factory=LightGBMConfig)
    catboost: CatBoostConfig = field(default_factory=CatBoostConfig)
    lstm: LSTMConfig = field(default_factory=LSTMConfig)
    gru: GRUConfig = field(default_factory=GRUConfig)
    bilstm: BiLSTMConfig = field(default_factory=BiLSTMConfig)
    cnn_lstm: CNNLSTMConfig = field(default_factory=CNNLSTMConfig)
    transformer: TransformerConfig = field(default_factory=TransformerConfig)
    optuna: OptunaConfig = field(default_factory=OptunaConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    visualization: VizConfig = field(default_factory=VizConfig)
    report: ReportConfig = field(default_factory=ReportConfig)

    # Paths (convenience access)
    root_dir: Path = field(default_factory=lambda: ROOT_DIR)
    data_dir: Path = field(default_factory=lambda: DATA_DIR)
    raw_dir: Path = field(default_factory=lambda: RAW_DIR)
    processed_dir: Path = field(default_factory=lambda: PROCESSED_DIR)
    models_dir: Path = field(default_factory=lambda: MODELS_DIR)
    results_dir: Path = field(default_factory=lambda: RESULTS_DIR)
    reports_dir: Path = field(default_factory=lambda: REPORTS_DIR)
    figures_dir: Path = field(default_factory=lambda: FIGURES_DIR)
    tables_dir: Path = field(default_factory=lambda: TABLES_DIR)
    logs_dir: Path = field(default_factory=lambda: LOGS_DIR)


# Singleton instance
cfg = Config()


# ─────────────────────────────────────────────
# Helper: model names list
# ─────────────────────────────────────────────
ALL_MODELS: List[str] = [
    "linear_regression",
    "random_forest",
    "xgboost",
    "lightgbm",
    "catboost",
    "lstm",
    "gru",
    "bilstm",
    "cnn_lstm",
    "transformer",
]

DL_MODELS: List[str] = ["lstm", "gru", "bilstm", "cnn_lstm", "transformer"]
ML_MODELS: List[str] = ["linear_regression", "random_forest", "xgboost", "lightgbm", "catboost"]
