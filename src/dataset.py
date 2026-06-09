"""
Dataset utilities: loading, splitting, scaling, sequence creation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.config import DataConfig, cfg
from src.logger import log


class StockDataset:
    """
    Manages dataset preparation for both ML (tabular) and DL (sequence) models.

    Workflow:
        ds = StockDataset()
        ds.load(path)
        ds.prepare(target_col="Close", horizon=1)
        X_train, X_val, X_test, y_train, y_val, y_test = ds.split()
        X_seq, y_seq = ds.build_sequences(X_scaled, y_scaled)
    """

    def __init__(self, data_cfg: Optional[DataConfig] = None) -> None:
        self.cfg = data_cfg or cfg.data
        self.raw_df: Optional[pd.DataFrame] = None
        self.feature_df: Optional[pd.DataFrame] = None
        self.X: Optional[np.ndarray] = None
        self.y: Optional[np.ndarray] = None
        self.feature_cols: List[str] = []
        self.scaler_X = StandardScaler()
        self.scaler_y = MinMaxScaler()
        self.dates: Optional[pd.DatetimeIndex] = None

    # ──────────────────────────────────────────────────────────────────
    # Load
    # ──────────────────────────────────────────────────────────────────
    def load(self, path: Path) -> "StockDataset":
        """Load processed CSV into the dataset."""
        log.info(f"Loading data from {path}")
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        log.info(f"  Shape: {df.shape}  |  Columns: {list(df.columns[:5])} …")
        self.feature_df = df
        return self

    # ──────────────────────────────────────────────────────────────────
    # Prepare
    # ──────────────────────────────────────────────────────────────────
    def prepare(
        self,
        target_col: str = "Close",
        horizon: int = 1,
        feature_cols: Optional[List[str]] = None,
    ) -> "StockDataset":
        """
        Build X / y arrays from the feature DataFrame.

        Target y is the Close price `horizon` days ahead (shifted).
        """
        df = self.feature_df.copy()

        # Shift target to predict future price
        df["Target"] = df[target_col].shift(-horizon)
        df = df.dropna(subset=["Target"])

        base_cols = {
            "Open", "High", "Low", "Close", "Volume",
            "Adj Close", "Dividends", "Stock Splits", "Target",
        }

        if feature_cols is not None:
            self.feature_cols = feature_cols
        else:
            self.feature_cols = [c for c in df.columns if c not in base_cols]

        self.X = df[self.feature_cols].values.astype(np.float32)
        self.y = df["Target"].values.astype(np.float32)
        self.dates = df.index
        log.info(
            f"Dataset prepared: X={self.X.shape}, y={self.y.shape}, "
            f"features={len(self.feature_cols)}"
        )
        return self

    # ──────────────────────────────────────────────────────────────────
    # Temporal split
    # ──────────────────────────────────────────────────────────────────
    def split(
        self,
        test_size: float = 0.15,
        val_size: float = 0.15,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Perform non-leaking temporal train / val / test split.

        Returns
        -------
        X_train, X_val, X_test, y_train, y_val, y_test
        """
        n = len(self.X)
        test_n = int(n * test_size)
        val_n = int(n * val_size)
        train_n = n - test_n - val_n

        X_train = self.X[:train_n]
        X_val = self.X[train_n: train_n + val_n]
        X_test = self.X[train_n + val_n:]

        y_train = self.y[:train_n]
        y_val = self.y[train_n: train_n + val_n]
        y_test = self.y[train_n + val_n:]

        log.info(
            f"Split → train={len(X_train)}, val={len(X_val)}, test={len(X_test)}"
        )
        return X_train, X_val, X_test, y_train, y_val, y_test

    # ──────────────────────────────────────────────────────────────────
    # Scaling
    # ──────────────────────────────────────────────────────────────────
    def scale(
        self,
        X_train: np.ndarray,
        X_val: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_val: np.ndarray,
        y_test: np.ndarray,
    ) -> Tuple[
        np.ndarray, np.ndarray, np.ndarray,
        np.ndarray, np.ndarray, np.ndarray,
    ]:
        """Fit scalers on training data only and transform all sets."""
        X_train_s = self.scaler_X.fit_transform(X_train)
        X_val_s = self.scaler_X.transform(X_val)
        X_test_s = self.scaler_X.transform(X_test)

        y_train_s = self.scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
        y_val_s = self.scaler_y.transform(y_val.reshape(-1, 1)).ravel()
        y_test_s = self.scaler_y.transform(y_test.reshape(-1, 1)).ravel()

        log.info("Scaling complete (fitted on training set only).")
        return X_train_s, X_val_s, X_test_s, y_train_s, y_val_s, y_test_s

    def inverse_transform_y(self, y_scaled: np.ndarray) -> np.ndarray:
        """Inverse-transform scaled predictions back to price domain."""
        return self.scaler_y.inverse_transform(y_scaled.reshape(-1, 1)).ravel()

    # ──────────────────────────────────────────────────────────────────
    # Sequence builder (for RNN / Transformer)
    # ──────────────────────────────────────────────────────────────────
    @staticmethod
    def build_sequences(
        X: np.ndarray,
        y: np.ndarray,
        seq_len: int = 60,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert flat arrays into rolling 3-D windows for DL models.

        Returns
        -------
        X_seq : ndarray, shape (samples, seq_len, features)
        y_seq : ndarray, shape (samples,)
        """
        xs, ys = [], []
        for i in range(seq_len, len(X)):
            xs.append(X[i - seq_len: i])
            ys.append(y[i])
        return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)

    # ──────────────────────────────────────────────────────────────────
    # TimeSeriesSplit generator
    # ──────────────────────────────────────────────────────────────────
    def tscv_splits(
        self, n_splits: int = 5
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Return (train_idx, val_idx) list from TimeSeriesSplit."""
        tscv = TimeSeriesSplit(n_splits=n_splits)
        splits = list(tscv.split(self.X))
        log.info(f"TimeSeriesSplit: {n_splits} folds generated.")
        return splits

    # ──────────────────────────────────────────────────────────────────
    # Info
    # ──────────────────────────────────────────────────────────────────
    def summary(self) -> Dict:
        return {
            "n_samples": len(self.X) if self.X is not None else 0,
            "n_features": len(self.feature_cols),
            "feature_columns": self.feature_cols,
            "date_range": (
                str(self.dates[0].date()) if self.dates is not None else "N/A",
                str(self.dates[-1].date()) if self.dates is not None else "N/A",
            ),
        }
