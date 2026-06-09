"""
Advanced financial feature engineering for stock price prediction.

Features generated
──────────────────
• Simple / Exponential Moving Averages
• Volatility (rolling std, ATR)
• Returns (daily, log)
• Momentum (RSI, MACD, Stochastic, Williams %R)
• Bollinger Bands
• Volume indicators (OBV, Volume Change)
• Lag features
• Calendar features
• Price ratios / spread features
"""

from __future__ import annotations

import warnings
from typing import List, Optional

import numpy as np
import pandas as pd

from src.config import FeatureConfig, cfg
from src.logger import log

warnings.filterwarnings("ignore")


class FeatureEngineer:
    """
    Transforms raw OHLCV DataFrame into a feature-rich DataFrame
    suitable for ML/DL model training.

    Parameters
    ----------
    feature_cfg : FeatureConfig
        Configuration controlling which features to compute and their parameters.
    """

    def __init__(self, feature_cfg: Optional[FeatureConfig] = None) -> None:
        self.cfg = feature_cfg or cfg.features

    # ──────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute all features and return the enriched DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            Raw OHLCV data with columns Open, High, Low, Close, Volume.

        Returns
        -------
        pd.DataFrame
            DataFrame with all engineered features appended.
        """
        log.info("Starting feature engineering …")
        df = df.copy()
        df = self._validate_columns(df)

        # Compute features
        df = self._moving_averages(df)
        df = self._ema(df)
        df = self._returns(df)
        df = self._volatility(df)
        df = self._rsi(df)
        df = self._macd(df)
        df = self._bollinger_bands(df)
        df = self._atr(df)
        df = self._obv(df)
        df = self._volume_features(df)
        df = self._lag_features(df)
        df = self._calendar_features(df)
        df = self._price_ratios(df)

        # Drop rows with NaN (from rolling windows)
        if self.cfg.drop_na:
            before = len(df)
            df = df.dropna()
            dropped = before - len(df)
            log.info(f"Dropped {dropped} rows due to NaN values (lookback warm-up).")

        log.info(f"Feature engineering complete. Shape: {df.shape}")
        return df

    # ──────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────
    @staticmethod
    def _validate_columns(df: pd.DataFrame) -> pd.DataFrame:
        required = {"Open", "High", "Low", "Close", "Volume"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame is missing columns: {missing}")
        return df

    def _moving_averages(self, df: pd.DataFrame) -> pd.DataFrame:
        for w in self.cfg.sma_windows:
            df[f"SMA_{w}"] = df["Close"].rolling(window=w).mean()
            df[f"SMA_{w}_ratio"] = df["Close"] / df[f"SMA_{w}"]
        log.debug(f"SMA computed for windows: {self.cfg.sma_windows}")
        return df

    def _ema(self, df: pd.DataFrame) -> pd.DataFrame:
        for w in self.cfg.ema_windows:
            df[f"EMA_{w}"] = df["Close"].ewm(span=w, adjust=False).mean()
            df[f"EMA_{w}_ratio"] = df["Close"] / df[f"EMA_{w}"]
        log.debug(f"EMA computed for windows: {self.cfg.ema_windows}")
        return df

    def _returns(self, df: pd.DataFrame) -> pd.DataFrame:
        df["Returns"] = df["Close"].pct_change()
        df["Log_Returns"] = np.log(df["Close"] / df["Close"].shift(1))
        df["Returns_5d"] = df["Close"].pct_change(5)
        df["Returns_10d"] = df["Close"].pct_change(10)
        return df

    def _volatility(self, df: pd.DataFrame) -> pd.DataFrame:
        w = self.cfg.rolling_vol_window
        df[f"Volatility_{w}"] = df["Returns"].rolling(window=w).std() * np.sqrt(252)
        df[f"Volatility_5"] = df["Returns"].rolling(window=5).std()
        return df

    def _rsi(self, df: pd.DataFrame) -> pd.DataFrame:
        period = self.cfg.rsi_period
        delta = df["Close"].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
        avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
        rs = avg_gain / (avg_loss + 1e-9)
        df["RSI"] = 100 - (100 / (1 + rs))
        # Normalised RSI
        df["RSI_norm"] = (df["RSI"] - 50) / 50
        return df

    def _macd(self, df: pd.DataFrame) -> pd.DataFrame:
        fast, slow, signal = self.cfg.macd_fast, self.cfg.macd_slow, self.cfg.macd_signal
        ema_fast = df["Close"].ewm(span=fast, adjust=False).mean()
        ema_slow = df["Close"].ewm(span=slow, adjust=False).mean()
        df["MACD"] = ema_fast - ema_slow
        df["MACD_Signal"] = df["MACD"].ewm(span=signal, adjust=False).mean()
        df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]
        df["MACD_Cross"] = np.sign(df["MACD_Hist"])
        return df

    def _bollinger_bands(self, df: pd.DataFrame) -> pd.DataFrame:
        w, std_mult = self.cfg.bb_window, self.cfg.bb_std
        sma = df["Close"].rolling(window=w).mean()
        std = df["Close"].rolling(window=w).std()
        df["BB_Upper"] = sma + std_mult * std
        df["BB_Lower"] = sma - std_mult * std
        df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / (sma + 1e-9)
        df["BB_Position"] = (df["Close"] - df["BB_Lower"]) / (
            df["BB_Upper"] - df["BB_Lower"] + 1e-9
        )
        return df

    def _atr(self, df: pd.DataFrame) -> pd.DataFrame:
        period = self.cfg.atr_period
        high_low = df["High"] - df["Low"]
        high_close = (df["High"] - df["Close"].shift(1)).abs()
        low_close = (df["Low"] - df["Close"].shift(1)).abs()
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df["ATR"] = true_range.ewm(com=period - 1, min_periods=period).mean()
        df["ATR_pct"] = df["ATR"] / (df["Close"] + 1e-9)
        return df

    def _obv(self, df: pd.DataFrame) -> pd.DataFrame:
        direction = np.sign(df["Close"].diff()).fillna(0)
        df["OBV"] = (direction * df["Volume"]).cumsum()
        df["OBV_EMA"] = df["OBV"].ewm(span=20, adjust=False).mean()
        return df

    def _volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df["Volume_Change"] = df["Volume"].pct_change()
        df["Volume_SMA_20"] = df["Volume"].rolling(20).mean()
        df["Volume_Ratio"] = df["Volume"] / (df["Volume_SMA_20"] + 1e-9)
        df["Price_Volume"] = df["Close"] * df["Volume"]
        return df

    def _lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        for lag in self.cfg.lag_periods:
            df[f"Close_Lag_{lag}"] = df["Close"].shift(lag)
            df[f"Returns_Lag_{lag}"] = df["Returns"].shift(lag)
            df[f"Volume_Lag_{lag}"] = df["Volume"].shift(lag)
        return df

    def _calendar_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(df.index, pd.DatetimeIndex):
            log.warning("Index is not DatetimeIndex; skipping calendar features.")
            return df
        df["Day_of_Week"] = df.index.dayofweek
        df["Month"] = df.index.month
        df["Quarter"] = df.index.quarter
        df["Day_of_Month"] = df.index.day
        df["Week_of_Year"] = df.index.isocalendar().week.astype(int)
        df["Is_Month_Start"] = df.index.is_month_start.astype(int)
        df["Is_Month_End"] = df.index.is_month_end.astype(int)
        df["Is_Quarter_Start"] = df.index.is_quarter_start.astype(int)
        # Cyclical encoding for seasonality
        df["Month_sin"] = np.sin(2 * np.pi * df["Month"] / 12)
        df["Month_cos"] = np.cos(2 * np.pi * df["Month"] / 12)
        df["DOW_sin"] = np.sin(2 * np.pi * df["Day_of_Week"] / 5)
        df["DOW_cos"] = np.cos(2 * np.pi * df["Day_of_Week"] / 5)
        return df

    def _price_ratios(self, df: pd.DataFrame) -> pd.DataFrame:
        df["High_Low_Ratio"] = df["High"] / (df["Low"] + 1e-9)
        df["Open_Close_Ratio"] = df["Open"] / (df["Close"] + 1e-9)
        df["Upper_Shadow"] = df["High"] - df[["Open", "Close"]].max(axis=1)
        df["Lower_Shadow"] = df[["Open", "Close"]].min(axis=1) - df["Low"]
        df["Body"] = (df["Close"] - df["Open"]).abs()
        df["Gap"] = df["Open"] - df["Close"].shift(1)
        return df

    # ──────────────────────────────────────────────────────────────────
    # Utility: feature names
    # ──────────────────────────────────────────────────────────────────
    def get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """Return all feature columns (excludes OHLCV base columns)."""
        base_cols = {"Open", "High", "Low", "Close", "Volume", "Adj Close", "Dividends",
                     "Stock Splits"}
        return [c for c in df.columns if c not in base_cols]
