"""
Comprehensive evaluation metrics for stock price prediction.

Regression: MAE, MSE, RMSE, RMSLE, MAPE, R²
Finance: Directional Accuracy, Sharpe Ratio, Sortino Ratio
"""

from __future__ import annotations

import warnings
from typing import Dict, Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────────────────────────────
# Regression Metrics
# ──────────────────────────────────────────────────────────────────────

def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def root_mean_squared_log_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true_c = np.clip(y_true, 0, None)
    y_pred_c = np.clip(y_pred, 0, None)
    return float(np.sqrt(np.mean((np.log1p(y_true_c) - np.log1p(y_pred_c)) ** 2)))


def mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true != 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return 0.0
    return float(1 - ss_res / ss_tot)


# ──────────────────────────────────────────────────────────────────────
# Finance Metrics
# ──────────────────────────────────────────────────────────────────────

def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of time predicted direction matches actual direction."""
    true_dir = np.diff(y_true)
    pred_dir = np.diff(y_pred)
    correct = np.sign(true_dir) == np.sign(pred_dir)
    return float(correct.mean() * 100)


def sharpe_ratio(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    risk_free_rate: float = 0.04,
    trading_days: int = 252,
) -> float:
    """
    Simulated Sharpe ratio from a naive long/short strategy driven by predictions.

    Strategy: go long if predicted price > today's price, short otherwise.
    """
    actual_returns = np.diff(y_true) / (y_true[:-1] + 1e-9)
    pred_signals = np.sign(np.diff(y_pred))
    strategy_returns = pred_signals * actual_returns

    daily_rf = risk_free_rate / trading_days
    excess = strategy_returns - daily_rf
    std = excess.std()
    if std == 0:
        return 0.0
    return float((excess.mean() / std) * np.sqrt(trading_days))


def sortino_ratio(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    risk_free_rate: float = 0.04,
    trading_days: int = 252,
) -> float:
    """Sortino ratio using downside deviation."""
    actual_returns = np.diff(y_true) / (y_true[:-1] + 1e-9)
    pred_signals = np.sign(np.diff(y_pred))
    strategy_returns = pred_signals * actual_returns

    daily_rf = risk_free_rate / trading_days
    excess = strategy_returns - daily_rf
    downside = excess[excess < 0]
    downside_std = downside.std() if len(downside) > 1 else 1e-9
    if downside_std == 0:
        return 0.0
    return float((excess.mean() / downside_std) * np.sqrt(trading_days))


# ──────────────────────────────────────────────────────────────────────
# Master evaluator
# ──────────────────────────────────────────────────────────────────────

def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "model",
    risk_free_rate: float = 0.04,
    trading_days: int = 252,
) -> Dict[str, float]:
    """
    Compute all metrics and return a flat dictionary.

    Parameters
    ----------
    y_true, y_pred : ndarray
        Actual and predicted prices (original scale, not normalised).
    model_name : str
        Label for logging.

    Returns
    -------
    dict
        All metric values keyed by name.
    """
    metrics = {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mean_squared_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "RMSLE": root_mean_squared_log_error(y_true, y_pred),
        "MAPE": mean_absolute_percentage_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
        "Directional_Accuracy": directional_accuracy(y_true, y_pred),
        "Sharpe_Ratio": sharpe_ratio(y_true, y_pred, risk_free_rate, trading_days),
        "Sortino_Ratio": sortino_ratio(y_true, y_pred, risk_free_rate, trading_days),
    }
    return metrics


def build_comparison_table(results: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """
    Convert {model_name: metrics_dict} into a ranked DataFrame.
    Ranked by ascending RMSE (primary), descending R² (secondary).
    """
    rows = []
    for model, metrics in results.items():
        row = {"Model": model}
        row.update(metrics)
        rows.append(row)

    df = pd.DataFrame(rows).set_index("Model")
    df = df.sort_values(["RMSE", "R2"], ascending=[True, False])
    return df
