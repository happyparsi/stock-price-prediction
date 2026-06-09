"""
Publication-quality visualisations for stock price prediction.

Generates all required figures as PNG and SVG.
Interactive Plotly HTML files are also exported when configured.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import VizConfig, cfg
from src.logger import log

warnings.filterwarnings("ignore")


class StockPlotter:
    """
    Generates and saves all visualisations.

    Parameters
    ----------
    fig_dir : Path
        Directory where figures are saved.
    viz_cfg : VizConfig, optional
        Visualization configuration.
    """

    def __init__(
        self,
        fig_dir: Optional[Path] = None,
        viz_cfg: Optional[VizConfig] = None,
    ) -> None:
        self.fig_dir = fig_dir or cfg.figures_dir
        self.viz_cfg = viz_cfg or cfg.visualization
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        plt.style.use(self.viz_cfg.style)
        self._palette = sns.color_palette(self.viz_cfg.palette)

    # ──────────────────────────────────────────────────────────────────
    # Helper: save figure
    # ──────────────────────────────────────────────────────────────────
    def _save(self, fig: plt.Figure, name: str) -> None:
        base = self.fig_dir / name
        if self.viz_cfg.save_png:
            fig.savefig(base.with_suffix(".png"), dpi=self.viz_cfg.dpi, bbox_inches="tight")
        if self.viz_cfg.save_svg:
            fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
        plt.close(fig)
        log.info(f"Figure saved → {base}.{{png,svg}}")

    # ──────────────────────────────────────────────────────────────────
    # 1. Actual vs Predicted
    # ──────────────────────────────────────────────────────────────────
    def plot_actual_vs_predicted(
        self,
        dates: pd.DatetimeIndex,
        y_true: np.ndarray,
        predictions: Dict[str, np.ndarray],
        title: str = "Actual vs Predicted Close Price",
    ) -> None:
        fig, ax = plt.subplots(figsize=self.viz_cfg.figsize)
        ax.plot(dates, y_true, label="Actual", color="black", linewidth=1.8, zorder=5)
        for i, (model_name, y_pred) in enumerate(predictions.items()):
            ax.plot(
                dates, y_pred,
                label=model_name.replace("_", " ").title(),
                color=self._palette[i % len(self._palette)],
                linewidth=1.2,
                alpha=0.85,
                linestyle="--",
            )
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlabel("Date")
        ax.set_ylabel("Price (USD)")
        ax.legend(loc="upper left", fontsize=9)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        fig.autofmt_xdate()
        self._save(fig, "actual_vs_predicted")

    # ──────────────────────────────────────────────────────────────────
    # 2. Residual Plot
    # ──────────────────────────────────────────────────────────────────
    def plot_residuals(
        self,
        dates: pd.DatetimeIndex,
        y_true: np.ndarray,
        predictions: Dict[str, np.ndarray],
    ) -> None:
        n = len(predictions)
        cols = min(n, 3)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4 * rows))
        axes = np.array(axes).flatten()

        for ax in axes[n:]:
            ax.set_visible(False)

        for i, (name, y_pred) in enumerate(predictions.items()):
            residuals = y_true - y_pred
            ax = axes[i]
            ax.scatter(dates, residuals, s=6, alpha=0.5,
                       color=self._palette[i % len(self._palette)])
            ax.axhline(0, color="red", linewidth=1.5, linestyle="--")
            ax.set_title(name.replace("_", " ").title(), fontsize=11)
            ax.set_xlabel("Date")
            ax.set_ylabel("Residual")
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        fig.suptitle("Residuals over Time", fontsize=14, fontweight="bold")
        fig.tight_layout()
        self._save(fig, "residual_plot")

    # ──────────────────────────────────────────────────────────────────
    # 3. Error Distribution
    # ──────────────────────────────────────────────────────────────────
    def plot_error_distribution(
        self,
        y_true: np.ndarray,
        predictions: Dict[str, np.ndarray],
    ) -> None:
        fig, ax = plt.subplots(figsize=self.viz_cfg.figsize)
        for i, (name, y_pred) in enumerate(predictions.items()):
            errors = y_true - y_pred
            sns.kdeplot(
                errors, ax=ax, label=name.replace("_", " ").title(),
                color=self._palette[i % len(self._palette)], linewidth=1.8,
            )
        ax.axvline(0, color="black", linewidth=1.5, linestyle="--")
        ax.set_title("Prediction Error Distribution (KDE)", fontsize=14, fontweight="bold")
        ax.set_xlabel("Error (Actual − Predicted)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=9)
        self._save(fig, "error_distribution")

    # ──────────────────────────────────────────────────────────────────
    # 4. Correlation Heatmap
    # ──────────────────────────────────────────────────────────────────
    def plot_correlation_heatmap(
        self,
        df: pd.DataFrame,
        max_features: int = 30,
    ) -> None:
        numeric_df = df.select_dtypes(include=[np.number])
        if len(numeric_df.columns) > max_features:
            # Select highest-variance features
            variances = numeric_df.var().nlargest(max_features).index
            numeric_df = numeric_df[variances]
        corr = numeric_df.corr()
        fig, ax = plt.subplots(figsize=(min(20, len(corr.columns)), min(18, len(corr.columns))))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(
            corr, mask=mask, cmap="RdYlGn", vmin=-1, vmax=1,
            center=0, annot=False, square=True, ax=ax,
            linewidths=0.3, cbar_kws={"shrink": 0.6},
        )
        ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
        fig.tight_layout()
        self._save(fig, "correlation_heatmap")

    # ──────────────────────────────────────────────────────────────────
    # 5. Feature Importance
    # ──────────────────────────────────────────────────────────────────
    def plot_feature_importance(
        self,
        feature_names: List[str],
        importances: np.ndarray,
        model_name: str = "Random Forest",
        top_n: int = 25,
    ) -> None:
        idx = np.argsort(importances)[::-1][:top_n]
        fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.3)))
        ax.barh(
            [feature_names[i] for i in idx[::-1]],
            importances[idx[::-1]],
            color=self._palette[0],
            edgecolor="white",
        )
        ax.set_title(
            f"Top {top_n} Feature Importances — {model_name}", fontsize=13, fontweight="bold"
        )
        ax.set_xlabel("Importance")
        fig.tight_layout()
        self._save(fig, f"feature_importance_{model_name.lower().replace(' ', '_')}")

    # ──────────────────────────────────────────────────────────────────
    # 6. Learning Curves (train/val loss)
    # ──────────────────────────────────────────────────────────────────
    def plot_learning_curves(
        self,
        history: Dict[str, List[float]],
        model_name: str,
    ) -> None:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(history["train_loss"], label="Train Loss", color="steelblue", linewidth=1.8)
        if "val_loss" in history:
            ax.plot(history["val_loss"], label="Val Loss", color="darkorange", linewidth=1.8)
        ax.set_title(f"Training/Validation Loss — {model_name}", fontsize=13, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.legend()
        ax.set_yscale("log")
        self._save(fig, f"learning_curves_{model_name.lower().replace(' ', '_')}")

    # ──────────────────────────────────────────────────────────────────
    # 7. Model Comparison Bar Chart
    # ──────────────────────────────────────────────────────────────────
    def plot_model_comparison(
        self,
        comparison_df: pd.DataFrame,
        metrics: Optional[List[str]] = None,
    ) -> None:
        if metrics is None:
            metrics = ["RMSE", "MAE", "MAPE", "R2"]
        available = [m for m in metrics if m in comparison_df.columns]
        if not available:
            return
        n = len(available)
        fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
        if n == 1:
            axes = [axes]
        for ax, metric in zip(axes, available):
            vals = comparison_df[metric].astype(float)
            bars = ax.bar(
                range(len(vals)),
                vals,
                color=self._palette[: len(vals)],
                edgecolor="white",
            )
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels(
                [m.replace("_", " ").title() for m in comparison_df.index],
                rotation=35, ha="right", fontsize=9,
            )
            ax.set_title(metric, fontsize=12, fontweight="bold")
            # Annotate
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2, h * 1.01,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=8,
                )
        fig.suptitle("Model Comparison", fontsize=14, fontweight="bold")
        fig.tight_layout()
        self._save(fig, "model_comparison")

    # ──────────────────────────────────────────────────────────────────
    # 8. Prediction Horizon Plot
    # ──────────────────────────────────────────────────────────────────
    def plot_prediction_horizon(
        self,
        dates: pd.DatetimeIndex,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str,
        n_zoom: int = 120,
    ) -> None:
        """Zoom into the last n_zoom test days."""
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        # Full picture
        axes[0].plot(dates, y_true, label="Actual", color="black", linewidth=1.5)
        axes[0].plot(dates, y_pred, label="Predicted", color="crimson",
                     linewidth=1.2, linestyle="--")
        axes[0].set_title(f"Full Test Period — {model_name}", fontsize=12, fontweight="bold")
        axes[0].legend()
        # Zoomed
        axes[1].plot(dates[-n_zoom:], y_true[-n_zoom:], label="Actual", color="black",
                     linewidth=1.5)
        axes[1].plot(dates[-n_zoom:], y_pred[-n_zoom:], label="Predicted", color="crimson",
                     linewidth=1.2, linestyle="--")
        axes[1].fill_between(
            dates[-n_zoom:], y_true[-n_zoom:], y_pred[-n_zoom:],
            alpha=0.15, color="crimson",
        )
        axes[1].set_title(f"Last {n_zoom} Days (Zoomed)", fontsize=12, fontweight="bold")
        axes[1].legend()
        for ax in axes:
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
            ax.set_ylabel("Price (USD)")
        fig.tight_layout()
        self._save(fig, f"prediction_horizon_{model_name.lower().replace(' ', '_')}")

    # ──────────────────────────────────────────────────────────────────
    # 9. Candlestick Chart (last N days)
    # ──────────────────────────────────────────────────────────────────
    def plot_candlestick(
        self,
        df: pd.DataFrame,
        n_days: int = 120,
        ticker: str = "AAPL",
    ) -> None:
        try:
            import mplfinance as mpf
        except ImportError:
            log.warning("mplfinance not available; skipping candlestick chart.")
            return

        recent = df.tail(n_days).copy()
        recent.index = pd.DatetimeIndex(recent.index)
        mc = mpf.make_marketcolors(up="green", down="red", wick="inherit", edge="inherit")
        style = mpf.make_mpf_style(
            marketcolors=mc, gridstyle="--", facecolor="white"
        )
        save_path = str(self.fig_dir / "candlestick.png")
        mpf.plot(
            recent,
            type="candle",
            volume=True,
            title=f"{ticker} — Last {n_days} Trading Days",
            style=style,
            savefig=dict(fname=save_path, dpi=self.viz_cfg.dpi, bbox_inches="tight"),
        )
        log.info(f"Candlestick saved → {save_path}")

    # ──────────────────────────────────────────────────────────────────
    # 10. Rolling Forecast Plot
    # ──────────────────────────────────────────────────────────────────
    def plot_rolling_forecast(
        self,
        dates: pd.DatetimeIndex,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        confidence: float = 0.95,
        model_name: str = "Best Model",
    ) -> None:
        window = 20
        errors = y_true - y_pred
        rolling_std = pd.Series(errors).rolling(window, min_periods=1).std().values
        z = 1.96 if confidence == 0.95 else 2.576
        upper = y_pred + z * rolling_std
        lower = y_pred - z * rolling_std

        fig, ax = plt.subplots(figsize=self.viz_cfg.figsize)
        ax.plot(dates, y_true, label="Actual", color="black", linewidth=1.8)
        ax.plot(dates, y_pred, label="Predicted", color="royalblue",
                linewidth=1.5, linestyle="--")
        ax.fill_between(dates, lower, upper, alpha=0.2, color="royalblue",
                         label=f"{int(confidence * 100)}% Confidence Band")
        ax.set_title(
            f"Rolling Forecast with Confidence Bands — {model_name}",
            fontsize=13, fontweight="bold",
        )
        ax.set_xlabel("Date")
        ax.set_ylabel("Price (USD)")
        ax.legend()
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        fig.autofmt_xdate()
        self._save(fig, f"rolling_forecast_{model_name.lower().replace(' ', '_')}")

    # ──────────────────────────────────────────────────────────────────
    # Interactive Plotly: Actual vs Predicted
    # ──────────────────────────────────────────────────────────────────
    def plot_interactive(
        self,
        dates: pd.DatetimeIndex,
        y_true: np.ndarray,
        predictions: Dict[str, np.ndarray],
    ) -> None:
        if not self.viz_cfg.interactive:
            return
        try:
            import plotly.graph_objects as go
        except ImportError:
            log.warning("Plotly not available; skipping interactive plot.")
            return

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(x=list(dates), y=y_true, name="Actual", line=dict(color="black", width=2))
        )
        colors = [
            "royalblue", "crimson", "green", "darkorange",
            "purple", "brown", "hotpink", "teal", "gold", "navy",
        ]
        for i, (name, y_pred) in enumerate(predictions.items()):
            fig.add_trace(
                go.Scatter(
                    x=list(dates), y=y_pred,
                    name=name.replace("_", " ").title(),
                    line=dict(color=colors[i % len(colors)], width=1.5, dash="dash"),
                )
            )
        fig.update_layout(
            title="Actual vs Predicted — Interactive",
            xaxis_title="Date",
            yaxis_title="Price (USD)",
            hovermode="x unified",
            template="plotly_white",
        )
        out = self.fig_dir / "actual_vs_predicted_interactive.html"
        fig.write_html(str(out))
        log.info(f"Interactive plot saved → {out}")
