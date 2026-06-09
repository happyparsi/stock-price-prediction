#!/usr/bin/env python3
"""
Model evaluation: compute all metrics, generate tables, and create visualisations.

Usage
-----
python scripts/evaluate.py
python scripts/evaluate.py --ticker AAPL
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd

from src.config import cfg, ALL_MODELS, DL_MODELS
from src.dataset import StockDataset
from src.evaluation.metrics import evaluate_model, build_comparison_table
from src.logger import log
from src.visualization.plotter import StockPlotter


def load_predictions(
    ticker: str,
    ds_info: dict,
) -> dict:
    """Load saved models and generate test-set predictions."""
    X_test_s = ds_info["X_test_s"]
    y_test = ds_info["y_test"]
    scaler_y = ds_info["scaler_y"]
    feature_cols = ds_info["feature_cols"]
    n_features = X_test_s.shape[1]

    # Build DL sequences from test
    seq_len = cfg.data.sequence_length
    y_test_s = ds_info["y_test_s"]
    X_ts_seq, y_ts_seq = StockDataset.build_sequences(X_test_s, y_test_s, seq_len)

    predictions = {}
    metrics_all = {}
    y_true = None

    for mname in ALL_MODELS:
        # Try to load model file
        model_path_pt = cfg.models_dir / f"{mname}.pt"
        model_path_pkl = cfg.models_dir / f"{mname}.pkl"
        model_path_cbm = cfg.models_dir / f"{mname}.cbm"

        is_dl = mname in DL_MODELS

        try:
            if is_dl and model_path_pt.exists():
                from src.models.dl_models import (
                    LSTMModel, GRUModel, BiLSTMModel, CNNLSTMModel, TransformerModel
                )
                cls_map = {
                    "lstm": LSTMModel,
                    "gru": GRUModel,
                    "bilstm": BiLSTMModel,
                    "cnn_lstm": CNNLSTMModel,
                    "transformer": TransformerModel,
                }
                model = cls_map[mname](n_features=n_features)
                model.load(model_path_pt)
                preds_s = model.predict(X_ts_seq)
                preds = scaler_y.inverse_transform(preds_s.reshape(-1, 1)).ravel()
                y_true = scaler_y.inverse_transform(y_ts_seq.reshape(-1, 1)).ravel()

            elif not is_dl and model_path_pkl.exists():
                sk_model = joblib.load(model_path_pkl)
                preds_s = sk_model.predict(X_test_s)
                preds = scaler_y.inverse_transform(preds_s.reshape(-1, 1)).ravel()
                # Align to DL sequence length
                preds = preds[-len(X_ts_seq):]
                y_true = y_test[-len(X_ts_seq):]

            elif not is_dl and model_path_cbm.exists():
                from catboost import CatBoostRegressor
                sk_model = CatBoostRegressor()
                sk_model.load_model(str(model_path_cbm))
                preds_s = sk_model.predict(X_test_s)
                preds = scaler_y.inverse_transform(preds_s.reshape(-1, 1)).ravel()
                # Align to DL sequence length
                preds = preds[-len(X_ts_seq):]
                y_true = y_test[-len(X_ts_seq):]

            else:
                log.warning(f"[{mname}] No saved model found, skipping.")
                continue

            predictions[mname] = preds
            metrics_all[mname] = evaluate_model(
                y_true, preds,
                model_name=mname,
                risk_free_rate=cfg.evaluation.risk_free_rate,
                trading_days=cfg.evaluation.trading_days,
            )
            log.info(
                f"[{mname}] RMSE={metrics_all[mname]['RMSE']:.4f}  "
                f"R²={metrics_all[mname]['R2']:.4f}  "
                f"DirAcc={metrics_all[mname]['Directional_Accuracy']:.1f}%"
            )

        except Exception as e:
            log.error(f"[{mname}] Evaluation failed: {e}", exc_info=True)

    return predictions, metrics_all, y_true


def save_tables(
    metrics_all: dict,
    ticker: str,
) -> pd.DataFrame:
    """Build and save comparison tables."""
    comp_df = build_comparison_table(metrics_all)

    # CSV
    comp_csv = cfg.tables_dir / "model_comparison.csv"
    comp_df.to_csv(comp_csv)
    log.info(f"Comparison table (CSV) → {comp_csv}")

    # Excel
    comp_xl = cfg.tables_dir / "model_comparison.xlsx"
    comp_df.to_excel(comp_xl)
    log.info(f"Comparison table (XLSX) → {comp_xl}")

    # Markdown
    comp_md = cfg.tables_dir / "model_comparison.md"
    comp_md.write_text(comp_df.to_markdown())
    log.info(f"Comparison table (MD) → {comp_md}")

    return comp_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all trained models.")
    parser.add_argument("--ticker", default="AAPL")
    args = parser.parse_args()
    ticker = args.ticker.upper()

    # Load dataset info
    ds_info_path = cfg.results_dir / "dataset_info.pkl"
    if not ds_info_path.exists():
        log.error(f"Dataset info not found: {ds_info_path}")
        log.error("Run: python scripts/train.py first.")
        sys.exit(1)

    ds_info = joblib.load(ds_info_path)
    dates_test = ds_info["dates_test"]

    log.info("=" * 55)
    log.info("  Stock Price Prediction — Evaluation")
    log.info("=" * 55)

    # Generate predictions
    predictions, metrics_all, y_true = load_predictions(ticker, ds_info)

    if not predictions:
        log.error("No predictions generated. Ensure models are trained first.")
        sys.exit(1)

    # Save all predictions
    preds_df = pd.DataFrame(predictions, index=dates_test[-len(list(predictions.values())[0]):])
    preds_df.insert(0, "Actual", y_true)
    preds_path = cfg.results_dir / "predictions.csv"
    preds_df.to_csv(preds_path)
    log.info(f"\nAll predictions saved → {preds_path}")

    # Build comparison table
    comp_df = save_tables(metrics_all, ticker)

    log.info("\n" + "=" * 70)
    log.info("  MODEL COMPARISON TABLE")
    log.info("=" * 70)
    log.info("\n" + comp_df[["RMSE", "MAE", "MAPE", "R2", "Directional_Accuracy",
                              "Sharpe_Ratio"]].to_string())

    # Best model
    best_model_name = comp_df.index[0]  # sorted by RMSE ascending
    best_metrics = metrics_all[best_model_name]
    best_json = {
        "model_name": best_model_name,
        **{k: float(v) for k, v in best_metrics.items()},
    }
    (cfg.results_dir / "best_model.json").write_text(json.dumps(best_json, indent=2))
    log.info(f"\n🏆 Best model: {best_model_name}  RMSE={best_metrics['RMSE']:.4f}")

    # ── Visualisations ────────────────────────────────────────────────
    log.info("\nGenerating visualisations …")
    plotter = StockPlotter(cfg.figures_dir, cfg.visualization)

    # Load raw data for candlestick
    raw_path = cfg.raw_dir / f"{ticker}_raw.csv"
    feat_path = cfg.processed_dir / f"{ticker}_features.csv"
    feat_df = pd.read_csv(feat_path, index_col=0, parse_dates=True)

    # Use test-set dates
    n_preds = len(list(predictions.values())[0])
    test_dates = pd.DatetimeIndex(dates_test[-n_preds:])

    # 1. Actual vs Predicted
    plotter.plot_actual_vs_predicted(test_dates, y_true, predictions)

    # 2. Residuals
    plotter.plot_residuals(test_dates, y_true, predictions)

    # 3. Error distribution
    plotter.plot_error_distribution(y_true, predictions)

    # 4. Correlation heatmap
    plotter.plot_correlation_heatmap(feat_df)

    # 5. Feature importance (best tree model)
    tree_models = ["random_forest", "xgboost", "lightgbm", "catboost"]
    for tm in tree_models:
        model_path = cfg.models_dir / f"{tm}.pkl"
        if model_path.exists():
            sk_model = joblib.load(model_path)
            if hasattr(sk_model, "feature_importances_"):
                fi = sk_model.feature_importances_
                feature_names = ds_info["feature_cols"]
                if len(fi) == len(feature_names):
                    plotter.plot_feature_importance(feature_names, fi, tm)
            break

    # 6 & 7. Learning curves for DL models
    for mname in DL_MODELS:
        hist_path = cfg.results_dir / f"{mname}_history.json"
        if hist_path.exists():
            history = json.loads(hist_path.read_text())
            plotter.plot_learning_curves(history, mname)

    # 8. Model comparison bar chart
    plotter.plot_model_comparison(comp_df)

    # 9. Prediction horizon (best model)
    if best_model_name in predictions:
        plotter.plot_prediction_horizon(
            test_dates, y_true, predictions[best_model_name], best_model_name
        )

    # 10. Rolling forecast (best model)
    if best_model_name in predictions:
        plotter.plot_rolling_forecast(
            test_dates, y_true, predictions[best_model_name],
            model_name=best_model_name,
        )

    # 11. Candlestick
    if raw_path.exists():
        raw_df = pd.read_csv(raw_path, index_col=0, parse_dates=True)
        plotter.plot_candlestick(raw_df, ticker=ticker)

    # 12. Interactive Plotly
    plotter.plot_interactive(test_dates, y_true, predictions)

    log.info("\nEvaluation complete. Run: python scripts/generate_report.py")


if __name__ == "__main__":
    main()
