#!/usr/bin/env python3
"""
Prediction script: load best model and predict next N days.

Usage
-----
python scripts/predict.py                          # Predict next 1 day
python scripts/predict.py --days 5                 # Predict next 5 days
python scripts/predict.py --model xgboost          # Use specific model
python scripts/predict.py --ticker AAPL --days 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime, timedelta

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd

from src.config import cfg, DL_MODELS
from src.dataset import StockDataset
from src.logger import log


def load_best_model_name() -> str:
    """Read best model name from results/best_model.json."""
    best_path = cfg.results_dir / "best_model.json"
    if not best_path.exists():
        raise FileNotFoundError(
            "best_model.json not found. Run evaluate.py first."
        )
    return json.loads(best_path.read_text())["model_name"]


def load_model(model_name: str, n_features: int):
    """Load a trained model from disk."""
    is_dl = model_name in DL_MODELS

    if is_dl:
        model_path = cfg.models_dir / f"{model_name}.pt"
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        from src.models.dl_models import (
            LSTMModel, GRUModel, BiLSTMModel, CNNLSTMModel, TransformerModel
        )
        cls_map = {
            "lstm": LSTMModel, "gru": GRUModel, "bilstm": BiLSTMModel,
            "cnn_lstm": CNNLSTMModel, "transformer": TransformerModel,
        }
        model = cls_map[model_name](n_features=n_features)
        model.load(model_path)
        return model, True

    else:
        # Try pkl first, then cbm
        pkl_path = cfg.models_dir / f"{model_name}.pkl"
        cbm_path = cfg.models_dir / f"{model_name}.cbm"
        if pkl_path.exists():
            return joblib.load(pkl_path), False
        elif cbm_path.exists():
            from catboost import CatBoostRegressor
            m = CatBoostRegressor()
            m.load_model(str(cbm_path))
            return m, False
        else:
            raise FileNotFoundError(f"No saved model found for {model_name}")


def predict_next_n_days(
    ticker: str,
    model_name: str,
    n_days: int,
) -> pd.DataFrame:
    """
    Predict the next n_days closing prices iteratively.

    Strategy
    --------
    Re-download the latest data, engineer features, scale with training
    scalers, feed to the model, then step forward iteratively.
    """
    # Load dataset info (scalers, feature columns)
    ds_info_path = cfg.results_dir / "dataset_info.pkl"
    if not ds_info_path.exists():
        raise FileNotFoundError(
            "dataset_info.pkl not found. Run train.py first."
        )
    ds_info = joblib.load(ds_info_path)
    scaler_X = ds_info["scaler_X"]
    scaler_y = ds_info["scaler_y"]
    feature_cols = ds_info["feature_cols"]
    n_features = len(feature_cols)

    model, is_dl = load_model(model_name, n_features)
    seq_len = cfg.data.sequence_length

    # Download latest data for context
    log.info(f"Downloading latest {ticker} data for inference …")
    import yfinance as yf
    lookback_days = seq_len + 200  # enough for feature warmup
    df_live = yf.download(
        ticker,
        period=f"{lookback_days}d",
        interval="1d",
        progress=False,
    )
    if isinstance(df_live.columns, pd.MultiIndex):
        df_live.columns = df_live.columns.get_level_values(0)

    # Feature engineering
    from src.feature_engineering import FeatureEngineer
    fe = FeatureEngineer(cfg.features)
    df_feat = fe.fit_transform(df_live)

    # Align to training feature columns
    available = [c for c in feature_cols if c in df_feat.columns]
    missing_cols = [c for c in feature_cols if c not in df_feat.columns]
    if missing_cols:
        log.warning(f"Missing {len(missing_cols)} feature columns; filling with 0.")
        for mc in missing_cols:
            df_feat[mc] = 0.0
    df_feat = df_feat[feature_cols]

    X_raw = df_feat.values.astype(np.float32)
    X_scaled = scaler_X.transform(X_raw)

    predictions = []
    last_date = df_live.index[-1]

    for day_i in range(n_days):
        if is_dl:
            # Use last seq_len rows as context window
            if len(X_scaled) < seq_len:
                log.error("Not enough data for DL sequence. Increase lookback.")
                break
            X_seq = X_scaled[-seq_len:].reshape(1, seq_len, n_features)
            pred_s = model.predict(X_seq)
        else:
            X_input = X_scaled[-1:].reshape(1, -1)
            pred_s = model.predict(X_input) if hasattr(model, "predict") else model.predict(X_input)

        # Inverse transform
        pred_price = scaler_y.inverse_transform(
            np.array(pred_s).reshape(-1, 1)
        ).ravel()[0]

        # Advance date (skip weekends)
        next_date = last_date + timedelta(days=1)
        while next_date.weekday() >= 5:  # Sat=5, Sun=6
            next_date += timedelta(days=1)
        last_date = next_date

        predictions.append({
            "Date": next_date.strftime("%Y-%m-%d"),
            "Predicted_Close": round(float(pred_price), 4),
            "Day": day_i + 1,
        })
        log.info(f"  Day {day_i + 1}: {next_date.date()}  →  ${pred_price:.2f}")

        # Roll forward: append a synthetic row with predicted close
        # (simple approximation: use pred_price for all OHLC)
        new_row = X_scaled[-1:].copy()
        X_scaled = np.vstack([X_scaled, new_row])

    result_df = pd.DataFrame(predictions).set_index("Date")
    return result_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict next N days of stock closing price."
    )
    parser.add_argument("--ticker", default="AAPL")
    parser.add_argument("--days", type=int, default=5, help="Days to predict ahead")
    parser.add_argument(
        "--model", default=None,
        help="Model name (default: best model from best_model.json)",
    )
    args = parser.parse_args()

    ticker = args.ticker.upper()

    # Determine model
    model_name = args.model
    if model_name is None:
        try:
            model_name = load_best_model_name()
            log.info(f"Using best model: {model_name}")
        except FileNotFoundError as e:
            log.error(str(e))
            sys.exit(1)

    log.info("=" * 55)
    log.info(f"  Predicting next {args.days} day(s) for {ticker}")
    log.info(f"  Model: {model_name}")
    log.info("=" * 55)

    try:
        result_df = predict_next_n_days(ticker, model_name, args.days)
    except Exception as e:
        log.error(f"Prediction failed: {e}", exc_info=True)
        sys.exit(1)

    # Display
    print("\n" + "=" * 45)
    print(f"  {ticker} Price Predictions ({model_name})")
    print("=" * 45)
    print(result_df.to_string())
    print("=" * 45 + "\n")

    # Save
    out_path = cfg.results_dir / "predictions.csv"
    result_df.to_csv(out_path)
    log.info(f"Predictions saved → {out_path}")


if __name__ == "__main__":
    main()
