#!/usr/bin/env python3
"""
Full training pipeline: all ML + DL models with optional HPO.

Usage
-----
python scripts/train.py                            # Train all models
python scripts/train.py --models rf xgb lgbm      # Train specific models
python scripts/train.py --hpo --hpo_trials 30     # With hyperparameter optimisation
python scripts/train.py --ticker MSFT              # Different ticker
python scripts/train.py --skip_dl                  # Skip deep learning (faster)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd

from src.config import cfg, ALL_MODELS, DL_MODELS, ML_MODELS
from src.dataset import StockDataset
from src.logger import log
from src.training.trainer import HyperparameterOptimizer


# ──────────────────────────────────────────────────────────────────────
# Model factory
# ──────────────────────────────────────────────────────────────────────

def get_model(name: str, n_features: int = 1):
    """Instantiate a model by name."""
    from src.models.ml_models import (
        LinearRegressionModel, RandomForestModel, XGBoostModel,
        LightGBMModel, CatBoostModel,
    )
    from src.models.dl_models import (
        LSTMModel, GRUModel, BiLSTMModel, CNNLSTMModel, TransformerModel,
    )
    registry = {
        "linear_regression": LinearRegressionModel,
        "random_forest": RandomForestModel,
        "xgboost": XGBoostModel,
        "lightgbm": LightGBMModel,
        "catboost": CatBoostModel,
        "lstm": lambda: LSTMModel(n_features=n_features),
        "gru": lambda: GRUModel(n_features=n_features),
        "bilstm": lambda: BiLSTMModel(n_features=n_features),
        "cnn_lstm": lambda: CNNLSTMModel(n_features=n_features),
        "transformer": lambda: TransformerModel(n_features=n_features),
    }
    if name not in registry:
        raise ValueError(f"Unknown model: {name}. Choose from {list(registry.keys())}")
    factory = registry[name]
    return factory() if callable(factory) and not isinstance(factory, type) else factory()


# ──────────────────────────────────────────────────────────────────────
# Training pipeline
# ──────────────────────────────────────────────────────────────────────

def train_all(
    ticker: str = "AAPL",
    models_to_train: List[str] = None,
    run_hpo: bool = False,
    hpo_trials: int = 30,
    skip_dl: bool = False,
) -> Dict:
    """
    Train all models and persist them.

    Returns
    -------
    dict
        {model_name: {"model": ..., "time_s": float}}
    """
    if models_to_train is None:
        models_to_train = list(ALL_MODELS)
    if skip_dl:
        models_to_train = [m for m in models_to_train if m not in DL_MODELS]

    # ── Load and prepare dataset ──────────────────────────────────────
    feat_path = cfg.processed_dir / f"{ticker}_features.csv"
    if not feat_path.exists():
        log.error(f"Features not found: {feat_path}")
        log.error("Run: python scripts/preprocess.py first.")
        sys.exit(1)

    ds = StockDataset(cfg.data)
    ds.load(feat_path).prepare(
        target_col=cfg.data.target_col,
        horizon=cfg.data.prediction_horizon,
    )

    X_train, X_val, X_test, y_train, y_val, y_test = ds.split(
        test_size=cfg.data.test_size,
        val_size=cfg.data.val_size,
    )
    X_train_s, X_val_s, X_test_s, y_train_s, y_val_s, y_test_s = ds.scale(
        X_train, X_val, X_test, y_train, y_val, y_test
    )

    # Save dataset split info and scaler for prediction script
    joblib.dump(
        {
            "scaler_X": ds.scaler_X,
            "scaler_y": ds.scaler_y,
            "feature_cols": ds.feature_cols,
            "dates_test": ds.dates[-len(X_test):],
            "y_test": y_test,                       # original scale
            "y_test_s": y_test_s,
            "X_test_s": X_test_s,
        },
        cfg.results_dir / "dataset_info.pkl",
    )
    log.info(f"Dataset info saved → {cfg.results_dir / 'dataset_info.pkl'}")

    n_features = X_train_s.shape[1]
    seq_len = cfg.data.sequence_length

    # Build DL sequences
    X_tr_seq, y_tr_seq = StockDataset.build_sequences(X_train_s, y_train_s, seq_len)
    X_vl_seq, y_vl_seq = StockDataset.build_sequences(X_val_s, y_val_s, seq_len)
    X_ts_seq, y_ts_seq = StockDataset.build_sequences(X_test_s, y_test_s, seq_len)

    # ── Optional HPO ─────────────────────────────────────────────────
    best_params: Dict = {}
    if run_hpo:
        log.info("\n" + "=" * 50)
        log.info("  Hyperparameter Optimisation (Optuna)")
        log.info("=" * 50)
        hpo_targets = [m for m in models_to_train if m in ML_MODELS and m != "linear_regression"]
        for mname in hpo_targets:
            log.info(f"\n[HPO] Optimising {mname} with {hpo_trials} trials …")
            opt = HyperparameterOptimizer(mname, X_train_s, y_train_s, X_val_s, y_val_s)
            best_params[mname] = opt.optimize(n_trials=hpo_trials)
        # Save all best params
        if best_params:
            out = cfg.results_dir / "best_params.json"
            out.write_text(json.dumps(best_params, indent=2))
            log.info(f"Best params saved → {out}")

    # ── Train each model ─────────────────────────────────────────────
    trained: Dict = {}
    summary_rows = []

    log.info("\n" + "=" * 50)
    log.info("  Model Training")
    log.info("=" * 50)

    for mname in models_to_train:
        log.info(f"\n{'─' * 40}")
        log.info(f"  Training: {mname}")
        log.info(f"{'─' * 40}")
        t0 = time.time()
        is_dl = mname in DL_MODELS
        try:
            if is_dl:
                model = get_model(mname, n_features)
                model.fit(X_tr_seq, y_tr_seq, X_vl_seq, y_vl_seq)
                # Store test predictions (scaled)
                preds_s = model.predict(X_ts_seq)
                preds = ds.inverse_transform_y(preds_s)
                y_true = ds.inverse_transform_y(y_ts_seq)
            else:
                model = get_model(mname, n_features)
                model.fit(X_train_s, y_train_s, X_val_s, y_val_s)
                preds_s = model.predict(X_test_s)
                preds = ds.inverse_transform_y(preds_s)
                y_true = y_test

            elapsed = time.time() - t0

            # Save model
            suffix = ".pt" if is_dl else ".pkl"
            model_path = cfg.models_dir / f"{mname}{suffix}"
            if is_dl:
                import torch
                model.save(model_path)
            else:
                if mname == "catboost":
                    model.save(model_path.with_suffix(".cbm"))
                else:
                    joblib.dump(model.model, model_path)
                    log.info(f"[{mname}] Model saved → {model_path}")

            # Quick metrics
            from src.evaluation.metrics import evaluate_model
            metrics = evaluate_model(y_true, preds)
            trained[mname] = {
                "model": model,
                "preds": preds,
                "y_true": y_true,
                "metrics": metrics,
                "time_s": elapsed,
                "is_dl": is_dl,
            }
            summary_rows.append({
                "Model": mname,
                "RMSE": f"{metrics['RMSE']:.4f}",
                "MAE": f"{metrics['MAE']:.4f}",
                "R²": f"{metrics['R2']:.4f}",
                "Dir.Acc%": f"{metrics['Directional_Accuracy']:.1f}",
                "Time(s)": f"{elapsed:.1f}",
            })
            log.info(
                f"[{mname}] RMSE={metrics['RMSE']:.4f}  MAE={metrics['MAE']:.4f}  "
                f"R²={metrics['R2']:.4f}  Time={elapsed:.1f}s"
            )

            # Save learning history for DL models
            if is_dl and hasattr(model, "history"):
                hist_path = cfg.results_dir / f"{mname}_history.json"
                hist_path.write_text(json.dumps(model.history))

        except Exception as e:
            log.error(f"[{mname}] Training failed: {e}", exc_info=True)
            continue

    # ── Summary table ─────────────────────────────────────────────────
    if summary_rows:
        summary_df = pd.DataFrame(summary_rows).set_index("Model")
        log.info("\n" + "=" * 60)
        log.info("  Training Summary")
        log.info("=" * 60)
        log.info("\n" + summary_df.to_string())

        # Save summary
        summary_path = cfg.results_dir / "training_summary.csv"
        summary_df.to_csv(summary_path)
        log.info(f"\nSummary saved → {summary_path}")

    # ── Best model selection ──────────────────────────────────────────
    if trained:
        best_name = min(
            trained, key=lambda k: trained[k]["metrics"]["RMSE"]
        )
        best_info = {
            "model_name": best_name,
            "RMSE": trained[best_name]["metrics"]["RMSE"],
            "R2": trained[best_name]["metrics"]["R2"],
            "Directional_Accuracy": trained[best_name]["metrics"]["Directional_Accuracy"],
        }
        best_path = cfg.results_dir / "best_model.json"
        best_path.write_text(json.dumps(best_info, indent=2))
        log.info(f"\n🏆 Best model: {best_name}  RMSE={best_info['RMSE']:.4f}")
        log.info(f"Best model info saved → {best_path}")

    log.info("\nTraining complete. Run: python scripts/evaluate.py")
    return trained


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Train all stock prediction models.")
    parser.add_argument("--ticker", default="AAPL")
    parser.add_argument(
        "--models", nargs="+", default=None,
        choices=ALL_MODELS,
        help="Which models to train (default: all)",
    )
    parser.add_argument("--hpo", action="store_true", help="Run Optuna HPO")
    parser.add_argument("--hpo_trials", type=int, default=30)
    parser.add_argument("--skip_dl", action="store_true", help="Skip DL models")
    args = parser.parse_args()

    train_all(
        ticker=args.ticker.upper(),
        models_to_train=args.models,
        run_hpo=args.hpo,
        hpo_trials=args.hpo_trials,
        skip_dl=args.skip_dl,
    )


if __name__ == "__main__":
    main()
