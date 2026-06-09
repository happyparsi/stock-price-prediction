"""
Model training orchestrator with Optuna HPO and walk-forward validation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import optuna
from sklearn.model_selection import TimeSeriesSplit

from src.config import cfg, OptunaConfig, RESULTS_DIR
from src.evaluation.metrics import evaluate_model, root_mean_squared_error
from src.logger import log

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ──────────────────────────────────────────────────────────────────────
# Walk-Forward Validation
# ──────────────────────────────────────────────────────────────────────

def walk_forward_evaluate(
    model_factory: Callable,
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    is_dl: bool = False,
    seq_len: int = 60,
    scaler_y=None,
) -> Dict[str, float]:
    """
    Walk-forward (time-series) cross-validation.

    Returns averaged metrics across all folds.
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_metrics: List[Dict] = []

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_tr, X_vl = X[train_idx], X[val_idx]
        y_tr, y_vl = y[train_idx], y[val_idx]

        if is_dl:
            from src.dataset import StockDataset
            min_seq = seq_len + 10
            if len(X_tr) < min_seq or len(X_vl) < seq_len:
                log.warning(f"Fold {fold}: not enough data for sequences, skipping.")
                continue
            X_tr_s, y_tr_s = StockDataset.build_sequences(X_tr, y_tr, seq_len)
            X_vl_s, y_vl_s = StockDataset.build_sequences(X_vl, y_vl, seq_len)
            if len(X_tr_s) == 0 or len(X_vl_s) == 0:
                continue
            model = model_factory(n_features=X.shape[1])
            model.fit(X_tr_s, y_tr_s, X_vl_s, y_vl_s)
            preds = model.predict(X_vl_s)
            y_true = y_vl_s
        else:
            model = model_factory()
            model.fit(X_tr, y_tr, X_vl, y_vl)
            preds = model.predict(X_vl)
            y_true = y_vl

        # Inverse-transform if scaler provided
        if scaler_y is not None:
            preds = scaler_y.inverse_transform(preds.reshape(-1, 1)).ravel()
            y_true = scaler_y.inverse_transform(y_true.reshape(-1, 1)).ravel()

        m = evaluate_model(y_true, preds)
        fold_metrics.append(m)
        log.info(f"  Fold {fold + 1}/{n_splits}: RMSE={m['RMSE']:.4f}  R²={m['R2']:.4f}")

    if not fold_metrics:
        return {}

    avg = {k: float(np.mean([fm[k] for fm in fold_metrics])) for k in fold_metrics[0]}
    return avg


# ──────────────────────────────────────────────────────────────────────
# Optuna HPO
# ──────────────────────────────────────────────────────────────────────

class HyperparameterOptimizer:
    """
    Bayesian hyperparameter optimisation via Optuna for the ML models.

    Usage
    -----
    opt = HyperparameterOptimizer("xgboost", X_train, y_train, X_val, y_val)
    best_params = opt.optimize(n_trials=50)
    """

    def __init__(
        self,
        model_name: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        optuna_cfg: Optional[OptunaConfig] = None,
    ) -> None:
        self.model_name = model_name
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.optuna_cfg = optuna_cfg or cfg.optuna
        self.best_params: Dict[str, Any] = {}

    def optimize(self, n_trials: Optional[int] = None) -> Dict[str, Any]:
        n = n_trials or self.optuna_cfg.n_trials
        study = optuna.create_study(
            direction=self.optuna_cfg.direction,
            study_name=f"{self.optuna_cfg.study_name}_{self.model_name}",
        )
        study.optimize(
            self._objective,
            n_trials=n,
            timeout=self.optuna_cfg.timeout,
            show_progress_bar=self.optuna_cfg.show_progress_bar,
        )
        self.best_params = study.best_params
        log.info(
            f"[HPO] {self.model_name}: best RMSE={study.best_value:.4f}  "
            f"params={self.best_params}"
        )
        return self.best_params

    def save_best_params(self, all_params: Dict[str, Dict]) -> None:
        out = RESULTS_DIR / "best_params.json"
        with open(out, "w") as f:
            json.dump(all_params, f, indent=2)
        log.info(f"Best hyperparameters saved → {out}")

    def _objective(self, trial: optuna.Trial) -> float:
        params = self._suggest(trial)
        model = self._build(params)
        model.fit(self.X_train, self.y_train, self.X_val, self.y_val)
        preds = model.predict(self.X_val)
        return root_mean_squared_error(self.y_val, preds)

    def _suggest(self, trial: optuna.Trial) -> Dict[str, Any]:
        name = self.model_name
        if name == "random_forest":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "max_depth": trial.suggest_int("max_depth", 3, 20),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
            }
        elif name == "xgboost":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 100, 600),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            }
        elif name == "lightgbm":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 100, 600),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 20, 100),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            }
        elif name == "catboost":
            return {
                "iterations": trial.suggest_int("iterations", 100, 600),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "depth": trial.suggest_int("depth", 4, 10),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
            }
        else:
            return {}

    def _build(self, params: Dict[str, Any]):
        name = self.model_name
        if name == "random_forest":
            from src.config import RandomForestConfig
            from src.models.ml_models import RandomForestModel
            c = RandomForestConfig(**params)
            return RandomForestModel(c)
        elif name == "xgboost":
            from src.config import XGBoostConfig
            from src.models.ml_models import XGBoostModel
            c = XGBoostConfig(**params)
            return XGBoostModel(c)
        elif name == "lightgbm":
            from src.config import LightGBMConfig
            from src.models.ml_models import LightGBMModel
            c = LightGBMConfig(**params)
            return LightGBMModel(c)
        elif name == "catboost":
            from src.config import CatBoostConfig
            from src.models.ml_models import CatBoostModel
            c = CatBoostConfig(**params)
            return CatBoostModel(c)
        else:
            raise ValueError(f"Unknown model: {name}")
