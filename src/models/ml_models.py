"""
Classical / ensemble machine-learning models.
Each class wraps an underlying estimator and exposes a consistent
fit / predict / save / load interface.
"""

from __future__ import annotations

import joblib
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from src.config import (
    CatBoostConfig,
    LightGBMConfig,
    LinearConfig,
    RandomForestConfig,
    XGBoostConfig,
    cfg,
)
from src.logger import log


# ──────────────────────────────────────────────────────────────────────
# Base
# ──────────────────────────────────────────────────────────────────────
class BaseMLModel:
    """Thin wrapper providing a common interface for all sklearn-style models."""

    name: str = "base"

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "BaseMLModel":
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)
        log.info(f"[{self.name}] Model saved → {path}")

    def load(self, path: Path) -> "BaseMLModel":
        self.model = joblib.load(path)
        log.info(f"[{self.name}] Model loaded ← {path}")
        return self

    def get_feature_importance(self) -> Optional[np.ndarray]:
        return getattr(self.model, "feature_importances_", None)


# ──────────────────────────────────────────────────────────────────────
# Linear Regression
# ──────────────────────────────────────────────────────────────────────
class LinearRegressionModel(BaseMLModel):
    name = "linear_regression"

    def __init__(self, model_cfg: Optional[LinearConfig] = None) -> None:
        self.model_cfg = model_cfg or cfg.linear
        self.model = LinearRegression(fit_intercept=self.model_cfg.fit_intercept)

    def fit(self, X_train, y_train, X_val=None, y_val=None) -> "LinearRegressionModel":
        log.info(f"[{self.name}] Training …")
        self.model.fit(X_train, y_train)
        log.info(f"[{self.name}] Training complete.")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def get_feature_importance(self) -> Optional[np.ndarray]:
        return np.abs(self.model.coef_)


# ──────────────────────────────────────────────────────────────────────
# Random Forest
# ──────────────────────────────────────────────────────────────────────
class RandomForestModel(BaseMLModel):
    name = "random_forest"

    def __init__(self, model_cfg: Optional[RandomForestConfig] = None) -> None:
        self.model_cfg = model_cfg or cfg.random_forest
        self.model = RandomForestRegressor(
            n_estimators=self.model_cfg.n_estimators,
            max_depth=self.model_cfg.max_depth,
            min_samples_split=self.model_cfg.min_samples_split,
            min_samples_leaf=self.model_cfg.min_samples_leaf,
            n_jobs=self.model_cfg.n_jobs,
            random_state=self.model_cfg.random_state,
        )

    def fit(self, X_train, y_train, X_val=None, y_val=None) -> "RandomForestModel":
        log.info(f"[{self.name}] Training {self.model_cfg.n_estimators} trees …")
        self.model.fit(X_train, y_train)
        log.info(f"[{self.name}] Training complete.")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


# ──────────────────────────────────────────────────────────────────────
# XGBoost
# ──────────────────────────────────────────────────────────────────────
class XGBoostModel(BaseMLModel):
    name = "xgboost"

    def __init__(self, model_cfg: Optional[XGBoostConfig] = None) -> None:
        self.model_cfg = model_cfg or cfg.xgboost
        import xgboost as xgb  # lazy import
        self.model = xgb.XGBRegressor(
            n_estimators=self.model_cfg.n_estimators,
            learning_rate=self.model_cfg.learning_rate,
            max_depth=self.model_cfg.max_depth,
            subsample=self.model_cfg.subsample,
            colsample_bytree=self.model_cfg.colsample_bytree,
            reg_alpha=self.model_cfg.reg_alpha,
            reg_lambda=self.model_cfg.reg_lambda,
            random_state=self.model_cfg.random_state,
            n_jobs=self.model_cfg.n_jobs,
            verbosity=0,
        )

    def fit(self, X_train, y_train, X_val=None, y_val=None) -> "XGBoostModel":
        log.info(f"[{self.name}] Training …")
        eval_set = [(X_val, y_val)] if X_val is not None else None
        callbacks = []
        if X_val is not None:
            import xgboost as xgb
            callbacks.append(
                xgb.callback.EarlyStopping(
                    rounds=self.model_cfg.early_stopping_rounds, save_best=True
                )
            )
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            callbacks=callbacks if callbacks else None,
            verbose=False,
        )
        log.info(f"[{self.name}] Training complete.")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


# ──────────────────────────────────────────────────────────────────────
# LightGBM
# ──────────────────────────────────────────────────────────────────────
class LightGBMModel(BaseMLModel):
    name = "lightgbm"

    def __init__(self, model_cfg: Optional[LightGBMConfig] = None) -> None:
        self.model_cfg = model_cfg or cfg.lightgbm
        import lightgbm as lgb  # lazy import
        self.model = lgb.LGBMRegressor(
            n_estimators=self.model_cfg.n_estimators,
            learning_rate=self.model_cfg.learning_rate,
            max_depth=self.model_cfg.max_depth,
            num_leaves=self.model_cfg.num_leaves,
            subsample=self.model_cfg.subsample,
            colsample_bytree=self.model_cfg.colsample_bytree,
            reg_alpha=self.model_cfg.reg_alpha,
            reg_lambda=self.model_cfg.reg_lambda,
            random_state=self.model_cfg.random_state,
            n_jobs=self.model_cfg.n_jobs,
            verbose=self.model_cfg.verbose,
        )

    def fit(self, X_train, y_train, X_val=None, y_val=None) -> "LightGBMModel":
        log.info(f"[{self.name}] Training …")
        callbacks = []
        if X_val is not None:
            import lightgbm as lgb
            callbacks = [
                lgb.early_stopping(self.model_cfg.early_stopping_rounds, verbose=False),
                lgb.log_evaluation(period=-1),
            ]
        eval_set = [(X_val, y_val)] if X_val is not None else None
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            callbacks=callbacks if callbacks else None,
        )
        log.info(f"[{self.name}] Training complete.")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


# ──────────────────────────────────────────────────────────────────────
# CatBoost
# ──────────────────────────────────────────────────────────────────────
class CatBoostModel(BaseMLModel):
    name = "catboost"

    def __init__(self, model_cfg: Optional[CatBoostConfig] = None) -> None:
        self.model_cfg = model_cfg or cfg.catboost
        from catboost import CatBoostRegressor  # lazy import
        self.model = CatBoostRegressor(
            iterations=self.model_cfg.iterations,
            learning_rate=self.model_cfg.learning_rate,
            depth=self.model_cfg.depth,
            l2_leaf_reg=self.model_cfg.l2_leaf_reg,
            random_seed=self.model_cfg.random_seed,
            verbose=self.model_cfg.verbose,
            early_stopping_rounds=self.model_cfg.early_stopping_rounds,
        )

    def fit(self, X_train, y_train, X_val=None, y_val=None) -> "CatBoostModel":
        log.info(f"[{self.name}] Training …")
        eval_set = (X_val, y_val) if X_val is not None else None
        self.model.fit(X_train, y_train, eval_set=eval_set, verbose=False)
        log.info(f"[{self.name}] Training complete.")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(path))
        log.info(f"[{self.name}] Model saved → {path}")

    def load(self, path: Path) -> "CatBoostModel":
        from catboost import CatBoostRegressor
        self.model = CatBoostRegressor()
        self.model.load_model(str(path))
        log.info(f"[{self.name}] Model loaded ← {path}")
        return self
