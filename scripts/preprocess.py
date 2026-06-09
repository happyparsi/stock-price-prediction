#!/usr/bin/env python3
"""
Preprocessing pipeline: feature engineering + dataset preparation.

Usage
-----
python scripts/preprocess.py
python scripts/preprocess.py --ticker AAPL
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import cfg
from src.feature_engineering import FeatureEngineer
from src.logger import log


def main() -> None:
    parser = argparse.ArgumentParser(description="Run feature engineering pipeline.")
    parser.add_argument("--ticker", default="AAPL")
    args = parser.parse_args()

    ticker = args.ticker.upper()
    raw_path = cfg.raw_dir / f"{ticker}_raw.csv"

    if not raw_path.exists():
        log.error(f"Raw data not found: {raw_path}")
        log.error("Run: python scripts/download_data.py first.")
        sys.exit(1)

    log.info(f"Loading raw data: {raw_path}")
    df = pd.read_csv(raw_path, index_col=0, parse_dates=True)
    log.info(f"Raw shape: {df.shape}")

    # Feature engineering
    fe = FeatureEngineer(cfg.features)
    df_features = fe.fit_transform(df)

    # Save
    out_path = cfg.processed_dir / f"{ticker}_features.csv"
    df_features.to_csv(out_path)
    log.info(f"Features saved → {out_path}  (shape: {df_features.shape})")

    # Print feature summary table
    feature_cols = fe.get_feature_columns(df_features)
    log.info(f"\n  Total features: {len(feature_cols)}")
    log.info(f"  Sample features: {feature_cols[:10]}")

    # Save feature list
    feat_list_path = cfg.processed_dir / f"{ticker}_feature_list.txt"
    feat_list_path.write_text("\n".join(feature_cols))
    log.info(f"Feature list saved → {feat_list_path}")

    # Dataset statistics
    log.info("\n  Preprocessed Dataset Summary")
    log.info(f"  Shape          : {df_features.shape}")
    log.info(f"  Date range     : {df_features.index[0].date()} → {df_features.index[-1].date()}")
    log.info(f"  Missing values : {df_features.isnull().sum().sum()}")
    log.info(f"  Numeric cols   : {df_features.select_dtypes(include='number').shape[1]}")

    log.info("\nPreprocessing complete. Run: python scripts/train.py")


if __name__ == "__main__":
    main()
