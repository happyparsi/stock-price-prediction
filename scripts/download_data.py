#!/usr/bin/env python3
"""
Automatic stock data downloader using Yahoo Finance (yfinance).

Usage
-----
python scripts/download_data.py --ticker AAPL
python scripts/download_data.py --ticker MSFT --start 2015-01-01 --end 2024-12-31
python scripts/download_data.py --tickers AAPL MSFT GOOG TSLA NVDA META
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import yfinance as yf

from src.config import cfg
from src.logger import log


# ──────────────────────────────────────────────────────────────────────
# Download function
# ──────────────────────────────────────────────────────────────────────

def download_stock(
    ticker: str,
    start: str,
    end: str,
    interval: str = "1d",
    save_dir: Path = None,
) -> pd.DataFrame:
    """
    Download OHLCV data for a single ticker from Yahoo Finance.

    Parameters
    ----------
    ticker : str
        Stock symbol, e.g. "AAPL".
    start : str
        Start date "YYYY-MM-DD".
    end : str
        End date "YYYY-MM-DD".
    interval : str
        Candle interval: 1d, 1wk, 1mo, etc.
    save_dir : Path, optional
        Where to save the CSV.

    Returns
    -------
    pd.DataFrame
        Raw OHLCV data.
    """
    log.info(f"Downloading {ticker} | {start} → {end} @ {interval} …")
    df = yf.download(ticker, start=start, end=end, interval=interval, progress=False)

    if df.empty:
        raise ValueError(f"No data returned for {ticker}. Check the ticker symbol.")

    # Flatten multi-level columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Validate required columns
    required = {"Open", "High", "Low", "Close", "Volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    # Handle missing values
    n_before = len(df)
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df["Volume"] = df["Volume"].fillna(0)
    n_dropped = n_before - len(df)
    if n_dropped:
        log.warning(f"Dropped {n_dropped} rows with NaN OHLC values.")

    # Log statistics
    log.info(f"  Rows        : {len(df)}")
    log.info(f"  Date range  : {df.index[0].date()} → {df.index[-1].date()}")
    log.info(f"  Price range : ${df['Close'].min():.2f} – ${df['Close'].max():.2f}")
    log.info(f"  Avg volume  : {df['Volume'].mean():,.0f}")
    log.info(f"  Missing vals: {df.isnull().sum().sum()}")

    # Save
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        path = save_dir / f"{ticker}_raw.csv"
        df.to_csv(path)
        log.info(f"  Saved → {path}")

    return df


def download_multiple(
    tickers: list,
    start: str,
    end: str,
    interval: str = "1d",
    save_dir: Path = None,
) -> dict:
    """Download multiple tickers and return a dict of DataFrames."""
    results = {}
    for ticker in tickers:
        try:
            df = download_stock(ticker, start, end, interval, save_dir)
            results[ticker] = df
        except Exception as e:
            log.error(f"Failed to download {ticker}: {e}")
    return results


def print_dataset_info(df: pd.DataFrame, ticker: str) -> None:
    """Print a detailed dataset summary."""
    print("\n" + "=" * 55)
    print(f"  Dataset Summary — {ticker}")
    print("=" * 55)
    print(f"  Shape          : {df.shape}")
    print(f"  Date range     : {df.index[0].date()} → {df.index[-1].date()}")
    print(f"  Trading days   : {len(df)}")
    print(f"  Columns        : {list(df.columns)}")
    print(f"\n  Price Statistics (Close):")
    print(f"    Min     : ${df['Close'].min():.2f}")
    print(f"    Max     : ${df['Close'].max():.2f}")
    print(f"    Mean    : ${df['Close'].mean():.2f}")
    print(f"    Std Dev : ${df['Close'].std():.2f}")
    print(f"\n  Volume Statistics:")
    print(f"    Min     : {df['Volume'].min():,.0f}")
    print(f"    Max     : {df['Volume'].max():,.0f}")
    print(f"    Mean    : {df['Volume'].mean():,.0f}")
    print(f"\n  Missing Values  : {df.isnull().sum().sum()}")
    print("=" * 55 + "\n")


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download historical stock data from Yahoo Finance."
    )
    parser.add_argument(
        "--ticker", default="AAPL",
        help="Single stock ticker (default: AAPL)",
    )
    parser.add_argument(
        "--tickers", nargs="+",
        help="Multiple tickers (overrides --ticker)",
    )
    parser.add_argument(
        "--start", default=cfg.data.start_date,
        help=f"Start date YYYY-MM-DD (default: {cfg.data.start_date})",
    )
    parser.add_argument(
        "--end", default=cfg.data.end_date,
        help=f"End date YYYY-MM-DD (default: {cfg.data.end_date})",
    )
    parser.add_argument(
        "--interval", default="1d",
        choices=["1d", "1wk", "1mo"],
        help="Candle interval (default: 1d)",
    )
    args = parser.parse_args()

    tickers = args.tickers if args.tickers else [args.ticker.upper()]

    if len(tickers) == 1:
        df = download_stock(
            tickers[0], args.start, args.end, args.interval, cfg.raw_dir
        )
        print_dataset_info(df, tickers[0])
        # Update config ticker for downstream scripts
        # (downstream scripts re-read from the CSV file)
    else:
        results = download_multiple(
            tickers, args.start, args.end, args.interval, cfg.raw_dir
        )
        for ticker, df in results.items():
            print_dataset_info(df, ticker)

    log.info("Download complete. Run: python scripts/preprocess.py")


if __name__ == "__main__":
    main()
