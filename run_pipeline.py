#!/usr/bin/env python3
"""
Master pipeline runner — executes the full project pipeline end-to-end.

Usage
-----
python run_pipeline.py                         # Full pipeline, AAPL
python run_pipeline.py --ticker MSFT           # Different ticker
python run_pipeline.py --skip_dl               # Skip DL (faster)
python run_pipeline.py --hpo                   # Enable Optuna HPO
python run_pipeline.py --days 5                # Predict next 5 days
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

# Reconfigure standard streams to UTF-8 on Windows to prevent UnicodeEncodeErrors
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


def _run_step(name: str, cmd: list, cwd: Path) -> bool:
    print(f"\n{'=' * 60}")
    print(f"  STEP: {name}")
    print(f"{'=' * 60}")
    t0 = time.time()
    result = subprocess.run(cmd, cwd=str(cwd))
    elapsed = time.time() - t0
    if result.returncode == 0:
        print(f"  ✅  {name} completed in {elapsed:.1f}s")
        return True
    else:
        print(f"  ❌  {name} FAILED (exit code {result.returncode})")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full prediction pipeline.")
    parser.add_argument("--ticker", default="AAPL")
    parser.add_argument("--skip_dl", action="store_true")
    parser.add_argument("--hpo", action="store_true")
    parser.add_argument("--hpo_trials", type=int, default=30)
    parser.add_argument("--days", type=int, default=5)
    parser.add_argument("--no_pdf", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    py = sys.executable

    steps = [
        (
            "Download Data",
            [py, "scripts/download_data.py", "--ticker", args.ticker],
        ),
        (
            "Feature Engineering",
            [py, "scripts/preprocess.py", "--ticker", args.ticker],
        ),
    ]

    # Train
    train_cmd = [py, "scripts/train.py", "--ticker", args.ticker]
    if args.skip_dl:
        train_cmd.append("--skip_dl")
    if args.hpo:
        train_cmd += ["--hpo", "--hpo_trials", str(args.hpo_trials)]
    steps.append(("Train Models", train_cmd))

    steps += [
        ("Evaluate Models", [py, "scripts/evaluate.py", "--ticker", args.ticker]),
    ]

    if args.no_pdf:
        steps.append((
            "Generate Report",
            [py, "scripts/generate_report.py", "--ticker", args.ticker, "--no_pdf"],
        ))
    else:
        steps.append((
            "Generate Report",
            [py, "scripts/generate_report.py", "--ticker", args.ticker],
        ))

    steps.append((
        "Predict Next Days",
        [py, "scripts/predict.py", "--ticker", args.ticker, "--days", str(args.days)],
    ))

    print("\n" + "=" * 60)
    print("  Stock Price Prediction — Full Pipeline")
    print(f"  Ticker: {args.ticker}  |  Steps: {len(steps)}")
    print("=" * 60)

    t_total = time.time()
    failed = []
    for name, cmd in steps:
        ok = _run_step(name, cmd, root)
        if not ok:
            failed.append(name)

    print("\n" + "=" * 60)
    print("  Pipeline Summary")
    print("=" * 60)
    print(f"  Total time : {time.time() - t_total:.1f}s")
    print(f"  Steps OK   : {len(steps) - len(failed)}/{len(steps)}")
    if failed:
        print(f"  Failed     : {failed}")
    else:
        print("  Status     : ✅ All steps completed successfully!")
        print(f"\n  📊 Open report: reports/Final_Report.html")
        print(f"  📈 Predictions: results/predictions.csv")
    print("=" * 60)


if __name__ == "__main__":
    main()
