#!/usr/bin/env python3
"""
Virtual environment creator and dependency installer for Stock Price Prediction.

Usage
-----
Windows:  python scripts/create_venv.py
Linux/macOS: python3 scripts/create_venv.py

Optional flags:
  --name   ENV_NAME   Name of the virtual environment (default: venv)
  --force             Delete existing venv and recreate
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path


# ── Helpers ───────────────────────────────────────────────────────────

def _print(msg: str, level: str = "INFO") -> None:
    colours = {"INFO": "\033[92m", "WARN": "\033[93m", "ERR": "\033[91m", "RESET": "\033[0m"}
    tag = f"{colours.get(level, '')}[{level}]{colours['RESET']}"
    print(f"{tag} {msg}")


def _run(cmd: list, check: bool = True, **kwargs) -> subprocess.CompletedProcess:
    _print(f"  $ {' '.join(str(c) for c in cmd)}")
    return subprocess.run(cmd, check=check, **kwargs)


# ── Main ──────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Create project virtual environment.")
    parser.add_argument("--name", default="venv", help="Venv directory name")
    parser.add_argument("--force", action="store_true", help="Recreate if exists")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    venv_dir = project_root / args.name
    requirements = project_root / "requirements.txt"

    _print("=" * 60)
    _print("  Stock Price Prediction — Environment Setup")
    _print("=" * 60)
    _print(f"Python      : {sys.version}")
    _print(f"Platform    : {platform.system()} {platform.machine()}")
    _print(f"Project root: {project_root}")
    _print(f"Venv dir    : {venv_dir}")

    # Python version check
    if sys.version_info < (3, 11):
        _print("Python 3.11+ is required.", "ERR")
        sys.exit(1)

    # Delete existing venv if --force
    if venv_dir.exists():
        if args.force:
            _print(f"Removing existing venv at {venv_dir} ...", "WARN")
            import shutil
            shutil.rmtree(venv_dir)
        else:
            _print(f"Venv already exists at {venv_dir}. Use --force to recreate.", "WARN")

    # Create venv
    if not venv_dir.exists():
        _print(f"\nCreating virtual environment: {args.name} ...")
        _run([sys.executable, "-m", "venv", str(venv_dir)])
        _print("Virtual environment created.")

    # Determine python/pip paths inside venv
    is_windows = platform.system() == "Windows"
    if is_windows:
        python_bin = venv_dir / "Scripts" / "python.exe"
        pip_bin = venv_dir / "Scripts" / "pip.exe"
    else:
        python_bin = venv_dir / "bin" / "python"
        pip_bin = venv_dir / "bin" / "pip"

    # Upgrade pip
    _print("\nUpgrading pip ...")
    _run([str(python_bin), "-m", "pip", "install", "--upgrade", "pip", "--quiet"])

    # Install requirements
    if not requirements.exists():
        _print(f"requirements.txt not found at {requirements}", "ERR")
        sys.exit(1)

    _print(f"\nInstalling dependencies from {requirements} ...")
    _print("This may take several minutes - please wait.\n")
    _run([str(pip_bin), "install", "-r", str(requirements), "--quiet"])
    _print("\nAll dependencies installed successfully.")

    # Verify critical packages
    _print("\nVerifying critical packages ...")
    checks = [
        "yfinance", "pandas", "numpy", "sklearn",
        "xgboost", "lightgbm", "catboost",
        "torch", "optuna", "plotly", "matplotlib",
    ]
    ok, failed = [], []
    for pkg in checks:
        try:
            result = subprocess.run(
                [str(python_bin), "-c", f"import {pkg}; print({pkg}.__version__ if hasattr({pkg}, '__version__') else 'ok')"],
                capture_output=True, text=True,
            )
            if result.returncode == 0:
                version = result.stdout.strip()
                _print(f"  OK   {pkg:<20} {version}")
                ok.append(pkg)
            else:
                _print(f"  FAIL {pkg}", "ERR")
                failed.append(pkg)
        except Exception:
            _print(f"  FAIL {pkg}", "ERR")
            failed.append(pkg)

    _print(f"\n{len(ok)}/{len(checks)} packages verified.")
    if failed:
        _print(f"Failed packages: {failed}", "WARN")

    # Print activation instructions
    _print("\n" + "=" * 60)
    _print("  Activation Instructions")
    _print("=" * 60)
    if is_windows:
        _print(f"  Windows CMD  : {args.name}\\Scripts\\activate.bat")
        _print(f"  Windows PS   : {args.name}\\Scripts\\Activate.ps1")
    else:
        _print(f"  Linux/macOS  : source {args.name}/bin/activate")
    _print("\nAfter activation, run the pipeline:")
    _print("  python scripts/download_data.py --ticker AAPL")
    _print("  python scripts/preprocess.py")
    _print("  python scripts/train.py")
    _print("  python scripts/evaluate.py")
    _print("  python scripts/generate_report.py")
    _print("=" * 60)


if __name__ == "__main__":
    main()
