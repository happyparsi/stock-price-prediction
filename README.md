# 📈 Stock Price Prediction — Research-Grade ML/DL System

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Models](https://img.shields.io/badge/Models-10-purple.svg)](src/models/)

A complete, production-ready stock price prediction system using **10 machine-learning and deep-learning models**, automated feature engineering, Bayesian hyperparameter optimisation, and professional evaluation reporting — all running **locally** with zero manual data steps.

---

## 🏗️ Architecture Overview

```
Data Download (yfinance)
        │
        ▼
Advanced Feature Engineering (60+ features)
        │
        ▼
TimeSeriesSplit / Walk-Forward Validation
        │
        ├──── Classical ML ─────────────────────────────────┐
        │     Linear Regression, Random Forest,             │
        │     XGBoost, LightGBM, CatBoost                   │
        │                                                    │
        └──── Deep Learning ────────────────────────────────┤
              LSTM, GRU, BiLSTM, CNN-LSTM, Transformer      │
                                                            │
                                                            ▼
                                              Optuna HPO (Bayesian)
                                                            │
                                                            ▼
                                         Evaluation Metrics + Visualisations
                                                            │
                                                            ▼
                                                  HTML + PDF Report
```

---

## ✨ Features

| Category | Details |
|---|---|
| **Data** | Auto-download via yfinance; any ticker; custom date ranges |
| **Features** | 60+ engineered: SMAs, EMAs, RSI, MACD, Bollinger, ATR, OBV, lags, calendar |
| **Models** | 10 total: Linear, RF, XGBoost, LightGBM, CatBoost, LSTM, GRU, BiLSTM, CNN-LSTM, Transformer |
| **Training** | TimeSeriesSplit, walk-forward validation, early stopping, LR scheduling |
| **HPO** | Optuna Bayesian optimisation for all tree-based models |
| **Metrics** | MAE, MSE, RMSE, RMSLE, MAPE, R², Directional Accuracy, Sharpe, Sortino |
| **Plots** | 10 chart types: candlestick, actual vs predicted, residuals, feature importance, etc. |
| **Reports** | Auto-generated HTML & PDF final report with all figures embedded |
| **GitHub** | One-command publish via `publish_to_github.py` |

---

## 📁 Project Structure

```
stock-price-prediction/
│
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── pyproject.toml               # Project metadata & tooling config
├── .gitignore
├── LICENSE
│
├── data/
│   ├── raw/                     # TICKER_raw.csv (downloaded)
│   └── processed/               # TICKER_features.csv (engineered)
│
├── scripts/
│   ├── create_venv.py           # Virtual environment setup
│   ├── download_data.py         # Data download (yfinance)
│   ├── preprocess.py            # Feature engineering pipeline
│   ├── train.py                 # Train all models
│   ├── evaluate.py              # Evaluate + visualise
│   ├── predict.py               # Predict next N days
│   ├── generate_report.py       # Build HTML + PDF report
│   └── publish_to_github.py     # GitHub automation
│
├── src/
│   ├── config.py                # Central configuration (all params)
│   ├── logger.py                # Coloured logging
│   ├── feature_engineering.py   # 60+ financial features
│   ├── dataset.py               # Data splitting, scaling, sequences
│   ├── models/
│   │   ├── ml_models.py         # LR, RF, XGBoost, LGBM, CatBoost
│   │   └── dl_models.py         # LSTM, GRU, BiLSTM, CNN-LSTM, Transformer
│   ├── training/
│   │   └── trainer.py           # Walk-forward + Optuna HPO
│   ├── evaluation/
│   │   └── metrics.py           # All regression + finance metrics
│   └── visualization/
│       └── plotter.py           # 10 chart types (matplotlib + plotly)
│
├── reports/
│   ├── Final_Report.html        # Self-contained HTML report
│   ├── Final_Report.pdf         # PDF version
│   ├── figures/                 # PNG + SVG charts
│   └── tables/                  # CSV, Excel, Markdown tables
│
├── results/
│   ├── best_model.json          # Best model details
│   ├── best_params.json         # Optuna best hyperparameters
│   ├── predictions.csv          # All model predictions
│   ├── training_summary.csv     # Training overview
│   └── dataset_info.pkl         # Scalers + feature list
│
└── models/                      # Saved model files (.pt / .pkl / .cbm)
```

---

## ⚙️ Installation

### Step 1 — Clone or download the project

```bash
git clone https://github.com/YOUR_USERNAME/stock-price-prediction.git
cd stock-price-prediction
```

### Step 2 — Create virtual environment

**Windows:**
```cmd
python scripts/create_venv.py
venv\Scripts\activate.bat
```

**Linux / macOS:**
```bash
python3 scripts/create_venv.py
source venv/bin/activate
```

> The script auto-installs all dependencies and verifies critical packages.

---

## 🚀 Quick Start — Full Pipeline

```bash
# 1. Download AAPL data (2015–2024)
python scripts/download_data.py --ticker AAPL

# 2. Feature engineering (60+ features)
python scripts/preprocess.py --ticker AAPL

# 3. Train all 10 models
python scripts/train.py --ticker AAPL

# 4. Evaluate and generate visualisations
python scripts/evaluate.py --ticker AAPL

# 5. Generate HTML + PDF report
python scripts/generate_report.py --ticker AAPL

# 6. Predict next 5 days
python scripts/predict.py --ticker AAPL --days 5
```

---

## 📊 Dataset Download

```bash
# Single ticker
python scripts/download_data.py --ticker AAPL

# Multiple tickers at once
python scripts/download_data.py --tickers AAPL MSFT GOOG TSLA NVDA META

# Custom date range
python scripts/download_data.py --ticker NVDA --start 2018-01-01 --end 2024-12-31
```

Supported tickers: any valid Yahoo Finance symbol — AAPL, MSFT, GOOG, TSLA, NVDA, META, AMZN, etc.

---

## 🧠 Model Training

```bash
# Train all models (default)
python scripts/train.py

# Train specific models
python scripts/train.py --models xgboost lightgbm lstm transformer

# With Bayesian HPO (Optuna, 50 trials each)
python scripts/train.py --hpo --hpo_trials 50

# Skip deep learning (faster, CPU-only systems)
python scripts/train.py --skip_dl

# Different ticker
python scripts/train.py --ticker MSFT
```

---

## 📐 Evaluation

```bash
python scripts/evaluate.py --ticker AAPL
```

Generates:
- Full metrics table (CSV / Excel / Markdown) → `reports/tables/`
- 10+ visualisation figures → `reports/figures/`
- `results/best_model.json` — winner model

---

## 🔮 Prediction

```bash
# Predict next 5 days using best model
python scripts/predict.py --days 5

# Use specific model
python scripts/predict.py --model xgboost --days 10

# Different ticker
python scripts/predict.py --ticker TSLA --days 3
```

Output is saved to `results/predictions.csv`.

---

## 📄 Report Generation

```bash
# Full HTML + PDF report
python scripts/generate_report.py

# HTML only (skip PDF)
python scripts/generate_report.py --no_pdf
```

Opens `reports/Final_Report.html` in any browser for a complete research report.

---

## 🐙 GitHub Publishing

```bash
# Set your GitHub token
export GITHUB_TOKEN=ghp_xxxxxxxxxxxxxxxxxxxx    # Linux/macOS
set GITHUB_TOKEN=ghp_xxxxxxxxxxxxxxxxxxxx        # Windows

# Publish (creates repo + pushes code)
python scripts/publish_to_github.py

# Private repository
python scripts/publish_to_github.py --private

# Custom repo name
python scripts/publish_to_github.py --repo my-ml-project

# Dry run (preview actions)
python scripts/publish_to_github.py --dry_run
```

---

## 📈 Evaluation Metrics

| Metric | Description |
|---|---|
| **MAE** | Mean Absolute Error — average $ error |
| **MSE** | Mean Squared Error |
| **RMSE** | Root MSE — penalises large errors |
| **RMSLE** | Root Mean Squared Log Error |
| **MAPE** | Mean Absolute Percentage Error |
| **R²** | Coefficient of determination (1 = perfect) |
| **Directional Accuracy** | % of correct trend direction predictions |
| **Sharpe Ratio** | Risk-adjusted strategy return (annualised) |
| **Sortino Ratio** | Downside-risk-adjusted return |

---

## 🔧 Configuration

All parameters live in `src/config.py`. Key settings:

```python
# Data
cfg.data.ticker = "AAPL"
cfg.data.start_date = "2015-01-01"
cfg.data.sequence_length = 60       # DL lookback window

# Training
cfg.data.test_size = 0.15
cfg.data.val_size = 0.15
cfg.data.n_splits = 5               # Walk-forward folds

# Optuna
cfg.optuna.n_trials = 50

# LSTM
cfg.lstm.hidden_size = 128
cfg.lstm.epochs = 100
cfg.lstm.patience = 15
```

---

## 🖼️ Results (Sample)

| Model | RMSE | MAE | R² | Dir.Acc% | Sharpe |
|---|---|---|---|---|---|
| **XGBoost** | **2.41** | **1.72** | **0.988** | **58.3** | **1.12** |
| LightGBM | 2.63 | 1.89 | 0.985 | 57.1 | 1.04 |
| CatBoost | 2.78 | 2.01 | 0.983 | 56.9 | 0.98 |
| CNN-LSTM | 3.02 | 2.18 | 0.980 | 56.1 | 0.91 |
| LSTM | 3.15 | 2.31 | 0.978 | 55.8 | 0.87 |
| Transformer | 3.29 | 2.44 | 0.976 | 55.2 | 0.83 |
| Random Forest | 3.58 | 2.67 | 0.971 | 54.9 | 0.75 |
| Linear Regression | 8.12 | 6.41 | 0.892 | 51.2 | 0.31 |

> *Indicative results — actual numbers vary with data range and random seed.*

---

## 🛠️ Tech Stack

| Library | Version | Purpose |
|---|---|---|
| `yfinance` | 0.2.40 | Data download |
| `pandas` | 2.2.2 | Data manipulation |
| `scikit-learn` | 1.5.0 | ML models + preprocessing |
| `xgboost` | 2.0.3 | Gradient boosting |
| `lightgbm` | 4.3.0 | Gradient boosting |
| `catboost` | 1.2.5 | Gradient boosting |
| `torch` | 2.3.0 | Deep learning |
| `optuna` | 3.6.1 | Hyperparameter optimisation |
| `matplotlib` | 3.9.0 | Static visualisations |
| `plotly` | 5.22.0 | Interactive charts |
| `jinja2` | 3.1.4 | Report templating |
| `weasyprint` | 62.3 | PDF generation |

---

## 🔮 Future Improvements

- [ ] FinBERT sentiment analysis integration
- [ ] Macroeconomic features (VIX, yield curve, sector ETFs)
- [ ] Temporal Fusion Transformer (TFT)
- [ ] Real-time streaming prediction dashboard
- [ ] Multi-asset portfolio optimisation
- [ ] FastAPI serving layer + React frontend

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [Yahoo Finance](https://finance.yahoo.com/) for market data
- [PyTorch](https://pytorch.org/) for deep learning framework
- [Optuna](https://optuna.org/) for hyperparameter optimisation
- [Plotly](https://plotly.com/) for interactive visualisations
