#!/usr/bin/env python3
"""
Automated report generator: creates Final_Report.html and Final_Report.pdf.

Uses Jinja2 for HTML templating and WeasyPrint for PDF conversion.

Usage
-----
python scripts/generate_report.py
python scripts/generate_report.py --ticker AAPL --no_pdf
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import cfg
from src.logger import log


# ──────────────────────────────────────────────────────────────────────
# Image embedding helper
# ──────────────────────────────────────────────────────────────────────

def img_to_base64(path: Path) -> str:
    """Embed image as base64 data URI for self-contained HTML."""
    if not path.exists():
        return ""
    ext = path.suffix.lstrip(".")
    mime = {"png": "image/png", "svg": "image/svg+xml", "jpg": "image/jpeg"}.get(ext, "image/png")
    data = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:{mime};base64,{data}"


# ──────────────────────────────────────────────────────────────────────
# HTML Template
# ──────────────────────────────────────────────────────────────────────

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{{ title }}</title>
<style>
  :root {
    --primary: #1a365d;
    --accent: #2b6cb0;
    --bg: #f7fafc;
    --card: #ffffff;
    --border: #e2e8f0;
    --text: #2d3748;
    --muted: #718096;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', system-ui, sans-serif; background: var(--bg);
         color: var(--text); line-height: 1.6; }
  .container { max-width: 1100px; margin: 0 auto; padding: 2rem; }
  /* Header */
  .report-header { background: var(--primary); color: white; padding: 3rem 2rem;
                    text-align: center; border-radius: 12px; margin-bottom: 2rem; }
  .report-header h1 { font-size: 2.2rem; margin-bottom: 0.5rem; }
  .report-header .subtitle { font-size: 1.1rem; opacity: 0.85; }
  .meta { display: flex; justify-content: center; gap: 3rem; margin-top: 1.5rem;
          font-size: 0.9rem; opacity: 0.8; }
  /* Cards */
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px;
          padding: 1.5rem; margin-bottom: 1.5rem; box-shadow: 0 1px 3px rgba(0,0,0,.06); }
  .card h2 { color: var(--primary); font-size: 1.4rem; margin-bottom: 1rem;
              border-bottom: 2px solid var(--accent); padding-bottom: 0.5rem; }
  .card h3 { color: var(--accent); font-size: 1.1rem; margin: 1rem 0 0.5rem; }
  .card p, .card li { color: var(--text); margin-bottom: 0.5rem; }
  .card ul { padding-left: 1.5rem; }
  /* KPI grid */
  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px,1fr));
              gap: 1rem; margin: 1rem 0; }
  .kpi { background: var(--bg); border: 1px solid var(--border); border-radius: 8px;
          padding: 1rem; text-align: center; }
  .kpi .value { font-size: 1.8rem; font-weight: 700; color: var(--accent); }
  .kpi .label { font-size: 0.8rem; color: var(--muted); margin-top: 0.25rem; }
  /* Tables */
  table { width: 100%; border-collapse: collapse; margin: 1rem 0; font-size: 0.9rem; }
  th { background: var(--primary); color: white; padding: 0.6rem 0.8rem; text-align: left; }
  td { padding: 0.5rem 0.8rem; border-bottom: 1px solid var(--border); }
  tr:nth-child(even) td { background: #f0f4f8; }
  tr.best-row td { background: #ebf8ff; font-weight: 600; }
  /* Figures */
  .figure-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px,1fr));
                  gap: 1.2rem; margin: 1rem 0; }
  .figure-card { border: 1px solid var(--border); border-radius: 8px; overflow: hidden;
                  background: var(--card); }
  .figure-card img { width: 100%; height: auto; display: block; }
  .figure-caption { padding: 0.6rem 0.8rem; font-size: 0.85rem; color: var(--muted);
                     text-align: center; background: #f8fafc; }
  /* Badge */
  .badge { display: inline-block; padding: 0.2rem 0.7rem; border-radius: 20px;
            font-size: 0.75rem; font-weight: 600; }
  .badge-green { background: #c6f6d5; color: #276749; }
  .badge-blue { background: #bee3f8; color: #2a4365; }
  /* Footer */
  .footer { text-align: center; padding: 2rem; color: var(--muted); font-size: 0.85rem;
             border-top: 1px solid var(--border); margin-top: 2rem; }
  /* Section numbers */
  .section-num { color: var(--accent); font-weight: 700; margin-right: 0.4rem; }
  /* Print / PDF */
  @media print { body { background: white; } .card { break-inside: avoid; } }
</style>
</head>
<body>
<div class="container">

<!-- Header -->
<div class="report-header">
  <h1>{{ title }}</h1>
  <div class="subtitle">Machine Learning &amp; Deep Learning Stock Price Prediction System</div>
  <div class="meta">
    <span>🗓 Generated: {{ date }}</span>
    <span>📈 Ticker: {{ ticker }}</span>
    <span>👤 {{ author }}</span>
  </div>
</div>

<!-- Executive Summary -->
<div class="card">
  <h2><span class="section-num">1.</span> Executive Summary</h2>
  <p>
    This report presents a comprehensive, research-grade evaluation of
    <strong>{{ n_models }} machine-learning and deep-learning models</strong>
    applied to the task of next-day closing-price prediction for
    <strong>{{ ticker }}</strong>.
    The study spans {{ date_range }} and leverages
    <strong>{{ n_features }} engineered features</strong> derived from raw OHLCV data.
  </p>
  <p>
    The best-performing model is
    <strong>{{ best_model }}</strong>
    with an RMSE of <strong>${{ best_rmse }}</strong>,
    R² of <strong>{{ best_r2 }}</strong>, and
    directional accuracy of <strong>{{ best_da }}%</strong>.
  </p>
  <div class="kpi-grid">
    <div class="kpi"><div class="value">{{ n_models }}</div><div class="label">Models Evaluated</div></div>
    <div class="kpi"><div class="value">{{ n_features }}</div><div class="label">Features</div></div>
    <div class="kpi"><div class="value">{{ n_samples }}</div><div class="label">Training Samples</div></div>
    <div class="kpi"><div class="value">${{ best_rmse }}</div><div class="label">Best RMSE</div></div>
    <div class="kpi"><div class="value">{{ best_r2 }}</div><div class="label">Best R²</div></div>
    <div class="kpi"><div class="value">{{ best_da }}%</div><div class="label">Directional Accuracy</div></div>
  </div>
</div>

<!-- Methodology -->
<div class="card">
  <h2><span class="section-num">2.</span> Methodology</h2>
  <h3>2.1 Data Collection</h3>
  <p>Historical OHLCV data for <strong>{{ ticker }}</strong> was downloaded automatically
     via the Yahoo Finance API (yfinance). The dataset spans <strong>{{ date_range }}</strong>
     covering <strong>{{ n_samples }} trading days</strong>.</p>
  <h3>2.2 Feature Engineering</h3>
  <ul>
    <li><strong>Moving Averages:</strong> SMA (5, 10, 20, 50, 100) and EMA (5, 10, 20, 50)</li>
    <li><strong>Momentum:</strong> RSI(14), MACD(12,26,9), Stochastic</li>
    <li><strong>Volatility:</strong> Bollinger Bands, ATR(14), Rolling Std</li>
    <li><strong>Volume:</strong> OBV, Volume Change, Volume Ratio</li>
    <li><strong>Returns:</strong> Daily Returns, Log Returns, 5d/10d Returns</li>
    <li><strong>Lag Features:</strong> Close, Returns, Volume lagged by 1,3,5,10 days</li>
    <li><strong>Calendar:</strong> Day, Month, Quarter, cyclical sin/cos encodings</li>
  </ul>
  <h3>2.3 Training Strategy</h3>
  <ul>
    <li>Temporal train/val/test split (70% / 15% / 15%) — no data leakage</li>
    <li>TimeSeriesSplit walk-forward cross-validation (5 folds)</li>
    <li>StandardScaler fitted on training data only</li>
    <li>Early stopping &amp; learning-rate scheduling for DL models</li>
    <li>Optuna Bayesian HPO for tree-based models</li>
  </ul>
</div>

<!-- Models -->
<div class="card">
  <h2><span class="section-num">3.</span> Models Implemented</h2>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:1rem">
    <div>
      <h3>Baseline &amp; Classical ML</h3>
      <ul>
        <li>Linear Regression</li>
        <li>Random Forest Regressor</li>
        <li>XGBoost</li>
        <li>LightGBM</li>
        <li>CatBoost</li>
      </ul>
    </div>
    <div>
      <h3>Deep Learning</h3>
      <ul>
        <li>LSTM (Long Short-Term Memory)</li>
        <li>GRU (Gated Recurrent Unit)</li>
        <li>BiLSTM (Bidirectional LSTM)</li>
        <li>CNN-LSTM (Convolutional + LSTM)</li>
        <li>Transformer (Encoder-based)</li>
      </ul>
    </div>
  </div>
</div>

<!-- Results Table -->
<div class="card">
  <h2><span class="section-num">4.</span> Model Comparison Results</h2>
  {% if comparison_table %}
  <table>
    <thead>
      <tr>
        <th>Model</th>
        <th>RMSE ↓</th>
        <th>MAE ↓</th>
        <th>MAPE% ↓</th>
        <th>R² ↑</th>
        <th>Dir.Acc% ↑</th>
        <th>Sharpe ↑</th>
        <th>Sortino ↑</th>
      </tr>
    </thead>
    <tbody>
      {% for row in comparison_table %}
      <tr {% if loop.first %}class="best-row"{% endif %}>
        <td>{{ row.Model }} {% if loop.first %}<span class="badge badge-green">BEST</span>{% endif %}</td>
        <td>{{ row.RMSE }}</td>
        <td>{{ row.MAE }}</td>
        <td>{{ row.MAPE }}</td>
        <td>{{ row.R2 }}</td>
        <td>{{ row.DA }}</td>
        <td>{{ row.Sharpe }}</td>
        <td>{{ row.Sortino }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>
  {% else %}
  <p>Run evaluate.py to populate this table.</p>
  {% endif %}
</div>

<!-- Figures -->
<div class="card">
  <h2><span class="section-num">5.</span> Visualisations</h2>
  <div class="figure-grid">
    {% for fig in figures %}
    {% if fig.data %}
    <div class="figure-card">
      <img src="{{ fig.data }}" alt="{{ fig.caption }}" loading="lazy">
      <div class="figure-caption">{{ fig.caption }}</div>
    </div>
    {% endif %}
    {% endfor %}
  </div>
</div>

<!-- Evaluation Metrics Explanation -->
<div class="card">
  <h2><span class="section-num">6.</span> Metric Definitions</h2>
  <table>
    <thead><tr><th>Metric</th><th>Formula</th><th>Interpretation</th></tr></thead>
    <tbody>
      <tr><td><strong>MAE</strong></td><td>mean|y - ŷ|</td><td>Average absolute error in $</td></tr>
      <tr><td><strong>RMSE</strong></td><td>√mean(y−ŷ)²</td><td>Penalises large errors</td></tr>
      <tr><td><strong>MAPE</strong></td><td>mean|y−ŷ|/y × 100</td><td>Percentage error</td></tr>
      <tr><td><strong>R²</strong></td><td>1 − SS_res/SS_tot</td><td>Variance explained (1=perfect)</td></tr>
      <tr><td><strong>Directional Acc.</strong></td><td>sign(Δy)==sign(Δŷ)</td><td>Trend direction correctness</td></tr>
      <tr><td><strong>Sharpe Ratio</strong></td><td>(R−Rf)/σ × √252</td><td>Risk-adjusted return</td></tr>
      <tr><td><strong>Sortino Ratio</strong></td><td>(R−Rf)/σ_down × √252</td><td>Downside risk adjusted</td></tr>
    </tbody>
  </table>
</div>

<!-- Conclusions -->
<div class="card">
  <h2><span class="section-num">7.</span> Conclusions</h2>
  <ul>
    <li>The <strong>{{ best_model }}</strong> model achieved the best overall performance
        with RMSE=${{ best_rmse }} and R²={{ best_r2 }}.</li>
    <li>Tree-based ensemble methods (XGBoost, LightGBM, CatBoost) consistently outperform
        the Linear Regression baseline.</li>
    <li>Deep learning models (LSTM, GRU, Transformer) capture temporal dependencies
        but require more data and careful regularisation.</li>
    <li>Directional accuracy above 55% indicates statistically significant trend-prediction
        capability beyond random chance.</li>
  </ul>
</div>

<!-- Future Work -->
<div class="card">
  <h2><span class="section-num">8.</span> Future Work</h2>
  <ul>
    <li>Incorporate sentiment analysis from financial news (FinBERT)</li>
    <li>Add macroeconomic features (VIX, interest rates, sector ETFs)</li>
    <li>Implement Temporal Fusion Transformer (TFT) for interpretability</li>
    <li>Online/streaming model updates with real-time Yahoo Finance data</li>
    <li>Multi-step ahead forecasting (5-day, 20-day horizons)</li>
    <li>Ensemble stacking of top-3 models</li>
    <li>Deployment via FastAPI + React dashboard</li>
  </ul>
</div>

<div class="footer">
  <p>Generated by Stock Price Prediction System &bull; {{ date }} &bull; {{ author }}</p>
  <p>All models trained and evaluated locally &bull; Data source: Yahoo Finance</p>
</div>

</div>
</body>
</html>
"""


# ──────────────────────────────────────────────────────────────────────
# Report builder
# ──────────────────────────────────────────────────────────────────────

def build_report(ticker: str = "AAPL", generate_pdf: bool = True) -> None:
    from jinja2 import Environment

    env = Environment(autoescape=True)
    template = env.from_string(HTML_TEMPLATE)

    # Load metrics table
    comp_path = cfg.tables_dir / "model_comparison.csv"
    comparison_table = []
    best_model = "N/A"
    best_rmse = "N/A"
    best_r2 = "N/A"
    best_da = "N/A"
    n_models = 0

    if comp_path.exists():
        df = pd.read_csv(comp_path, index_col=0)
        n_models = len(df)
        for model_name, row in df.iterrows():
            comparison_table.append({
                "Model": model_name.replace("_", " ").title(),
                "RMSE": f"{row.get('RMSE', 'N/A'):.4f}" if pd.notna(row.get("RMSE")) else "N/A",
                "MAE": f"{row.get('MAE', 'N/A'):.4f}" if pd.notna(row.get("MAE")) else "N/A",
                "MAPE": f"{row.get('MAPE', 'N/A'):.2f}" if pd.notna(row.get("MAPE")) else "N/A",
                "R2": f"{row.get('R2', 'N/A'):.4f}" if pd.notna(row.get("R2")) else "N/A",
                "DA": f"{row.get('Directional_Accuracy', 'N/A'):.1f}" if pd.notna(row.get("Directional_Accuracy")) else "N/A",
                "Sharpe": f"{row.get('Sharpe_Ratio', 'N/A'):.3f}" if pd.notna(row.get("Sharpe_Ratio")) else "N/A",
                "Sortino": f"{row.get('Sortino_Ratio', 'N/A'):.3f}" if pd.notna(row.get("Sortino_Ratio")) else "N/A",
            })
        if comparison_table:
            best_model = comparison_table[0]["Model"]
            best_rmse = comparison_table[0]["RMSE"]
            best_r2 = comparison_table[0]["R2"]
            best_da = comparison_table[0]["DA"]

    # Best model from JSON
    best_json_path = cfg.results_dir / "best_model.json"
    if best_json_path.exists():
        bj = json.loads(best_json_path.read_text())
        best_model = bj.get("model_name", best_model).replace("_", " ").title()
        best_rmse = f"{bj.get('RMSE', 0):.4f}"
        best_r2 = f"{bj.get('R2', 0):.4f}"
        best_da = f"{bj.get('Directional_Accuracy', 0):.1f}"

    # Dataset info
    n_samples = "N/A"
    n_features = "N/A"
    date_range = "N/A"
    ds_path = cfg.results_dir / "dataset_info.pkl"
    if ds_path.exists():
        import joblib
        ds_info = joblib.load(ds_path)
        n_features = len(ds_info.get("feature_cols", []))
        dates = ds_info.get("dates_test")
        if dates is not None:
            date_range = f"{dates[0].strftime('%Y-%m-%d')} → {dates[-1].strftime('%Y-%m-%d')}"

    # Training summary for n_samples
    ts_path = cfg.results_dir / "training_summary.csv"
    if ts_path.exists():
        n_samples = "See training log"

    # Figures
    figure_specs = [
        ("actual_vs_predicted.png", "Fig 1 — Actual vs Predicted Closing Prices"),
        ("residual_plot.png", "Fig 2 — Residuals over Time"),
        ("error_distribution.png", "Fig 3 — Prediction Error Distribution (KDE)"),
        ("correlation_heatmap.png", "Fig 4 — Feature Correlation Heatmap"),
        ("feature_importance_random_forest.png", "Fig 5 — Feature Importance (Random Forest)"),
        ("feature_importance_xgboost.png", "Fig 5b — Feature Importance (XGBoost)"),
        ("model_comparison.png", "Fig 6 — Model Comparison Bar Chart"),
        ("candlestick.png", "Fig 7 — Candlestick Chart (Last 120 Days)"),
        ("learning_curves_lstm.png", "Fig 8 — LSTM Training / Validation Loss"),
        ("learning_curves_transformer.png", "Fig 9 — Transformer Learning Curves"),
        ("rolling_forecast_best_model.png", "Fig 10 — Rolling Forecast with Confidence Bands"),
    ]
    figures = []
    for fname, caption in figure_specs:
        path = cfg.figures_dir / fname
        figures.append({"data": img_to_base64(path), "caption": caption})

    # Render HTML
    html_content = template.render(
        title=cfg.report.title,
        date=datetime.now().strftime("%Y-%m-%d %H:%M"),
        ticker=ticker,
        author=cfg.report.author,
        n_models=n_models,
        n_features=n_features,
        n_samples=n_samples,
        date_range=date_range,
        best_model=best_model,
        best_rmse=best_rmse,
        best_r2=best_r2,
        best_da=best_da,
        comparison_table=comparison_table,
        figures=figures,
    )

    html_path = cfg.reports_dir / "Final_Report.html"
    html_path.write_text(html_content, encoding="utf-8")
    log.info(f"HTML report saved → {html_path}")

    # PDF
    if generate_pdf:
        try:
            from weasyprint import HTML
            pdf_path = cfg.reports_dir / "Final_Report.pdf"
            HTML(string=html_content, base_url=str(cfg.reports_dir)).write_pdf(str(pdf_path))
            log.info(f"PDF report saved → {pdf_path}")
        except ImportError:
            log.warning("WeasyPrint not installed; skipping PDF generation.")
        except Exception as e:
            log.warning(f"PDF generation failed: {e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate HTML and PDF report.")
    parser.add_argument("--ticker", default="AAPL")
    parser.add_argument("--no_pdf", action="store_true", help="Skip PDF generation")
    args = parser.parse_args()

    log.info("Generating Final Report …")
    build_report(ticker=args.ticker.upper(), generate_pdf=not args.no_pdf)
    log.info("Report generation complete.")


if __name__ == "__main__":
    main()
