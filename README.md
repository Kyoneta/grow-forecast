# grow-forecast

[![CI Quality and Leakage Checks](https://github.com/Kyoneta/grow-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/Kyoneta/grow-forecast/actions/workflows/ci.yml)

A time-series forecasting and market regime analysis pipeline for the Growtopia in-game economy, built with strict temporal validation and calibrated uncertainty intervals.

## Problem Statement

The Growtopia in-game market (BGL/DL exchange rates and item pricing) exhibits high volatility, recurring calendar seasonality (payday effects), and sudden structural breaks driven by game updates, seasonal events, and ban waves. Rather than relying solely on fragile point forecasts, this project focuses on:

1. **Calibrated Prediction Intervals:** Estimating dynamic upper and lower price bounds using Rolling Volatility-Scaled Conformal Prediction.
2. **Economic Regime Tracking:** Classifying directional market states (inflation, neutral, deflation) to support data-driven trading and holding decisions.

## Evaluation Protocol

To reflect realistic deployment conditions and avoid lookahead bias, every model in this repository must follow two strict rules:

* **Walk-Forward Validation:** All splits strictly preserve chronological order. Random train/test shuffling is prohibited.
* **Naive Persistence Baseline:** Every candidate model must be benchmarked against a naive baseline ($\hat{y}_{t+1} = y_t$) using out-of-sample error metrics (MAE, RMSE) and empirical conformal coverage.

## Project Structure

```text
grow-forecast/
├── .github/workflows/    # CI pipeline for linting and data leakage checks
├── data/
│   ├── raw/              # Raw historical market data (ignored by Git)
│   ├── processed/        # Feature-engineered datasets (ignored by Git)
│   └── sample/           # Small public sample for reproducible testing
├── notebooks/            # Exploratory data analysis and prototyping
├── reports/
│   └── figures/          # Diagnostic plots and backtest visualizations
├── scripts/              # End-to-end training and inference entry points
├── src/
│   ├── data/             # Data loading, cleaning, and schema validation
│   ├── features/         # Lag features, rolling volatility, and cyclical encodings
│   ├── models/           # Naive baseline, Compact Ridge V1, and challengers
│   └── evaluation/       # Walk-forward splits, metrics, and conformal calibration
├── tests/                # Unit tests and future data leakage guards
├── pyproject.toml        # Ruff and Pytest configuration
└── requirements.txt      # Core runtime dependencies
```

## Quickstart

Requires **Python 3.13**.

```powershell
# Clone the repository
git clone [https://github.com/Kyoneta/grow-forecast.git](https://github.com/Kyoneta/grow-forecast.git)
cd grow-forecast

# Create and activate a virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install core and development dependencies
pip install -r requirements.txt
pip install ruff pytest

# Run lint and data leakage tests
ruff check .
pytest
```

## Roadmap

* [x] Initialize modular time-series repository structure
* [x] Set up GitHub Actions CI with Ruff linting and future leakage tests
* [ ] Migrate cyclical feature engineering (`dom_sin`, `dom_cos`) and lag builders to `src/features/`
* [ ] Implement Naive Persistence Baseline and Compact Ridge V1 with walk-forward evaluation
* [ ] Add DVC pipeline orchestration (`dvc.yaml`) and experiment tracking
* [ ] Build automated inference script for daily database updates