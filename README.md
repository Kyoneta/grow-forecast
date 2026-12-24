# grow-forecast

[![CI Quality and Leakage Checks](https://github.com/Kyoneta/grow-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/Kyoneta/grow-forecast/actions/workflows/ci.yml)

A reproducible time-series forecasting and uncertainty quantification pipeline for the Growtopia in-game economy (BGL/IDR exchange rates), built with strict causal feature engineering, expanding-window walk-forward validation, and rolling conformal prediction.

## Problem Statement

The Growtopia BGL market exhibits extreme multi-year regime shifts (from IDR 558k in Jan 2024 down to IDR 10.5k in Apr 2026, then rebounding past IDR 165k in Dec 2026), recurring calendar seasonality, and sudden shocks from ban waves or item removals. Instead of relying on fragile single-point forecasts, this project prioritizes:

1. **Calibrated Prediction Intervals:** Estimating dynamic upper and lower price bounds via Rolling Damped Volatility-Scaled Conformal Prediction.
2. **Causal Microstructure Signals:** Reconstructing tick-level mid-prices from intraday Discord order quotes to prevent buy/sell inversion during evening market panics while extracting lagged spread, intraday range, quote activity, and buy-pause ratios.

## V1 Walk-Forward Benchmark (Dec 2023 to Dec 2026)

Evaluated strictly out-of-sample across **713 daily observations** (`min_train_size = 180` warmup rows) using an expanding-window protocol with zero future leakage.

### Point Forecast Comparison

| Model | OOS Days | Return MAE | Return RMSE | Price MAPE | Dir. Acc (Non-Zero) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive Persistence ($\hat{r}_t = 0$) | 713 | 0.03395 | 0.05471 | 3.405% | N/A |
| Compact Ridge V1 ($\alpha = 300$, 16 features) | 713 | **0.03391** | **0.05431** | **3.391%** | **59.1%** |

*Statistical honesty note:* At the 1-day horizon, point-forecast error gains over Naive Persistence are not yet statistically significant under a Diebold-Mariano test ($p = 0.905$ on AE, $p = 0.365$ on SE). Against the 54.85% always-down base rate on non-zero days, Ridge directional accuracy reaches 59.14% (exact McNemar $p = 0.110$). This confirms that next-day BGL returns remain close to a noisy random walk, making calibrated uncertainty intervals the primary actionable output of V1.

### Rolling Conformal Intervals (Target Coverage: 80%, `calib_window = 60`)

| Scaling Method (`Compact Ridge V1`) | Total Cov. | Low-Vol Cov. | High-Vol Cov. | Avg. Band Width | Winkler Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Unscaled (`vol_power = 0.0`) | 80.9% | 83.5% | 78.2% | 10.82% | 0.19859 |
| **Damped Vol-Scaled (`vol_power = 0.5`)** | **81.0%** | **79.2%** | **82.8%** | **11.16%** | **0.19583** |
| Linear Vol-Scaled (`vol_power = 1.0`) | 79.8% | 73.4% | 86.2% | 13.65% | 0.21373 |

Linear volatility scaling (`vol_power = 1.0`) over-widens bands after transient shocks and under-covers quiet regimes (73.4%). Damped scaling ($\sqrt{\sigma_{14}}$) achieves the best Winkler score and the tightest balance across low- and high-volatility regimes.

![Walk-Forward Ridge V1 and 80% Conformal Intervals](reports/figures/walkforward_conformal_v1.png)

## DVC Pipeline Architecture

Because expanding-window walk-forward validation refits the model at every chronological step, training and out-of-sample evaluation are unified into a single `backtest` stage rather than artificially splitting them:

```text
data/raw/bgl_prices_clean.csv
   │
   ▼  [prepare]   scripts/prepare.py   -> data/processed/daily_bgl.csv
   ▼  [featurize] scripts/featurize.py -> data/processed/features_bgl.csv
   ▼  [backtest]  scripts/train.py     -> data/processed/oos_predictions.csv
                                       -> reports/metrics.json (Git-tracked metric)
                                       -> reports/figures/walkforward_conformal_v1.png
```

## Quickstart

Requires **Python 3.13**.

```powershell
# Clone and set up environment (Windows PowerShell)
git clone [https://github.com/Kyoneta/grow-forecast.git](https://github.com/Kyoneta/grow-forecast.git)
cd grow-forecast
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies and local orchestration tools
pip install -r requirements.txt
pip install ruff pytest dvc

# Run linting and causality/leakage test suite
ruff check .
pytest

# Reproduce the full pipeline (requires data/raw/bgl_prices_clean.csv locally)
dvc repro
dvc metrics show
```

## Roadmap

* [x] Initialize modular time-series repository structure and GitHub Actions CI
* [x] Build intraday BGL loader with causal mid-price reconstruction and microstructure features
* [x] Implement Naive Persistence Baseline, Compact Ridge V1, and Damped Vol-Scaled Conformal Prediction
* [x] Orchestrate reproducible 3-stage pipeline with DVC (`dvc.yaml`, `params.yaml`)
* [ ] Extract causal text shock indicators (`nuked`, `removed`, `suspend`) from `raw_bgl.txt` and evaluate 3-day / 7-day horizons
* [ ] Benchmark challenger models (`HuberRegressor`, `HistGradientBoostingRegressor`) with automated promotion gates