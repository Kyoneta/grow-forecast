# grow-forecast

[![CI Quality and Leakage Checks](https://github.com/Kyoneta/grow-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/Kyoneta/grow-forecast/actions/workflows/ci.yml)

A reproducible multi-horizon time-series forecasting and uncertainty quantification pipeline for the Growtopia in-game economy (BGL/IDR exchange rates), built with strict causal feature engineering, purged expanding-window walk-forward validation, and rolling conformal prediction.

## Problem Statement

The Growtopia BGL market exhibits extreme multi-year regime shifts (from IDR 558k in Jan 2024 down to IDR 10.5k in Apr 2026, then rebounding past IDR 165k in Dec 2026), recurring monthly payday seasonality, and sudden shocks from ban waves or item removals. Instead of relying solely on noisy 1-day point forecasts, this project focuses on:

1. **Multi-Horizon Purged Forecasting:** Evaluating 1, 3, and 7 observed-day horizons with strict `h - 1` purge gaps during both training and conformal calibration so overlapping targets never leak future information.
2. **Calibrated Prediction Intervals:** Estimating dynamic upper and lower price bounds via Rolling Damped Volatility-Scaled Conformal Prediction (`vol_power = 0.25`).
3. **Causal Microstructure Signals:** Reconstructing tick-level mid-prices from intraday Discord quotes to avoid buy/sell inversion during evening market panics while extracting lagged relative spread, intraday range, quote activity, and buy-pause ratios.

## Observed-Day vs. Calendar-Day Horizon Transparency

Because 16.0% of calendar days contain no store quote posts, the pipeline indexes horizons by **observed trading days** (similar to active market days in equities) rather than silently forward-filling missing days, which would fabricate zero-return rows and distort volatility. Actual out-of-sample calendar spans are tracked in `reports/metrics.json`:

| Horizon (Observed Days) | OOS Samples | Median Span | Mean Span | P90 Span | Max Span | Exact Calendar Match |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `h = 1` | 713 | 1.0 d | 1.24 d | 2.0 d | 10.0 d | 88.08% |
| `h = 3` (Primary) | 709 | 3.0 d | 3.72 d | 5.0 d | 18.0 d | 73.91% |
| `h = 7` | 701 | 7.0 d | 8.69 d | 13.0 d | 27.0 d | 59.77% |

## Multi-Horizon Purged Walk-Forward Benchmark (Dec 2023 to Dec 2026)

Evaluated strictly out-of-sample (`min_train_size = 180`, Compact Ridge V1 with `alpha = 300`, 16 causal features, `vol_power = 0.25`, target conformal coverage = 80%).

### Point Forecast & Statistical Significance

| Horizon | Naive MAE | Ridge V1 MAE | MAE Change | DM HAC $p$ (AE) | Indep. Blocks $p$ | Dir. Acc (vs. Always-Down) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1-Obs-Day | 0.03395 | 0.03391 | -0.12% | 0.9045 | 0.9046 ($n=713$) | 59.1% (54.8%) |
| **3-Obs-Day** | 0.06441 | **0.06031** | **-6.36%** | **< 0.0001** | **0.0019** ($n=237$) | **66.5%** (52.9%) |
| 7-Obs-Day | 0.10763 | **0.09703** | **-9.85%** | **0.0005** | **0.0344** ($n=101$) | **67.4%** (53.8%) |

*Key drivers:* At 1 day, returns behave close to a noisy random walk. At 3 and 7 observed days, lagged relative spread (`spread_pct_lag_1`) and monthly payday seasonality (`dom_cos`) produce statistically significant MAE reductions even on strictly non-overlapping independent blocks.

### Rolling Conformal Intervals (Target: 80%, `calib_window = 60`, `vol_power = 0.25`)

| Horizon | Coverage Total | Low-Vol Cov. | High-Vol Cov. | Band Width (% Price) | Ridge Winkler (vs. Naive) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1-Obs-Day | 81.3% | 82.3% | 80.4% | 10.79% | **0.1950** (0.1987) |
| **3-Obs-Day** | **79.8%** | **75.3%** | **84.2%** | **21.17%** | **0.3341** (0.3463) |
| 7-Obs-Day | 76.9% | 69.5% | 84.2% | 33.23% | **0.5052** (0.5282) |

`h = 3` is set as the primary horizon because it combines strong out-of-sample point-forecast gains with near-exact 80% empirical coverage, whereas `h = 7` begins to under-cover quiet regimes (69.5%) due to fewer independent weekly blocks inside the 60-observation calibration window.

![Multi-Horizon Purged Walk-Forward Summary](reports/figures/multihorizon_benchmark.png)

![Purged Walk-Forward Ridge V1 and 80% Conformal Intervals](reports/figures/walkforward_conformal_v1.png)

### Documented Negative Result: Raw Discord Text Shocks (Hypothesis A)

Parsing 4,674 deduplicated Discord messages (`src/data/text_signals.py`, `scripts/evaluate_hypothesis_a.py`) revealed severe reporting drift: commentary and ban/nuke mentions were near-zero in 2023 to 2024 and concentrated in 2026. Adding 5 lagged text shock indicators failed to improve MAE across any horizon (HAC $p = 0.248$ at 1d, $p = 0.527$ at 3d, $p = 0.598$ at 7d). To keep the production DAG lean, text shock features are excluded from `dvc.yaml` while preserving the ablation script for reproducibility.

## DVC Pipeline Architecture

Because purged expanding-window walk-forward validation refits the model chronologically at each step, training and out-of-sample evaluation remain unified inside the `backtest` stage:

```text
data/raw/bgl_prices_clean.csv
   │
   ▼  [prepare]   scripts/prepare.py   -> data/processed/daily_bgl.csv
   ▼  [featurize] scripts/featurize.py -> data/processed/features_bgl.csv
   ▼  [backtest]  scripts/train.py     -> data/processed/oos_predictions.csv
                                       -> reports/metrics.json (Git-tracked metric)
                                       -> reports/figures/walkforward_conformal_v1.png
                                       -> reports/figures/multihorizon_benchmark.png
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

# Reproduce the full multi-horizon pipeline (requires data/raw/bgl_prices_clean.csv locally)
dvc repro
dvc metrics show --md
```

## Roadmap

* [x] Initialize modular time-series repository structure and GitHub Actions CI
* [x] Build intraday BGL loader with causal mid-price reconstruction and microstructure features
* [x] Implement Naive Persistence Baseline, Compact Ridge V1, and Damped Vol-Scaled Conformal Prediction
* [x] Orchestrate reproducible 3-stage pipeline with DVC (`dvc.yaml`, `params.yaml`)
* [x] Run Hypothesis A ablation (text shock audit + purged 1d/3d/7d horizons) and integrate multi-horizon evaluation into `main`
* [ ] Benchmark challenger models (`HuberRegressor`, `HistGradientBoostingRegressor`) with automated promotion gates (`scripts/promote_model.py`)