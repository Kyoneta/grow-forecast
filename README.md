# grow-forecast

[![CI Quality and Leakage Checks](https://github.com/Kyoneta/grow-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/Kyoneta/grow-forecast/actions/workflows/ci.yml)

A reproducible multi-horizon time-series forecasting and uncertainty quantification pipeline for the Growtopia in-game economy (BGL/IDR exchange rates), built with strict causal feature engineering, purged expanding-window walk-forward validation, rolling conformal prediction, and automated model promotion gates.

## Problem Statement

The Growtopia BGL market exhibits extreme multi-year regime shifts (from IDR 558k in Jan 2024 down to IDR 10.5k in Apr 2026, then rebounding past IDR 165k in Dec 2026), recurring monthly payday seasonality, and sudden shocks from ban waves or item removals. Instead of relying solely on noisy 1-day point forecasts, this project focuses on:

1. **Multi-Horizon Purged Forecasting:** Evaluating 1, 3, and 7 observed-day horizons with strict `h - 1` purge gaps during both training and conformal calibration so overlapping targets never leak future information.
2. **Calibrated Prediction Intervals:** Estimating dynamic upper and lower price bounds via Rolling Damped Volatility-Scaled Conformal Prediction (`vol_power = 0.25`).
3. **Causal Microstructure Signals:** Reconstructing tick-level mid-prices from intraday Discord quotes to prevent buy/sell inversion during evening market panics while extracting lagged relative spread, intraday range, quote activity, and buy-pause ratios.

## Observed-Day vs. Calendar-Day Horizon Transparency

Because 16.0% of calendar days contain no store quote posts, the pipeline indexes horizons by **observed trading days** rather than silently forward-filling missing days, which would fabricate zero-return rows and distort volatility. Actual out-of-sample calendar spans are tracked in `reports/metrics.json`:

| Horizon (Observed Days) | OOS Samples | Median Span | Mean Span | P90 Span | Max Span | Exact Calendar Match |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `h = 1` | 713 | 1.0 d | 1.24 d | 2.0 d | 10.0 d | 88.08% |
| `h = 3` (Primary) | 709 | 3.0 d | 3.72 d | 5.0 d | 18.0 d | 73.91% |
| `h = 7` | 701 | 7.0 d | 8.69 d | 13.0 d | 27.0 d | 59.77% |

## V2 Champion Benchmark (`Huber Robust`, Dec 2023 to Dec 2026)

Evaluated strictly out-of-sample (`min_train_size = 180`, `active_model = huber_robust`, `reg_alpha = 300`, `refit_every = 7`, 16 causal features, `vol_power = 0.25`, target conformal coverage = 80%).

### Point Forecast & Statistical Significance

| Horizon | Naive MAE | Huber V2 MAE | MAE Change | DM HAC $p$ (AE) | Indep. Blocks $p$ | Dir. Acc (vs. Always-Down) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1-Obs-Day | 0.03395 | 0.03370 | -0.74% | 0.6131 | 0.6135 ($n=713$) | 58.7% (54.8%) |
| **3-Obs-Day** | 0.06441 | **0.05956** | **-7.53%** | **0.0002** | **0.0115** ($n=237$) | **65.6%** (52.9%) |
| 7-Obs-Day | 0.10763 | 0.09618 | -10.64% | 0.0043 | 0.1087 ($n=101$) | 67.1% (53.8%) |

### Rolling Conformal Intervals (Target: 80%, `calib_window = 60`, `vol_power = 0.25`)

| Horizon | Coverage Total | Low-Vol Cov. | High-Vol Cov. | Band Width (% Price) | Huber Winkler (vs. Naive) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1-Obs-Day | 80.2% | 81.0% | 79.4% | 10.28% | **0.1886** (0.1987) |
| **3-Obs-Day** | **79.8%** | **75.6%** | **83.9%** | **20.62%** | **0.3253** (0.3463) |
| 7-Obs-Day | 76.7% | 69.2% | 84.2% | 33.34% | **0.5073** (0.5282) |

*Trade-off note:* Uniformly adopting `huber_robust` avoids per-horizon cherry-picking and significantly improves interval sharpness and RMSE at `h = 1` and `h = 3`. At `h = 7`, however, `huber_robust` exhibits slightly higher variance across the 101 independent weekly blocks ($p = 0.1087$ vs. Naive, compared to $p = 0.0344$ for Ridge V1).

![Multi-Horizon Purged Walk-Forward Summary](reports/figures/multihorizon_benchmark.png)

![Purged Walk-Forward Huber V2 and 80% Conformal Intervals](reports/figures/walkforward_conformal.png)

## Challenger Benchmark & Promotion Gate (Hypothesis B)

Challenger models (`huber_robust`, `hgb_l1_shallow`, `hgb_l2_shallow`) were benchmarked against Champion V1 (`compact_ridge_v1`) via `scripts/promote_model.py`. A challenger is promoted at the primary horizon (`h = 3`) only if it beats Naive Persistence on independent blocks ($p < 0.05$), stays within the 75% to 85% conformal coverage corridor, lowers both MAE and Winkler score, and achieves a statistically significant HAC Diebold-Mariano gain ($p < 0.05$) on MAE or Winkler score.

| Model (`h = 3` Obs Days) | Ret MAE | Ret RMSE | Cov. (80% Target) | Winkler Score | DM Winkler vs. V1 ($p$) | Gate Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `compact_ridge_v1` (V1 Champion) | 0.06031 | 0.08831 | 79.8% | 0.3341 | 1.0000 | Baseline |
| **`huber_robust` (V2 Champion)** | **0.05956** | **0.08665** | **79.8%** | **0.3253** | **0.0180** | **PROMOTED** |
| `hgb_l1_shallow` (`max_depth=2`) | 0.06246 | 0.09005 | 78.8% | 0.3380 | 0.2012 | REJECTED |
| `hgb_l2_shallow` (`max_depth=2`) | 0.06205 | 0.08983 | 79.8% | 0.3411 | 0.0411 (worse) | REJECTED |

![Hypothesis B Challenger Benchmark](reports/figures/hypothesis_b_challengers.png)

### Documented Negative Result: Raw Discord Text Shocks (Hypothesis A)

Parsing 4,674 deduplicated Discord messages (`src/data/text_signals.py`, `scripts/evaluate_hypothesis_a.py`) revealed severe reporting drift: commentary and ban/nuke mentions were near-zero in 2023 to 2024 and concentrated in 2026. Adding 5 lagged text shock indicators failed to improve MAE across any horizon (HAC $p = 0.248$ at 1d, $p = 0.527$ at 3d, $p = 0.598$ at 7d). Text shock features remain excluded from `dvc.yaml` while preserving the ablation script for reproducibility.

## DVC Pipeline Architecture

```text
data/raw/bgl_prices_clean.csv
   │
   ▼  [prepare]   scripts/prepare.py   -> data/processed/daily_bgl.csv
   ▼  [featurize] scripts/featurize.py -> data/processed/features_bgl.csv
   ▼  [backtest]  scripts/train.py     -> data/processed/oos_predictions.csv
                                       -> reports/metrics.json (Git-tracked metric)
                                       -> reports/figures/walkforward_conformal.png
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

# Run linting and causality/leakage/gate test suite
ruff check .
pytest

# Run the full 4-stage pipeline on the committed synthetic sample dataset (no private data required)
python -m scripts.run_demo

# Or reproduce the full DVC pipeline using your local raw dataset (data/raw/bgl_prices_clean.csv)
dvc repro
dvc metrics show --md

# Ingest new Discord quotes (preview first, then apply and refresh DVC)
python -m scripts.ingest --from-log data/raw/new_quotes.txt --date-order mdy --dry-run
python -m scripts.ingest --buy 130000 --sell 140000 --repro

# Re-run the challenger promotion gate benchmark
python -m scripts.promote_model
```

## Roadmap

* [x] Initialize modular time-series repository structure and GitHub Actions CI
* [x] Build intraday BGL loader with causal mid-price reconstruction and microstructure features
* [x] Implement Naive Persistence Baseline, Compact Ridge V1, and Damped Vol-Scaled Conformal Prediction
* [x] Orchestrate reproducible 3-stage pipeline with DVC (`dvc.yaml`, `params.yaml`)
* [x] Run Hypothesis A ablation (text shock audit + purged 1d/3d/7d horizons)
* [x] Benchmark challenger models (`HuberRegressor`, `HistGradientBoostingRegressor`) with automated promotion gates and promote `huber_robust` to V2
* [ ] Build production inference entry point (`scripts/predict.py`) exporting latest multi-horizon price intervals and market regimes