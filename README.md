# grow-forecast

Causal multi-horizon time-series forecasting, volatility-adaptive conformal prediction, and modular MLOps pipeline for the Growtopia Blue Gem Lock (BGL) secondary market (IDR).

Built with **Python 3.13**, **Scikit-Learn**, **DVC**, **Pytest**, **Ruff**, and **GitHub Actions CI**.

---

## Project Overview

The Growtopia BGL secondary market behaves like a thin, volatile OTC market: quote frequency varies across days (with ~14% missing calendar days), dealers occasionally pause one side of the book (`buy` closed while `sell` stays active), and extreme price regimes break naive models and static error intervals.

`grow-forecast` addresses these constraints with a strictly causal, end-to-end engineering pipeline:

* **Causal Tick-Mid Reconstruction (`src/data/loader.py`):** Aggregates 4,167 raw intraday dealer quotes (`2023-12-20` to `2026-12-25`) into **928 observed daily closes**, imputing one-sided quotes via an expanding-window median half-spread so no future information leaks backward.
* **16 Strictly Causal Features (`src/features/build_features.py`):** Combines lagged log returns, rolling volatility, moving-average ratios, dealer microstructure signals (`spread_pct_lag_1`, `intraday_range_lag_1`, `quote_count_log_lag_1`, `buy_paused_ratio_lag_1`), and cyclical calendar encodings evaluated at the forecast target date.
* **Documented Negative Result (Text Features):** Exploratory text and sentiment signals parsed from raw dealer commentary (`raw_bgl.txt`) failed out-of-sample statistical validation due to reporting drift and were excluded from the production feature set.
* **Model-Agnostic Promotion Gate (`scripts/promote_model.py`):** Benchmarked challengers (Compact Ridge V1, Huber Robust, shallow HistGradientBoosting with L1/L2 loss) under purged multi-horizon walk-forward evaluation. **`huber_robust`** (`alpha = 300`, `refit_every = 7`) was promoted to V2 Champion at the `2026-12-04` development cutoff (908 days), confirming that outlier-robust linear regularization outperforms tree ensembles on noisy ~900-row financial regimes.
* **Rolling Damped Volatility-Scaled Conformal Prediction (`src/evaluation/conformal.py`):** Produces calibrated 80% price intervals (`alpha = 0.20`, `calib_window = 60`, `vol_power = 0.25`) with purge gaps (`horizon - 1`) to prevent overlapping residual leakage.
* **Self-Contained Reproducibility & Production Guardrails:** Includes a 4-stage DVC pipeline with isolated stage caching, a committed synthetic sample dataset (`data/sample/bgl_prices_sample.csv`) for zero-setup demos and CI, data staleness SLAs (`max_data_age_days = 3`), an idempotent incremental quote ingestor (`scripts/ingest.py`), and a post-deployment forward-time auditor (`scripts/audit_forward.py`).

---

## Multi-Horizon Benchmark Results (Updated Through Dec 25, 2026)

Evaluated via strictly causal, purged walk-forward validation across **928 observed daily closes** (`2023-12-20` to `2026-12-25`, 4,167 raw intraday quotes) using the V2 Champion **`huber_robust`** (`alpha = 300`, `min_train_size = 180`, `refit_every = 7`) and Rolling Damped Volatility-Scaled Conformal Prediction (`alpha = 0.20`, `calib_window = 60`, `vol_power = 0.25`).

![Multi-Horizon Benchmark](reports/figures/multihorizon_benchmark.png)

| Horizon (`obs_days`) | Mean Cal. Span | Naive Ret MAE | `huber_robust` MAE | MAE Change | DM HAC $p$ | Indep. Block $p$ | Dir. Acc. (Down Base) | 80% Conformal Cov. (Low / High Vol) | Winkler (Naive) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1-Obs-Day** | 1.23 d | 0.03336 | 0.03320 | -0.48% | 0.7403 | 0.7406 | 58.8% (55.0%) | 80.7% (81.0% / 80.4%) | **0.1857** (0.1957) |
| **3-Obs-Day (Primary)** | 3.71 d | 0.06336 | **0.05882** | **-7.17%** | **0.0004** | **0.0195** | **65.4%** (53.4%) | **80.4%** (76.0% / 84.7%) | **0.3209** (0.3411) |
| **7-Obs-Day** | 8.65 d | 0.10593 | **0.09499** | **-10.33%** | **0.0051** | 0.1124 | **67.1%** (53.9%) | 77.1% (69.8% / 84.4%) | **0.5063** (0.5242) |

![Walk-Forward Conformal Bands](reports/figures/walkforward_conformal.png)

*Note: Model selection and challenger promotion (`scripts/promote_model.py`) were frozen at the `v2.0.0` development cutoff (`2026-12-04`, 908 daily observations) to prevent post-hoc retuning on prospective December data.*

---

## Post-Deployment Forward Audit (Dec 5 to Dec 25, 2026)

After freezing all model, feature, and conformal hyperparameters at `v2.1.0` (`2026-12-04`), 72 unseen intraday Discord quotes spanning **20 new observed days** (`2026-12-05` to `2026-12-25`) were ingested via `scripts/ingest.py` and audited with `scripts/audit_forward.py` (`reports/forward_audit.json`).

![Prospective Forward Audit](reports/figures/forward_audit.png)

### 1. Frozen Single-Origin Forecasts (`origin_date = 2026-12-04`, Last = 130,000 IDR)

Audited directly against the pre-ingestion snapshot locked in `reports/locked_forecast_2026_12_04.json`:

| Horizon | Realized Target Date | Pred. Price (IDR) | Actual Mid-Price (IDR) | Locked 80% Conformal Band (IDR) | Band Status |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `h = 1` obs day | 2026-12-05 (1d) | 131,359 (+1.05%) | 130,000 (0.00%) | 124,203 to 138,927 | **IN BAND** |
| `h = 3` obs days | 2026-12-07 (3d) | 133,010 (+2.32%) | 126,000 (-3.13%) | 118,238 to 149,628 | **IN BAND** |
| `h = 7` obs days | 2026-12-11 (7d) | 134,761 (+3.66%) | 120,000 (-8.00%) | 109,444 to 165,935 | **IN BAND** |

### 2. Prospective Rolling Holdout (`origin_date >= 2026-12-04`)

| Horizon | Prospective $n$ | Naive Ret MAE | Model Ret MAE | MAE Change | Empirical Coverage | Exact 95% CI | Winkler (Naive) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `h = 1` | 20 | 0.01256 | 0.01562 | +24.33% | 19/20 (95.0%) | [75.1%, 99.9%] | **0.0898** (0.0982) |
| `h = 3` | 18 | 0.02264 | 0.03081 | +36.12% | 18/18 (100.0%) | [81.5%, 100.0%] | 0.1726 (0.1635) |
| `h = 7` | 14 | 0.02893 | 0.03033 | +4.84% | 14/14 (100.0%) | [76.8%, 100.0%] | 0.4164 (0.3397) |

### Key Takeaways From the Live Window
* **Point forecasts trailed Naive in a sudden sideways regime:** Between Dec 5 and Dec 25, BGL consolidated tightly inside 120,000 to 130,000 IDR. Naive MAE dropped roughly 65% to 73% below its historical average (`0.0226` vs `0.0634` at `h = 3`), making zero-return persistence very hard to beat when directional movement stalls.
* **Conformal bands exhibited conservative over-coverage (95% to 100% vs 80% target):** Because `calib_window = 60` still retained large residuals from the late-November spike and `vol_power = 0.25` intentionally damps volatility scaling, intervals narrowed gradually after volatility collapsed. This explains the slightly higher Winkler score at `h = 3` and `h = 7` during this window. By Dec 25, the live `h = 3` band width had already adapted down from `24.1%` (Dec 4) to `7.3%` (`117,537` to `126,532` IDR).
* **No post-hoc retuning:** Hyperparameters were intentionally left unchanged. Retuning on 14 to 20 correlated days would overfit to a single calm regime while full-history OOS calibration (`80.4%` at `h = 3`) and statistical edge (`-7.17%` MAE, HAC $p = 0.0004$) remain intact.

---

## Latest Live Forecast Snapshot (`2026-12-25`)

Generated by `scripts/predict.py` into `reports/latest_forecast.json` (Last observed mid-price: **123,000 IDR**, `is_stale = false`):

| Horizon | Est. Target Date | Pred. Price (IDR) | Expected Move | 80% Conformal Band (IDR) | Band Width | Regime |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `h = 1` obs day | 2026-12-26 | 122,325 | -0.55% | 119,031 to 125,711 | 5.4% | `DEFLATION` |
| `h = 3` obs days | 2026-12-28 | 121,952 | -0.85% | 117,537 to 126,532 | 7.3% | `DEFLATION` |
| `h = 7` obs days | 2027-01-01 | 122,192 | -0.66% | 106,746 to 139,874 | 26.9% | `DEFLATION` |

---

## Pipeline Architecture & Repository Structure

The production workflow is orchestrated by DVC (`dvc.yaml`) across four deterministic stages with isolated parameter tracking:

| Stage | Command | Purpose | Key Output |
| :--- | :--- | :--- | :--- |
| `prepare` | `python -m scripts.prepare` | Filter clean quotes and aggregate intraday logs to causal daily closes | `data/processed/daily_bgl.csv` |
| `featurize` | `python -m scripts.featurize` | Build 16 strictly causal lag, volatility, microstructure, and calendar features | `data/processed/features_bgl.csv` |
| `backtest` | `python -m scripts.train` | Run purged multi-horizon walk-forward evaluation and conformal calibration | `reports/metrics.json`, `reports/figures/*.png` |
| `predict` | `python -m scripts.predict` | Fit full-history models per horizon, verify freshness SLA, export JSON payload | `reports/latest_forecast.json` |

### Key Directories & Files

* `src/data/`: Causal intraday-to-daily loader (`loader.py`) and idempotent Discord/CLI quote parser and validator (`ingestion.py`).
* `src/features/`: Strictly causal feature engineering (`build_features.py`).
* `src/models/`: Model registry (`forecasters.py`) and full-history live inference with freshness SLA checks (`inference.py`).
* `src/evaluation/`: Purged walk-forward engine and HAC Diebold-Mariano tests (`walk_forward.py`), rolling conformal intervals (`conformal.py`), and post-deployment forward monitoring (`monitoring.py`).
* `scripts/`: DVC stage entrypoints (`prepare.py`, `featurize.py`, `train.py`, `predict.py`), challenger promotion gate (`promote_model.py`), incremental ingestor (`ingest.py`), forward auditor (`audit_forward.py`), and self-contained sample demo (`generate_sample_data.py`, `run_demo.py`).
* `data/sample/`: Committed deterministic synthetic dataset (`bgl_prices_sample.csv`, 1,241 intraday rows / 360 daily rows) paired with `params.sample.yaml` so external users and CI can execute the entire 4-stage pipeline without private raw logs.
* `tests/`: **29 unit and end-to-end tests** covering causality, leakage prevention, conformal calibration, promotion gates, quote ingestion, forward monitoring, and isolated sample pipeline execution.
* `reports/`: Versioned benchmark metrics (`metrics.json`), live forecast payload (`latest_forecast.json`), pre-ingestion frozen snapshot (`locked_forecast_2026_12_04.json`), forward audit report (`forward_audit.json`), and diagnostic plots (`figures/`).

---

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

# Run linting and the 29-test causality, ingestion, monitoring, and E2E suite
ruff check .
pytest

# Run the full 4-stage pipeline on the committed synthetic sample dataset (no private data required)
python -m scripts.run_demo

# Or reproduce the full DVC pipeline using your local raw dataset (data/raw/bgl_prices_clean.csv)
dvc repro
dvc metrics show --md

# Ingest new Discord quotes safely (preview with --dry-run, then apply and refresh DVC)
python -m scripts.ingest --from-log data/raw/dec_2026_quotes.txt --date-order dmy --reference-date 2026-12-25 --dry-run
python -m scripts.ingest --from-log data/raw/dec_2026_quotes.txt --date-order dmy --reference-date 2026-12-25 --repro

# Run prospective post-deployment forward audit (locked origin + rolling holdout)
python -m scripts.audit_forward

# Re-run the challenger promotion gate benchmark
python -m scripts.promote_model
```

---

## Caveats & Methodological Notes

* **Observed-Day Horizons:** Horizons (`h = 1, 3, 7`) are defined in observed trading days rather than rigid calendar days because OTC dealer posts skip roughly 14% of calendar days. Actual calendar spans are tracked explicitly in `reports/metrics.json`.
* **Synthetic Demo Expectations:** `data/sample/bgl_prices_sample.csv` is designed to verify causality, microstructure parsing, and 4-stage orchestration in isolation (`demo_output/`), not to reproduce real Growtopia market alpha.
* **Data Privacy:** Raw scraped dealer logs (`data/raw/`) and intermediate processed CSVs (`data/processed/`) are excluded from Git via `.gitignore`; only aggregated metrics, audit reports, figures, and the synthetic sample dataset are committed.