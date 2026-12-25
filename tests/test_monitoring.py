import numpy as np
import pandas as pd
import pytest

from src.evaluation.monitoring import (
    clopper_pearson_ci_pct,
    evaluate_frozen_origin_forecasts,
    run_prospective_forward_audit,
)


def _make_daily_series(n_days: int = 200) -> pd.DataFrame:
    """Create a deterministic synthetic daily series with occasional calendar gaps."""
    rng = np.random.default_rng(77)
    all_dates = pd.date_range("2025-06-01", periods=n_days + 25, freq="D")
    keep_mask = np.arange(len(all_dates)) % 9 != 4
    dates = all_dates[keep_mask][:n_days]
    returns = rng.normal(0.0, 0.025, size=n_days)
    prices = 100_000.0 * np.exp(np.cumsum(returns))
    return pd.DataFrame(
        {
            "date": dates,
            "price": prices,
            "spread_pct_mean": np.full(n_days, 0.045),
            "intraday_range": np.abs(returns) * 0.5,
            "quote_count": np.full(n_days, 4),
            "buy_paused_ratio": np.zeros(n_days),
        }
    )


def test_clopper_pearson_ci_bounds() -> None:
    """Verify exact binomial confidence interval bounds are ordered and valid."""
    lo, hi = clopper_pearson_ci_pct(k=12, n=15, confidence=0.95)
    assert 0.0 < lo < 80.0 < hi < 100.0
    assert clopper_pearson_ci_pct(k=0, n=10)[0] == 0.0
    assert clopper_pearson_ci_pct(k=10, n=10)[1] == 100.0


def test_evaluate_frozen_origin_matches_observed_days_and_handles_pending() -> None:
    """Verify frozen audit resolves observed-day horizons and flags pending targets."""
    daily_df = _make_daily_series(n_days=40)
    origin_idx = 35
    origin_date = daily_df["date"].iloc[origin_idx].strftime("%Y-%m-%d")
    origin_price = float(daily_df["price"].iloc[origin_idx])

    h1_price = float(daily_df["price"].iloc[origin_idx + 1])
    h3_price = float(daily_df["price"].iloc[origin_idx + 3])

    locked_payload = {
        "forecasts": [
            {
                "origin_date": origin_date,
                "origin_price_idr": origin_price,
                "horizon_obs_days": 1,
                "estimated_target_date": "2025-07-10",
                "pred_log_return": 0.01,
                "pred_price_idr": origin_price * np.exp(0.01),
                "lower_price_idr": h1_price * 0.90,
                "upper_price_idr": h1_price * 1.10,
            },
            {
                "origin_date": origin_date,
                "origin_price_idr": origin_price,
                "horizon_obs_days": 3,
                "estimated_target_date": "2025-07-12",
                "pred_log_return": 0.02,
                "pred_price_idr": origin_price * np.exp(0.02),
                "lower_price_idr": h3_price * 1.50,
                "upper_price_idr": h3_price * 1.80,
            },
            {
                "origin_date": origin_date,
                "origin_price_idr": origin_price,
                "horizon_obs_days": 7,
                "estimated_target_date": "2025-07-16",
                "pred_log_return": 0.03,
                "pred_price_idr": origin_price * np.exp(0.03),
                "lower_price_idr": origin_price * 0.80,
                "upper_price_idr": origin_price * 1.20,
            },
        ]
    }

    checks = evaluate_frozen_origin_forecasts(daily_df, locked_payload)
    assert len(checks) == 3

    assert checks[0].status == "realized"
    assert checks[0].covered is True
    assert checks[0].actual_price_idr == pytest.approx(round(h1_price, 2))
    assert checks[0].realized_target_date == daily_df["date"].iloc[origin_idx + 1].strftime(
        "%Y-%m-%d"
    )

    assert checks[1].status == "realized"
    assert checks[1].covered is False

    assert checks[2].status == "pending"
    assert checks[2].actual_price_idr is None


def test_run_prospective_forward_audit_filters_origins_strictly_at_or_after_cutoff() -> None:
    """Verify rolling forward audit only includes forecasts with origin_date >= cutoff."""
    daily_df = _make_daily_series(n_days=200)
    cutoff_date = daily_df["date"].iloc[-16].strftime("%Y-%m-%d")

    summaries, frames = run_prospective_forward_audit(
        daily_df=daily_df,
        cutoff_date=cutoff_date,
        model_name="huber_robust",
        horizons=[1, 3],
        reg_alpha=100.0,
        min_train_size=60,
        refit_every=7,
        calib_window=30,
    )

    assert len(summaries) == 2
    for summary in summaries:
        assert summary.n_prospective > 0
        assert summary.coverage_pct is not None
        assert summary.coverage_ci95_low_pct is not None
        assert summary.coverage_ci95_high_pct is not None
        assert summary.status in {"ok", "alert_undercoverage", "low_sample"}

    for h in (1, 3):
        df_h = frames[h]
        assert not df_h.empty
        assert (pd.to_datetime(df_h["origin_date"]) >= pd.Timestamp(cutoff_date)).all()
        assert (pd.to_datetime(df_h["target_date"]) > pd.Timestamp(cutoff_date)).all()