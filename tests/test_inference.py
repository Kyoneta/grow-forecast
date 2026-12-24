import numpy as np
import pandas as pd
import pytest

from src.evaluation.walk_forward import run_walk_forward
from src.features.build_features import FEATURE_COLUMNS, build_features
from src.models.forecasters import get_model_factory
from src.models.inference import (
    build_live_feature_row,
    calibrate_live_conformal_radius,
    generate_live_forecasts,
)


def _make_daily_series(n_days: int = 120) -> pd.DataFrame:
    """Create a deterministic synthetic daily price series for inference tests."""
    rng = np.random.default_rng(2026)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
    returns = rng.normal(0.0, 0.025, size=n_days)
    prices = 100000.0 * np.exp(np.cumsum(returns))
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


def test_live_feature_row_uses_latest_close_without_off_by_one() -> None:
    """Verify live inference features incorporate the final observed close."""
    daily_df = _make_daily_series(n_days=40)
    live_base = build_live_feature_row(daily_df, horizon=3)

    expected_last_ret = float(
        np.log(daily_df["price"].iloc[-1] / daily_df["price"].iloc[-2])
    )
    assert live_base["ret_lag_1"] == pytest.approx(expected_last_ret)
    assert pd.Timestamp(live_base["origin_date"]) == daily_df["date"].iloc[-1]
    assert pd.Timestamp(live_base["estimated_target_date"]) == (
        daily_df["date"].iloc[-1] + pd.Timedelta(days=3)
    )

    daily_updated = daily_df.copy()
    daily_updated.loc[daily_updated.index[-1], "price"] *= 1.25
    live_updated = build_live_feature_row(daily_updated, horizon=3)
    assert live_updated["ret_lag_1"] != pytest.approx(live_base["ret_lag_1"])


def test_generate_live_forecasts_end_to_end_and_guardrails() -> None:
    """Verify full-history fitting, OOS conformal calibration, and model mismatch check."""
    daily_df = _make_daily_series(n_days=140)
    feature_df = build_features(daily_df)
    model_name = "huber_robust"

    oos_frames = []
    for h in (1, 3):
        oos = run_walk_forward(
            feature_df,
            FEATURE_COLUMNS,
            get_model_factory(model_name, alpha=100.0),
            min_train_size=40,
            refit_every=7,
            horizon=h,
        )
        oos["horizon_obs_days"] = h
        oos["model_name"] = model_name
        oos_frames.append(oos)
    oos_all = pd.concat(oos_frames, ignore_index=True)

    forecasts = generate_live_forecasts(
        daily_df=daily_df,
        oos_df=oos_all,
        model_name=model_name,
        horizons=[1, 3],
        reg_alpha=100.0,
        calib_window=30,
    )
    assert len(forecasts) == 2
    for fc in forecasts:
        assert fc.lower_price_idr < fc.pred_price_idr < fc.upper_price_idr
        assert fc.band_width_pct > 0.0
        assert fc.regime in {"inflation", "neutral", "deflation"}

    with pytest.raises(ValueError, match="OOS calibration file was generated"):
        generate_live_forecasts(
            daily_df=daily_df,
            oos_df=oos_all,
            model_name="compact_ridge_v1",
            horizons=[1, 3],
            calib_window=30,
        )


def test_conformal_calibration_rejects_insufficient_oos_history() -> None:
    """Ensure live conformal calibration fails fast if fewer than calib_window rows exist."""
    tiny_oos = pd.DataFrame(
        {
            "target_date": pd.date_range("2026-01-01", periods=10, freq="D"),
            "target_log_return": np.zeros(10),
            "pred_log_return": np.zeros(10),
            "rolling_vol_14": np.full(10, 0.03),
        }
    )
    with pytest.raises(ValueError, match="Need at least 60 OOS rows"):
        calibrate_live_conformal_radius(tiny_oos, live_volatility=0.03, calib_window=60)