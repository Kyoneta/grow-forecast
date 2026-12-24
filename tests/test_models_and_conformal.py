import numpy as np
import pandas as pd

from src.evaluation.conformal import (
    classify_market_regime,
    evaluate_conformal_intervals,
    rolling_conformal_intervals,
)
from src.evaluation.walk_forward import evaluate_point_forecasts, run_walk_forward
from src.features.build_features import FEATURE_COLUMNS, TARGET_COLUMN, build_features
from src.models.forecasters import NaivePersistenceModel, build_compact_ridge_v1


def _make_daily_series(n_days: int = 120) -> pd.DataFrame:
    """Create a deterministic synthetic daily price series for unit testing."""
    rng = np.random.default_rng(7)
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


def test_walk_forward_strict_causality() -> None:
    """Verify future target shocks do not alter earlier walk-forward predictions."""
    base_df = _make_daily_series(n_days=100)
    shock_date = pd.Timestamp("2025-03-20")

    shocked_df = base_df.copy()
    shocked_df.loc[shocked_df["date"] >= shock_date, "price"] *= 5.0

    feat_base = build_features(base_df)
    feat_shocked = build_features(shocked_df)

    oos_base = run_walk_forward(
        feat_base,
        FEATURE_COLUMNS,
        lambda: build_compact_ridge_v1(alpha=100.0),
        min_train_size=40,
    )
    oos_shocked = run_walk_forward(
        feat_shocked,
        FEATURE_COLUMNS,
        lambda: build_compact_ridge_v1(alpha=100.0),
        min_train_size=40,
    )

    # Predictions up to and including shock_date must be identical
    pre_and_boundary = oos_base["date"] <= shock_date
    np.testing.assert_allclose(
        oos_base.loc[pre_and_boundary, "pred_log_return"].to_numpy(),
        oos_shocked.loc[pre_and_boundary, "pred_log_return"].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )


def test_rolling_conformal_causality_and_bounds() -> None:
    """Verify rolling conformal bounds are causal and strictly ordered."""
    rng = np.random.default_rng(123)
    n = 120
    y_true = rng.normal(0.0, 0.03, size=n)
    y_pred = np.zeros(n, dtype=float)
    vol = np.full(n, 0.03, dtype=float)

    lo_base, hi_base = rolling_conformal_intervals(
        y_true, y_pred, volatility=vol, alpha=0.20, calib_window=40, vol_power=0.5
    )

    y_shocked = y_true.copy()
    shock_idx = 80
    y_shocked[shock_idx:] = 10.0

    lo_shock, hi_shock = rolling_conformal_intervals(
        y_shocked, y_pred, volatility=vol, alpha=0.20, calib_window=40, vol_power=0.5
    )

    # Intervals up to and including shock_idx must depend only on residuals before shock_idx
    valid_prefix = slice(40, shock_idx + 1)
    np.testing.assert_allclose(lo_base[valid_prefix], lo_shock[valid_prefix])
    np.testing.assert_allclose(hi_base[valid_prefix], hi_shock[valid_prefix])
    assert np.all(lo_base[40:] <= hi_base[40:])


def test_naive_baseline_and_metrics_run_cleanly() -> None:
    """Ensure Naive baseline, point metrics, conformal stats, and regime labels work."""
    feat = build_features(_make_daily_series(n_days=120))
    oos = run_walk_forward(feat, FEATURE_COLUMNS, NaivePersistenceModel, min_train_size=40)
    assert np.all(oos["pred_log_return"].to_numpy() == 0.0)

    point_metrics = evaluate_point_forecasts(oos)
    assert point_metrics["ret_mae"] > 0.0
    assert np.isnan(point_metrics["directional_acc_pct"])

    lo, hi = rolling_conformal_intervals(
        oos[TARGET_COLUMN].to_numpy(),
        oos["pred_log_return"].to_numpy(),
        volatility=oos["rolling_vol_14"].to_numpy(),
        calib_window=30,
    )
    conf_metrics = evaluate_conformal_intervals(
        oos[TARGET_COLUMN].to_numpy(),
        lo,
        hi,
        oos["prev_price"].to_numpy(),
        oos["rolling_vol_14"].to_numpy(),
    )
    assert 0.0 <= conf_metrics["coverage_pct"] <= 100.0

    regimes = classify_market_regime(np.array([-0.02, 0.0, 0.02]), threshold=0.005)
    assert list(regimes) == ["deflation", "neutral", "inflation"]