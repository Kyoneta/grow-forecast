from pathlib import Path

import numpy as np
import pandas as pd

from src.data.text_signals import (
    TEXT_FEATURE_COLUMNS,
    add_causal_text_features,
    aggregate_daily_text_signals,
    parse_raw_discord_log,
)
from src.evaluation.conformal import rolling_conformal_intervals
from src.evaluation.walk_forward import diebold_mariano_hac, run_walk_forward
from src.features.build_features import FEATURE_COLUMNS, build_features
from src.models.forecasters import build_compact_ridge_v1


def _make_daily_series(n_days: int = 130) -> pd.DataFrame:
    """Create a deterministic synthetic daily price series for multi-horizon tests."""
    rng = np.random.default_rng(99)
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


def test_multihorizon_purged_walk_forward_no_leakage() -> None:
    """Verify h=7 purged walk-forward never leaks future targets into earlier steps."""
    base_df = _make_daily_series(n_days=130)
    shock_date = pd.Timestamp("2025-04-01")

    shocked_df = base_df.copy()
    shocked_df.loc[shocked_df["date"] >= shock_date, "price"] *= 8.0

    oos_base = run_walk_forward(
        build_features(base_df),
        FEATURE_COLUMNS,
        lambda: build_compact_ridge_v1(alpha=100.0),
        min_train_size=40,
        horizon=7,
    )
    oos_shocked = run_walk_forward(
        build_features(shocked_df),
        FEATURE_COLUMNS,
        lambda: build_compact_ridge_v1(alpha=100.0),
        min_train_size=40,
        horizon=7,
    )

    pre_mask = oos_base["origin_date"] < shock_date
    assert pre_mask.any()
    np.testing.assert_allclose(
        oos_base.loc[pre_mask, "pred_log_return"].to_numpy(),
        oos_shocked.loc[pre_mask, "pred_log_return"].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )


def test_multihorizon_purged_conformal_no_leakage() -> None:
    """Verify h=7 conformal calibration excludes unrealized residuals in the purge gap."""
    rng = np.random.default_rng(77)
    n = 120
    y_true = rng.normal(0.0, 0.05, size=n)
    y_pred = np.zeros(n, dtype=float)
    vol = np.full(n, 0.03, dtype=float)

    lo_base, hi_base = rolling_conformal_intervals(
        y_true, y_pred, volatility=vol, alpha=0.20, calib_window=30, horizon=7
    )

    shock_idx = 70
    y_shocked = y_true.copy()
    y_shocked[shock_idx:] = 5.0

    lo_shock, hi_shock = rolling_conformal_intervals(
        y_shocked, y_pred, volatility=vol, alpha=0.20, calib_window=30, horizon=7
    )

    safe_slice = slice(36, shock_idx + 7)
    np.testing.assert_allclose(lo_base[safe_slice], lo_shock[safe_slice])
    np.testing.assert_allclose(hi_base[safe_slice], hi_shock[safe_slice])


def test_discord_log_parser_deduplication_and_causality(tmp_path: Path) -> None:
    """Verify raw log parsing, relative date resolution, deduplication, and 1-day lag."""
    sample_log = "\n".join(
        [
            "piterpstore.com [PP], Owner \u2014 02/12/2026 19:00",
            "86 WORLD NUKED x10 BGL",
            "piterpstore.com [PP], Owner \u2014 02/12/2026 19:00",
            "86 WORLD NUKED x10 BGL",
            "piterpstore.com [PP], Owner \u2014 Yesterday at 10:00",
            "Transaksi pindah WEB piterpstore.com",
            "piterpstore.com [PP], Owner \u2014 08:30",
            ":ARROW: BUY :DL: 1.150 & :BGL: 115.000",
        ]
    )
    log_file = tmp_path / "raw_sample.txt"
    log_file.write_text(sample_log, encoding="utf-8")

    msgs = parse_raw_discord_log(log_file, ref_date="2026-12-04", min_date="2026-12-01")
    assert len(msgs) == 3

    daily_txt = aggregate_daily_text_signals(msgs)
    assert int(daily_txt.loc[daily_txt["date"] == "2026-12-02", "ban_shock_count"].iloc[0]) == 1
    assert (
        int(daily_txt.loc[daily_txt["date"] == "2026-12-03", "store_pause_count"].iloc[0]) == 1
    )

    prices = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-12-02", "2026-12-03", "2026-12-04"]),
            "price": [120000.0, 125000.0, 130000.0],
        }
    )
    merged = add_causal_text_features(prices, daily_txt)
    assert all(col in merged.columns for col in TEXT_FEATURE_COLUMNS)
    assert np.isnan(merged.loc[0, "ban_shock_lag_1"])
    assert merged.loc[1, "ban_shock_lag_1"] == 1.0


def test_diebold_mariano_hac_positive_improvement() -> None:
    """Verify HAC Diebold-Mariano flags a clear positive loss reduction as significant."""
    rng = np.random.default_rng(11)
    diff = rng.normal(loc=0.05, scale=0.02, size=100)
    stat, pval = diebold_mariano_hac(diff, horizon=7)
    assert stat > 2.0
    assert pval < 0.05