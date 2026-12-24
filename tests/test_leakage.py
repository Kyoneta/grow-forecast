from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.loader import (
    aggregate_to_daily,
    find_missing_dates,
    load_intraday_bgl_data,
)
from src.features.build_features import FEATURE_COLUMNS, TARGET_COLUMN, build_features


def _make_synthetic_intraday(n_days: int = 40) -> pd.DataFrame:
    """Create deterministic synthetic intraday BGL quotes for testing."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2026-01-01", periods=n_days, freq="D")
    rows = []
    price = 100000.0
    for day in dates:
        for hour in (9, 15, 20):
            price = max(10000.0, price + rng.normal(0.0, 1200.0))
            spread = round(price * 0.04, 2)
            rows.append(
                {
                    "timestamp": day + pd.Timedelta(hours=hour),
                    "buy_bgl": round(price - spread / 2.0, 2),
                    "sell_bgl": round(price + spread / 2.0, 2),
                    "spread": spread,
                    "source_type": "discord",
                    "error_flag": np.nan,
                    "is_clean": 1,
                }
            )
    return pd.DataFrame(rows)


def test_end_to_end_intraday_no_future_leakage() -> None:
    """Verify extreme future intraday shocks do not leak into past or boundary features."""
    base_intraday = _make_synthetic_intraday(n_days=40)
    shock_date = pd.Timestamp("2026-01-26")

    shocked_intraday = base_intraday.copy()
    mask = shocked_intraday["timestamp"] >= shock_date
    shocked_intraday.loc[mask, "buy_bgl"] = 950000.0
    shocked_intraday.loc[mask, "sell_bgl"] = 1050000.0
    shocked_intraday.loc[mask, "spread"] = 100000.0

    feat_base = build_features(aggregate_to_daily(base_intraday))
    feat_shocked = build_features(aggregate_to_daily(shocked_intraday))

    pre_and_boundary = feat_base["date"] <= shock_date
    pd.testing.assert_frame_equal(
        feat_base.loc[pre_and_boundary, FEATURE_COLUMNS].reset_index(drop=True),
        feat_shocked.loc[pre_and_boundary, FEATURE_COLUMNS].reset_index(drop=True),
    )

    # Sanity check: the target on shock_date must reflect the injected shock
    boundary_idx = feat_base.index[feat_base["date"] == shock_date][0]
    assert feat_base.loc[boundary_idx, TARGET_COLUMN] != feat_shocked.loc[
        boundary_idx, TARGET_COLUMN
    ]


def test_loader_filters_dirty_rows_and_min_date(tmp_path: Path) -> None:
    """Ensure loader drops flagged dirty rows and pre-cutoff orphan quotes."""
    csv_path = tmp_path / "bgl_raw.csv"
    raw = pd.DataFrame(
        {
            "timestamp": [
                "2023-03-15 19:34:00",
                "2023-12-20 11:25:00",
                "2023-12-20 15:06:00",
            ],
            "buy_bgl": [np.nan, 485000.0, 261.0],
            "sell_bgl": [300000.0, 500000.0, 500000.0],
            "spread": [np.nan, 15000.0, 499739.0],
            "source_type": ["discord", "discord", "discord"],
            "error_flag": [np.nan, np.nan, "out_of_range"],
            "is_clean": [1, 1, 0],
        }
    )
    raw.to_csv(csv_path, index=False)

    cleaned = load_intraday_bgl_data(csv_path)
    assert len(cleaned) == 1
    assert cleaned.loc[0, "buy_bgl"] == 485000.0


def test_one_sided_evening_crash_avoids_price_inversion() -> None:
    """Verify evening buy-paused sell quotes do not mix with stale afternoon buy quotes."""
    intraday = pd.DataFrame(
        {
            "timestamp": [
                pd.Timestamp("2026-06-03 17:40:00"),
                pd.Timestamp("2026-06-03 21:49:00"),
            ],
            "buy_bgl": [39000.0, np.nan],
            "sell_bgl": [40500.0, 30000.0],
            "spread": [1500.0, np.nan],
            "is_clean": [1, 1],
        }
    )
    daily = aggregate_to_daily(intraday)
    # Reconstructed close mid-price must sit below the 21:49 sell quote (30,000)
    assert daily.loc[0, "price"] < 30000.0
    assert daily.loc[0, "buy_paused_ratio"] == pytest.approx(0.5)


def test_find_missing_dates_detects_gaps() -> None:
    """Verify that missing calendar days are accurately identified."""
    df = pd.DataFrame(
        {
            "date": ["2026-01-01", "2026-01-02", "2026-01-05"],
            "price": [10000, 10100, 10200],
        }
    )
    missing = find_missing_dates(df)
    expected = pd.DatetimeIndex(["2026-01-03", "2026-01-04"])
    pd.testing.assert_index_equal(missing, expected, check_freq=False)