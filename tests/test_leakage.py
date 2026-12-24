from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.loader import find_missing_dates, load_market_data
from src.features.build_features import FEATURE_COLUMNS, TARGET_COLUMN, build_features


def test_no_future_data_leakage() -> None:
    """Verify that future price shocks do not alter past or boundary features."""
    dates = pd.date_range("2026-01-01", periods=40, freq="D")
    rng = np.random.default_rng(42)
    prices = 10000.0 + np.cumsum(rng.normal(0.0, 150.0, size=40))
    base = pd.DataFrame({"date": dates, "price": prices})

    shock_idx = 25
    shocked = base.copy()
    # Inject an extreme price shock starting on shock_idx
    shocked.loc[shock_idx:, "price"] = 999999.0

    feat_base = build_features(base)
    feat_shocked = build_features(shocked)

    # Features up to and including shock_idx must depend only on prices before shock_idx
    pd.testing.assert_frame_equal(
        feat_base.loc[:shock_idx, FEATURE_COLUMNS].reset_index(drop=True),
        feat_shocked.loc[:shock_idx, FEATURE_COLUMNS].reset_index(drop=True),
    )

    # Sanity check: the target on shock_idx must reflect the injected shock
    assert feat_base.loc[shock_idx, TARGET_COLUMN] != feat_shocked.loc[
        shock_idx, TARGET_COLUMN
    ]


def test_loader_sorts_and_deduplicates(tmp_path: Path) -> None:
    """Ensure loader sorts chronologically and keeps the latest duplicate row."""
    csv_path = tmp_path / "sample.csv"
    raw = pd.DataFrame(
        {
            "date": ["2026-01-03", "2026-01-01", "2026-01-02", "2026-01-02"],
            "price": [10300, 10000, 10100, 10200],
        }
    )
    raw.to_csv(csv_path, index=False)

    cleaned = load_market_data(csv_path)
    assert list(cleaned["price"]) == [10000, 10200, 10300]
    assert cleaned["date"].is_monotonic_increasing


def test_loader_rejects_non_positive_price(tmp_path: Path) -> None:
    """Ensure loader fails fast on zero or negative prices."""
    csv_path = tmp_path / "bad.csv"
    pd.DataFrame({"date": ["2026-01-01"], "price": [0]}).to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="strictly positive"):
        load_market_data(csv_path)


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