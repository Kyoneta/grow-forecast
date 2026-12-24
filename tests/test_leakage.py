import numpy as np
import pandas as pd


def make_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create strictly causal lag and rolling volatility features."""
    out = df.copy()
    out["lag_1"] = out["price"].shift(1)
    out["rolling_vol_7"] = out["price"].pct_change().rolling(7).std().shift(1)
    return out


def test_no_future_data_leakage() -> None:
    """Verify that extreme future price shocks do not alter past features."""
    dates = pd.date_range("2026-01-01", periods=20, freq="D")
    base = pd.DataFrame({"date": dates, "price": np.linspace(100, 120, 20)})

    shocked = base.copy()
    # Inject an extreme price shock into the final 5 days
    shocked.loc[15:, "price"] = 999999.0

    feat_base = make_lag_features(base)
    feat_shocked = make_lag_features(shocked)

    # Features for days 0 through 14 must remain identical
    pd.testing.assert_frame_equal(
        feat_base.iloc[:15].reset_index(drop=True),
        feat_shocked.iloc[:15].reset_index(drop=True),
    )