import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "ret_lag_1",
    "ret_lag_2",
    "ret_lag_3",
    "ret_lag_7",
    "rolling_vol_7",
    "rolling_vol_14",
    "rolling_mean_ret_7",
    "price_to_ma_14",
    "spread_pct_lag_1",
    "intraday_range_lag_1",
    "quote_count_log_lag_1",
    "buy_paused_ratio_lag_1",
    "dom_sin",
    "dom_cos",
    "dow_sin",
    "dow_cos",
]

TARGET_COLUMN = "target_log_return"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly causal features and log-return target for forecast date t.

    Every price and microstructure feature on row t relies solely on observations
    up to day t - 1. Calendar encodings represent the target date t, which is
    known deterministically in advance.
    """
    if "date" not in df.columns or "price" not in df.columns:
        raise ValueError("Input DataFrame must contain 'date' and 'price' columns.")

    out = df.sort_values("date").reset_index(drop=True).copy()
    dates = pd.to_datetime(out["date"])
    price = out["price"].astype(float)

    # Target at row t: daily log return from previous observed close to date t
    log_return = np.log(price / price.shift(1))
    out[TARGET_COLUMN] = log_return
    out["is_next_day_obs"] = dates.diff().dt.days == 1

    # Strictly causal lagged returns (minimum 1-day shift)
    out["ret_lag_1"] = log_return.shift(1)
    out["ret_lag_2"] = log_return.shift(2)
    out["ret_lag_3"] = log_return.shift(3)
    out["ret_lag_7"] = log_return.shift(7)

    # Strictly causal rolling volatility and momentum features
    out["rolling_vol_7"] = log_return.rolling(window=7, min_periods=7).std().shift(1)
    out["rolling_vol_14"] = log_return.rolling(window=14, min_periods=14).std().shift(1)
    out["rolling_mean_ret_7"] = (
        log_return.rolling(window=7, min_periods=7).mean().shift(1)
    )

    ma_14 = price.rolling(window=14, min_periods=14).mean()
    out["price_to_ma_14"] = ((price / ma_14) - 1.0).shift(1)

    # Strictly causal intraday microstructure features (shifted by 1 day)
    if "spread_pct_mean" in out.columns:
        out["spread_pct_lag_1"] = out["spread_pct_mean"].ffill().shift(1)
    else:
        out["spread_pct_lag_1"] = 0.0

    if "intraday_range" in out.columns:
        out["intraday_range_lag_1"] = out["intraday_range"].shift(1)
    else:
        out["intraday_range_lag_1"] = 0.0

    if "quote_count" in out.columns:
        out["quote_count_log_lag_1"] = np.log1p(out["quote_count"].astype(float)).shift(1)
    else:
        out["quote_count_log_lag_1"] = 0.0

    if "buy_paused_ratio" in out.columns:
        out["buy_paused_ratio_lag_1"] = out["buy_paused_ratio"].shift(1)
    else:
        out["buy_paused_ratio_lag_1"] = 0.0

    # Cyclical calendar encodings for target date t (payday and weekly cycles)
    days_in_month = dates.dt.days_in_month
    day_angle = 2.0 * np.pi * (dates.dt.day - 1) / days_in_month
    out["dom_sin"] = np.sin(day_angle)
    out["dom_cos"] = np.cos(day_angle)

    dow_angle = 2.0 * np.pi * dates.dt.day_of_week / 7.0
    out["dow_sin"] = np.sin(dow_angle)
    out["dow_cos"] = np.cos(dow_angle)

    return out