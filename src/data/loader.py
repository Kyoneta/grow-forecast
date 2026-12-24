from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_INTRADAY_COLUMNS = ("timestamp", "buy_bgl", "sell_bgl", "spread", "is_clean")
DEFAULT_MIN_DATE = "2023-12-20"
DEFAULT_HALF_SPREAD_FALLBACK = 0.023


def load_intraday_bgl_data(
    filepath: Path | str,
    min_date: str | None = DEFAULT_MIN_DATE,
    clean_only: bool = True,
) -> pd.DataFrame:
    """Load, filter, and chronologically sort raw intraday BGL quote data."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    df = pd.read_csv(path)
    missing = [col for col in REQUIRED_INTRADAY_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="raise")
    for col in ("buy_bgl", "sell_bgl", "spread"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if clean_only:
        df = df[df["is_clean"] == 1].copy()

    if min_date is not None:
        df = df[df["timestamp"] >= pd.Timestamp(min_date)].copy()

    # Keep only rows with at least one valid quote side
    df = df[df["buy_bgl"].notna() | df["sell_bgl"].notna()].copy()

    if (df["buy_bgl"].dropna() <= 0).any() or (df["sell_bgl"].dropna() <= 0).any():
        raise ValueError("Quote prices must be strictly positive when present.")

    # Use stable mergesort to preserve original message order on identical timestamps
    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    return df


def aggregate_to_daily(intraday_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate intraday quotes to daily close prices and microstructure metrics.

    Tick-level mid-prices are reconstructed before daily aggregation using a
    strictly causal expanding median half-spread for one-sided quotes. This
    prevents stale buy quotes from mixing with newer sell quotes during crashes.
    """
    if intraday_df.empty:
        raise ValueError("Cannot aggregate an empty intraday DataFrame.")

    df = (
        intraday_df.sort_values("timestamp", kind="mergesort")
        .reset_index(drop=True)
        .copy()
    )
    has_both = df["buy_bgl"].notna() & df["sell_bgl"].notna()

    raw_mid = np.where(has_both, 0.5 * (df["buy_bgl"] + df["sell_bgl"]), np.nan)
    raw_half_spread_pct = np.where(
        has_both & (raw_mid > 0),
        0.5 * (df["sell_bgl"] - df["buy_bgl"]) / raw_mid,
        np.nan,
    )
    causal_half_spread = (
        pd.Series(raw_half_spread_pct, index=df.index)
        .expanding(min_periods=1)
        .median()
        .ffill()
        .fillna(DEFAULT_HALF_SPREAD_FALLBACK)
    )

    df["tick_mid"] = np.where(
        has_both,
        raw_mid,
        np.where(
            df["sell_bgl"].notna(),
            df["sell_bgl"] / (1.0 + causal_half_spread),
            df["buy_bgl"] / (1.0 - causal_half_spread),
        ),
    )
    df["tick_spread_pct"] = np.where(
        has_both & (raw_mid > 0),
        (df["sell_bgl"] - df["buy_bgl"]) / raw_mid,
        np.nan,
    )
    df["is_one_sided"] = (~has_both).astype(float)
    df["buy_paused"] = (df["buy_bgl"].isna() & df["sell_bgl"].notna()).astype(float)
    df["date"] = df["timestamp"].dt.normalize()

    daily = (
        df.groupby("date", as_index=False)
        .agg(
            price=("tick_mid", "last"),
            price_open=("tick_mid", "first"),
            price_high=("tick_mid", "max"),
            price_low=("tick_mid", "min"),
            buy_close=("buy_bgl", "last"),
            sell_close=("sell_bgl", "last"),
            spread_pct_mean=("tick_spread_pct", "mean"),
            quote_count=("timestamp", "size"),
            one_sided_ratio=("is_one_sided", "mean"),
            buy_paused_ratio=("buy_paused", "mean"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )

    daily["intraday_range"] = (daily["price_high"] - daily["price_low"]) / daily["price"]
    daily["days_since_prev"] = daily["date"].diff().dt.days
    return daily


def load_daily_market_data(
    filepath: Path | str,
    min_date: str | None = DEFAULT_MIN_DATE,
    clean_only: bool = True,
) -> pd.DataFrame:
    """Convenience loader that returns daily aggregated BGL market data."""
    intraday = load_intraday_bgl_data(
        filepath=filepath,
        min_date=min_date,
        clean_only=clean_only,
    )
    return aggregate_to_daily(intraday)


def find_missing_dates(df: pd.DataFrame) -> pd.DatetimeIndex:
    """Return calendar dates missing between the first and last observation."""
    if df.empty:
        return pd.DatetimeIndex([])

    dates = pd.to_datetime(df["date"]).dt.normalize()
    full_range = pd.date_range(start=dates.min(), end=dates.max(), freq="D")
    return full_range.difference(dates)