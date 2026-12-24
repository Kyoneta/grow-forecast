from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ("date", "price")

def load_market_data(filepath: Path | str) -> pd.DataFrame:
    """Load, validate, and chronologically sort historical market price data."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    df = pd.read_csv(path)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    df["price"] = pd.to_numeric(df["price"], errors="raise")

    if df["price"].isna().any() or (df["price"] <= 0).any():
        raise ValueError("Price column must contain strictly positive, non-null values.")

    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    df = df.reset_index(drop=True)
    return df


def find_missing_dates(df: pd.DataFrame) -> pd.DatetimeIndex:
    """Return calendar dates missing between the first and last observation."""
    if df.empty:
        return pd.DatetimeIndex([])

    dates = pd.to_datetime(df["date"]).dt.normalize()
    full_range = pd.date_range(start=dates.min(), end=dates.max(), freq="D")
    return full_range.difference(dates)