import re
from pathlib import Path

import numpy as np
import pandas as pd

HEADER_RE = re.compile(
    r"^.+?\s\u2014\s(?:(\d{2}/\d{2}/\d{4}\s+\d{2}:\d{2})"
    r"|Yesterday at (\d{2}:\d{2})|(\d{2}:\d{2}))\s*$"
)
QUOTE_RE = re.compile(
    r":ARROW:|BUY\s+:DL:|SELL\s+:DL:|RATE BUY|RATE SELL",
    flags=re.IGNORECASE,
)
BAN_SHOCK_RE = re.compile(
    r"\b(?:nuked?|nuke|removed?|ban(?:ned)?|suspend(?:ed)?|ubidev|dev\s*on|rawan|"
    r"kebanned|keremoved|rip\s+\d+\s*bgl)\b",
    flags=re.IGNORECASE,
)
STORE_PAUSE_RE = re.compile(
    r"\b(?:close\s*store|full\s*close|off\s*dulu|tutup|pindah\s*(?:ke\s*)?web|"
    r"via\s*chat\s*off|dm\s*discord\s*off|manual\s*(?:dulu|sedang\s*off)|"
    r"transaksi\s*(?:di|semua\s*(?:ke|melalui|pindah))\s*web)\b",
    flags=re.IGNORECASE,
)
PANIC_RE = re.compile(
    r"\b(?:dupe|rollback|crash|tragedi|cooked|anj(?:ing|ir)?|kimak|sialan|"
    r"rugi|panik|panic|gila|parah|hancur|drop\s*parah)\b",
    flags=re.IGNORECASE,
)

TEXT_FEATURE_COLUMNS = [
    "ban_shock_lag_1",
    "ban_shock_roll_7",
    "store_pause_lag_1",
    "panic_lag_1",
    "commentary_log_lag_1",
]


def parse_raw_discord_log(
    filepath: Path | str,
    ref_date: str = "2026-12-04",
    min_date: str | None = "2023-12-20",
) -> pd.DataFrame:
    """Parse and deduplicate raw Discord export messages into timestamped rows."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Raw text log not found: {path}")

    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    ref_ts = pd.Timestamp(ref_date)

    messages: list[tuple[pd.Timestamp, str]] = []
    current_ts: pd.Timestamp | None = None
    current_body: list[str] = []
    skip_sidebar = False

    for line in raw_lines:
        clean_line = line.lstrip("\ufeff").strip()
        if clean_line == "Naven":
            if current_ts is not None:
                messages.append((current_ts, "\n".join(current_body).strip()))
                current_ts = None
                current_body = []
            skip_sidebar = True
            continue

        match = HEADER_RE.match(clean_line)
        if match:
            skip_sidebar = False
            if current_ts is not None:
                messages.append((current_ts, "\n".join(current_body).strip()))
            if match.group(1):
                current_ts = pd.to_datetime(match.group(1), format="%d/%m/%Y %H:%M")
            elif match.group(2):
                hh, mm = map(int, match.group(2).split(":"))
                current_ts = (ref_ts - pd.Timedelta(days=1)) + pd.Timedelta(
                    hours=hh, minutes=mm
                )
            else:
                hh, mm = map(int, match.group(3).split(":"))
                current_ts = ref_ts + pd.Timedelta(hours=hh, minutes=mm)
            current_body = []
        elif not skip_sidebar and current_ts is not None:
            current_body.append(clean_line)

    if current_ts is not None:
        messages.append((current_ts, "\n".join(current_body).strip()))

    if not messages:
        return pd.DataFrame(columns=["timestamp", "text"])

    df = pd.DataFrame(messages, columns=["timestamp", "text"])
    df["norm_text"] = df["text"].str.replace(r"\s+", " ", regex=True).str.strip()
    df = (
        df.drop_duplicates(subset=["timestamp", "norm_text"])
        .sort_values("timestamp", kind="mergesort")
        .reset_index(drop=True)
    )
    if min_date is not None:
        df = df[df["timestamp"] >= pd.Timestamp(min_date)].reset_index(drop=True)
    return df[["timestamp", "norm_text"]].rename(columns={"norm_text": "text"})


def aggregate_daily_text_signals(messages_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate parsed Discord messages into daily operational and shock counts."""
    if messages_df.empty:
        return pd.DataFrame(
            columns=[
                "date",
                "commentary_count",
                "ban_shock_count",
                "store_pause_count",
                "panic_count",
            ]
        )

    df = messages_df.copy()
    text_series = df["text"].fillna("")
    df["is_commentary"] = (~text_series.str.contains(QUOTE_RE)).astype(int)
    df["ban_shock"] = text_series.str.contains(BAN_SHOCK_RE).astype(int)
    df["store_pause"] = text_series.str.contains(STORE_PAUSE_RE).astype(int)
    df["panic"] = text_series.str.contains(PANIC_RE).astype(int)
    df["date"] = pd.to_datetime(df["timestamp"]).dt.normalize()

    return (
        df.groupby("date", as_index=False)
        .agg(
            commentary_count=("is_commentary", "sum"),
            ban_shock_count=("ban_shock", "sum"),
            store_pause_count=("store_pause", "sum"),
            panic_count=("panic", "sum"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )


def add_causal_text_features(
    feature_df: pd.DataFrame, daily_text_df: pd.DataFrame
) -> pd.DataFrame:
    """Merge daily text counts and shift by 1 day to enforce strict causality."""
    out = feature_df.sort_values("date").reset_index(drop=True).copy()
    out = out.merge(daily_text_df, on="date", how="left")
    for col in ("commentary_count", "ban_shock_count", "store_pause_count", "panic_count"):
        out[col] = out[col].fillna(0.0)

    out["ban_shock_lag_1"] = (out["ban_shock_count"] > 0).astype(float).shift(1)
    out["ban_shock_roll_7"] = (
        out["ban_shock_count"].rolling(window=7, min_periods=1).sum().shift(1)
    )
    out["store_pause_lag_1"] = (out["store_pause_count"] > 0).astype(float).shift(1)
    out["panic_lag_1"] = (out["panic_count"] > 0).astype(float).shift(1)
    out["commentary_log_lag_1"] = np.log1p(out["commentary_count"].astype(float)).shift(1)
    return out