from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

INGESTION_COLUMNS = [
    "timestamp",
    "buy_bgl",
    "sell_bgl",
    "spread",
    "source_type",
    "error_flag",
    "is_clean",
]

DEFAULT_MIN_PRICE_IDR = 5_000.0
DEFAULT_MAX_PRICE_IDR = 1_500_000.0
DEFAULT_MAX_SPREAD_PCT = 0.50

_ISO_TS_RE = re.compile(
    r"(?P<y>\d{4})-(?P<m>\d{1,2})-(?P<d>\d{1,2})[T\s]+(?P<H>\d{1,2}):(?P<M>\d{2})(?::(?P<S>\d{2}))?"
)
_SLASH_TS_RE = re.compile(
    r"(?P<p1>\d{1,2})/(?P<p2>\d{1,2})/(?P<y>\d{2,4})[\s,]+(?P<H>\d{1,2})[:.](?P<M>\d{2})"
    r"(?:\s*(?P<ampm>[AaPp][Mm]))?"
)
_REL_TS_RE = re.compile(
    r"(?:—|--|-)\s*(?:(?P<day_word>today|yesterday|hari ini|kemarin)\s*(?:at|pukul)?\s*)?"
    r"(?P<H>\d{1,2}):(?P<M>\d{2})(?:\s*(?P<ampm>[AaPp][Mm]))?\s*$",
    re.I,
)
_PRICE_TOKEN_RE = re.compile(
    r"(?:rp\.?\s*)?(?P<num>\d+(?:[.,]\d+)?(?:\.\d{3})*)(?P<suffix>\s*[kK]\b)?"
)
_PAUSED_RE = re.compile(r"\b(?:close|closed|off|stop|pause|paused|kosong|habis|tutup)\b", re.I)
_BGL_TAG_RE = re.compile(
    r":?bgl:?\s*[:=\-]?\s*(?P<rest>.*?)(?=\b(?:sell|jual|buy|beli)\b|[|/\n]|$)",
    re.I,
)
_BGL_BUY_RE = re.compile(
    r"\b(?:buy|beli|b)\b(?:\s*:?bgl:?)?\s*[:=\-]?\s*(?P<rest>.*?)(?=\b(?:sell|jual|s)\b|[|/\n]|$)",
    re.I,
)
_BGL_SELL_RE = re.compile(
    r"\b(?:sell|jual|s)\b(?:\s*:?bgl:?)?\s*[:=\-]?\s*(?P<rest>.*?)(?=\b(?:buy|beli|b)\b|[|/\n]|$)",
    re.I,
)
_DL_ONLY_RE = re.compile(r"(?:\b|:)(?:dl|dls|wl|wls)(?:\b|:)", re.I)
_WEB_NOTICE_RE = re.compile(r"pindah\s+(?:ke\s+)?web", re.I)


@dataclass(frozen=True)
class IngestionSummary:
    """Audit summary returned after merging new quotes into the raw dataset."""

    parsed_rows: int
    existing_rows: int
    added_rows: int
    duplicate_rows: int
    clean_added_rows: int
    flagged_added_rows: int
    total_rows_after: int
    target_path: str
    dry_run: bool


def parse_idr_price(text: str) -> float | None:
    """Parse an Indonesian Rupiah price token into a float, or None if paused/absent.

    Supports formats such as `125.000`, `125,000`, `125000`, `125k`, `125.5k`,
    `125,5k`, and `Rp 125.000`. Returns None for paused markers (`CLOSE`, `OFF`).
    """
    cleaned = text.strip()
    if not cleaned or _PAUSED_RE.search(cleaned):
        return None

    match = _PRICE_TOKEN_RE.search(cleaned)
    if not match:
        return None

    num_str = match.group("num")
    has_k = match.group("suffix") is not None

    if has_k:
        normalized = num_str.replace(",", ".")
        return float(normalized) * 1_000.0

    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", num_str):
        return float(num_str.replace(".", ""))
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+", num_str):
        return float(num_str.replace(",", ""))

    return float(num_str.replace(",", "."))


def _apply_ampm(hour: int, ampm: str | None) -> int:
    """Convert 12-hour clock hour to 24-hour clock when AM/PM suffix is present."""
    if not ampm:
        return hour
    upper = ampm.upper()
    if upper == "PM" and hour != 12:
        return hour + 12
    if upper == "AM" and hour == 12:
        return 0
    return hour


def parse_timestamp_from_line(
    line: str,
    date_order: Literal["mdy", "dmy"] = "dmy",
    reference_date: str | date | pd.Timestamp | None = None,
) -> pd.Timestamp | None:
    """Extract a timestamp from a Discord log header line, or return None.

    Supports ISO timestamps (`YYYY-MM-DD HH:MM`), slash dates (`DD/MM/YYYY HH:MM`
    or `MM/DD/YYYY HH:MM AM/PM`), and relative Discord UI headers (`— 10:54`,
    `— Today at 10:54`, `— Yesterday at 21:00`) resolved against `reference_date`.
    """
    iso_match = _ISO_TS_RE.search(line)
    if iso_match:
        sec = int(iso_match.group("S") or 0)
        return pd.Timestamp(
            year=int(iso_match.group("y")),
            month=int(iso_match.group("m")),
            day=int(iso_match.group("d")),
            hour=int(iso_match.group("H")),
            minute=int(iso_match.group("M")),
            second=sec,
        )

    slash_match = _SLASH_TS_RE.search(line)
    if slash_match:
        p1 = int(slash_match.group("p1"))
        p2 = int(slash_match.group("p2"))
        year = int(slash_match.group("y"))
        if year < 100:
            year += 2000
        hour = _apply_ampm(int(slash_match.group("H")), slash_match.group("ampm"))
        minute = int(slash_match.group("M"))
        month, day = (p1, p2) if date_order == "mdy" else (p2, p1)
        return pd.Timestamp(year=year, month=month, day=day, hour=hour, minute=minute)

    rel_match = _REL_TS_RE.search(line)
    if rel_match:
        ref = (
            pd.Timestamp(datetime.now().date())
            if reference_date is None
            else pd.Timestamp(reference_date).normalize()
        )
        day_word = (rel_match.group("day_word") or "").lower()
        if day_word in {"yesterday", "kemarin"}:
            ref = ref - pd.Timedelta(days=1)
        hour = _apply_ampm(int(rel_match.group("H")), rel_match.group("ampm"))
        minute = int(rel_match.group("M"))
        return ref + pd.Timedelta(hours=hour, minutes=minute)

    return None


def build_validated_quote_record(
    timestamp: str | datetime | pd.Timestamp,
    buy_bgl: float | None,
    sell_bgl: float | None,
    source_type: str = "discord",
    min_price_idr: float = DEFAULT_MIN_PRICE_IDR,
    max_price_idr: float = DEFAULT_MAX_PRICE_IDR,
    max_spread_pct: float = DEFAULT_MAX_SPREAD_PCT,
) -> dict[str, object]:
    """Validate a single BGL quote and compute spread, error_flag, and is_clean."""
    ts = pd.Timestamp(timestamp)
    if pd.isna(ts):
        raise ValueError("Quote timestamp must be valid.")

    buy_val = None if (buy_bgl is None or pd.isna(buy_bgl)) else float(buy_bgl)
    sell_val = None if (sell_bgl is None or pd.isna(sell_bgl)) else float(sell_bgl)

    if buy_val is None and sell_val is None:
        raise ValueError("At least one of buy_bgl or sell_bgl must be provided.")

    flags: list[str] = []
    for val in (buy_val, sell_val):
        if val is not None and not (min_price_idr <= val <= max_price_idr):
            if "out_of_range" not in flags:
                flags.append("out_of_range")

    spread_val: float = np.nan
    if buy_val is not None and sell_val is not None:
        spread_val = sell_val - buy_val
        if spread_val <= 0.0:
            flags.append("non_positive_spread")
        else:
            mid = 0.5 * (buy_val + sell_val)
            if mid > 0.0 and (spread_val / mid) > max_spread_pct:
                flags.append("extreme_spread")

    error_flag: object = "; ".join(flags) if flags else np.nan
    is_clean = 1 if not flags else 0

    return {
        "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
        "buy_bgl": buy_val if buy_val is not None else np.nan,
        "sell_bgl": sell_val if sell_val is not None else np.nan,
        "spread": spread_val,
        "source_type": source_type,
        "error_flag": error_flag,
        "is_clean": is_clean,
    }


def _extract_bgl_price_from_side(rest: str) -> float | None:
    """Extract BGL price from a BUY/SELL segment, skipping inline `:DL:` prefixes."""
    bgl_match = _BGL_TAG_RE.search(rest)
    if bgl_match:
        return parse_idr_price(bgl_match.group("rest"))
    return parse_idr_price(rest)


def _extract_quote_from_block(
    timestamp: pd.Timestamp,
    lines: list[str],
    source_type: str = "discord",
) -> dict[str, object] | None:
    """Extract a validated BGL quote from lines belonging to one message block."""
    block_text = "\n".join(lines)
    if _WEB_NOTICE_RE.search(block_text):
        return None

    buy_val: float | None = None
    sell_val: float | None = None
    in_bgl_section = any("bgl" in line.lower() for line in lines)

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        low = line.lower()

        if _DL_ONLY_RE.search(low) and "bgl" not in low:
            continue

        has_bgl_on_line = "bgl" in low
        if not (has_bgl_on_line or in_bgl_section):
            continue

        buy_match = _BGL_BUY_RE.search(line)
        if buy_match:
            parsed_buy = _extract_bgl_price_from_side(buy_match.group("rest"))
            if parsed_buy is not None:
                buy_val = parsed_buy

        sell_match = _BGL_SELL_RE.search(line)
        if sell_match:
            parsed_sell = _extract_bgl_price_from_side(sell_match.group("rest"))
            if parsed_sell is not None:
                sell_val = parsed_sell

    if buy_val is None and sell_val is None:
        return None

    return build_validated_quote_record(
        timestamp=timestamp,
        buy_bgl=buy_val,
        sell_bgl=sell_val,
        source_type=source_type,
    )


def parse_discord_log_text(
    text: str,
    date_order: Literal["mdy", "dmy"] = "dmy",
    source_type: str = "discord",
    reference_date: str | date | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Parse raw Discord log text into validated BGL quote rows.

    Handles both single-currency lines (`Buy BGL : 125.000`) and combined
    inline DL/BGL lines (`:ARROW: BUY :DL: 1.200 & :BGL: 120.000`), skips
    web-transfer notices, and resolves relative UI headers (`— 10:54`).
    """
    current_ts: pd.Timestamp | None = None
    current_lines: list[str] = []
    records: list[dict[str, object]] = []

    def _flush() -> None:
        if current_ts is None or not current_lines:
            return
        record = _extract_quote_from_block(
            timestamp=current_ts,
            lines=current_lines,
            source_type=source_type,
        )
        if record is not None:
            records.append(record)

    for raw_line in text.splitlines():
        line = raw_line.strip()
        ts = parse_timestamp_from_line(
            line,
            date_order=date_order,
            reference_date=reference_date,
        )
        if ts is not None:
            _flush()
            current_ts = ts
            current_lines = [line]
        elif current_ts is not None:
            current_lines.append(line)

    _flush()

    if not records:
        return pd.DataFrame(columns=INGESTION_COLUMNS)
    return pd.DataFrame(records, columns=INGESTION_COLUMNS)


def _canonical_dedup_key(df: pd.DataFrame) -> pd.Series:
    """Build a NaN-safe deduplication key on (timestamp, buy_bgl, sell_bgl)."""
    ts_str = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    buy_key = df["buy_bgl"].map(lambda x: "NA" if pd.isna(x) else f"{float(x):.2f}")
    sell_key = df["sell_bgl"].map(lambda x: "NA" if pd.isna(x) else f"{float(x):.2f}")
    return ts_str + "|" + buy_key + "|" + sell_key


def append_quotes_idempotently(
    new_quotes: pd.DataFrame,
    target_path: Path | str,
    dry_run: bool = False,
) -> tuple[pd.DataFrame, IngestionSummary]:
    """Merge new quotes into the target CSV with strict deduplication and sorting.

    Deduplication uses `(timestamp, buy_bgl, sell_bgl)` so legitimate same-minute
    price revisions are preserved while re-ingesting overlapping logs is a no-op.
    """
    path = Path(target_path)
    if path.exists():
        existing_df = pd.read_csv(path)
    else:
        existing_df = pd.DataFrame(columns=INGESTION_COLUMNS)

    existing_cols = (
        list(existing_df.columns) if len(existing_df.columns) > 0 else INGESTION_COLUMNS
    )
    for col in INGESTION_COLUMNS:
        if col not in existing_df.columns:
            existing_df[col] = np.nan

    if new_quotes.empty:
        summary = IngestionSummary(
            parsed_rows=0,
            existing_rows=len(existing_df),
            added_rows=0,
            duplicate_rows=0,
            clean_added_rows=0,
            flagged_added_rows=0,
            total_rows_after=len(existing_df),
            target_path=str(path),
            dry_run=dry_run,
        )
        return pd.DataFrame(columns=INGESTION_COLUMNS), summary

    incoming = new_quotes.copy()
    incoming["_dedup_key"] = _canonical_dedup_key(incoming)
    incoming = incoming.drop_duplicates(subset=["_dedup_key"], keep="last")

    existing_keys = set(_canonical_dedup_key(existing_df)) if not existing_df.empty else set()
    is_new_mask = ~incoming["_dedup_key"].isin(existing_keys)
    to_add = incoming.loc[is_new_mask, INGESTION_COLUMNS].reset_index(drop=True)

    duplicate_rows = len(new_quotes) - len(to_add)
    clean_added = int((to_add["is_clean"] == 1).sum())
    flagged_added = int((to_add["is_clean"] == 0).sum())

    if not dry_run and not to_add.empty:
        if existing_df.empty:
            combined = to_add.copy()
        else:
            combined = pd.concat([existing_df[INGESTION_COLUMNS], to_add], ignore_index=True)

        combined["_sort_ts"] = pd.to_datetime(combined["timestamp"])
        combined = (
            combined.sort_values("_sort_ts", kind="mergesort")
            .drop(columns=["_sort_ts"])
            .reset_index(drop=True)
        )
        combined["is_clean"] = combined["is_clean"].astype(int)

        out_cols = [c for c in existing_cols if c in combined.columns]
        for c in INGESTION_COLUMNS:
            if c not in out_cols:
                out_cols.append(c)

        path.parent.mkdir(parents=True, exist_ok=True)
        combined[out_cols].to_csv(path, index=False)

    summary = IngestionSummary(
        parsed_rows=len(new_quotes),
        existing_rows=len(existing_df),
        added_rows=len(to_add),
        duplicate_rows=duplicate_rows,
        clean_added_rows=clean_added,
        flagged_added_rows=flagged_added,
        total_rows_after=len(existing_df) + len(to_add),
        target_path=str(path),
        dry_run=dry_run,
    )
    return to_add, summary