from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import (
    Column,
    Engine,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    func,
    select,
)

from src.data.ingestion import INGESTION_COLUMNS

DEFAULT_SQLITE_URL = "sqlite:///data/grow_forecast.db"

metadata = MetaData()

bgl_quotes_table = Table(
    "bgl_quotes",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("dedup_key", String(96), nullable=False, unique=True, index=True),
    Column("timestamp", String(32), nullable=False, index=True),
    Column("buy_bgl", Float, nullable=True),
    Column("sell_bgl", Float, nullable=True),
    Column("spread", Float, nullable=True),
    Column("source_type", String(32), nullable=False, default="discord"),
    Column("error_flag", String(128), nullable=True),
    Column("is_clean", Integer, nullable=False, default=1),
)


@dataclass(frozen=True)
class DbWriteSummary:
    """Result summary returned after idempotent quote insertion into the database."""

    parsed_rows: int
    existing_rows: int
    added_rows: int
    duplicate_rows: int
    clean_added_rows: int
    flagged_added_rows: int
    total_rows_after: int
    dry_run: bool


def normalize_database_url(database_url: str | None) -> str:
    """Normalize SQLite or PostgreSQL URLs for SQLAlchemy 2.0 + psycopg v3."""
    raw = (database_url or "").strip()
    if not raw:
        return DEFAULT_SQLITE_URL
    if raw.startswith("postgres://"):
        return "postgresql+psycopg://" + raw[len("postgres://") :]
    if raw.startswith("postgresql://"):
        return "postgresql+psycopg://" + raw[len("postgresql://") :]
    return raw


def create_db_engine(database_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine and ensure local SQLite directories exist."""
    url = normalize_database_url(database_url)
    connect_args: dict[str, object] = {}
    if url.startswith("sqlite:///"):
        db_file = Path(url[len("sqlite:///") :])
        if str(db_file) != ":memory:":
            db_file.parent.mkdir(parents=True, exist_ok=True)
        connect_args = {"check_same_thread": False}
    return create_engine(url, future=True, pool_pre_ping=True, connect_args=connect_args)


def init_db(engine: Engine) -> None:
    """Create database tables if they do not yet exist."""
    metadata.create_all(engine)


def canonical_dedup_key(df: pd.DataFrame) -> pd.Series:
    """Build a NaN-safe deduplication key on (timestamp, buy_bgl, sell_bgl)."""
    ts_str = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    buy_key = df["buy_bgl"].map(lambda x: "NA" if pd.isna(x) else f"{float(x):.2f}")
    sell_key = df["sell_bgl"].map(lambda x: "NA" if pd.isna(x) else f"{float(x):.2f}")
    return ts_str + "|" + buy_key + "|" + sell_key


def count_quotes(engine: Engine) -> int:
    """Return the total number of stored raw quotes."""
    with engine.connect() as conn:
        result = conn.execute(select(func.count()).select_from(bgl_quotes_table)).scalar_one()
    return int(result)


def _none_if_nan(val: object) -> float | None:
    """Convert pandas/numpy missing values to None for SQL insertion."""
    if val is None or pd.isna(val):
        return None
    return float(val)


def _str_or_none(val: object) -> str | None:
    """Convert optional text fields to stripped string or None."""
    if val is None or pd.isna(val):
        return None
    text = str(val).strip()
    return text if text else None


def insert_quotes_idempotently(
    engine: Engine,
    quotes_df: pd.DataFrame,
    dry_run: bool = False,
) -> tuple[pd.DataFrame, DbWriteSummary]:
    """Insert validated quotes into the database while skipping existing dedup keys."""
    existing_count = count_quotes(engine)

    if quotes_df.empty:
        summary = DbWriteSummary(
            parsed_rows=0,
            existing_rows=existing_count,
            added_rows=0,
            duplicate_rows=0,
            clean_added_rows=0,
            flagged_added_rows=0,
            total_rows_after=existing_count,
            dry_run=dry_run,
        )
        return pd.DataFrame(columns=INGESTION_COLUMNS), summary

    incoming = quotes_df.copy()
    for col in INGESTION_COLUMNS:
        if col not in incoming.columns:
            incoming[col] = np.nan

    incoming["timestamp"] = pd.to_datetime(incoming["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    incoming["dedup_key"] = canonical_dedup_key(incoming)
    incoming = incoming.drop_duplicates(subset=["dedup_key"], keep="last").reset_index(drop=True)

    candidate_keys = incoming["dedup_key"].tolist()
    existing_keys: set[str] = set()
    chunk_size = 500
    with engine.connect() as conn:
        for i in range(0, len(candidate_keys), chunk_size):
            batch = candidate_keys[i : i + chunk_size]
            rows = conn.execute(
                select(bgl_quotes_table.c.dedup_key).where(
                    bgl_quotes_table.c.dedup_key.in_(batch)
                )
            ).scalars()
            existing_keys.update(rows)

    to_add = incoming.loc[~incoming["dedup_key"].isin(existing_keys)].reset_index(drop=True)
    added_count = len(to_add)
    duplicate_count = len(quotes_df) - added_count
    clean_added = int((to_add["is_clean"].astype(int) == 1).sum()) if added_count else 0
    flagged_added = added_count - clean_added

    if not dry_run and added_count > 0:
        records = [
            {
                "dedup_key": str(row["dedup_key"]),
                "timestamp": str(row["timestamp"]),
                "buy_bgl": _none_if_nan(row["buy_bgl"]),
                "sell_bgl": _none_if_nan(row["sell_bgl"]),
                "spread": _none_if_nan(row["spread"]),
                "source_type": _str_or_none(row["source_type"]) or "discord",
                "error_flag": _str_or_none(row["error_flag"]),
                "is_clean": int(row["is_clean"]),
            }
            for _, row in to_add.iterrows()
        ]
        with engine.begin() as conn:
            for i in range(0, len(records), 1000):
                conn.execute(bgl_quotes_table.insert(), records[i : i + 1000])

    total_after = existing_count if dry_run else existing_count + added_count
    summary = DbWriteSummary(
        parsed_rows=len(quotes_df),
        existing_rows=existing_count,
        added_rows=added_count,
        duplicate_rows=duplicate_count,
        clean_added_rows=clean_added,
        flagged_added_rows=flagged_added,
        total_rows_after=total_after,
        dry_run=dry_run,
    )
    return to_add[INGESTION_COLUMNS].copy(), summary


def seed_database_from_csv(engine: Engine, csv_path: Path | str) -> DbWriteSummary:
    """Seed the quotes table idempotently from a raw CSV file."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Seed CSV not found: {path}")
    df = pd.read_csv(path)
    _, summary = insert_quotes_idempotently(engine, df, dry_run=False)
    return summary


def load_quotes_dataframe(engine: Engine) -> pd.DataFrame:
    """Load all stored quotes ordered chronologically as a DataFrame."""
    stmt = select(
        bgl_quotes_table.c.timestamp,
        bgl_quotes_table.c.buy_bgl,
        bgl_quotes_table.c.sell_bgl,
        bgl_quotes_table.c.spread,
        bgl_quotes_table.c.source_type,
        bgl_quotes_table.c.error_flag,
        bgl_quotes_table.c.is_clean,
    ).order_by(bgl_quotes_table.c.timestamp.asc(), bgl_quotes_table.c.id.asc())

    with engine.connect() as conn:
        rows = conn.execute(stmt).mappings().all()

    if not rows:
        return pd.DataFrame(columns=INGESTION_COLUMNS)
    return pd.DataFrame(rows, columns=INGESTION_COLUMNS)