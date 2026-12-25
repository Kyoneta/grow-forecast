import argparse
import os
import sys
from pathlib import Path

import yaml

from src.serving.db import (
    create_db_engine,
    init_db,
    normalize_database_url,
    seed_database_from_csv,
)

DEFAULT_PARAMS_PATH = Path("params.yaml")


def main() -> None:
    """Seed a SQLite or PostgreSQL database idempotently from a raw BGL CSV."""
    parser = argparse.ArgumentParser(
        description="Seed grow-forecast database (SQLite or PostgreSQL) from raw CSV."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Path to raw CSV (defaults to data.raw_path in params.yaml).",
    )
    parser.add_argument(
        "--database-url",
        type=str,
        default=None,
        help="Target SQLAlchemy/PostgreSQL URL (defaults to DATABASE_URL env or local SQLite).",
    )
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS_PATH)
    args = parser.parse_args()

    csv_path = args.csv
    if csv_path is None:
        with args.params.open("r", encoding="utf-8") as f:
            params = yaml.safe_load(f)
        csv_path = Path(params["data"]["raw_path"])

    if not csv_path.exists():
        print(f"[ERROR] CSV file not found: {csv_path}", file=sys.stderr)
        sys.exit(1)

    db_url = normalize_database_url(args.database_url or os.getenv("DATABASE_URL"))
    backend = "postgresql" if db_url.startswith("postgresql") else "sqlite"

    engine = create_db_engine(db_url)
    init_db(engine)
    summary = seed_database_from_csv(engine, csv_path)
    engine.dispose()

    print(f"=== Database Seed Complete ({backend}) ===")
    print(
        f"Source: {csv_path} | Parsed: {summary.parsed_rows} | "
        f"Added: {summary.added_rows} | Duplicates skipped: {summary.duplicate_rows} | "
        f"Total rows in DB: {summary.total_rows_after}"
    )


if __name__ == "__main__":
    main()