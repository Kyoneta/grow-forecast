import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Literal

import pandas as pd
import yaml

from src.data.ingestion import (
    INGESTION_COLUMNS,
    append_quotes_idempotently,
    build_validated_quote_record,
    parse_discord_log_text,
)

DEFAULT_PARAMS_PATH = Path("params.yaml")


def resolve_target_path(params_path: Path, explicit_target: Path | None) -> Path:
    """Resolve the raw CSV destination from CLI override or params.yaml."""
    if explicit_target is not None:
        return explicit_target
    with params_path.open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    return Path(params["data"]["raw_path"])


def run_ingest(
    target_path: Path,
    from_log: Path | None = None,
    buy_bgl: float | None = None,
    sell_bgl: float | None = None,
    timestamp: str | None = None,
    date_order: Literal["mdy", "dmy"] = "dmy",
    reference_date: str | None = None,
    source_type: str | None = None,
    dry_run: bool = False,
) -> tuple[pd.DataFrame, int]:
    """Ingest quotes from either a Discord log file or manual CLI arguments."""
    if from_log is not None and (buy_bgl is not None or sell_bgl is not None):
        raise ValueError("Provide either --from-log OR --buy/--sell, not both.")

    if from_log is not None:
        if not from_log.exists():
            raise FileNotFoundError(f"Log file not found: {from_log}")
        text = from_log.read_text(encoding="utf-8")
        src = source_type or "discord"
        new_quotes = parse_discord_log_text(
            text,
            date_order=date_order,
            source_type=src,
            reference_date=reference_date,
        )
    elif buy_bgl is not None or sell_bgl is not None:
        ts_val = (
            timestamp
            if timestamp is not None
            else datetime.now().replace(second=0, microsecond=0).strftime("%Y-%m-%d %H:%M:%S")
        )
        src = source_type or "cli_manual"
        record = build_validated_quote_record(
            timestamp=ts_val,
            buy_bgl=buy_bgl,
            sell_bgl=sell_bgl,
            source_type=src,
        )
        new_quotes = pd.DataFrame([record], columns=INGESTION_COLUMNS)
    else:
        raise ValueError("Specify --from-log <file> or at least one of --buy / --sell.")

    added_df, summary = append_quotes_idempotently(
        new_quotes=new_quotes,
        target_path=target_path,
        dry_run=dry_run,
    )

    mode_label = "DRY RUN" if summary.dry_run else "APPLIED"
    print(f"=== Incremental BGL Quote Ingestion ({mode_label}) ===")
    print(
        f"Target: {summary.target_path} | Parsed: {summary.parsed_rows} | "
        f"New: {summary.added_rows} (Clean: {summary.clean_added_rows}, "
        f"Flagged: {summary.flagged_added_rows}) | "
        f"Duplicates skipped: {summary.duplicate_rows} | "
        f"Total rows: {summary.total_rows_after}"
    )

    if not added_df.empty:
        print("\nRows to append:" if dry_run else "\nAppended rows:")
        print(added_df.to_string(index=False))

    return added_df, summary.added_rows


def main() -> None:
    """CLI entrypoint for incremental log or manual BGL quote ingestion."""
    parser = argparse.ArgumentParser(
        description="Parse, validate, deduplicate, and append new BGL market quotes."
    )
    parser.add_argument(
        "--params",
        type=Path,
        default=DEFAULT_PARAMS_PATH,
        help="Path to pipeline parameters YAML file.",
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=None,
        help="Optional override for target raw CSV path (defaults to params.yaml data.raw_path).",
    )
    parser.add_argument(
        "--from-log",
        type=Path,
        default=None,
        help="Path to a plain-text Discord log export or pasted snippet.",
    )
    parser.add_argument(
        "--date-order",
        choices=("mdy", "dmy"),
        default="dmy",
        help="Slash-date interpretation for Discord logs: 'dmy' (default ID/EU) or 'mdy' (US).",
    )
    parser.add_argument(
        "--reference-date",
        type=str,
        default=None,
        help="Reference date (YYYY-MM-DD) for time-only Discord headers such as '— 10:54'.",
    )
    parser.add_argument("--buy", type=float, default=None, help="Manual buy BGL price in IDR.")
    parser.add_argument("--sell", type=float, default=None, help="Manual sell BGL price in IDR.")
    parser.add_argument(
        "--timestamp",
        type=str,
        default=None,
        help="Manual quote timestamp (YYYY-MM-DD HH:MM:SS). Defaults to current local time.",
    )
    parser.add_argument(
        "--source-type",
        type=str,
        default=None,
        help="Optional source_type label (defaults to 'discord' for logs or 'cli_manual').",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview parsed, validated, and deduplicated rows without modifying the CSV.",
    )
    parser.add_argument(
        "--repro",
        action="store_true",
        help="Run 'dvc repro' automatically after appending new quotes (ignored with --dry-run).",
    )
    args = parser.parse_args()

    try:
        target_path = resolve_target_path(args.params, args.target)
        _, added_count = run_ingest(
            target_path=target_path,
            from_log=args.from_log,
            buy_bgl=args.buy,
            sell_bgl=args.sell,
            timestamp=args.timestamp,
            date_order=args.date_order,
            reference_date=args.reference_date,
            source_type=args.source_type,
            dry_run=args.dry_run,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

    if args.repro and not args.dry_run:
        if added_count == 0:
            print("\nNo new quotes added; skipping 'dvc repro'.")
            return
        print("\nTriggering 'dvc repro' to refresh features, backtest, and live forecast...")
        result = subprocess.run(["dvc", "repro"], check=False)
        if result.returncode != 0:
            sys.exit(result.returncode)


if __name__ == "__main__":
    main()