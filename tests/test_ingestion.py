from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.ingest import run_ingest
from src.data.ingestion import (
    INGESTION_COLUMNS,
    append_quotes_idempotently,
    build_validated_quote_record,
    parse_discord_log_text,
    parse_idr_price,
)


def test_parse_idr_price_formats_and_paused_markers() -> None:
    """Verify Rupiah price parsing across thousand separators, k-suffixes, and pauses."""
    assert parse_idr_price("Rp 125.000") == pytest.approx(125_000.0)
    assert parse_idr_price("135,000") == pytest.approx(135_000.0)
    assert parse_idr_price("128.5k") == pytest.approx(128_500.0)
    assert parse_idr_price("130,5K") == pytest.approx(130_500.0)
    assert parse_idr_price("140000") == pytest.approx(140_000.0)
    assert parse_idr_price("CLOSE") is None
    assert parse_idr_price("OFF / Kosong") is None


def test_build_validated_quote_record_flags_dirty_rows() -> None:
    """Verify inverted spreads and DL-scale out-of-range prices are flagged unclean."""
    clean = build_validated_quote_record("2026-12-24 10:00:00", 125_000.0, 135_000.0)
    assert clean["is_clean"] == 1
    assert pd.isna(clean["error_flag"])
    assert clean["spread"] == pytest.approx(10_000.0)

    inverted = build_validated_quote_record("2026-12-24 10:05:00", 140_000.0, 135_000.0)
    assert inverted["is_clean"] == 0
    assert "non_positive_spread" in str(inverted["error_flag"])

    dl_typo = build_validated_quote_record("2026-12-24 10:10:00", 1_250.0, 135_000.0)
    assert dl_typo["is_clean"] == 0
    assert "out_of_range" in str(dl_typo["error_flag"])

    one_sided = build_validated_quote_record("2026-12-24 10:15:00", None, 135_000.0)
    assert one_sided["is_clean"] == 1
    assert pd.isna(one_sided["buy_bgl"])
    assert pd.isna(one_sided["spread"])


def test_parse_discord_log_text_handles_formats_and_ignores_dl_lines() -> None:
    """Verify Discord log parser extracts multi-line, single-line, and one-sided quotes."""
    sample_log = """
    [12/24/2026 9:15 AM] PiterPStore
    Update Rate!
    Buy DL : 1.250
    Sell DL : 1.350
    Buy BGL : Rp 125.000
    Sell BGL : Rp 135.000

    [12/24/2026 1:00 PM] PiterPStore
    Buy BGL : 128k | Sell BGL : 138k

    [12/24/2026 7:30 PM] PiterPStore
    Buy BGL : CLOSE | Sell BGL : 140k

    [2026-12-25 11:00:00] PiterPStore
    Just an announcement with no prices today.
    """
    parsed = parse_discord_log_text(sample_log, date_order="mdy")
    assert len(parsed) == 3
    assert list(parsed["timestamp"]) == [
        "2026-12-24 09:15:00",
        "2026-12-24 13:00:00",
        "2026-12-24 19:30:00",
    ]
    assert parsed.loc[0, "buy_bgl"] == pytest.approx(125_000.0)
    assert parsed.loc[1, "buy_bgl"] == pytest.approx(128_000.0)
    assert parsed.loc[1, "sell_bgl"] == pytest.approx(138_000.0)
    assert pd.isna(parsed.loc[2, "buy_bgl"])
    assert parsed.loc[2, "sell_bgl"] == pytest.approx(140_000.0)
    assert list(parsed["is_clean"]) == [1, 1, 1]


def test_append_quotes_idempotent_and_preserves_same_minute_revisions(
    tmp_path: Path,
) -> None:
    """Verify re-ingesting identical quotes is a no-op while same-minute edits remain."""
    csv_path = tmp_path / "bgl_prices_clean.csv"
    base_row = build_validated_quote_record("2026-12-24 09:15:00", 125_000.0, 135_000.0)
    pd.DataFrame([base_row], columns=INGESTION_COLUMNS).to_csv(csv_path, index=False)

    incoming = pd.DataFrame(
        [
            build_validated_quote_record("2026-12-24 09:15:00", 125_000.0, 135_000.0),
            build_validated_quote_record("2026-12-24 09:15:00", 125_000.0, 138_000.0),
            build_validated_quote_record("2026-12-25 08:00:00", np.nan, 140_000.0),
        ],
        columns=INGESTION_COLUMNS,
    )

    _, dry_summary = append_quotes_idempotently(incoming, csv_path, dry_run=True)
    assert dry_summary.added_rows == 2
    assert dry_summary.duplicate_rows == 1
    assert len(pd.read_csv(csv_path)) == 1

    _, apply_summary = append_quotes_idempotently(incoming, csv_path, dry_run=False)
    assert apply_summary.added_rows == 2
    assert apply_summary.total_rows_after == 3

    _, repeat_summary = append_quotes_idempotently(incoming, csv_path, dry_run=False)
    assert repeat_summary.added_rows == 0
    assert repeat_summary.duplicate_rows == 3
    assert len(pd.read_csv(csv_path)) == 3


def test_run_ingest_cli_manual_and_dmy_log(tmp_path: Path) -> None:
    """Verify end-to-end run_ingest works for manual quotes and DMY Discord logs."""
    csv_path = tmp_path / "bgl_prices_clean.csv"
    log_path = tmp_path / "snippet.txt"
    log_path.write_text(
        "PiterPStore 25/12/2026 14:20\nBuy BGL: 128.000\nSell BGL: 138.000\n",
        encoding="utf-8",
    )

    _, added_log = run_ingest(
        target_path=csv_path,
        from_log=log_path,
        date_order="dmy",
        dry_run=False,
    )
    assert added_log == 1

    _, added_manual = run_ingest(
        target_path=csv_path,
        buy_bgl=130_000.0,
        sell_bgl=140_000.0,
        timestamp="2026-12-25 18:00:00",
        dry_run=False,
    )
    assert added_manual == 1

    saved = pd.read_csv(csv_path)
    assert len(saved) == 2
    assert list(saved["timestamp"]) == ["2026-12-25 14:20:00", "2026-12-25 18:00:00"]
    assert list(saved["source_type"]) == ["discord", "cli_manual"]

def test_parse_piterpstore_combined_dl_bgl_web_notice_and_relative_time() -> None:
    """Verify real PiterPStore inline DL/BGL format, web-notice skip, and relative time."""
    real_snippet = """
    piterpstore.com autostore [PP], Role icon, Owner — 10:54
    :ARROW: BUY  :DL: 1.200 & :BGL:  120.000
    :ARROW:  SELL :DL: 1.260 & :BGL: 126.000

    piterpstore.com autostore [PP], Role icon, Owner — 18/12/2026 19:18
    Transaksi pindah WEB sampai besok pagi
    RATE BUY 1.280
    RATE SELL 1.230

    piterpstore.com autostore [PP], Role icon, Owner — 10/12/2026 17:42
    BUY :BGL: 117.000 YOK
    """
    parsed = parse_discord_log_text(
        real_snippet,
        date_order="dmy",
        reference_date="2026-12-25",
    )
    assert len(parsed) == 2
    assert list(parsed["timestamp"]) == ["2026-12-25 10:54:00", "2026-12-10 17:42:00"]
    assert parsed.loc[0, "buy_bgl"] == pytest.approx(120_000.0)
    assert parsed.loc[0, "sell_bgl"] == pytest.approx(126_000.0)
    assert parsed.loc[1, "buy_bgl"] == pytest.approx(117_000.0)
    assert pd.isna(parsed.loc[1, "sell_bgl"])
    assert list(parsed["is_clean"]) == [1, 1]