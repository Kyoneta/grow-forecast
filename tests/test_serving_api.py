from pathlib import Path

from fastapi.testclient import TestClient

from src.serving.app import create_app


def _build_test_client(tmp_path: Path, admin_token: str = "secret-test-token") -> TestClient:
    """Create an isolated TestClient backed by a temporary SQLite DB and sample CSV."""
    db_url = f"sqlite:///{(tmp_path / 'test_bgl.db').as_posix()}"
    application = create_app(
        database_url=db_url,
        admin_token=admin_token,
        params_path=Path("params.sample.yaml"),
        sample_csv_path=Path("data/sample/bgl_prices_sample.csv"),
    )
    return TestClient(application)


def test_health_dashboard_and_forecast_endpoints(tmp_path: Path) -> None:
    """Verify startup auto-seeding and read endpoints return valid forecast structures."""
    with _build_test_client(tmp_path) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        h_data = health.json()
        assert h_data["status"] == "ok"
        assert h_data["db_backend"] == "sqlite"
        assert h_data["data_mode"] == "demo_sample"
        assert h_data["raw_quotes"] > 1000
        assert h_data["admin_ingest_enabled"] is True

        dash = client.get("/api/dashboard")
        assert dash.status_code == 200
        d_data = dash.json()
        assert len(d_data["forecasts"]) == 3
        assert len(d_data["history"]) > 300
        assert len(d_data["recent_quotes"]) > 0
        assert d_data["ticker"]["mid_price_idr"] > 0

        fc = client.get("/api/forecast")
        assert fc.status_code == 200
        assert len(fc.json()["forecasts"]) == 3


def test_admin_ingest_auth_dry_run_apply_and_idempotency(tmp_path: Path) -> None:
    """Verify admin token enforcement, dry-run preview, persistence, and deduplication."""
    headers = {"X-Admin-Token": "secret-test-token"}
    sample_discord = (
        "piterpstore.com autostore [PP], Role icon, Owner — 26/07/2026 14:30\n"
        ":ARROW: BUY  :DL: 2.550 & :BGL:  255.000\n"
        ":ARROW:  SELL :DL: 2.700 & :BGL: 270.000\n"
    )

    with _build_test_client(tmp_path) as client:
        before_count = client.get("/api/health").json()["raw_quotes"]

        unauth = client.post(
            "/api/ingest",
            json={"mode": "manual", "buy_bgl": 255000, "sell_bgl": 270000},
        )
        assert unauth.status_code == 401

        wrong = client.post(
            "/api/ingest",
            headers={"X-Admin-Token": "wrong-token"},
            json={"mode": "manual", "buy_bgl": 255000, "sell_bgl": 270000},
        )
        assert wrong.status_code == 401

        dry = client.post(
            "/api/ingest",
            headers=headers,
            json={
                "mode": "log",
                "log_text": sample_discord,
                "date_order": "dmy",
                "dry_run": True,
            },
        )
        assert dry.status_code == 200
        dry_body = dry.json()
        assert dry_body["dry_run"] is True
        assert dry_body["added_rows"] == 1
        assert dry_body["forecast_refreshed"] is False
        assert client.get("/api/health").json()["raw_quotes"] == before_count

        applied = client.post(
            "/api/ingest",
            headers=headers,
            json={
                "mode": "log",
                "log_text": sample_discord,
                "date_order": "dmy",
                "dry_run": False,
            },
        )
        assert applied.status_code == 200
        app_body = applied.json()
        assert app_body["added_rows"] == 1
        assert app_body["forecast_refreshed"] is True
        assert app_body["total_rows_after"] == before_count + 1

        repeat = client.post(
            "/api/ingest",
            headers=headers,
            json={
                "mode": "log",
                "log_text": sample_discord,
                "date_order": "dmy",
                "dry_run": False,
            },
        )
        assert repeat.status_code == 200
        rep_body = repeat.json()
        assert rep_body["added_rows"] == 0
        assert rep_body["duplicate_rows"] == 1
        assert rep_body["forecast_refreshed"] is False

def test_dashboard_html_served_at_root(tmp_path: Path) -> None:
    """Verify the interactive tracker frontend HTML is served at the root route."""
    with _build_test_client(tmp_path) as client:
        res = client.get("/")
        assert res.status_code == 200
        assert "text/html" in res.headers["content-type"]
        assert "Grow-Forecast" in res.text