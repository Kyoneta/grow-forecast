from __future__ import annotations

import os
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from src.data.ingestion import (
    INGESTION_COLUMNS,
    build_validated_quote_record,
    parse_discord_log_text,
)
from src.serving.db import (
    create_db_engine,
    insert_quotes_idempotently,
    normalize_database_url,
)
from src.serving.service import ForecastService

STATIC_INDEX_PATH = Path(__file__).parent / "static" / "index.html"


class IngestRequest(BaseModel):
    """Request body for admin quote ingestion (Discord log paste or manual quote)."""

    mode: Literal["log", "manual"]
    log_text: str | None = Field(default=None, description="Raw Discord log snippet.")
    date_order: Literal["dmy", "mdy"] = Field(default="dmy")
    reference_date: str | None = Field(default=None, description="YYYY-MM-DD for time-only posts.")
    buy_bgl: float | None = Field(default=None, gt=0)
    sell_bgl: float | None = Field(default=None, gt=0)
    timestamp: str | None = Field(default=None, description="YYYY-MM-DD HH:MM:SS")
    source_type: str | None = Field(default=None)
    dry_run: bool = Field(default=False)


def _get_service(request: Request) -> ForecastService:
    """Retrieve initialized ForecastService from FastAPI application state."""
    return request.app.state.forecast_service


def _verify_admin_token(
    request: Request,
    x_admin_token: Annotated[str | None, Header(alias="X-Admin-Token")] = None,
) -> None:
    """Validate admin API token using constant-time comparison."""
    expected = request.app.state.admin_token
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Admin ingestion is disabled because ADMIN_TOKEN is not configured.",
        )
    if not x_admin_token or not secrets.compare_digest(x_admin_token, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-Admin-Token header.",
        )


ServiceDep = Annotated[ForecastService, Depends(_get_service)]


def _df_to_json_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Serialize a quotes DataFrame safely with JSON-friendly nulls."""
    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        records.append(
            {
                "timestamp": str(row["timestamp"]),
                "buy_bgl": None if pd.isna(row["buy_bgl"]) else round(float(row["buy_bgl"]), 2),
                "sell_bgl": None if pd.isna(row["sell_bgl"]) else round(float(row["sell_bgl"]), 2),
                "spread": None if pd.isna(row["spread"]) else round(float(row["spread"]), 2),
                "source_type": str(row["source_type"]),
                "error_flag": None if pd.isna(row["error_flag"]) else str(row["error_flag"]),
                "is_clean": int(row["is_clean"]),
            }
        )
    return records


def create_app(
    database_url: str | None = None,
    admin_token: str | None = None,
    params_path: Path = Path("params.yaml"),
    sample_csv_path: Path = Path("data/sample/bgl_prices_sample.csv"),
) -> FastAPI:
    """Application factory supporting local SQLite, cloud Postgres, and Pytest isolation."""
    resolved_url = normalize_database_url(database_url or os.getenv("DATABASE_URL"))
    resolved_token = admin_token if admin_token is not None else os.getenv("ADMIN_TOKEN", "")
    db_backend = "postgresql" if resolved_url.startswith("postgresql") else "sqlite"

    engine = create_db_engine(resolved_url)
    service = ForecastService(
        engine=engine,
        params_path=params_path,
        sample_csv_path=sample_csv_path,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        service.initialize()
        application.state.forecast_service = service
        application.state.admin_token = resolved_token
        application.state.db_backend = db_backend
        yield
        engine.dispose()

    application = FastAPI(
        title="Grow-Forecast BGL/IDR Tracker API",
        version="3.0.0",
        description="Causal multi-horizon BGL/IDR price forecasting and conformal band API.",
        lifespan=lifespan,
    )

    @application.get("/", include_in_schema=False)
    def serve_dashboard() -> Any:
        if STATIC_INDEX_PATH.exists():
            return FileResponse(STATIC_INDEX_PATH)
        return HTMLResponse(
            "<h1>Grow-Forecast API Running</h1>"
            "<p>Dashboard frontend not installed yet. Visit <a href='/docs'>/docs</a>.</p>"
        )

    @application.get("/api/health")
    def health_check(request: Request, svc: ServiceDep) -> dict[str, Any]:
        dash = svc.get_dashboard()
        return {
            "status": "ok",
            "db_backend": request.app.state.db_backend,
            "data_mode": dash["data_mode"],
            "active_model": dash["active_model"],
            "raw_quotes": dash["counts"]["raw_quotes"],
            "daily_observations": dash["counts"]["daily_observations"],
            "latest_observed_date": dash["freshness"]["latest_observed_date"],
            "is_stale": dash["freshness"]["is_stale"],
            "admin_ingest_enabled": bool(request.app.state.admin_token),
        }

    @application.get("/api/dashboard")
    def get_dashboard(svc: ServiceDep) -> dict[str, Any]:
        return svc.get_dashboard()

    @application.get("/api/forecast")
    def get_forecast(svc: ServiceDep) -> dict[str, Any]:
        dash = svc.get_dashboard()
        return {
            "generated_at_utc": dash["generated_at_utc"],
            "data_mode": dash["data_mode"],
            "active_model": dash["active_model"],
            "freshness": dash["freshness"],
            "ticker": dash["ticker"],
            "forecasts": dash["forecasts"],
        }

    @application.post("/api/ingest", dependencies=[Depends(_verify_admin_token)])
    def ingest_quotes(payload: IngestRequest, svc: ServiceDep) -> dict[str, Any]:
        if payload.mode == "log":
            if not payload.log_text or not payload.log_text.strip():
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="log_text is required when mode='log'.",
                )
            src = payload.source_type or "discord"
            new_quotes = parse_discord_log_text(
                payload.log_text,
                date_order=payload.date_order,
                source_type=src,
                reference_date=payload.reference_date,
            )
        else:
            if payload.buy_bgl is None and payload.sell_bgl is None:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="Provide at least one of buy_bgl or sell_bgl when mode='manual'.",
                )
            ts_val = (
                payload.timestamp
                if payload.timestamp
                else datetime.now().replace(second=0, microsecond=0).strftime("%Y-%m-%d %H:%M:%S")
            )
            try:
                record = build_validated_quote_record(
                    timestamp=ts_val,
                    buy_bgl=payload.buy_bgl,
                    sell_bgl=payload.sell_bgl,
                    source_type=payload.source_type or "web_manual",
                )
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=str(exc),
                ) from exc
            new_quotes = pd.DataFrame([record], columns=INGESTION_COLUMNS)

        added_df, summary = insert_quotes_idempotently(
            engine=svc.engine,
            quotes_df=new_quotes,
            dry_run=payload.dry_run,
        )

        refreshed = False
        if not payload.dry_run and summary.added_rows > 0:
            svc.refresh()
            refreshed = True

        return {
            "dry_run": summary.dry_run,
            "parsed_rows": summary.parsed_rows,
            "added_rows": summary.added_rows,
            "duplicate_rows": summary.duplicate_rows,
            "clean_added_rows": summary.clean_added_rows,
            "flagged_added_rows": summary.flagged_added_rows,
            "total_rows_after": summary.total_rows_after,
            "forecast_refreshed": refreshed,
            "preview_rows": _df_to_json_records(added_df),
        }

    @application.post("/api/refresh", dependencies=[Depends(_verify_admin_token)])
    def refresh_cache(svc: ServiceDep) -> dict[str, Any]:
        dash = svc.refresh()
        return {
            "status": "refreshed",
            "generated_at_utc": dash["generated_at_utc"],
            "raw_quotes": dash["counts"]["raw_quotes"],
            "latest_observed_date": dash["freshness"]["latest_observed_date"],
        }

    return application


app = create_app()