from __future__ import annotations

import json
import tempfile
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sqlalchemy import Engine

from src.data.loader import load_daily_market_data
from src.evaluation.conformal import rolling_conformal_intervals
from src.evaluation.walk_forward import run_walk_forward
from src.features.build_features import FEATURE_COLUMNS, TARGET_COLUMN, build_features
from src.models.forecasters import get_model_factory
from src.serving.db import (
    count_quotes,
    init_db,
    load_quotes_dataframe,
    seed_database_from_csv,
)

DEFAULT_PARAMS_PATH = Path("params.yaml")
DEFAULT_SAMPLE_PARAMS_PATH = Path("params.sample.yaml")
DEFAULT_SAMPLE_CSV_PATH = Path("data/sample/bgl_prices_sample.csv")
DEFAULT_METRICS_PATH = Path("reports/metrics.json")
DEFAULT_AUDIT_PATH = Path("reports/forward_audit.json")


def _load_optional_json(path: Path) -> dict[str, Any] | None:
    """Load a JSON report artifact if present on disk."""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _classify_regime(pred_log_return: float, neutral_band: float = 0.002) -> str:
    """Classify predicted return direction into INFLATION, DEFLATION, or NEUTRAL."""
    if pred_log_return > neutral_band:
        return "INFLATION"
    if pred_log_return < -neutral_band:
        return "DEFLATION"
    return "NEUTRAL"


def _prepare_horizon_training_frame(feature_df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Align causal features and multi-horizon targets for full-history model fitting."""
    df = feature_df.sort_values("date").reset_index(drop=True).copy()
    dates = pd.to_datetime(df["date"])
    price = df["price"].astype(float)
    df["prev_price"] = price.shift(1)
    df["origin_date"] = dates.shift(1)
    if horizon == 1:
        return df

    target_price = price.shift(-(horizon - 1))
    df[TARGET_COLUMN] = np.log(target_price / df["prev_price"])
    est_target = df["origin_date"] + pd.to_timedelta(horizon, unit="D")
    df["dom_sin"] = np.sin(2.0 * np.pi * (est_target.dt.day - 1) / est_target.dt.days_in_month)
    df["dom_cos"] = np.cos(2.0 * np.pi * (est_target.dt.day - 1) / est_target.dt.days_in_month)
    df["dow_sin"] = np.sin(2.0 * np.pi * est_target.dt.day_of_week / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * est_target.dt.day_of_week / 7.0)
    return df


def _compute_live_horizon_forecast(
    daily_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    model_factory: Any,
    horizon: int,
    min_train_size: int,
    refit_every: int,
    alpha: float,
    calib_window: int,
    vol_power: float,
    vol_floor: float,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compute calibrated live forecast and historical OOS conformal frame for one horizon."""
    oos_df = run_walk_forward(
        feature_df=feature_df,
        feature_columns=FEATURE_COLUMNS,
        model_factory=model_factory,
        min_train_size=min_train_size,
        refit_every=refit_every,
        horizon=horizon,
    )

    y_all = oos_df[TARGET_COLUMN].to_numpy(dtype=float)
    p_all = oos_df["pred_log_return"].to_numpy(dtype=float)
    vol_all = oos_df["rolling_vol_14"].to_numpy(dtype=float)
    prev_all = oos_df["prev_price"].to_numpy(dtype=float)

    lo_ret, hi_ret = rolling_conformal_intervals(
        y_true=y_all,
        y_pred=p_all,
        volatility=vol_all,
        alpha=alpha,
        calib_window=calib_window,
        vol_power=vol_power,
        vol_floor=vol_floor,
        horizon=horizon,
    )

    oos_out = oos_df.copy()
    oos_out["lower_price"] = prev_all * np.exp(lo_ret)
    oos_out["upper_price"] = prev_all * np.exp(hi_ret)

    horizon_frame = _prepare_horizon_training_frame(feature_df, horizon=horizon)
    usable_train = horizon_frame.dropna(subset=[*FEATURE_COLUMNS, TARGET_COLUMN])
    full_model = model_factory()
    full_model.fit(
        usable_train[FEATURE_COLUMNS].to_numpy(dtype=float),
        usable_train[TARGET_COLUMN].to_numpy(dtype=float),
    )

    last_row = daily_df.sort_values("date").iloc[-1]
    origin_ts = pd.Timestamp(last_row["date"])
    origin_price = float(last_row["price"])
    est_target_ts = origin_ts + pd.Timedelta(days=horizon)

    future_stub = pd.DataFrame(
        [
            {
                "date": est_target_ts,
                "price": np.nan,
                "spread_pct_mean": np.nan,
                "intraday_range": np.nan,
                "quote_count": 0,
                "buy_paused_ratio": 0.0,
            }
        ]
    )
    extended_daily = pd.concat([daily_df, future_stub], ignore_index=True)
    extended_features = build_features(extended_daily)
    live_row = extended_features.iloc[-1]

    x_live = live_row[FEATURE_COLUMNS].to_numpy(dtype=float).reshape(1, -1)
    pred_ret = float(full_model.predict(x_live)[0])
    live_vol = float(live_row["rolling_vol_14"])

    scale_all = (
        np.ones(len(y_all), dtype=float)
        if vol_power == 0.0
        else np.power(np.maximum(vol_all, vol_floor), vol_power)
    )
    nonconf = np.abs(y_all - p_all) / scale_all
    recent_scores = nonconf[-calib_window:]
    q_level = min(1.0, np.ceil((len(recent_scores) + 1) * (1.0 - alpha)) / len(recent_scores))
    q_hat = float(np.quantile(recent_scores, q_level, method="higher"))
    live_scale = 1.0 if vol_power == 0.0 else float(max(live_vol, vol_floor) ** vol_power)
    radius = q_hat * live_scale

    lower_ret = pred_ret - radius
    upper_ret = pred_ret + radius

    pred_price = origin_price * float(np.exp(pred_ret))
    lower_price = origin_price * float(np.exp(lower_ret))
    upper_price = origin_price * float(np.exp(upper_ret))
    expected_move_pct = (pred_price / origin_price - 1.0) * 100.0
    band_width_pct = (upper_price - lower_price) / origin_price * 100.0

    payload = {
        "horizon_obs_days": horizon,
        "origin_date": origin_ts.strftime("%Y-%m-%d"),
        "origin_price_idr": round(origin_price, 2),
        "estimated_target_date": est_target_ts.strftime("%Y-%m-%d"),
        "pred_log_return": round(pred_ret, 6),
        "pred_price_idr": round(pred_price, 2),
        "expected_move_pct": round(expected_move_pct, 2),
        "lower_price_idr": round(lower_price, 2),
        "upper_price_idr": round(upper_price, 2),
        "band_width_pct": round(band_width_pct, 2),
        "regime": _classify_regime(pred_ret),
    }
    return payload, oos_out


class ForecastService:
    """Thread-safe serving engine backed by SQLite/PostgreSQL and cached ML state."""

    def __init__(
        self,
        engine: Engine,
        params_path: Path = DEFAULT_PARAMS_PATH,
        sample_csv_path: Path = DEFAULT_SAMPLE_CSV_PATH,
        metrics_path: Path = DEFAULT_METRICS_PATH,
        audit_path: Path = DEFAULT_AUDIT_PATH,
    ) -> None:
        self.engine = engine
        self.params_path = params_path
        self.sample_csv_path = sample_csv_path
        self.metrics_path = metrics_path
        self.audit_path = audit_path
        self._lock = threading.RLock()
        self._cache: dict[str, Any] | None = None
        self.data_mode: str = "production"

    def initialize(self) -> dict[str, Any]:
        """Initialize schema, auto-seed if empty, and build the initial forecast cache."""
        init_db(self.engine)
        params = self._load_params()
        raw_csv = Path(params["data"]["raw_path"])

        if count_quotes(self.engine) == 0:
            if raw_csv.exists():
                seed_database_from_csv(self.engine, raw_csv)
            elif self.sample_csv_path.exists():
                seed_database_from_csv(self.engine, self.sample_csv_path)
            else:
                raise RuntimeError(
                    "Database is empty and neither raw CSV nor sample CSV was found."
                )

        raw_df = load_quotes_dataframe(self.engine)
        is_sample_source = "synthetic" in set(raw_df["source_type"].dropna().astype(str))
        is_sample_file = (
            raw_csv.exists()
            and self.sample_csv_path.exists()
            and raw_csv.resolve() == self.sample_csv_path.resolve()
        )
        self.data_mode = "demo_sample" if (is_sample_source or is_sample_file) else "production"
        return self.refresh()

    def _load_params(self) -> dict[str, Any]:
        """Load active pipeline parameters from YAML."""
        with self.params_path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def get_dashboard(self) -> dict[str, Any]:
        """Return cached dashboard payload, refreshing lazily if uninitialized."""
        with self._lock:
            if self._cache is None:
                return self.refresh()
            return self._cache

    def refresh(self) -> dict[str, Any]:
        """Recompute daily series, multi-horizon forecasts, and chart payloads from DB."""
        with self._lock:
            params = self._load_params()
            raw_df = load_quotes_dataframe(self.engine)
            if raw_df.empty:
                raise RuntimeError("No quotes available in database.")

            data_cfg = params["data"]
            model_cfg = params["model"]
            conf_cfg = params["conformal"]
            fresh_cfg = params.get("freshness", {})
            max_age_days = int(fresh_cfg.get("max_data_age_days", 3))

            min_date = data_cfg["min_date"]
            if self.data_mode == "demo_sample" and DEFAULT_SAMPLE_PARAMS_PATH.exists():
                with DEFAULT_SAMPLE_PARAMS_PATH.open("r", encoding="utf-8") as f:
                    sample_params = yaml.safe_load(f)
                min_date = sample_params["data"]["min_date"]
                min_train_size = int(sample_params["model"]["min_train_size"])
                calib_window = int(sample_params["conformal"]["calib_window"])
            else:
                min_train_size = int(model_cfg["min_train_size"])
                calib_window = int(conf_cfg["calib_window"])

            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_csv = Path(tmp_dir) / "quotes.csv"
                raw_df.to_csv(tmp_csv, index=False)
                daily_df = load_daily_market_data(
                    filepath=tmp_csv,
                    min_date=min_date,
                    clean_only=bool(data_cfg["clean_only"]),
                )

            feature_df = build_features(daily_df)
            active_model = str(model_cfg["active_model"])
            reg_alpha = float(model_cfg["reg_alpha"])
            refit_every = int(model_cfg["refit_every"])
            horizons = [int(h) for h in model_cfg["horizons"]]
            primary_horizon = int(model_cfg["primary_horizon"])
            alpha = float(conf_cfg["alpha"])
            vol_power = float(conf_cfg["vol_power"])
            vol_floor = float(conf_cfg["vol_floor"])

            effective_min_train = min(min_train_size, max(60, len(daily_df) // 2))
            effective_calib = min(calib_window, max(20, len(daily_df) // 5))
            model_factory = get_model_factory(active_model, alpha=reg_alpha)

            forecasts: list[dict[str, Any]] = []
            oos_by_horizon: dict[int, pd.DataFrame] = {}
            for h in horizons:
                fc, oos_h = _compute_live_horizon_forecast(
                    daily_df=daily_df,
                    feature_df=feature_df,
                    model_factory=model_factory,
                    horizon=h,
                    min_train_size=effective_min_train,
                    refit_every=refit_every,
                    alpha=alpha,
                    calib_window=effective_calib,
                    vol_power=vol_power,
                    vol_floor=vol_floor,
                )
                forecasts.append(fc)
                oos_by_horizon[h] = oos_h

            clean_raw = raw_df[raw_df["is_clean"].astype(int) == 1]
            latest_raw = clean_raw.iloc[-1] if not clean_raw.empty else raw_df.iloc[-1]
            latest_daily = daily_df.iloc[-1]
            latest_date = pd.Timestamp(latest_daily["date"])
            today_utc = pd.Timestamp(datetime.now(UTC).date())
            data_age_days = int((today_utc - latest_date).days)
            is_stale = data_age_days > max_age_days

            latest_price = float(latest_daily["price"])
            prev_1d = float(daily_df.iloc[-2]["price"]) if len(daily_df) >= 2 else latest_price
            prev_7d = float(daily_df.iloc[-8]["price"]) if len(daily_df) >= 8 else latest_price
            change_1d_pct = (latest_price / prev_1d - 1.0) * 100.0
            change_7d_pct = (latest_price / prev_7d - 1.0) * 100.0

            latest_buy = (
                None if pd.isna(latest_raw["buy_bgl"]) else round(float(latest_raw["buy_bgl"]), 2)
            )
            latest_sell = (
                None
                if pd.isna(latest_raw["sell_bgl"])
                else round(float(latest_raw["sell_bgl"]), 2)
            )
            fallback_spread = (
                None
                if pd.isna(latest_daily["spread_pct_mean"])
                else round(float(latest_daily["spread_pct_mean"]) * 100.0, 2)
            )
            latest_spread_pct = (
                round((latest_sell - latest_buy) / latest_price * 100.0, 2)
                if (latest_buy is not None and latest_sell is not None and latest_price > 0)
                else fallback_spread
            )

            primary_oos = oos_by_horizon.get(primary_horizon, pd.DataFrame())
            oos_lookup: dict[str, dict[str, float | None]] = {}
            if not primary_oos.empty:
                for _, row in primary_oos.iterrows():
                    d_key = pd.Timestamp(row["target_date"]).strftime("%Y-%m-%d")
                    oos_lookup[d_key] = {
                        "pred_price": None
                        if pd.isna(row["pred_price"])
                        else round(float(row["pred_price"]), 2),
                        "lower_price": None
                        if pd.isna(row["lower_price"])
                        else round(float(row["lower_price"]), 2),
                        "upper_price": None
                        if pd.isna(row["upper_price"])
                        else round(float(row["upper_price"]), 2),
                    }

            history_series: list[dict[str, Any]] = []
            for _, row in daily_df.iterrows():
                d_str = pd.Timestamp(row["date"]).strftime("%Y-%m-%d")
                band = oos_lookup.get(d_str, {})
                history_series.append(
                    {
                        "date": d_str,
                        "price": round(float(row["price"]), 2),
                        "spread_pct": None
                        if pd.isna(row["spread_pct_mean"])
                        else round(float(row["spread_pct_mean"]) * 100.0, 2),
                        "quote_count": int(row["quote_count"]),
                        "oos_pred": band.get("pred_price"),
                        "oos_lower": band.get("lower_price"),
                        "oos_upper": band.get("upper_price"),
                    }
                )

            recent_quotes = []
            for _, row in raw_df.tail(25).iloc[::-1].iterrows():
                recent_quotes.append(
                    {
                        "timestamp": str(row["timestamp"]),
                        "buy_bgl": None
                        if pd.isna(row["buy_bgl"])
                        else round(float(row["buy_bgl"]), 2),
                        "sell_bgl": None
                        if pd.isna(row["sell_bgl"])
                        else round(float(row["sell_bgl"]), 2),
                        "spread": None
                        if pd.isna(row["spread"])
                        else round(float(row["spread"]), 2),
                        "source_type": str(row["source_type"]),
                        "is_clean": int(row["is_clean"]),
                        "error_flag": None
                        if pd.isna(row["error_flag"])
                        else str(row["error_flag"]),
                    }
                )

            primary_fc = next(
                (fc for fc in forecasts if fc["horizon_obs_days"] == primary_horizon),
                forecasts[0],
            )

            payload = {
                "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "data_mode": self.data_mode,
                "active_model": active_model,
                "primary_horizon": primary_horizon,
                "counts": {
                    "raw_quotes": int(len(raw_df)),
                    "daily_observations": int(len(daily_df)),
                },
                "freshness": {
                    "latest_observed_date": latest_date.strftime("%Y-%m-%d"),
                    "latest_quote_timestamp": str(latest_raw["timestamp"]),
                    "data_age_days": data_age_days,
                    "max_data_age_days": max_age_days,
                    "is_stale": is_stale,
                },
                "ticker": {
                    "mid_price_idr": round(latest_price, 2),
                    "buy_bgl_idr": latest_buy,
                    "sell_bgl_idr": latest_sell,
                    "spread_pct": latest_spread_pct,
                    "change_1d_pct": round(change_1d_pct, 2),
                    "change_7d_pct": round(change_7d_pct, 2),
                    "primary_regime": primary_fc["regime"],
                },
                "forecasts": forecasts,
                "history": history_series,
                "recent_quotes": recent_quotes,
                "benchmark_metrics": _load_optional_json(self.metrics_path),
                "forward_audit": _load_optional_json(self.audit_path),
            }
            self._cache = payload
            return payload