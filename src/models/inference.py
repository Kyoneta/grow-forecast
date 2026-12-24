from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd

from src.evaluation.conformal import classify_market_regime
from src.evaluation.walk_forward import prepare_horizon_frame
from src.features.build_features import FEATURE_COLUMNS, TARGET_COLUMN, build_features
from src.models.forecasters import get_model_factory


@dataclass(frozen=True)
class DataFreshnessReport:
    """Audit metadata describing the age and freshness of the latest market input."""

    origin_date: str
    as_of_date_utc: str
    data_age_days: int
    max_data_age_days: int
    is_stale: bool
    warning: str | None

    def to_dict(self) -> dict[str, object]:
        """Serialize freshness report to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class HorizonForecast:
    """Flat, database-ready forecast record for a single observed-day horizon."""

    model_name: str
    origin_date: str
    origin_price_idr: float
    horizon_obs_days: int
    estimated_target_date: str
    pred_log_return: float
    pred_price_idr: float
    lower_price_idr: float
    upper_price_idr: float
    band_width_pct: float
    conformal_target_cov_pct: float
    conformal_quantile: float
    live_rolling_vol_14: float
    regime: str

    def to_dict(self) -> dict[str, object]:
        """Serialize forecast record to a JSON-compatible dictionary."""
        return asdict(self)


def assess_data_freshness(
    origin_date: str | date | pd.Timestamp,
    as_of_date: str | date | pd.Timestamp | None = None,
    max_data_age_days: int = 3,
) -> DataFreshnessReport:
    """Evaluate whether the latest observed market date exceeds the freshness SLA."""
    if max_data_age_days < 0:
        raise ValueError("max_data_age_days must be non-negative.")

    origin_d = pd.Timestamp(origin_date).date()
    as_of_d = (
        datetime.now(UTC).date()
        if as_of_date is None
        else pd.Timestamp(as_of_date).date()
    )
    age_days = (as_of_d - origin_d).days
    is_stale = age_days > max_data_age_days

    warning: str | None = None
    if is_stale:
        warning = (
            f"Input market data is stale: last observed close is {origin_d.isoformat()} "
            f"({age_days} days old as of {as_of_d.isoformat()}, "
            f"limit is {max_data_age_days} days)."
        )

    return DataFreshnessReport(
        origin_date=origin_d.isoformat(),
        as_of_date_utc=as_of_d.isoformat(),
        data_age_days=age_days,
        max_data_age_days=max_data_age_days,
        is_stale=is_stale,
        warning=warning,
    )


def build_live_feature_row(daily_df: pd.DataFrame, horizon: int) -> pd.Series:
    """Build the strictly causal feature vector for forecasting beyond the last date.

    Extends the DataFrame by one placeholder target row after the final observed
    day so every `.shift(1)` lag, volatility, and microstructure feature uses
    observations up to and including the latest close, while calendar encodings
    reflect `origin_date + horizon` calendar days.
    """
    if horizon < 1:
        raise ValueError("Forecast horizon must be at least 1.")
    if len(daily_df) < 15:
        raise ValueError("At least 15 daily observations are required for live inference.")

    df = daily_df.sort_values("date").reset_index(drop=True).copy()
    df["date"] = pd.to_datetime(df["date"])

    last_date = df["date"].iloc[-1]
    estimated_target_date = last_date + pd.Timedelta(days=horizon)

    extended = df.reindex(range(len(df) + 1))
    extended.loc[len(df), "date"] = estimated_target_date

    feat_ext = build_features(extended)
    live_row = feat_ext.iloc[-1].copy()

    if live_row[FEATURE_COLUMNS].isna().any():
        missing = [col for col in FEATURE_COLUMNS if pd.isna(live_row[col])]
        raise ValueError(f"Live feature row contains missing values: {missing}")

    live_row["origin_date"] = last_date
    live_row["origin_price"] = float(df["price"].iloc[-1])
    live_row["estimated_target_date"] = estimated_target_date
    return live_row


def calibrate_live_conformal_radius(
    oos_horizon_df: pd.DataFrame,
    live_volatility: float,
    alpha: float = 0.20,
    calib_window: int = 60,
    vol_power: float = 0.25,
    vol_floor: float = 0.005,
) -> tuple[float, float]:
    """Compute conformal quantile and log-return radius from realized OOS residuals."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("Miscoverage level 'alpha' must lie strictly between 0 and 1.")
    if len(oos_horizon_df) < calib_window:
        raise ValueError(
            f"Need at least {calib_window} OOS rows for calibration, "
            f"got {len(oos_horizon_df)}."
        )

    recent = oos_horizon_df.sort_values("target_date").tail(calib_window)
    y_true = recent[TARGET_COLUMN].to_numpy(dtype=float)
    y_pred = recent["pred_log_return"].to_numpy(dtype=float)
    vol_hist = recent["rolling_vol_14"].to_numpy(dtype=float)

    if vol_power == 0.0:
        hist_scale = np.ones(len(recent), dtype=float)
        live_scale = 1.0
    else:
        hist_scale = np.power(np.maximum(vol_hist, vol_floor), vol_power)
        live_scale = float(np.power(max(float(live_volatility), vol_floor), vol_power))

    nonconf = np.abs(y_true - y_pred) / hist_scale
    k = len(nonconf)
    q_level = min(1.0, np.ceil((k + 1) * (1.0 - alpha)) / k)
    q = float(np.quantile(nonconf, q_level, method="higher"))
    radius = float(q * live_scale)
    return q, radius


def generate_live_forecasts(
    daily_df: pd.DataFrame,
    oos_df: pd.DataFrame,
    model_name: str,
    horizons: list[int],
    reg_alpha: float = 300.0,
    alpha: float = 0.20,
    calib_window: int = 60,
    vol_power: float = 0.25,
    vol_floor: float = 0.005,
    regime_threshold: float = 0.005,
) -> list[HorizonForecast]:
    """Fit full-history models per horizon and produce calibrated live forecasts."""
    feature_df = build_features(daily_df)
    model_factory = get_model_factory(model_name, alpha=reg_alpha)

    if "model_name" in oos_df.columns:
        oos_models = set(oos_df["model_name"].dropna().unique())
        if oos_models and model_name not in oos_models:
            raise ValueError(
                f"OOS calibration file was generated for {sorted(oos_models)}, "
                f"not active model '{model_name}'. Run 'dvc repro' first."
            )

    forecasts: list[HorizonForecast] = []
    for h in horizons:
        train_frame = prepare_horizon_frame(feature_df, horizon=h)
        train_usable = train_frame.dropna(
            subset=[*FEATURE_COLUMNS, TARGET_COLUMN]
        ).reset_index(drop=True)

        X_train = train_usable[FEATURE_COLUMNS].to_numpy(dtype=float)
        y_train = train_usable[TARGET_COLUMN].to_numpy(dtype=float)

        model = model_factory()
        model.fit(X_train, y_train)

        live_row = build_live_feature_row(daily_df, horizon=h)
        X_live = live_row[FEATURE_COLUMNS].to_numpy(dtype=float).reshape(1, -1)
        pred_ret = float(model.predict(X_live)[0])

        oos_h = oos_df[oos_df["horizon_obs_days"] == h]
        live_vol = float(live_row["rolling_vol_14"])
        q, radius = calibrate_live_conformal_radius(
            oos_horizon_df=oos_h,
            live_volatility=live_vol,
            alpha=alpha,
            calib_window=calib_window,
            vol_power=vol_power,
            vol_floor=vol_floor,
        )

        origin_price = float(live_row["origin_price"])
        pred_price = float(origin_price * np.exp(pred_ret))
        lower_price = float(origin_price * np.exp(pred_ret - radius))
        upper_price = float(origin_price * np.exp(pred_ret + radius))
        band_width_pct = float((upper_price - lower_price) / origin_price * 100.0)
        regime = str(
            classify_market_regime(np.array([pred_ret]), threshold=regime_threshold).iloc[0]
        )

        forecasts.append(
            HorizonForecast(
                model_name=model_name,
                origin_date=pd.Timestamp(live_row["origin_date"]).strftime("%Y-%m-%d"),
                origin_price_idr=round(origin_price, 2),
                horizon_obs_days=int(h),
                estimated_target_date=pd.Timestamp(
                    live_row["estimated_target_date"]
                ).strftime("%Y-%m-%d"),
                pred_log_return=round(pred_ret, 6),
                pred_price_idr=round(pred_price, 2),
                lower_price_idr=round(lower_price, 2),
                upper_price_idr=round(upper_price, 2),
                band_width_pct=round(band_width_pct, 2),
                conformal_target_cov_pct=round((1.0 - alpha) * 100.0, 1),
                conformal_quantile=round(q, 6),
                live_rolling_vol_14=round(live_vol, 6),
                regime=regime,
            )
        )

    return forecasts