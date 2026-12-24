from collections.abc import Callable
from typing import Protocol

import numpy as np
import pandas as pd
from scipy import stats

from src.features.build_features import TARGET_COLUMN


class RegressorProtocol(Protocol):
    """Minimal estimator interface required by walk-forward evaluation."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> object: ...
    def predict(self, X: np.ndarray) -> np.ndarray: ...


def prepare_horizon_frame(feature_df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Align multi-step cumulative log-return targets and causal target calendar.

    For row i, features are computed from observations up to index i - 1
    (origin_date = date[i - 1]). The h-step target is the cumulative log return
    from origin_price = price[i - 1] to target_price = price[i + h - 1].
    Calendar features are recomputed from origin_date + horizon calendar days
    so missing-date gaps in the future are never leaked.
    """
    if horizon < 1:
        raise ValueError("Forecast horizon must be at least 1.")

    df = feature_df.sort_values("date").reset_index(drop=True).copy()
    dates = pd.to_datetime(df["date"])
    price = df["price"].astype(float)

    df["prev_price"] = price.shift(1)
    df["origin_date"] = dates.shift(1)

    if horizon == 1:
        df["target_date"] = dates
        df["target_price"] = price
        return df

    df["target_date"] = dates.shift(-(horizon - 1))
    df["target_price"] = price.shift(-(horizon - 1))
    df[TARGET_COLUMN] = np.log(df["target_price"] / df["prev_price"])

    causal_target_date = df["origin_date"] + pd.to_timedelta(horizon, unit="D")
    days_in_month = causal_target_date.dt.days_in_month
    day_angle = 2.0 * np.pi * (causal_target_date.dt.day - 1) / days_in_month
    df["dom_sin"] = np.sin(day_angle)
    df["dom_cos"] = np.cos(day_angle)

    dow_angle = 2.0 * np.pi * causal_target_date.dt.day_of_week / 7.0
    df["dow_sin"] = np.sin(dow_angle)
    df["dow_cos"] = np.cos(dow_angle)
    return df


def run_walk_forward(
    feature_df: pd.DataFrame,
    feature_columns: list[str],
    model_factory: Callable[[], RegressorProtocol],
    min_train_size: int = 180,
    refit_every: int = 1,
    horizon: int = 1,
) -> pd.DataFrame:
    """Execute purged expanding-window walk-forward forecasting without leakage.

    For horizon h > 1, a purge gap of `h - 1` rows is enforced before index i
    so the training set contains only observations whose h-step target has
    already been realized on or before origin_date.
    """
    if min_train_size < 30:
        raise ValueError("min_train_size must be at least 30 rows.")
    if refit_every < 1:
        raise ValueError("refit_every must be at least 1.")
    if horizon < 1:
        raise ValueError("horizon must be at least 1.")

    df = prepare_horizon_frame(feature_df, horizon=horizon)
    usable = df.dropna(
        subset=[*feature_columns, TARGET_COLUMN, "prev_price", "target_price"]
    ).reset_index(drop=True)

    purge_gap = horizon - 1
    start_idx = min_train_size + purge_gap
    if len(usable) <= start_idx:
        raise ValueError(
            f"Usable dataset ({len(usable)} rows) must exceed "
            f"min_train_size + purge_gap ({start_idx})."
        )

    X_all = usable[feature_columns].to_numpy(dtype=float)
    y_all = usable[TARGET_COLUMN].to_numpy(dtype=float)
    preds = np.full(len(usable), np.nan, dtype=float)

    model: RegressorProtocol | None = None
    for i in range(start_idx, len(usable)):
        if model is None or (i - start_idx) % refit_every == 0:
            train_end = i - purge_gap
            model = model_factory()
            model.fit(X_all[:train_end], y_all[:train_end])
        preds[i] = float(model.predict(X_all[i : i + 1])[0])

    result = usable.iloc[start_idx:].copy().reset_index(drop=True)
    result["pred_log_return"] = preds[start_idx:]
    result["pred_price"] = result["prev_price"] * np.exp(result["pred_log_return"])
    return result


def evaluate_point_forecasts(
    oos_df: pd.DataFrame,
    strict_next_day_only: bool = False,
) -> dict[str, float]:
    """Compute out-of-sample return and reconstructed price accuracy metrics."""
    sub = (
        oos_df[oos_df["is_next_day_obs"]].copy()
        if strict_next_day_only and "is_next_day_obs" in oos_df.columns
        else oos_df.copy()
    )
    if sub.empty:
        raise ValueError("No out-of-sample rows available for point evaluation.")

    y_true = sub[TARGET_COLUMN].to_numpy(dtype=float)
    y_pred = sub["pred_log_return"].to_numpy(dtype=float)
    p_true = (
        sub["target_price"].to_numpy(dtype=float)
        if "target_price" in sub.columns
        else sub["price"].to_numpy(dtype=float)
    )
    p_pred = sub["pred_price"].to_numpy(dtype=float)

    non_zero = y_true != 0.0
    if np.any(y_pred != 0.0) and np.any(non_zero):
        dir_acc = float(
            np.mean(np.sign(y_pred[non_zero]) == np.sign(y_true[non_zero])) * 100.0
        )
    else:
        dir_acc = float("nan")

    return {
        "n_oos": float(len(sub)),
        "ret_mae": float(np.mean(np.abs(y_true - y_pred))),
        "ret_rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "price_mape_pct": float(np.mean(np.abs(p_true - p_pred) / p_true) * 100.0),
        "price_mae_idr": float(np.mean(np.abs(p_true - p_pred))),
        "directional_acc_pct": dir_acc,
    }


def diebold_mariano_hac(
    loss_diff: np.ndarray,
    horizon: int = 1,
) -> tuple[float, float]:
    """Compute a two-sided Diebold-Mariano test with Bartlett HAC variance.

    Positive mean `loss_diff` indicates the challenger model achieves lower loss
    than the baseline (loss_diff = loss_baseline - loss_challenger).
    """
    if horizon < 1:
        raise ValueError("horizon must be at least 1.")
    d = np.asarray(loss_diff, dtype=float)
    n = len(d)
    if n < 10:
        raise ValueError("At least 10 loss differential observations are required.")

    mean_d = float(np.mean(d))
    centered = d - mean_d
    var_hac = float(np.dot(centered, centered) / n)
    for lag in range(1, horizon):
        weight = 1.0 - (lag / horizon)
        gamma_k = float(np.dot(centered[lag:], centered[:-lag]) / n)
        var_hac += 2.0 * weight * gamma_k

    var_hac = max(var_hac, 1e-18)
    stat = float(mean_d / np.sqrt(var_hac / n))
    pval = float(2.0 * (1.0 - stats.norm.cdf(abs(stat))))
    return stat, pval