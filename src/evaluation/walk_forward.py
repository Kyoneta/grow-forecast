from collections.abc import Callable
from typing import Protocol

import numpy as np
import pandas as pd

from src.features.build_features import TARGET_COLUMN


class RegressorProtocol(Protocol):
    """Minimal estimator interface required by walk-forward evaluation."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> object: ...
    def predict(self, X: np.ndarray) -> np.ndarray: ...


def run_walk_forward(
    feature_df: pd.DataFrame,
    feature_columns: list[str],
    model_factory: Callable[[], RegressorProtocol],
    min_train_size: int = 180,
    refit_every: int = 1,
) -> pd.DataFrame:
    """Execute expanding-window walk-forward forecasting without lookahead bias.

    The model at index `i` is fitted strictly on rows `[:i]` and predicts only
    row `i`. Previous close price is captured prior to dropping warmup rows so
    predicted prices can be reconstructed accurately.
    """
    if min_train_size < 30:
        raise ValueError("min_train_size must be at least 30 rows.")
    if refit_every < 1:
        raise ValueError("refit_every must be at least 1.")

    df = feature_df.sort_values("date").reset_index(drop=True).copy()
    df["prev_price"] = df["price"].shift(1)

    usable = df.dropna(
        subset=[*feature_columns, TARGET_COLUMN, "prev_price"]
    ).reset_index(drop=True)

    if len(usable) <= min_train_size:
        raise ValueError(
            f"Usable dataset ({len(usable)} rows) must exceed "
            f"min_train_size ({min_train_size})."
        )

    X_all = usable[feature_columns].to_numpy(dtype=float)
    y_all = usable[TARGET_COLUMN].to_numpy(dtype=float)
    preds = np.full(len(usable), np.nan, dtype=float)

    model: RegressorProtocol | None = None
    for i in range(min_train_size, len(usable)):
        if model is None or (i - min_train_size) % refit_every == 0:
            model = model_factory()
            model.fit(X_all[:i], y_all[:i])
        preds[i] = float(model.predict(X_all[i : i + 1])[0])

    result = usable.iloc[min_train_size:].copy().reset_index(drop=True)
    result["pred_log_return"] = preds[min_train_size:]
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
    p_true = sub["price"].to_numpy(dtype=float)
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