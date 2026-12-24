import numpy as np
import pandas as pd


def rolling_conformal_intervals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    volatility: np.ndarray | None = None,
    alpha: float = 0.20,
    calib_window: int = 60,
    vol_power: float = 0.5,
    vol_floor: float = 0.005,
    horizon: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal, purged rolling volatility-scaled conformal intervals.

    At step i for forecast horizon h, a purge gap of `h - 1` rows is enforced so
    the nonconformity quantile uses only already-realized residuals from
    `[i - (h - 1) - calib_window, i - (h - 1))`.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("Miscoverage level 'alpha' must lie strictly between 0 and 1.")
    if calib_window < 10:
        raise ValueError("Calibration window must be at least 10 observations.")
    if vol_power < 0.0:
        raise ValueError("Volatility exponent 'vol_power' must be non-negative.")
    if horizon < 1:
        raise ValueError("Forecast horizon must be at least 1.")

    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    n = len(y_true_arr)

    if len(y_pred_arr) != n:
        raise ValueError("y_true and y_pred must have the same length.")

    if volatility is None or vol_power == 0.0:
        scale = np.ones(n, dtype=float)
    else:
        vol_arr = np.asarray(volatility, dtype=float)
        if len(vol_arr) != n:
            raise ValueError("volatility must have the same length as y_true.")
        scale = np.power(np.maximum(vol_arr, vol_floor), vol_power)

    nonconformity = np.abs(y_true_arr - y_pred_arr) / scale
    lower = np.full(n, np.nan, dtype=float)
    upper = np.full(n, np.nan, dtype=float)

    purge_gap = horizon - 1
    start_idx = calib_window + purge_gap
    for i in range(start_idx, n):
        calib_end = i - purge_gap
        window_scores = nonconformity[calib_end - calib_window : calib_end]
        k = len(window_scores)
        q_level = min(1.0, np.ceil((k + 1) * (1.0 - alpha)) / k)
        q = float(np.quantile(window_scores, q_level, method="higher"))
        radius = q * scale[i]
        lower[i] = y_pred_arr[i] - radius
        upper[i] = y_pred_arr[i] + radius

    return lower, upper


def evaluate_conformal_intervals(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    prev_price: np.ndarray,
    volatility: np.ndarray,
    alpha: float = 0.20,
) -> dict[str, float]:
    """Evaluate empirical coverage, regime balance, band width, and Winkler score."""
    valid = ~(np.isnan(lower) | np.isnan(upper))
    if not np.any(valid):
        raise ValueError("No valid conformal intervals available for evaluation.")

    yt = np.asarray(y_true, dtype=float)[valid]
    lo = np.asarray(lower, dtype=float)[valid]
    hi = np.asarray(upper, dtype=float)[valid]
    pp = np.asarray(prev_price, dtype=float)[valid]
    vol = np.asarray(volatility, dtype=float)[valid]

    covered = (yt >= lo) & (yt <= hi)
    med_vol = float(np.median(vol))
    low_vol_mask = vol <= med_vol
    high_vol_mask = vol > med_vol

    price_lo = pp * np.exp(lo)
    price_hi = pp * np.exp(hi)
    width_pct = float(np.mean((price_hi - price_lo) / pp) * 100.0)

    winkler = float(
        np.mean(
            (hi - lo)
            + (2.0 / alpha) * np.maximum(0.0, lo - yt)
            + (2.0 / alpha) * np.maximum(0.0, yt - hi)
        )
    )

    return {
        "n_eval": float(len(yt)),
        "coverage_pct": float(np.mean(covered) * 100.0),
        "low_vol_coverage_pct": float(np.mean(covered[low_vol_mask]) * 100.0),
        "high_vol_coverage_pct": float(np.mean(covered[high_vol_mask]) * 100.0),
        "avg_band_width_pct": width_pct,
        "winkler_score": winkler,
    }


def classify_market_regime(
    pred_log_return: pd.Series | np.ndarray,
    threshold: float = 0.005,
) -> pd.Series:
    """Map predicted log returns into discrete directional market regimes."""
    vals = pd.Series(pred_log_return, dtype=float)
    return pd.Series(
        np.where(
            vals > threshold,
            "inflation",
            np.where(vals < -threshold, "deflation", "neutral"),
        ),
        index=vals.index,
    )