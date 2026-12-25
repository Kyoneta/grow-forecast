from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.evaluation.conformal import (
    evaluate_conformal_intervals,
    rolling_conformal_intervals,
)
from src.evaluation.walk_forward import (
    evaluate_point_forecasts,
    run_walk_forward,
)
from src.features.build_features import FEATURE_COLUMNS, TARGET_COLUMN, build_features
from src.models.forecasters import NaivePersistenceModel, get_model_factory


@dataclass(frozen=True)
class FrozenOriginCheck:
    """Realized audit result for a single locked forecast from a frozen origin date."""

    horizon_obs_days: int
    origin_date: str
    origin_price_idr: float
    estimated_target_date: str
    realized_target_date: str | None
    actual_calendar_span_days: int | None
    pred_price_idr: float
    lower_price_idr: float
    upper_price_idr: float
    actual_price_idr: float | None
    actual_log_return: float | None
    pred_log_return: float
    model_abs_ret_err: float | None
    naive_abs_ret_err: float | None
    covered: bool | None
    direction_hit: bool | None
    status: str

    def to_dict(self) -> dict[str, object]:
        """Serialize record to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ProspectiveHorizonSummary:
    """Rolling post-deployment monitoring summary for one horizon after cutoff."""

    horizon_obs_days: int
    cutoff_date: str
    n_prospective: int
    first_target_date: str | None
    last_target_date: str | None
    naive_ret_mae: float | None
    model_ret_mae: float | None
    mae_change_pct: float | None
    directional_acc_pct: float | None
    always_down_pct: float | None
    covered_count: int
    coverage_pct: float | None
    target_coverage_pct: float
    coverage_ci95_low_pct: float | None
    coverage_ci95_high_pct: float | None
    undercoverage_pvalue: float | None
    avg_band_width_pct: float | None
    model_winkler: float | None
    naive_winkler: float | None
    status: str

    def to_dict(self) -> dict[str, object]:
        """Serialize summary to a JSON-compatible dictionary."""
        return asdict(self)


def clopper_pearson_ci_pct(
    k: int,
    n: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Compute exact Clopper-Pearson binomial confidence interval in percent."""
    if n <= 0:
        raise ValueError("Sample size n must be positive.")
    alpha = 1.0 - confidence
    low = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    high = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return round(low * 100.0, 2), round(high * 100.0, 2)


def evaluate_frozen_origin_forecasts(
    daily_df: pd.DataFrame,
    locked_payload: dict[str, Any],
) -> list[FrozenOriginCheck]:
    """Audit locked single-origin forecasts against realized observed trading days.

    Matches each `horizon_obs_days = h` to the h-th observed trading day strictly
    after `origin_date`, preserving exact consistency with the model's observed-day
    horizon definition even when calendar gaps occur.
    """
    df = daily_df.sort_values("date").reset_index(drop=True).copy()
    df["date"] = pd.to_datetime(df["date"])

    results: list[FrozenOriginCheck] = []
    for fc in locked_payload.get("forecasts", []):
        origin_ts = pd.Timestamp(fc["origin_date"])
        horizon = int(fc["horizon_obs_days"])
        origin_price = float(fc["origin_price_idr"])
        pred_price = float(fc["pred_price_idr"])
        lower_price = float(fc["lower_price_idr"])
        upper_price = float(fc["upper_price_idr"])
        pred_ret = float(fc["pred_log_return"])

        after_origin = df[df["date"] > origin_ts].reset_index(drop=True)
        if len(after_origin) < horizon:
            results.append(
                FrozenOriginCheck(
                    horizon_obs_days=horizon,
                    origin_date=origin_ts.strftime("%Y-%m-%d"),
                    origin_price_idr=round(origin_price, 2),
                    estimated_target_date=str(fc["estimated_target_date"]),
                    realized_target_date=None,
                    actual_calendar_span_days=None,
                    pred_price_idr=round(pred_price, 2),
                    lower_price_idr=round(lower_price, 2),
                    upper_price_idr=round(upper_price, 2),
                    actual_price_idr=None,
                    actual_log_return=None,
                    pred_log_return=round(pred_ret, 6),
                    model_abs_ret_err=None,
                    naive_abs_ret_err=None,
                    covered=None,
                    direction_hit=None,
                    status="pending",
                )
            )
            continue

        target_row = after_origin.iloc[horizon - 1]
        realized_ts = pd.Timestamp(target_row["date"])
        actual_price = float(target_row["price"])
        actual_ret = float(np.log(actual_price / origin_price))
        model_err = abs(actual_ret - pred_ret)
        naive_err = abs(actual_ret)
        covered = bool(lower_price <= actual_price <= upper_price)
        dir_hit = None if actual_ret == 0.0 else bool(np.sign(pred_ret) == np.sign(actual_ret))
        span_days = int((realized_ts - origin_ts).days)

        results.append(
            FrozenOriginCheck(
                horizon_obs_days=horizon,
                origin_date=origin_ts.strftime("%Y-%m-%d"),
                origin_price_idr=round(origin_price, 2),
                estimated_target_date=str(fc["estimated_target_date"]),
                realized_target_date=realized_ts.strftime("%Y-%m-%d"),
                actual_calendar_span_days=span_days,
                pred_price_idr=round(pred_price, 2),
                lower_price_idr=round(lower_price, 2),
                upper_price_idr=round(upper_price, 2),
                actual_price_idr=round(actual_price, 2),
                actual_log_return=round(actual_ret, 6),
                pred_log_return=round(pred_ret, 6),
                model_abs_ret_err=round(model_err, 6),
                naive_abs_ret_err=round(naive_err, 6),
                covered=covered,
                direction_hit=dir_hit,
                status="realized",
            )
        )

    return results


def run_prospective_forward_audit(
    daily_df: pd.DataFrame,
    cutoff_date: str,
    model_name: str,
    horizons: list[int],
    reg_alpha: float = 300.0,
    min_train_size: int = 180,
    refit_every: int = 7,
    alpha: float = 0.20,
    calib_window: int = 60,
    vol_power: float = 0.25,
    vol_floor: float = 0.005,
) -> tuple[list[ProspectiveHorizonSummary], dict[int, pd.DataFrame]]:
    """Run frozen walk-forward audit strictly on origins at or after cutoff_date.

    Evaluates only forecasts issued on or after `cutoff_date` (whose target dates
    occur strictly after `cutoff_date`), providing an honest post-deployment check
    with exact binomial confidence intervals for small prospective sample sizes.
    """
    cutoff_ts = pd.Timestamp(cutoff_date)
    target_cov = 1.0 - alpha
    target_cov_pct = round(target_cov * 100.0, 1)

    feature_df = build_features(daily_df)
    model_factory = get_model_factory(model_name, alpha=reg_alpha)

    summaries: list[ProspectiveHorizonSummary] = []
    prospective_frames: dict[int, pd.DataFrame] = {}

    for h in horizons:
        oos_naive = run_walk_forward(
            feature_df=feature_df,
            feature_columns=FEATURE_COLUMNS,
            model_factory=NaivePersistenceModel,
            min_train_size=min_train_size,
            refit_every=refit_every,
            horizon=h,
        )
        oos_model = run_walk_forward(
            feature_df=feature_df,
            feature_columns=FEATURE_COLUMNS,
            model_factory=model_factory,
            min_train_size=min_train_size,
            refit_every=refit_every,
            horizon=h,
        )

        y_all = oos_model[TARGET_COLUMN].to_numpy(dtype=float)
        p_all = oos_model["pred_log_return"].to_numpy(dtype=float)
        vol_all = oos_model["rolling_vol_14"].to_numpy(dtype=float)
        prev_all = oos_model["prev_price"].to_numpy(dtype=float)

        lo_model, hi_model = rolling_conformal_intervals(
            y_true=y_all,
            y_pred=p_all,
            volatility=vol_all,
            alpha=alpha,
            calib_window=calib_window,
            vol_power=vol_power,
            vol_floor=vol_floor,
            horizon=h,
        )
        lo_naive, hi_naive = rolling_conformal_intervals(
            y_true=y_all,
            y_pred=np.zeros_like(y_all),
            volatility=vol_all,
            alpha=alpha,
            calib_window=calib_window,
            vol_power=vol_power,
            vol_floor=vol_floor,
            horizon=h,
        )

        oos_model = oos_model.copy()
        oos_model["lower_ret"] = lo_model
        oos_model["upper_ret"] = hi_model
        oos_model["lower_price"] = prev_all * np.exp(lo_model)
        oos_model["upper_price"] = prev_all * np.exp(hi_model)
        oos_model["naive_lower_ret"] = lo_naive
        oos_model["naive_upper_ret"] = hi_naive
        oos_model["covered"] = (oos_model[TARGET_COLUMN] >= oos_model["lower_ret"]) & (
            oos_model[TARGET_COLUMN] <= oos_model["upper_ret"]
        )

        mask = (pd.to_datetime(oos_model["origin_date"]) >= cutoff_ts) & (
            oos_model["lower_ret"].notna()
        )
        sub_model = oos_model.loc[mask].reset_index(drop=True)
        sub_naive = oos_naive.loc[mask].reset_index(drop=True)
        prospective_frames[h] = sub_model

        n_prosp = len(sub_model)
        if n_prosp == 0:
            summaries.append(
                ProspectiveHorizonSummary(
                    horizon_obs_days=h,
                    cutoff_date=cutoff_ts.strftime("%Y-%m-%d"),
                    n_prospective=0,
                    first_target_date=None,
                    last_target_date=None,
                    naive_ret_mae=None,
                    model_ret_mae=None,
                    mae_change_pct=None,
                    directional_acc_pct=None,
                    always_down_pct=None,
                    covered_count=0,
                    coverage_pct=None,
                    target_coverage_pct=target_cov_pct,
                    coverage_ci95_low_pct=None,
                    coverage_ci95_high_pct=None,
                    undercoverage_pvalue=None,
                    avg_band_width_pct=None,
                    model_winkler=None,
                    naive_winkler=None,
                    status="no_new_data",
                )
            )
            continue

        m_naive = evaluate_point_forecasts(sub_naive)
        m_model = evaluate_point_forecasts(sub_model)
        mae_change_pct = (
            (m_model["ret_mae"] - m_naive["ret_mae"]) / m_naive["ret_mae"] * 100.0
            if m_naive["ret_mae"] > 0.0
            else 0.0
        )

        y_sub = sub_model[TARGET_COLUMN].to_numpy(dtype=float)
        nz = y_sub != 0.0
        always_down_pct = (
            round(float(np.mean(y_sub[nz] < 0.0) * 100.0), 2) if np.any(nz) else None
        )

        conf_model = evaluate_conformal_intervals(
            y_true=y_sub,
            lower=sub_model["lower_ret"].to_numpy(dtype=float),
            upper=sub_model["upper_ret"].to_numpy(dtype=float),
            prev_price=sub_model["prev_price"].to_numpy(dtype=float),
            volatility=sub_model["rolling_vol_14"].to_numpy(dtype=float),
            alpha=alpha,
        )
        conf_naive = evaluate_conformal_intervals(
            y_true=y_sub,
            lower=sub_model["naive_lower_ret"].to_numpy(dtype=float),
            upper=sub_model["naive_upper_ret"].to_numpy(dtype=float),
            prev_price=sub_model["prev_price"].to_numpy(dtype=float),
            volatility=sub_model["rolling_vol_14"].to_numpy(dtype=float),
            alpha=alpha,
        )

        k_cov = int(sub_model["covered"].sum())
        ci_lo, ci_hi = clopper_pearson_ci_pct(k_cov, n_prosp, confidence=0.95)
        undercov_p = float(stats.binom.cdf(k_cov, n_prosp, target_cov))

        if n_prosp < 5:
            status = "low_sample"
        elif undercov_p < 0.05:
            status = "alert_undercoverage"
        else:
            status = "ok"

        dir_acc = (
            None
            if np.isnan(m_model["directional_acc_pct"])
            else round(m_model["directional_acc_pct"], 2)
        )

        summaries.append(
            ProspectiveHorizonSummary(
                horizon_obs_days=h,
                cutoff_date=cutoff_ts.strftime("%Y-%m-%d"),
                n_prospective=n_prosp,
                first_target_date=pd.Timestamp(sub_model["target_date"].iloc[0]).strftime(
                    "%Y-%m-%d"
                ),
                last_target_date=pd.Timestamp(sub_model["target_date"].iloc[-1]).strftime(
                    "%Y-%m-%d"
                ),
                naive_ret_mae=round(m_naive["ret_mae"], 6),
                model_ret_mae=round(m_model["ret_mae"], 6),
                mae_change_pct=round(mae_change_pct, 2),
                directional_acc_pct=dir_acc,
                always_down_pct=always_down_pct,
                covered_count=k_cov,
                coverage_pct=round(conf_model["coverage_pct"], 2),
                target_coverage_pct=target_cov_pct,
                coverage_ci95_low_pct=ci_lo,
                coverage_ci95_high_pct=ci_hi,
                undercoverage_pvalue=round(undercov_p, 4),
                avg_band_width_pct=round(conf_model["avg_band_width_pct"], 2),
                model_winkler=round(conf_model["winkler_score"], 4),
                naive_winkler=round(conf_naive["winkler_score"], 4),
                status=status,
            )
        )

    return summaries, prospective_frames