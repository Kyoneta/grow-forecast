import argparse
import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import stats

from src.evaluation.conformal import (
    classify_market_regime,
    evaluate_conformal_intervals,
    rolling_conformal_intervals,
)
from src.evaluation.walk_forward import (
    diebold_mariano_hac,
    evaluate_point_forecasts,
    run_walk_forward,
)
from src.features.build_features import FEATURE_COLUMNS, TARGET_COLUMN
from src.models.forecasters import NaivePersistenceModel, get_model_factory

DEFAULT_PARAMS_PATH = Path("params.yaml")


def compute_calendar_span_stats(oos_df: pd.DataFrame, horizon: int) -> dict[str, float]:
    """Summarize actual calendar-day spans covered by h observed-day forecasts."""
    spans = (
        pd.to_datetime(oos_df["target_date"]) - pd.to_datetime(oos_df["origin_date"])
    ).dt.days.astype(float)
    return {
        "median_days": round(float(spans.median()), 2),
        "mean_days": round(float(spans.mean()), 2),
        "p90_days": round(float(spans.quantile(0.90)), 2),
        "max_days": round(float(spans.max()), 2),
        "exact_calendar_match_pct": round(float((spans == horizon).mean() * 100.0), 2),
    }


def save_primary_conformal_figure(
    eval_df: pd.DataFrame,
    output_path: Path,
    model_name: str,
    horizon: int,
    alpha: float,
    vol_power: float,
) -> None:
    """Save 2026 conformal price band and full OOS rolling coverage for primary horizon."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_df = eval_df.dropna(subset=["lower_price", "upper_price"]).copy()
    plot_df["covered"] = (plot_df[TARGET_COLUMN] >= plot_df["lower_ret"]) & (
        plot_df[TARGET_COLUMN] <= plot_df["upper_ret"]
    )
    plot_df["rolling_cov_60"] = plot_df["covered"].rolling(60, min_periods=30).mean() * 100.0
    target_pct = (1.0 - alpha) * 100.0
    display_name = model_name.replace("_", " ").title()

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 6.8), gridspec_kw={"height_ratios": [1.8, 1]}
    )

    sub26 = plot_df[plot_df["target_date"] >= "2026-01-01"]
    zoom_label = "2026 Regime"
    if len(sub26) < 30:
        sub26 = plot_df.tail(240)
        zoom_label = "Recent Regime"
    ax1.fill_between(
        sub26["target_date"],
        sub26["lower_price"] / 1000.0,
        sub26["upper_price"] / 1000.0,
        color="#93c5fd",
        alpha=0.45,
        label=f"{target_pct:.0f}% Damped Conformal Band (vol_power={vol_power:g})",
    )
    ax1.plot(
        sub26["target_date"],
        sub26["target_price"] / 1000.0,
        color="#0f172a",
        linewidth=1.4,
        label="Actual Target Mid-Price",
    )
    ax1.plot(
        sub26["target_date"],
        sub26["pred_price"] / 1000.0,
        color="#2563eb",
        linewidth=1.0,
        linestyle="--",
        alpha=0.85,
        label=f"{display_name} ({horizon}-Obs-Day Forecast)",
    )
    misses = sub26[~sub26["covered"]]
    ax1.scatter(
        misses["target_date"],
        misses["target_price"] / 1000.0,
        color="#dc2626",
        s=16,
        zorder=5,
        label=f"Outside Band ({len(misses)}/{len(sub26)})",
    )
    ax1.set_yscale("log")
    ax1.set_ylabel("BGL Price (IDR '000, log)")
    ax1.set_title(
        f"Purged Walk-Forward {display_name} + {target_pct:.0f}% Conformal "
        f"(h={horizon} obs days, {zoom_label})"
    )
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    ax2.plot(
        plot_df["target_date"],
        plot_df["rolling_cov_60"],
        color="#0f766e",
        linewidth=1.4,
        label="60-Obs Rolling Empirical Coverage (%)",
    )
    ax2.axhline(
        target_pct,
        color="#dc2626",
        linestyle="--",
        linewidth=1.1,
        label=f"Target ({target_pct:.0f}%)",
    )
    ax2.fill_between(
        plot_df["target_date"], target_pct - 5.0, target_pct + 5.0, color="#e2e8f0", alpha=0.5
    )
    ax2.set_ylim(50, 100)
    ax2.set_ylabel("Coverage (%)")
    ax2.set_xlabel("Target Date")
    ax2.set_title(
        f"Rolling 60-Obs Conformal Coverage Stability (h={horizon} obs days, Full OOS)"
    )
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def save_multihorizon_summary_figure(
    summary_rows: list[dict[str, float]],
    model_name: str,
    output_path: Path,
) -> None:
    """Save multi-horizon MAE reduction and directional skill comparison chart."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(summary_rows)
    x = np.arange(len(df))
    width = 0.32
    display_name = model_name.replace("_", " ").title()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5))

    ax1.bar(
        x - width / 2.0,
        df["naive_mae"] * 100.0,
        width=width,
        color="#94a3b8",
        label="Naive Persistence",
    )
    ax1.bar(
        x + width / 2.0,
        df["model_mae"] * 100.0,
        width=width,
        color="#0f766e",
        label=display_name,
    )
    for idx, row in df.iterrows():
        ax1.text(
            idx + width / 2.0,
            row["model_mae"] * 100.0 + 0.2,
            f"{row['mae_change_pct']:+.1f}%",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#0f766e",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{int(h)}-Obs-Day" for h in df["horizon"]])
    ax1.set_ylabel("Out-of-Sample Log-Return MAE (%)")
    ax1.set_title("Purged Walk-Forward MAE Across Horizons")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.5)

    ax2.bar(
        x - width / 2.0,
        df["always_down_pct"],
        width=width,
        color="#cbd5e1",
        label="Always-Down Base Rate",
    )
    ax2.bar(
        x + width / 2.0,
        df["model_dir_pct"],
        width=width,
        color="#2563eb",
        label=f"{display_name} Dir. Acc.",
    )
    for idx, row in df.iterrows():
        ax2.text(
            idx + width / 2.0,
            row["model_dir_pct"] + 1.2,
            f"{row['model_dir_pct']:.1f}%",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#1d4ed8",
        )
    ax2.set_ylim(0, 82)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{int(h)}-Obs-Day" for h in df["horizon"]])
    ax2.set_ylabel("Directional Accuracy on Non-Zero Moves (%)")
    ax2.set_title("Directional Skill vs. Bear-Market Base Rate")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)



def run_train(params_path: Path = DEFAULT_PARAMS_PATH) -> None:
    """Run parameter-driven multi-horizon purged walk-forward backtest."""
    with params_path.open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    data_cfg = params["data"]
    model_cfg = params["model"]
    conf_cfg = params["conformal"]
    report_cfg = params["reports"]

    feature_df = pd.read_csv(data_cfg["features_path"], parse_dates=["date"])
    horizons = [int(h) for h in model_cfg["horizons"]]
    primary_horizon = int(model_cfg["primary_horizon"])
    if primary_horizon not in horizons:
        raise ValueError(
            f"primary_horizon ({primary_horizon}) must be in horizons ({horizons})."
        )

    active_model = str(model_cfg["active_model"])
    reg_alpha = float(model_cfg["reg_alpha"])
    min_train_size = int(model_cfg["min_train_size"])
    refit_every = int(model_cfg["refit_every"])
    regime_threshold = float(model_cfg["regime_threshold"])

    alpha = float(conf_cfg["alpha"])
    calib_window = int(conf_cfg["calib_window"])
    vol_power = float(conf_cfg["vol_power"])
    vol_floor = float(conf_cfg["vol_floor"])

    model_factory = get_model_factory(active_model, alpha=reg_alpha)

    metrics_by_horizon: dict[str, dict[str, object]] = {}
    all_oos_frames: list[pd.DataFrame] = []
    summary_plot_rows: list[dict[str, float]] = []
    primary_oos_df: pd.DataFrame | None = None

    print(
        f"=== Multi-Horizon Purged Walk-Forward Benchmark "
        f"(Active Model: {active_model}, refit_every={refit_every}) ==="
    )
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

        m_naive = evaluate_point_forecasts(oos_naive)
        m_model = evaluate_point_forecasts(oos_model)

        y = oos_model[TARGET_COLUMN].to_numpy(dtype=float)
        p_model = oos_model["pred_log_return"].to_numpy(dtype=float)
        vol = oos_model["rolling_vol_14"].to_numpy(dtype=float)
        prev_price = oos_model["prev_price"].to_numpy(dtype=float)

        ae_diff = np.abs(y) - np.abs(y - p_model)
        se_diff = (y**2) - ((y - p_model) ** 2)
        _, dm_p_ae = diebold_mariano_hac(ae_diff, horizon=h)
        _, dm_p_se = diebold_mariano_hac(se_diff, horizon=h)

        indep_diff = ae_diff[::h]
        _, indep_p = stats.ttest_1samp(indep_diff, 0.0)

        nz = y != 0.0
        always_down_pct = float(np.mean(y[nz] < 0.0) * 100.0)
        mae_change_pct = (
            (m_model["ret_mae"] - m_naive["ret_mae"]) / m_naive["ret_mae"] * 100.0
        )

        lo_model, hi_model = rolling_conformal_intervals(
            y_true=y,
            y_pred=p_model,
            volatility=vol,
            alpha=alpha,
            calib_window=calib_window,
            vol_power=vol_power,
            vol_floor=vol_floor,
            horizon=h,
        )
        conf_model = evaluate_conformal_intervals(
            y_true=y,
            lower=lo_model,
            upper=hi_model,
            prev_price=prev_price,
            volatility=vol,
            alpha=alpha,
        )

        lo_naive, hi_naive = rolling_conformal_intervals(
            y_true=y,
            y_pred=np.zeros_like(y),
            volatility=vol,
            alpha=alpha,
            calib_window=calib_window,
            vol_power=vol_power,
            vol_floor=vol_floor,
            horizon=h,
        )
        conf_naive = evaluate_conformal_intervals(
            y_true=y,
            lower=lo_naive,
            upper=hi_naive,
            prev_price=prev_price,
            volatility=vol,
            alpha=alpha,
        )

        span_stats = compute_calendar_span_stats(oos_model, horizon=h)

        oos_model = oos_model.copy()
        oos_model["model_name"] = active_model
        oos_model["horizon_obs_days"] = h
        oos_model["lower_ret"] = lo_model
        oos_model["upper_ret"] = hi_model
        oos_model["lower_price"] = prev_price * np.exp(lo_model)
        oos_model["upper_price"] = prev_price * np.exp(hi_model)
        oos_model["regime"] = classify_market_regime(
            oos_model["pred_log_return"],
            threshold=regime_threshold,
        )
        all_oos_frames.append(oos_model)
        if h == primary_horizon:
            primary_oos_df = oos_model

        metrics_by_horizon[f"h{h}d"] = {
            "active_model": active_model,
            "horizon_obs_days": h,
            "calendar_span": span_stats,
            "point_forecasts": {
                "naive_persistence": {
                    k: (None if np.isnan(v) else round(v, 6)) for k, v in m_naive.items()
                },
                "active_model": {
                    k: (None if np.isnan(v) else round(v, 6)) for k, v in m_model.items()
                },
                "mae_change_pct": round(mae_change_pct, 3),
                "always_down_base_rate_pct": round(always_down_pct, 3),
                "dm_hac_pvalue_ae": round(dm_p_ae, 6),
                "dm_hac_pvalue_se": round(dm_p_se, 6),
                "independent_blocks_n": len(indep_diff),
                "independent_ttest_pvalue_ae": round(float(indep_p), 6),
            },
            "conformal_intervals": {
                "vol_power": vol_power,
                "naive_persistence": {k: round(v, 6) for k, v in conf_naive.items()},
                "active_model": {k: round(v, 6) for k, v in conf_model.items()},
            },
        }

        summary_plot_rows.append(
            {
                "horizon": float(h),
                "naive_mae": m_naive["ret_mae"],
                "model_mae": m_model["ret_mae"],
                "mae_change_pct": mae_change_pct,
                "always_down_pct": always_down_pct,
                "model_dir_pct": m_model["directional_acc_pct"],
            }
        )

        print(
            f"h={h} obs days (mean {span_stats['mean_days']:.2f} cal days) | "
            f"Naive MAE={m_naive['ret_mae']:.5f} -> {active_model} MAE={m_model['ret_mae']:.5f} "
            f"({mae_change_pct:+.2f}%, HAC p={dm_p_ae:.4f}, Indep p={indep_p:.4f}) | "
            f"Dir={m_model['directional_acc_pct']:.1f}% (Down={always_down_pct:.1f}%) | "
            f"Conf80 Cov={conf_model['coverage_pct']:.1f}% "
            f"(L={conf_model['low_vol_coverage_pct']:.1f}%, "
            f"H={conf_model['high_vol_coverage_pct']:.1f}%) | "
            f"Winkler={conf_model['winkler_score']:.4f} "
            f"(Naive={conf_naive['winkler_score']:.4f})"
        )

    combined_oos = pd.concat(all_oos_frames, ignore_index=True)
    preds_path = Path(data_cfg["predictions_path"])
    preds_path.parent.mkdir(parents=True, exist_ok=True)
    combined_oos.to_csv(preds_path, index=False)

    if primary_oos_df is None:
        raise RuntimeError("Primary horizon predictions were not generated.")

    primary_fig_path = Path(report_cfg["figure_path"])
    save_primary_conformal_figure(
        primary_oos_df,
        output_path=primary_fig_path,
        model_name=active_model,
        horizon=primary_horizon,
        alpha=alpha,
        vol_power=vol_power,
    )

    summary_fig_path = Path(report_cfg["multihorizon_figure_path"])
    save_multihorizon_summary_figure(
        summary_plot_rows,
        model_name=active_model,
        output_path=summary_fig_path,
    )

    metrics_path = Path(report_cfg["metrics_path"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(metrics_by_horizon, indent=2) + "\n", encoding="utf-8"
    )

    print(f"\nSaved unified multi-horizon predictions to {preds_path}")
    print(f"Saved metrics to {metrics_path}")
    print(f"Saved primary conformal figure to {primary_fig_path}")
    print(f"Saved multi-horizon summary figure to {summary_fig_path}")

def main() -> None:
    """CLI entrypoint for the multi-horizon walk-forward backtest stage."""
    parser = argparse.ArgumentParser(description="Run multi-horizon walk-forward backtest.")
    parser.add_argument(
        "--params",
        type=Path,
        default=DEFAULT_PARAMS_PATH,
        help="Path to pipeline parameters YAML file.",
    )
    args = parser.parse_args()
    run_train(args.params)

if __name__ == "__main__":
    main()