import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.evaluation.conformal import (
    classify_market_regime,
    evaluate_conformal_intervals,
    rolling_conformal_intervals,
)
from src.evaluation.walk_forward import evaluate_point_forecasts, run_walk_forward
from src.features.build_features import FEATURE_COLUMNS, TARGET_COLUMN
from src.models.forecasters import NaivePersistenceModel, build_compact_ridge_v1

PARAMS_PATH = Path("params.yaml")


def save_backtest_figure(eval_df: pd.DataFrame, output_path: Path, alpha: float) -> None:
    """Save diagnostic plot of 2026 conformal bands and full rolling coverage."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_df = eval_df.dropna(subset=["lower_price", "upper_price"]).copy()
    plot_df["covered"] = (plot_df[TARGET_COLUMN] >= plot_df["lower_ret"]) & (
        plot_df[TARGET_COLUMN] <= plot_df["upper_ret"]
    )
    plot_df["rolling_cov_60"] = plot_df["covered"].rolling(60, min_periods=30).mean() * 100.0
    target_pct = (1.0 - alpha) * 100.0

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 6.8), gridspec_kw={"height_ratios": [1.8, 1]}
    )

    sub26 = plot_df[plot_df["date"] >= "2026-01-01"]
    ax1.fill_between(
        sub26["date"],
        sub26["lower_price"] / 1000.0,
        sub26["upper_price"] / 1000.0,
        color="#93c5fd",
        alpha=0.45,
        label=f"{target_pct:.0f}% Damped Vol-Scaled Conformal Band",
    )
    ax1.plot(
        sub26["date"],
        sub26["price"] / 1000.0,
        color="#0f172a",
        linewidth=1.4,
        label="Actual Close Mid-Price",
    )
    ax1.plot(
        sub26["date"],
        sub26["pred_price"] / 1000.0,
        color="#2563eb",
        linewidth=1.0,
        linestyle="--",
        alpha=0.85,
        label="Ridge V1 Point Forecast",
    )
    misses = sub26[~sub26["covered"]]
    ax1.scatter(
        misses["date"],
        misses["price"] / 1000.0,
        color="#dc2626",
        s=16,
        zorder=5,
        label=f"Outside Band ({len(misses)}/{len(sub26)})",
    )
    ax1.set_yscale("log")
    ax1.set_ylabel("BGL Price (IDR '000, log)")
    ax1.set_title(f"Walk-Forward Ridge V1 + {target_pct:.0f}% Conformal Intervals (2026 Regime)")
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    ax2.plot(
        plot_df["date"],
        plot_df["rolling_cov_60"],
        color="#0f766e",
        linewidth=1.4,
        label="60-Day Rolling Empirical Coverage (%)",
    )
    ax2.axhline(
        target_pct,
        color="#dc2626",
        linestyle="--",
        linewidth=1.1,
        label=f"Target ({target_pct:.0f}%)",
    )
    ax2.fill_between(
        plot_df["date"], target_pct - 5.0, target_pct + 5.0, color="#e2e8f0", alpha=0.5
    )
    ax2.set_ylim(50, 100)
    ax2.set_ylabel("Coverage (%)")
    ax2.set_xlabel("Date")
    ax2.set_title("Rolling 60-Day Conformal Coverage Stability (Full OOS)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Run parameter-driven walk-forward backtest and export metrics and plots."""
    with PARAMS_PATH.open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    data_cfg = params["data"]
    model_cfg = params["model"]
    conf_cfg = params["conformal"]
    report_cfg = params["reports"]

    feature_df = pd.read_csv(data_cfg["features_path"], parse_dates=["date"])
    ridge_alpha = float(model_cfg["ridge_alpha"])
    min_train_size = int(model_cfg["min_train_size"])
    refit_every = int(model_cfg["refit_every"])

    models = {
        "naive_persistence": NaivePersistenceModel,
        "compact_ridge_v1": lambda: build_compact_ridge_v1(alpha=ridge_alpha),
    }

    print("=== Point Forecast Benchmark (Walk-Forward Expanding Window) ===")
    oos_results: dict[str, pd.DataFrame] = {}
    point_metrics_out: dict[str, dict[str, float | None]] = {}

    for key, factory in models.items():
        oos = run_walk_forward(
            feature_df=feature_df,
            feature_columns=FEATURE_COLUMNS,
            model_factory=factory,
            min_train_size=min_train_size,
            refit_every=refit_every,
        )
        oos_results[key] = oos
        metrics = evaluate_point_forecasts(oos, strict_next_day_only=False)
        point_metrics_out[key] = {
            k: (None if np.isnan(v) else round(v, 6)) for k, v in metrics.items()
        }
        print(
            f"{key:20s} | n={int(metrics['n_oos'])} | "
            f"Ret MAE={metrics['ret_mae']:.5f} | Ret RMSE={metrics['ret_rmse']:.5f} | "
            f"Price MAPE={metrics['price_mape_pct']:.3f}% | "
            f"DirAcc={metrics['directional_acc_pct']:.1f}%"
        )

    print("\n=== Conformal Interval Benchmark ===")
    ridge_oos = oos_results["compact_ridge_v1"].copy()
    alpha = float(conf_cfg["alpha"])
    calib_window = int(conf_cfg["calib_window"])
    vol_floor = float(conf_cfg["vol_floor"])
    active_vol_power = float(conf_cfg["vol_power"])

    conformal_metrics_out: dict[str, dict[str, float]] = {}
    selected_bounds: tuple[np.ndarray, np.ndarray] | None = None

    for key, power in [
        ("unscaled", 0.0),
        ("damped_vol_scaled", active_vol_power),
        ("linear_vol_scaled", 1.0),
    ]:
        lo, hi = rolling_conformal_intervals(
            y_true=ridge_oos[TARGET_COLUMN].to_numpy(),
            y_pred=ridge_oos["pred_log_return"].to_numpy(),
            volatility=ridge_oos["rolling_vol_14"].to_numpy(),
            alpha=alpha,
            calib_window=calib_window,
            vol_power=power,
            vol_floor=vol_floor,
        )
        stats = evaluate_conformal_intervals(
            y_true=ridge_oos[TARGET_COLUMN].to_numpy(),
            lower=lo,
            upper=hi,
            prev_price=ridge_oos["prev_price"].to_numpy(),
            volatility=ridge_oos["rolling_vol_14"].to_numpy(),
            alpha=alpha,
        )
        conformal_metrics_out[key] = {k: round(v, 6) for k, v in stats.items()}
        print(
            f"{key:20s} | Cov={stats['coverage_pct']:.1f}% "
            f"(LowVol={stats['low_vol_coverage_pct']:.1f}%, "
            f"HighVol={stats['high_vol_coverage_pct']:.1f}%) | "
            f"Width={stats['avg_band_width_pct']:.2f}% | "
            f"Winkler={stats['winkler_score']:.5f}"
        )
        if key == "damped_vol_scaled":
            selected_bounds = (lo, hi)

    if selected_bounds is None:
        raise RuntimeError("Selected conformal bounds were not computed.")

    lo_sel, hi_sel = selected_bounds
    ridge_oos["lower_ret"] = lo_sel
    ridge_oos["upper_ret"] = hi_sel
    ridge_oos["lower_price"] = ridge_oos["prev_price"] * np.exp(lo_sel)
    ridge_oos["upper_price"] = ridge_oos["prev_price"] * np.exp(hi_sel)
    ridge_oos["regime"] = classify_market_regime(
        ridge_oos["pred_log_return"],
        threshold=float(model_cfg["regime_threshold"]),
    )

    preds_path = Path(data_cfg["predictions_path"])
    preds_path.parent.mkdir(parents=True, exist_ok=True)
    ridge_oos.to_csv(preds_path, index=False)

    figure_path = Path(report_cfg["figure_path"])
    save_backtest_figure(ridge_oos, figure_path, alpha=alpha)

    metrics_payload = {
        "point_forecasts": point_metrics_out,
        "conformal_intervals": conformal_metrics_out,
    }
    metrics_path = Path(report_cfg["metrics_path"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")

    print(f"\nSaved predictions to {preds_path}")
    print(f"Saved metrics to {metrics_path}")
    print(f"Saved diagnostic figure to {figure_path}")


if __name__ == "__main__":
    main()