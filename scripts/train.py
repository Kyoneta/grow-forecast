from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.loader import load_daily_market_data
from src.evaluation.conformal import (
    classify_market_regime,
    evaluate_conformal_intervals,
    rolling_conformal_intervals,
)
from src.evaluation.walk_forward import evaluate_point_forecasts, run_walk_forward
from src.features.build_features import FEATURE_COLUMNS, TARGET_COLUMN, build_features
from src.models.forecasters import NaivePersistenceModel, build_compact_ridge_v1

DATA_PATH = Path("data/raw/bgl_prices_clean.csv")
FIGURE_PATH = Path("reports/figures/walkforward_conformal_v1.png")
ALPHA = 0.20
CALIB_WINDOW = 60
MIN_TRAIN_SIZE = 180


def save_backtest_figure(eval_df: pd.DataFrame, output_path: Path) -> None:
    """Save diagnostic plot of 2026 conformal bands and full rolling coverage."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_df = eval_df.dropna(subset=["lower_price", "upper_price"]).copy()
    plot_df["covered"] = (plot_df[TARGET_COLUMN] >= plot_df["lower_ret"]) & (
        plot_df[TARGET_COLUMN] <= plot_df["upper_ret"]
    )
    plot_df["rolling_cov_60"] = plot_df["covered"].rolling(60, min_periods=30).mean() * 100.0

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
        label="80% Damped Vol-Scaled Conformal Band",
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
    ax1.set_title("Walk-Forward Ridge V1 + 80% Conformal Intervals (2026 Regime)")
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
    ax2.axhline(80.0, color="#dc2626", linestyle="--", linewidth=1.1, label="Target (80%)")
    ax2.fill_between(plot_df["date"], 75.0, 85.0, color="#e2e8f0", alpha=0.5)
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
    """Run full walk-forward benchmark comparing Naive Baseline vs Ridge V1."""
    daily_df = load_daily_market_data(DATA_PATH)
    feature_df = build_features(daily_df)

    models = {
        "Naive Persistence": NaivePersistenceModel,
        "Compact Ridge V1 (alpha=300)": lambda: build_compact_ridge_v1(alpha=300.0),
    }

    print("=== Point Forecast Benchmark (Walk-Forward Expanding Window) ===")
    oos_results: dict[str, pd.DataFrame] = {}
    for name, factory in models.items():
        oos = run_walk_forward(
            feature_df=feature_df,
            feature_columns=FEATURE_COLUMNS,
            model_factory=factory,
            min_train_size=MIN_TRAIN_SIZE,
        )
        oos_results[name] = oos
        metrics = evaluate_point_forecasts(oos, strict_next_day_only=False)
        print(
            f"{name:30s} | n={int(metrics['n_oos'])} | "
            f"Ret MAE={metrics['ret_mae']:.5f} | Ret RMSE={metrics['ret_rmse']:.5f} | "
            f"Price MAPE={metrics['price_mape_pct']:.3f}% | "
            f"DirAcc={metrics['directional_acc_pct']:.1f}%"
        )

    print("\n=== Conformal Interval Benchmark (Target Coverage = 80%) ===")
    ridge_oos = oos_results["Compact Ridge V1 (alpha=300)"].copy()
    for label, vol_power in [
        ("Unscaled (power=0.0)", 0.0),
        ("Damped Vol-Scaled (power=0.5)", 0.5),
        ("Linear Vol-Scaled (power=1.0)", 1.0),
    ]:
        lo, hi = rolling_conformal_intervals(
            y_true=ridge_oos[TARGET_COLUMN].to_numpy(),
            y_pred=ridge_oos["pred_log_return"].to_numpy(),
            volatility=ridge_oos["rolling_vol_14"].to_numpy(),
            alpha=ALPHA,
            calib_window=CALIB_WINDOW,
            vol_power=vol_power,
        )
        stats = evaluate_conformal_intervals(
            y_true=ridge_oos[TARGET_COLUMN].to_numpy(),
            lower=lo,
            upper=hi,
            prev_price=ridge_oos["prev_price"].to_numpy(),
            volatility=ridge_oos["rolling_vol_14"].to_numpy(),
            alpha=ALPHA,
        )
        print(
            f"{label:32s} | Cov={stats['coverage_pct']:.1f}% "
            f"(LowVol={stats['low_vol_coverage_pct']:.1f}%, "
            f"HighVol={stats['high_vol_coverage_pct']:.1f}%) | "
            f"Width={stats['avg_band_width_pct']:.2f}% | "
            f"Winkler={stats['winkler_score']:.5f}"
        )

        if vol_power == 0.5:
            ridge_oos["lower_ret"] = lo
            ridge_oos["upper_ret"] = hi
            ridge_oos["lower_price"] = ridge_oos["prev_price"] * np.exp(lo)
            ridge_oos["upper_price"] = ridge_oos["prev_price"] * np.exp(hi)
            ridge_oos["regime"] = classify_market_regime(ridge_oos["pred_log_return"])
            save_backtest_figure(ridge_oos, FIGURE_PATH)
            print(f"\nSaved diagnostic figure to {FIGURE_PATH}")


if __name__ == "__main__":
    main()