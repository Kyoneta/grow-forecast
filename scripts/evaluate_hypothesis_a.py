import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.data.loader import load_daily_market_data
from src.data.text_signals import (
    TEXT_FEATURE_COLUMNS,
    add_causal_text_features,
    aggregate_daily_text_signals,
    parse_raw_discord_log,
)
from src.evaluation.conformal import evaluate_conformal_intervals, rolling_conformal_intervals
from src.evaluation.walk_forward import (
    diebold_mariano_hac,
    evaluate_point_forecasts,
    run_walk_forward,
)
from src.features.build_features import FEATURE_COLUMNS, TARGET_COLUMN, build_features
from src.models.forecasters import NaivePersistenceModel, build_compact_ridge_v1

PRICE_PATH = Path("data/raw/bgl_prices_clean.csv")
RAW_TEXT_PATH = Path("data/raw/raw_bgl.txt")
METRICS_OUT = Path("reports/hypothesis_a_metrics.json")
FIGURE_OUT = Path("reports/figures/hypothesis_a_horizons.png")
HORIZONS = (1, 3, 7)
RIDGE_ALPHA = 300.0
MIN_TRAIN_SIZE = 180
CONFORMAL_ALPHA = 0.20
CONFORMAL_VOL_POWER = 0.25


def save_horizon_figure(summary_df: pd.DataFrame, output_path: Path) -> None:
    """Save bar comparison of MAE reduction and directional accuracy across horizons."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    x = np.arange(len(summary_df))
    width = 0.26

    ax1.bar(
        x - width,
        summary_df["naive_mae"] * 100.0,
        width=width,
        color="#94a3b8",
        label="Naive Persistence",
    )
    ax1.bar(
        x,
        summary_df["ridge_base_mae"] * 100.0,
        width=width,
        color="#2563eb",
        label="Ridge V1 (16 Price/Micro/Cal)",
    )
    ax1.bar(
        x + width,
        summary_df["ridge_text_mae"] * 100.0,
        width=width,
        color="#f59e0b",
        label="Ridge V1 + Text Shocks (21)",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{int(h)}-Day" for h in summary_df["horizon"]])
    ax1.set_ylabel("Out-of-Sample Log-Return MAE (%)")
    ax1.set_title("Purged Walk-Forward MAE by Horizon")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.5)

    ax2.bar(
        x - width / 2.0,
        summary_df["always_down_pct"],
        width=width,
        color="#cbd5e1",
        label="Always-Down Base Rate",
    )
    ax2.bar(
        x + width / 2.0,
        summary_df["ridge_base_dir_pct"],
        width=width,
        color="#0f766e",
        label="Ridge V1 Directional Acc.",
    )
    for idx, row in summary_df.iterrows():
        ax2.text(
            idx + width / 2.0,
            row["ridge_base_dir_pct"] + 1.2,
            f"{row['ridge_base_dir_pct']:.1f}%",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#0f766e",
        )
    ax2.set_ylim(0, 82)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{int(h)}-Day" for h in summary_df["horizon"]])
    ax2.set_ylabel("Directional Accuracy on Non-Zero Moves (%)")
    ax2.set_title("Directional Skill vs. Bear-Market Base Rate")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Run Hypothesis A ablation: text shock signals and 1d/3d/7d purged horizons."""
    daily_df = load_daily_market_data(PRICE_PATH)
    feature_df = build_features(daily_df)

    messages_df = parse_raw_discord_log(RAW_TEXT_PATH)
    daily_text_df = aggregate_daily_text_signals(messages_df)
    full_df = add_causal_text_features(feature_df, daily_text_df)
    text_plus_cols = FEATURE_COLUMNS + TEXT_FEATURE_COLUMNS

    results: dict[str, dict[str, float]] = {}
    plot_rows: list[dict[str, float]] = []

    print("=== Hypothesis A: Purged Multi-Horizon & Text Shock Ablation ===")
    for h in HORIZONS:
        oos_naive = run_walk_forward(
            full_df, FEATURE_COLUMNS, NaivePersistenceModel, MIN_TRAIN_SIZE, horizon=h
        )
        oos_base = run_walk_forward(
            full_df,
            FEATURE_COLUMNS,
            lambda: build_compact_ridge_v1(alpha=RIDGE_ALPHA),
            MIN_TRAIN_SIZE,
            horizon=h,
        )
        oos_text = run_walk_forward(
            full_df,
            text_plus_cols,
            lambda: build_compact_ridge_v1(alpha=RIDGE_ALPHA),
            MIN_TRAIN_SIZE,
            horizon=h,
        )

        m_naive = evaluate_point_forecasts(oos_naive)
        m_base = evaluate_point_forecasts(oos_base)
        m_text = evaluate_point_forecasts(oos_text)

        y = oos_base[TARGET_COLUMN].to_numpy(dtype=float)
        p_base = oos_base["pred_log_return"].to_numpy(dtype=float)
        p_text = oos_text["pred_log_return"].to_numpy(dtype=float)

        ae_diff_base = np.abs(y) - np.abs(y - p_base)
        _, dm_p_base = diebold_mariano_hac(ae_diff_base, horizon=h)
        _, dm_p_text = diebold_mariano_hac(
            np.abs(y - p_base) - np.abs(y - p_text), horizon=h
        )

        indep_diff = ae_diff_base[::h]
        _, indep_p = stats.ttest_1samp(indep_diff, 0.0)

        nz = y != 0.0
        always_down = float(np.mean(y[nz] < 0.0) * 100.0)

        lo, hi = rolling_conformal_intervals(
            y_true=y,
            y_pred=p_base,
            volatility=oos_base["rolling_vol_14"].to_numpy(dtype=float),
            alpha=CONFORMAL_ALPHA,
            calib_window=60,
            vol_power=CONFORMAL_VOL_POWER,
            horizon=h,
        )
        conf_stats = evaluate_conformal_intervals(
            y_true=y,
            lower=lo,
            upper=hi,
            prev_price=oos_base["prev_price"].to_numpy(dtype=float),
            volatility=oos_base["rolling_vol_14"].to_numpy(dtype=float),
            alpha=CONFORMAL_ALPHA,
        )

        mae_gain_pct = (m_base["ret_mae"] - m_naive["ret_mae"]) / m_naive["ret_mae"] * 100.0
        print(
            f"h={h}d | Naive MAE={m_naive['ret_mae']:.5f} | "
            f"Base MAE={m_base['ret_mae']:.5f} ({mae_gain_pct:+.2f}%, HAC p={dm_p_base:.4f}, "
            f"Indep p={indep_p:.4f}) | +Text MAE={m_text['ret_mae']:.5f} "
            f"(vsBase p={dm_p_text:.3f}) | Dir={m_base['directional_acc_pct']:.1f}% "
            f"(Down={always_down:.1f}%) | Conf80 Cov={conf_stats['coverage_pct']:.1f}% "
            f"Winkler={conf_stats['winkler_score']:.4f}"
        )

        row_dict = {
            "horizon": float(h),
            "n_oos": m_base["n_oos"],
            "n_independent": float(len(indep_diff)),
            "naive_mae": round(m_naive["ret_mae"], 6),
            "ridge_base_mae": round(m_base["ret_mae"], 6),
            "ridge_text_mae": round(m_text["ret_mae"], 6),
            "mae_change_pct": round(mae_gain_pct, 3),
            "dm_hac_pvalue_base_vs_naive": round(dm_p_base, 6),
            "indep_ttest_pvalue_base_vs_naive": round(float(indep_p), 6),
            "dm_hac_pvalue_text_vs_base": round(dm_p_text, 6),
            "always_down_pct": round(always_down, 3),
            "ridge_base_dir_pct": round(m_base["directional_acc_pct"], 3),
            "ridge_text_dir_pct": round(m_text["directional_acc_pct"], 3),
            "conformal_cov_pct": round(conf_stats["coverage_pct"], 3),
            "conformal_winkler": round(conf_stats["winkler_score"], 6),
        }
        results[f"h{h}d"] = row_dict
        plot_rows.append(row_dict)

    METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)
    METRICS_OUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    save_horizon_figure(pd.DataFrame(plot_rows), FIGURE_OUT)
    print(f"\nSaved metrics to {METRICS_OUT}")
    print(f"Saved figure to {FIGURE_OUT}")


if __name__ == "__main__":
    main()