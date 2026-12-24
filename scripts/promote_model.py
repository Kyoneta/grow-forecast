import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import stats

from src.evaluation.conformal import evaluate_conformal_intervals, rolling_conformal_intervals
from src.evaluation.promotion import (
    CandidateMetrics,
    PromotionThresholds,
    compute_winkler_scores,
    evaluate_promotion_gate,
)
from src.evaluation.walk_forward import (
    diebold_mariano_hac,
    evaluate_point_forecasts,
    run_walk_forward,
)
from src.features.build_features import FEATURE_COLUMNS, TARGET_COLUMN
from src.models.forecasters import get_model_factory

PARAMS_PATH = Path("params.yaml")
REPORT_JSON_PATH = Path("reports/challenger_benchmark.json")
FIGURE_PATH = Path("reports/figures/hypothesis_b_challengers.png")

CHAMPION_NAME = "compact_ridge_v1"
CHALLENGER_SPECS: list[tuple[str, int]] = [
    ("huber_robust", 7),
    ("hgb_l1_shallow", 7),
    ("hgb_l2_shallow", 7),
]


def save_challenger_figure(
    primary_rows: list[dict[str, object]],
    primary_horizon: int,
    output_path: Path,
) -> None:
    """Save side-by-side MAE and Conformal Winkler comparison at primary horizon."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(primary_rows)
    labels = [str(m).replace("_", "\n") for m in df["model_name"]]
    colors = ["#2563eb", "#0f766e", "#f59e0b", "#dc2626"][: len(df)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6))

    x = np.arange(len(df))
    ax1.bar(x, df["ret_mae"] * 100.0, color=colors, width=0.55)
    for idx, val in enumerate(df["ret_mae"] * 100.0):
        ax1.text(
            idx,
            val + 0.08,
            f"{val:.3f}%",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, float(df["ret_mae"].max() * 100.0) * 1.18)
    ax1.set_ylabel("Out-of-Sample Log-Return MAE (%)")
    ax1.set_title(f"Point Forecast MAE (h={primary_horizon} Obs Days)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2.bar(x, df["winkler_score"], color=colors, width=0.55)
    for idx, row in df.iterrows():
        status = (
            "CHAMP"
            if row["model_name"] == CHAMPION_NAME
            else ("PASS" if row["promoted"] else "REJECT")
        )
        ax2.text(
            idx,
            float(row["winkler_score"]) + 0.005,
            f"{float(row['winkler_score']):.4f}\n({status})",
            ha="center",
            fontsize=8.0,
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(0, float(df["winkler_score"].max()) * 1.22)
    ax2.set_ylabel("Conformal Winkler Score (Lower Is Better)")
    ax2.set_title(f"80% Conformal Quality & Gate Verdict (h={primary_horizon} Obs Days)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Benchmark challengers against Champion Ridge V1 and apply promotion gates."""
    with PARAMS_PATH.open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    data_cfg = params["data"]
    model_cfg = params["model"]
    conf_cfg = params["conformal"]

    feature_df = pd.read_csv(data_cfg["features_path"], parse_dates=["date"])
    horizons = [int(h) for h in model_cfg["horizons"]]
    primary_horizon = int(model_cfg["primary_horizon"])
    ridge_alpha = float(model_cfg["ridge_alpha"])
    min_train_size = int(model_cfg["min_train_size"])

    alpha = float(conf_cfg["alpha"])
    calib_window = int(conf_cfg["calib_window"])
    vol_power = float(conf_cfg["vol_power"])
    vol_floor = float(conf_cfg["vol_floor"])

    thresholds = PromotionThresholds()
    all_specs = [(CHAMPION_NAME, int(model_cfg["refit_every"])), *CHALLENGER_SPECS]

    horizons_report: dict[str, dict[str, dict[str, object]]] = {}
    decisions_report: dict[str, dict[str, object]] = {}
    primary_plot_rows: list[dict[str, object]] = []

    print("=== Hypothesis B: Challenger Benchmark & Automated Promotion Gate ===")
    for h in horizons:
        print(f"\n--- Horizon h = {h} obs days ---")
        horizon_entries: dict[str, dict[str, object]] = {}

        oos_champ = run_walk_forward(
            feature_df=feature_df,
            feature_columns=FEATURE_COLUMNS,
            model_factory=get_model_factory(CHAMPION_NAME, alpha=ridge_alpha),
            min_train_size=min_train_size,
            refit_every=int(model_cfg["refit_every"]),
            horizon=h,
        )
        y = oos_champ[TARGET_COLUMN].to_numpy(dtype=float)
        p_champ = oos_champ["pred_log_return"].to_numpy(dtype=float)
        vol = oos_champ["rolling_vol_14"].to_numpy(dtype=float)
        prev_price = oos_champ["prev_price"].to_numpy(dtype=float)

        lo_c, hi_c = rolling_conformal_intervals(
            y_true=y,
            y_pred=p_champ,
            volatility=vol,
            alpha=alpha,
            calib_window=calib_window,
            vol_power=vol_power,
            vol_floor=vol_floor,
            horizon=h,
        )
        wink_c_arr = compute_winkler_scores(y, lo_c, hi_c, alpha=alpha)

        champion_candidate: CandidateMetrics | None = None

        for model_name, refit_every in all_specs:
            if model_name == CHAMPION_NAME:
                oos = oos_champ
                lo, hi = lo_c, hi_c
                wink_arr = wink_c_arr
            else:
                oos = run_walk_forward(
                    feature_df=feature_df,
                    feature_columns=FEATURE_COLUMNS,
                    model_factory=get_model_factory(model_name, alpha=ridge_alpha),
                    min_train_size=min_train_size,
                    refit_every=refit_every,
                    horizon=h,
                )
                p = oos["pred_log_return"].to_numpy(dtype=float)
                lo, hi = rolling_conformal_intervals(
                    y_true=y,
                    y_pred=p,
                    volatility=vol,
                    alpha=alpha,
                    calib_window=calib_window,
                    vol_power=vol_power,
                    vol_floor=vol_floor,
                    horizon=h,
                )
                wink_arr = compute_winkler_scores(y, lo, hi, alpha=alpha)

            p = oos["pred_log_return"].to_numpy(dtype=float)
            pt = evaluate_point_forecasts(oos)
            cf = evaluate_conformal_intervals(y, lo, hi, prev_price, vol, alpha=alpha)

            ae_vs_naive = np.abs(y) - np.abs(y - p)
            _, indep_p_naive = stats.ttest_1samp(ae_vs_naive[::h], 0.0)

            if model_name == CHAMPION_NAME:
                dm_p_mae = 1.0
                dm_p_rmse = 1.0
                dm_p_wink = 1.0
            else:
                _, dm_p_mae = diebold_mariano_hac(
                    np.abs(y - p_champ) - np.abs(y - p), horizon=h
                )
                _, dm_p_rmse = diebold_mariano_hac(
                    ((y - p_champ) ** 2) - ((y - p) ** 2), horizon=h
                )
                _, dm_p_wink = diebold_mariano_hac(wink_c_arr - wink_arr, horizon=h)

            cand = CandidateMetrics(
                model_name=model_name,
                ret_mae=pt["ret_mae"],
                ret_rmse=pt["ret_rmse"],
                winkler_score=cf["winkler_score"],
                coverage_pct=cf["coverage_pct"],
                indep_pvalue_vs_naive=float(indep_p_naive),
                dm_pvalue_mae_vs_champion=dm_p_mae,
                dm_pvalue_winkler_vs_champion=dm_p_wink,
            )

            if model_name == CHAMPION_NAME:
                champion_candidate = cand

            horizon_entries[model_name] = {
                "refit_every": refit_every,
                "ret_mae": round(pt["ret_mae"], 6),
                "ret_rmse": round(pt["ret_rmse"], 6),
                "directional_acc_pct": round(pt["directional_acc_pct"], 3),
                "coverage_pct": round(cf["coverage_pct"], 3),
                "low_vol_coverage_pct": round(cf["low_vol_coverage_pct"], 3),
                "high_vol_coverage_pct": round(cf["high_vol_coverage_pct"], 3),
                "avg_band_width_pct": round(cf["avg_band_width_pct"], 3),
                "winkler_score": round(cf["winkler_score"], 6),
                "indep_pvalue_vs_naive": round(float(indep_p_naive), 6),
                "dm_pvalue_mae_vs_champion": round(dm_p_mae, 6),
                "dm_pvalue_rmse_vs_champion": round(dm_p_rmse, 6),
                "dm_pvalue_winkler_vs_champion": round(dm_p_wink, 6),
            }

            print(
                f"  {model_name:18s} | MAE={pt['ret_mae']:.5f} (vsC p={dm_p_mae:.3f}) | "
                f"RMSE={pt['ret_rmse']:.5f} (p={dm_p_rmse:.3f}) | "
                f"Cov={cf['coverage_pct']:.1f}% | "
                f"Winkler={cf['winkler_score']:.4f} (vsC p={dm_p_wink:.4f}) | "
                f"IndepVsNaive p={indep_p_naive:.4f}"
            )

            if h == primary_horizon:
                if model_name == CHAMPION_NAME:
                    promoted_flag = False
                else:
                    if champion_candidate is None:
                        raise RuntimeError("Champion metrics must be computed first.")
                    decision = evaluate_promotion_gate(
                        champion=champion_candidate,
                        challenger=cand,
                        thresholds=thresholds,
                    )
                    promoted_flag = decision.promoted
                    decisions_report[model_name] = decision.to_dict()

                primary_plot_rows.append(
                    {
                        "model_name": model_name,
                        "ret_mae": pt["ret_mae"],
                        "winkler_score": cf["winkler_score"],
                        "promoted": promoted_flag,
                    }
                )

        horizons_report[f"h{h}d"] = horizon_entries

    print(f"\n=== Promotion Gate Summary (Primary Horizon: h={primary_horizon} obs days) ===")
    for model_name, dec in decisions_report.items():
        status = "PROMOTED" if dec["promoted"] else "REJECTED"
        print(f"  {model_name:18s} -> {status}")
        reasons = dec["failed_reasons"]
        if isinstance(reasons, list):
            for reason in reasons:
                print(f"      - {reason}")

    benchmark_report = {
        "champion": CHAMPION_NAME,
        "primary_horizon_obs_days": primary_horizon,
        "horizons": horizons_report,
        "promotion_decisions": decisions_report,
    }
    REPORT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON_PATH.write_text(
        json.dumps(benchmark_report, indent=2) + "\n", encoding="utf-8"
    )
    save_challenger_figure(primary_plot_rows, primary_horizon, FIGURE_PATH)
    print(f"\nSaved challenger report to {REPORT_JSON_PATH}")
    print(f"Saved challenger chart to {FIGURE_PATH}")


if __name__ == "__main__":
    main()