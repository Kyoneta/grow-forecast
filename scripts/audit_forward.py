import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from src.data.loader import load_daily_market_data
from src.evaluation.monitoring import (
    evaluate_frozen_origin_forecasts,
    run_prospective_forward_audit,
)

DEFAULT_PARAMS_PATH = Path("params.yaml")
DEFAULT_LOCKED_PATH = Path("reports/locked_forecast_2026_12_04.json")
DEFAULT_AUDIT_JSON_PATH = Path("reports/forward_audit.json")
DEFAULT_AUDIT_FIG_PATH = Path("reports/figures/forward_audit.png")


def save_forward_audit_figure(
    prospective_df: pd.DataFrame,
    cutoff_date: str,
    model_name: str,
    horizon: int,
    target_cov_pct: float,
    output_path: Path,
) -> None:
    """Plot realized prices against prospective point forecasts and conformal bands."""
    if prospective_df.empty:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = prospective_df.copy()
    display_name = model_name.replace("_", " ").title()

    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    ax.fill_between(
        df["target_date"],
        df["lower_price"] / 1000.0,
        df["upper_price"] / 1000.0,
        color="#93c5fd",
        alpha=0.45,
        label=f"{target_cov_pct:.0f}% Damped Conformal Band",
    )
    ax.plot(
        df["target_date"],
        df["target_price"] / 1000.0,
        color="#0f172a",
        linewidth=1.8,
        marker="o",
        markersize=4,
        label="Actual Realized Mid-Price",
    )
    ax.plot(
        df["target_date"],
        df["pred_price"] / 1000.0,
        color="#2563eb",
        linewidth=1.3,
        linestyle="--",
        label=f"{display_name} (h={horizon} obs days)",
    )

    misses = df[~df["covered"]]
    if not misses.empty:
        ax.scatter(
            misses["target_date"],
            misses["target_price"] / 1000.0,
            color="#dc2626",
            s=42,
            zorder=6,
            label=f"Outside Band ({len(misses)}/{len(df)})",
        )

    cov_pct = float(df["covered"].mean() * 100.0)
    ax.set_ylabel("BGL Mid-Price (IDR '000)")
    ax.set_xlabel("Realized Target Date")
    ax.set_title(
        f"Prospective Forward Audit (Origins >= {cutoff_date}, h={horizon} obs days | "
        f"Coverage: {int(df['covered'].sum())}/{len(df)} = {cov_pct:.1f}%)"
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=8.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    plt.xticks(rotation=25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def run_forward_audit(
    params_path: Path = DEFAULT_PARAMS_PATH,
    cutoff_date: str = "2026-12-04",
    locked_forecast_path: Path | None = DEFAULT_LOCKED_PATH,
    output_json_path: Path = DEFAULT_AUDIT_JSON_PATH,
    output_fig_path: Path = DEFAULT_AUDIT_FIG_PATH,
) -> dict[str, object]:
    """Execute both frozen-origin and rolling prospective post-deployment audits."""
    with params_path.open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    data_cfg = params["data"]
    model_cfg = params["model"]
    conf_cfg = params["conformal"]

    daily_df = load_daily_market_data(
        filepath=data_cfg["raw_path"],
        min_date=data_cfg["min_date"],
        clean_only=bool(data_cfg["clean_only"]),
    )

    active_model = str(model_cfg["active_model"])
    horizons = [int(h) for h in model_cfg["horizons"]]
    primary_horizon = int(model_cfg["primary_horizon"])
    alpha = float(conf_cfg["alpha"])

    frozen_checks = []
    if locked_forecast_path is not None and locked_forecast_path.exists():
        locked_payload = json.loads(locked_forecast_path.read_text(encoding="utf-8"))
        frozen_checks = evaluate_frozen_origin_forecasts(daily_df, locked_payload)

    prospective_summaries, prospective_frames = run_prospective_forward_audit(
        daily_df=daily_df,
        cutoff_date=cutoff_date,
        model_name=active_model,
        horizons=horizons,
        reg_alpha=float(model_cfg["reg_alpha"]),
        min_train_size=int(model_cfg["min_train_size"]),
        refit_every=int(model_cfg["refit_every"]),
        alpha=alpha,
        calib_window=int(conf_cfg["calib_window"]),
        vol_power=float(conf_cfg["vol_power"]),
        vol_floor=float(conf_cfg["vol_floor"]),
    )

    primary_df = prospective_frames.get(primary_horizon, pd.DataFrame())
    if not primary_df.empty:
        save_forward_audit_figure(
            prospective_df=primary_df,
            cutoff_date=cutoff_date,
            model_name=active_model,
            horizon=primary_horizon,
            target_cov_pct=(1.0 - alpha) * 100.0,
            output_path=output_fig_path,
        )

    report: dict[str, object] = {
        "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "active_model": active_model,
        "cutoff_date": cutoff_date,
        "latest_observed_date": pd.Timestamp(daily_df["date"].iloc[-1]).strftime("%Y-%m-%d"),
        "frozen_origin_audit": [item.to_dict() for item in frozen_checks],
        "prospective_rolling_audit": [item.to_dict() for item in prospective_summaries],
    }

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"=== Post-Deployment Forward Audit (Cutoff: {cutoff_date}, Model: {active_model}) ===")
    if frozen_checks:
        print("\n[1] Frozen Single-Origin Forecast Check:")
        for chk in frozen_checks:
            if chk.status != "realized":
                print(
                    f"  h={chk.horizon_obs_days} obs days | status=PENDING (not enough new days)"
                )
                continue
            hit_label = "IN BAND" if chk.covered else "MISS"
            print(
                f"  h={chk.horizon_obs_days} obs days (actual {chk.realized_target_date}, "
                f"{chk.actual_calendar_span_days}d) | Pred={chk.pred_price_idr:,.0f} vs "
                f"Actual={chk.actual_price_idr:,.0f} | "
                f"80% Band=[{chk.lower_price_idr:,.0f}, {chk.upper_price_idr:,.0f}] -> {hit_label}"
            )

    print("\n[2] Prospective Rolling Holdout (Origins >= Cutoff):")
    for row in prospective_summaries:
        if row.n_prospective == 0:
            print(f"  h={row.horizon_obs_days} obs days | n=0 (ingest newer quotes first)")
            continue
        print(
            f"  h={row.horizon_obs_days} obs days (n={row.n_prospective}, "
            f"{row.first_target_date}..{row.last_target_date}) | "
            f"Naive MAE={row.naive_ret_mae:.5f} -> Model MAE={row.model_ret_mae:.5f} "
            f"({row.mae_change_pct:+.2f}%) | Cov={row.covered_count}/{row.n_prospective} "
            f"({row.coverage_pct:.1f}%, 95% CI [{row.coverage_ci95_low_pct:.1f}%, "
            f"{row.coverage_ci95_high_pct:.1f}%], under-cov p={row.undercoverage_pvalue:.4f}) | "
            f"Winkler={row.model_winkler:.4f} (Naive={row.naive_winkler:.4f}) | "
            f"Status={row.status.upper()}"
        )

    print(f"\nSaved forward audit report to {output_json_path}")
    if not primary_df.empty:
        print(f"Saved forward audit figure to {output_fig_path}")
    return report


def main() -> None:
    """CLI entrypoint for prospective forward-time monitoring."""
    parser = argparse.ArgumentParser(
        description="Audit locked and rolling prospective forecasts on unseen post-cutoff data."
    )
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS_PATH)
    parser.add_argument(
        "--cutoff-date",
        type=str,
        default="2026-12-04",
        help="Freeze date (YYYY-MM-DD); only origins on or after this date are audited.",
    )
    parser.add_argument(
        "--locked-forecast",
        type=Path,
        default=DEFAULT_LOCKED_PATH,
        help="Path to frozen pre-ingestion latest_forecast.json snapshot.",
    )
    parser.add_argument("--output-json", type=Path, default=DEFAULT_AUDIT_JSON_PATH)
    parser.add_argument("--output-fig", type=Path, default=DEFAULT_AUDIT_FIG_PATH)
    args = parser.parse_args()

    run_forward_audit(
        params_path=args.params,
        cutoff_date=args.cutoff_date,
        locked_forecast_path=args.locked_forecast,
        output_json_path=args.output_json,
        output_fig_path=args.output_fig,
    )


if __name__ == "__main__":
    main()