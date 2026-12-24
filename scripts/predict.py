import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml

from src.models.inference import assess_data_freshness, generate_live_forecasts

DEFAULT_PARAMS_PATH = Path("params.yaml")


def run_predict(
    params_path: Path = DEFAULT_PARAMS_PATH,
    as_of_date: str | None = None,
    strict_freshness: bool = False,
) -> dict[str, object]:
    """Run live multi-horizon inference and export a database-ready JSON payload."""
    with params_path.open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    data_cfg = params["data"]
    model_cfg = params["model"]
    conf_cfg = params["conformal"]
    report_cfg = params["reports"]
    inf_cfg = params.get("inference", {})

    daily_df = pd.read_csv(data_cfg["daily_path"], parse_dates=["date"])
    oos_df = pd.read_csv(
        data_cfg["predictions_path"],
        parse_dates=["date", "origin_date", "target_date"],
    )

    active_model = str(model_cfg["active_model"])
    horizons = [int(h) for h in model_cfg["horizons"]]
    max_age_days = int(inf_cfg.get("max_data_age_days", 3))

    forecasts = generate_live_forecasts(
        daily_df=daily_df,
        oos_df=oos_df,
        model_name=active_model,
        horizons=horizons,
        reg_alpha=float(model_cfg["reg_alpha"]),
        alpha=float(conf_cfg["alpha"]),
        calib_window=int(conf_cfg["calib_window"]),
        vol_power=float(conf_cfg["vol_power"]),
        vol_floor=float(conf_cfg["vol_floor"]),
        regime_threshold=float(model_cfg["regime_threshold"]),
    )

    origin_date = forecasts[0].origin_date
    freshness = assess_data_freshness(
        origin_date=origin_date,
        as_of_date=as_of_date,
        max_data_age_days=max_age_days,
    )

    payload: dict[str, object] = {
        "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "active_model": active_model,
        "primary_horizon_obs_days": int(model_cfg["primary_horizon"]),
        "data_freshness": freshness.to_dict(),
        "forecasts": [item.to_dict() for item in forecasts],
    }

    output_path = Path(report_cfg["latest_forecast_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"=== Live Multi-Horizon Forecast (Active Model: {active_model}) ===")
    if freshness.is_stale and freshness.warning is not None:
        print(f"[WARNING] {freshness.warning}")

    for fc in forecasts:
        pct_move = (fc.pred_price_idr / fc.origin_price_idr - 1.0) * 100.0
        print(
            f"h={fc.horizon_obs_days} obs days (est. {fc.estimated_target_date}) | "
            f"Last={fc.origin_price_idr:,.0f} -> Pred={fc.pred_price_idr:,.0f} "
            f"({pct_move:+.2f}%) | "
            f"80% Band=[{fc.lower_price_idr:,.0f}, {fc.upper_price_idr:,.0f}] "
            f"(Width={fc.band_width_pct:.1f}%) | Regime={fc.regime.upper()}"
        )
    print(f"\nSaved latest forecast payload to {output_path}")

    if strict_freshness and freshness.is_stale:
        raise RuntimeError(freshness.warning or "Input data is stale.")

    return payload


def main() -> None:
    """CLI entrypoint for live multi-horizon inference."""
    parser = argparse.ArgumentParser(description="Run live multi-horizon BGL inference.")
    parser.add_argument(
        "--params",
        type=Path,
        default=DEFAULT_PARAMS_PATH,
        help="Path to pipeline parameters YAML file.",
    )
    parser.add_argument(
        "--as-of-date",
        type=str,
        default=None,
        help="Optional reference date (YYYY-MM-DD) for deterministic staleness checks.",
    )
    parser.add_argument(
        "--strict-freshness",
        action="store_true",
        help="Exit non-zero if the latest observed market date exceeds max_data_age_days.",
    )
    args = parser.parse_args()
    try:
        run_predict(
            params_path=args.params,
            as_of_date=args.as_of_date,
            strict_freshness=args.strict_freshness,
        )
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()