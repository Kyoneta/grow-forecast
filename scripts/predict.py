import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml

from src.models.inference import generate_live_forecasts

PARAMS_PATH = Path("params.yaml")


def main() -> None:
    """Run live multi-horizon inference and export a database-ready JSON payload."""
    with PARAMS_PATH.open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    data_cfg = params["data"]
    model_cfg = params["model"]
    conf_cfg = params["conformal"]
    report_cfg = params["reports"]

    daily_df = pd.read_csv(data_cfg["daily_path"], parse_dates=["date"])
    oos_df = pd.read_csv(
        data_cfg["predictions_path"],
        parse_dates=["date", "origin_date", "target_date"],
    )

    active_model = str(model_cfg["active_model"])
    horizons = [int(h) for h in model_cfg["horizons"]]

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

    payload = {
        "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "active_model": active_model,
        "primary_horizon_obs_days": int(model_cfg["primary_horizon"]),
        "forecasts": [item.to_dict() for item in forecasts],
    }

    output_path = Path(report_cfg["latest_forecast_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"=== Live Multi-Horizon Forecast (Active Model: {active_model}) ===")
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


if __name__ == "__main__":
    main()