import json
from pathlib import Path

import pytest
import yaml

from scripts.featurize import run_featurize
from scripts.predict import run_predict
from scripts.prepare import run_prepare
from scripts.train import run_train
from src.models.inference import assess_data_freshness

SAMPLE_CSV_PATH = Path("data/sample/bgl_prices_sample.csv")


def test_assess_data_freshness_boundaries() -> None:
    """Verify freshness SLA flags stale inputs only when age exceeds max_data_age_days."""
    fresh = assess_data_freshness("2026-12-22", as_of_date="2026-12-25", max_data_age_days=3)
    assert fresh.data_age_days == 3
    assert fresh.is_stale is False
    assert fresh.warning is None

    stale = assess_data_freshness("2026-12-21", as_of_date="2026-12-25", max_data_age_days=3)
    assert stale.data_age_days == 4
    assert stale.is_stale is True
    assert stale.warning is not None
    assert "stale" in stale.warning.lower()


def test_end_to_end_sample_pipeline_runs_in_isolation(tmp_path: Path) -> None:
    """Verify all 4 pipeline stages execute cleanly on the committed sample dataset."""
    assert SAMPLE_CSV_PATH.exists(), "Committed synthetic sample CSV is missing."

    out_dir = tmp_path / "demo_run"
    params = {
        "data": {
            "raw_path": str(SAMPLE_CSV_PATH),
            "daily_path": str(out_dir / "daily_bgl.csv"),
            "features_path": str(out_dir / "features_bgl.csv"),
            "predictions_path": str(out_dir / "oos_predictions.csv"),
            "min_date": "2023-12-20",
            "clean_only": True,
        },
        "model": {
            "active_model": "huber_robust",
            "horizons": [1, 3, 7],
            "primary_horizon": 3,
            "reg_alpha": 300.0,
            "min_train_size": 180,
            "refit_every": 7,
            "regime_threshold": 0.005,
        },
        "conformal": {
            "alpha": 0.20,
            "calib_window": 60,
            "vol_power": 0.25,
            "vol_floor": 0.005,
        },
        "inference": {
            "max_data_age_days": 3,
        },
        "reports": {
            "metrics_path": str(out_dir / "metrics.json"),
            "figure_path": str(out_dir / "walkforward_conformal.png"),
            "multihorizon_figure_path": str(out_dir / "multihorizon_benchmark.png"),
            "latest_forecast_path": str(out_dir / "latest_forecast.json"),
        },
    }
    params_file = tmp_path / "params.test.yaml"
    params_file.write_text(yaml.safe_dump(params), encoding="utf-8")

    run_prepare(params_file)
    run_featurize(params_file)
    run_train(params_file)
    payload = run_predict(params_file, as_of_date="2026-12-25", strict_freshness=False)

    assert (out_dir / "metrics.json").exists()
    assert (out_dir / "walkforward_conformal.png").exists()
    assert (out_dir / "multihorizon_benchmark.png").exists()
    assert (out_dir / "latest_forecast.json").exists()

    saved = json.loads((out_dir / "latest_forecast.json").read_text(encoding="utf-8"))
    assert len(saved["forecasts"]) == 3
    assert saved["data_freshness"]["is_stale"] is True
    assert payload["active_model"] == "huber_robust"

    with pytest.raises(RuntimeError, match="stale"):
        run_predict(params_file, as_of_date="2026-12-25", strict_freshness=True)

    origin_date = str(saved["data_freshness"]["origin_date"])
    fresh_payload = run_predict(
        params_file, as_of_date=origin_date, strict_freshness=True
    )
    freshness = fresh_payload["data_freshness"]
    assert isinstance(freshness, dict)
    assert freshness["is_stale"] is False
    assert freshness["data_age_days"] == 0