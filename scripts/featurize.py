import argparse
from pathlib import Path

import pandas as pd
import yaml

from src.features.build_features import build_features

DEFAULT_PARAMS_PATH = Path("params.yaml")


def run_featurize(params_path: Path = DEFAULT_PARAMS_PATH) -> None:
    """Build strictly causal lag, microstructure, and cyclical calendar features."""
    with params_path.open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    data_cfg = params["data"]
    daily_df = pd.read_csv(data_cfg["daily_path"], parse_dates=["date"])
    feature_df = build_features(daily_df)

    output_path = Path(data_cfg["features_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_csv(output_path, index=False)
    print(f"Saved {len(feature_df)} feature rows to {output_path}")


def main() -> None:
    """CLI entrypoint for the featurize stage."""
    parser = argparse.ArgumentParser(description="Build causal BGL forecasting features.")
    parser.add_argument(
        "--params",
        type=Path,
        default=DEFAULT_PARAMS_PATH,
        help="Path to pipeline parameters YAML file.",
    )
    args = parser.parse_args()
    run_featurize(args.params)


if __name__ == "__main__":
    main()