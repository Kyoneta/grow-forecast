from pathlib import Path

import pandas as pd
import yaml

from src.features.build_features import build_features

PARAMS_PATH = Path("params.yaml")


def main() -> None:
    """Build strictly causal lag, microstructure, and cyclical calendar features."""
    with PARAMS_PATH.open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    data_cfg = params["data"]
    daily_df = pd.read_csv(data_cfg["daily_path"], parse_dates=["date"])
    feature_df = build_features(daily_df)

    output_path = Path(data_cfg["features_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_csv(output_path, index=False)
    print(f"Saved {len(feature_df)} feature rows to {output_path}")


if __name__ == "__main__":
    main()