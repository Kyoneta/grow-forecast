import argparse
from pathlib import Path

import yaml

from src.data.loader import load_daily_market_data

DEFAULT_PARAMS_PATH = Path("params.yaml")


def run_prepare(params_path: Path = DEFAULT_PARAMS_PATH) -> None:
    """Load raw intraday BGL quotes and save daily aggregated market data."""
    with params_path.open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    data_cfg = params["data"]
    daily_df = load_daily_market_data(
        filepath=data_cfg["raw_path"],
        min_date=data_cfg["min_date"],
        clean_only=bool(data_cfg["clean_only"]),
    )

    output_path = Path(data_cfg["daily_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    daily_df.to_csv(output_path, index=False)
    print(f"Saved {len(daily_df)} daily rows to {output_path}")


def main() -> None:
    """CLI entrypoint for the prepare stage."""
    parser = argparse.ArgumentParser(description="Prepare daily BGL market dataset.")
    parser.add_argument(
        "--params",
        type=Path,
        default=DEFAULT_PARAMS_PATH,
        help="Path to pipeline parameters YAML file.",
    )
    args = parser.parse_args()
    run_prepare(args.params)


if __name__ == "__main__":
    main()