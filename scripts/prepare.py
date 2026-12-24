from pathlib import Path

import yaml

from src.data.loader import load_daily_market_data

PARAMS_PATH = Path("params.yaml")


def main() -> None:
    """Load raw intraday BGL quotes and save daily aggregated market data."""
    with PARAMS_PATH.open("r", encoding="utf-8") as f:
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


if __name__ == "__main__":
    main()