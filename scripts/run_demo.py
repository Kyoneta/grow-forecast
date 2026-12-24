from pathlib import Path

from scripts.featurize import run_featurize
from scripts.predict import run_predict
from scripts.prepare import run_prepare
from scripts.train import run_train

SAMPLE_PARAMS_PATH = Path("params.sample.yaml")


def main() -> None:
    """Execute the full 4-stage pipeline on the committed synthetic sample dataset."""
    print(f"Running self-contained 4-stage demo using {SAMPLE_PARAMS_PATH}...\n")
    run_prepare(SAMPLE_PARAMS_PATH)
    run_featurize(SAMPLE_PARAMS_PATH)
    run_train(SAMPLE_PARAMS_PATH)
    run_predict(SAMPLE_PARAMS_PATH)
    print("\nDemo completed cleanly without modifying production reports or dvc.lock.")


if __name__ == "__main__":
    main()