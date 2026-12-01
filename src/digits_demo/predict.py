"""Run the trained model on a CSV and write predictions.

Usage (from the repo root, with the conda env active):
    python -m digits_demo.predict \
        --input data/sample_input.csv \
        --output outputs/predictions.csv \
        --config configs/default.yaml

Output CSV columns: <id_column>, predicted_label, confidence

Exit codes: 0 = success, 2 = expected/fixable error (bad input, missing model), 1 = bug.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score

from digits_demo.config import DEFAULT_CONFIG, Config, load_config
from digits_demo.data import read_input_csv, validate_features
from digits_demo.errors import ModelArtifactError, ProjectError
from digits_demo.logging_config import setup_logging
from digits_demo.reproducibility import log_run_info, run_info
from digits_demo.train import METADATA_FILE, MODEL_FILE

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, type=Path, help="CSV file to score.")
    parser.add_argument("--output", required=True, type=Path, help="Where to write predictions.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Path to YAML config.")
    return parser.parse_args(argv)


def load_model(model_dir: Path):
    """Load the model and its metadata, checking both exist first.

    Security note: joblib/pickle files can execute code when loaded.
    Only load model files produced by this team.
    """
    model_path, meta_path = model_dir / MODEL_FILE, model_dir / METADATA_FILE
    for path in (model_path, meta_path):
        if not path.is_file():
            raise ModelArtifactError(
                f"Model artifact not found: {path}. Run `python -m digits_demo.train` first."
            )

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    trained_with = metadata["versions"]["scikit-learn"]
    if trained_with != sklearn.__version__:
        logger.warning(
            "Model was trained with scikit-learn %s but %s is installed. Results may differ "
            "or loading may fail. Recreate the env from environment.yml.",
            trained_with,
            sklearn.__version__,
        )
    model = joblib.load(model_path)
    logger.info(
        "Loaded model from run %s (trained %s, test accuracy %.4f)",
        metadata["run_id"],
        metadata["timestamp_utc"],
        metadata["metrics"]["test_accuracy"],
    )
    return model, metadata


def predict(config: Config, input_path: Path, output_path: Path) -> pd.DataFrame:
    log_run_info(run_info())

    # Fail fast: check the model and the input BEFORE doing any work.
    model, metadata = load_model(config.model_dir)
    feature_columns = metadata["feature_columns"]

    df = read_input_csv(input_path)
    validate_features(df, feature_columns, config.id_column)

    X = df[feature_columns]
    probabilities = model.predict_proba(X)
    predictions = pd.DataFrame(
        {
            config.id_column: df[config.id_column],
            "predicted_label": model.classes_[probabilities.argmax(axis=1)],
            "confidence": probabilities.max(axis=1).round(4),
        }
    )

    # Optional sanity check when the input happens to include true labels.
    if config.label_column in df.columns:
        acc = accuracy_score(df[config.label_column], predictions["predicted_label"])
        logger.info("Accuracy against '%s' column: %.4f", config.label_column, acc)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False)
    logger.info("Wrote %d predictions to %s", len(predictions), output_path)
    return predictions


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging()
    try:
        predict(load_config(args.config), args.input, args.output)
    except ProjectError as exc:
        logger.error("%s", exc)
        return 2
    except Exception:
        logger.exception("Unexpected error during prediction")
        return 1
    logger.info("Prediction finished successfully")
    return 0


if __name__ == "__main__":
    sys.exit(main())
