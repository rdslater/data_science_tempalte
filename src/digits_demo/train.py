"""Train the model and save it with its metadata.

Usage (from the repo root, with the conda env active):
    python -m digits_demo.train --config configs/default.yaml

Writes:
    models/model.joblib    the fitted pipeline
    models/metadata.json   feature schema, metrics, versions, config, git commit

Exit codes: 0 = success, 2 = expected/fixable error, 1 = unexpected bug.
"""

import argparse
import json
import logging
import sys

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from digits_demo.config import DEFAULT_CONFIG, Config, load_config
from digits_demo.data import load_digits_splits
from digits_demo.errors import ProjectError
from digits_demo.logging_config import setup_logging
from digits_demo.reproducibility import log_run_info, run_info, set_seeds

logger = logging.getLogger(__name__)

MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Path to YAML config.")
    return parser.parse_args(argv)


def train(config: Config) -> dict:
    """Fit, evaluate and save. Returns the metadata that was written."""
    info = run_info()
    log_run_info(info)
    set_seeds(config.seed)

    X_train, X_test, y_train, y_test = load_digits_splits(config.train.test_size, config.seed)
    logger.info("Data split: %d train rows, %d test rows", len(X_train), len(X_test))

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=config.train.max_iter, random_state=config.seed),
    )
    model.fit(X_train, y_train)

    accuracy = float(accuracy_score(y_test, model.predict(X_test)))
    logger.info("Test accuracy: %.4f", accuracy)

    # Quality gate: never save a model that silently got worse.
    if accuracy < config.train.min_accuracy:
        raise ProjectError(
            f"Test accuracy {accuracy:.4f} is below train.min_accuracy "
            f"{config.train.min_accuracy}. Model NOT saved."
        )

    metadata = {
        **info,
        "model_type": "StandardScaler + LogisticRegression",
        "feature_columns": list(X_train.columns),
        "classes": [int(c) for c in model.classes_],
        "metrics": {"test_accuracy": accuracy},
        "n_train_rows": len(X_train),
        "n_test_rows": len(X_test),
        "config": config.to_dict(),
    }

    config.model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.model_dir / MODEL_FILE)
    (config.model_dir / METADATA_FILE).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Saved model and metadata to %s", config.model_dir)
    return metadata


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging()
    try:
        train(load_config(args.config))
    except ProjectError as exc:
        logger.error("%s", exc)  # expected problem: clean one-line message
        return 2
    except Exception:
        logger.exception("Unexpected error during training")  # bug: full traceback
        return 1
    logger.info("Training finished successfully")
    return 0


if __name__ == "__main__":
    sys.exit(main())
