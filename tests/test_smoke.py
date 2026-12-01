"""Smoke test: train -> predict on the committed sample -> check the output is *valid*.

"Valid" means more than "didn't crash": right rows, right columns, no blanks,
and accuracy good enough that we'd notice a silently broken model.
"""

import json
from pathlib import Path

import pandas as pd
import yaml

from digits_demo import predict
from digits_demo.config import PROJECT_ROOT

SAMPLE_INPUT = PROJECT_ROOT / "data" / "sample_input.csv"


def test_training_writes_model_and_metadata(trained_config):
    model_dir = Path(yaml.safe_load(trained_config.read_text())["paths"]["model_dir"])
    metadata = json.loads((model_dir / "metadata.json").read_text())
    assert (model_dir / "model.joblib").is_file()
    assert len(metadata["feature_columns"]) == 64
    assert metadata["metrics"]["test_accuracy"] >= 0.90
    assert metadata["git_commit"]  # recorded, even if "unknown"


def test_predict_on_sample_input(trained_config, tmp_path, isolated_logs):
    output = tmp_path / "predictions.csv"
    exit_code = predict.main(
        ["--input", str(SAMPLE_INPUT), "--output", str(output), "--config", str(trained_config)]
    )
    assert exit_code == 0

    sample = pd.read_csv(SAMPLE_INPUT)
    preds = pd.read_csv(output)

    assert list(preds.columns) == ["id", "predicted_label", "confidence"]
    assert len(preds) == len(sample)
    assert preds.notna().all().all()
    assert preds["id"].tolist() == sample["id"].tolist()  # ids pass through in order
    assert preds["confidence"].between(0, 1).all()
    assert (preds["predicted_label"] == sample["label"]).mean() >= 0.85

    assert (isolated_logs / "run.log").is_file()
