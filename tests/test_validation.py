"""Negative tests: bad input must fail fast, clearly, and without leaking data."""

import pandas as pd
import pytest
import yaml

from digits_demo import predict
from digits_demo.config import PROJECT_ROOT
from digits_demo.data import validate_features
from digits_demo.errors import DataValidationError

SAMPLE_INPUT = PROJECT_ROOT / "data" / "sample_input.csv"

FEATURES = [f"pixel_{r}_{c}" for r in range(8) for c in range(8)]


@pytest.fixture
def sample() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_INPUT)


def run_predict(config, input_path, tmp_path) -> int:
    return predict.main(
        ["--input", str(input_path), "--output", str(tmp_path / "out.csv"), "--config", str(config)]
    )


# ---- end-to-end: exit codes and log file --------------------------------


def test_missing_input_file_exits_2_and_logs_error(trained_config, tmp_path, isolated_logs):
    assert run_predict(trained_config, tmp_path / "does_not_exist.csv", tmp_path) == 2
    log_text = (isolated_logs / "run.log").read_text()
    assert "ERROR" in log_text
    assert "Input file not found" in log_text
    assert not (tmp_path / "out.csv").exists()


def test_missing_model_exits_2(test_config, tmp_path):
    raw = yaml.safe_load(test_config.read_text())
    raw["paths"]["model_dir"] = str(tmp_path / "empty_model_dir")
    bad_config = tmp_path / "cfg.yaml"
    bad_config.write_text(yaml.safe_dump(raw))
    assert run_predict(bad_config, SAMPLE_INPUT, tmp_path) == 2


def test_missing_column_exits_2(trained_config, sample, tmp_path):
    bad = tmp_path / "bad.csv"
    sample.drop(columns=["pixel_3_4"]).to_csv(bad, index=False)
    assert run_predict(trained_config, bad, tmp_path) == 2


# ---- unit tests on the validator's messages -----------------------------


def test_missing_column_message_names_the_column(sample):
    with pytest.raises(DataValidationError, match="pixel_3_4"):
        validate_features(sample.drop(columns=["pixel_3_4"]), FEATURES, "id")


def test_out_of_range_message_does_not_leak_values(sample):
    sample.loc[0, "pixel_2_2"] = 987654  # a distinctive value we can search for
    with pytest.raises(DataValidationError) as excinfo:
        validate_features(sample, FEATURES, "id")
    message = str(excinfo.value)
    assert "pixel_2_2" in message
    assert "987654" not in message  # PII rule: never echo cell values


def test_nulls_and_duplicate_ids_are_reported_together(sample):
    sample.loc[0, "pixel_1_1"] = None
    sample.loc[1, "id"] = sample.loc[2, "id"]
    with pytest.raises(DataValidationError) as excinfo:
        validate_features(sample, FEATURES, "id")
    message = str(excinfo.value)
    assert "missing values" in message
    assert "duplicate" in message


def test_valid_sample_passes(sample):
    validate_features(sample, FEATURES, "id")  # should not raise
