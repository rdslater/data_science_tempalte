"""Shared test fixtures.

Tests never touch the real models/, outputs/ or logs/ folders: everything is
written to pytest's temporary directories.
"""

from pathlib import Path

import pytest
import yaml

from digits_demo import train
from digits_demo.config import DEFAULT_CONFIG


@pytest.fixture(autouse=True)
def isolated_logs(tmp_path, monkeypatch) -> Path:
    """Send logs to a temp folder for every test."""
    log_dir = tmp_path / "logs"
    monkeypatch.setenv("LOG_DIR", str(log_dir))
    return log_dir


@pytest.fixture(scope="session")
def test_config(tmp_path_factory) -> Path:
    """A copy of the default config whose model_dir points to a temp folder."""
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    raw["paths"]["model_dir"] = str(tmp_path_factory.mktemp("models"))
    path = tmp_path_factory.mktemp("configs") / "test.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


@pytest.fixture(scope="session")
def trained_config(test_config) -> Path:
    """Train once per test session; return the config that points at the model."""
    assert train.main(["--config", str(test_config)]) == 0
    return test_config
