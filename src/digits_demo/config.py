"""Load and validate the YAML config.

Validation happens here, once, so train.py and predict.py can trust the values.
A typo in the config fails immediately with a clear message instead of
causing a confusing error deep inside training.
"""

import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml
from dotenv import load_dotenv

from digits_demo.errors import ConfigError

logger = logging.getLogger(__name__)

# src/digits_demo/config.py -> parents[2] is the repo root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


@dataclass(frozen=True)
class TrainConfig:
    test_size: float
    max_iter: int
    min_accuracy: float


@dataclass(frozen=True)
class Config:
    seed: int
    model_dir: Path
    id_column: str
    label_column: str
    train: TrainConfig

    def to_dict(self) -> dict:
        """JSON-friendly copy, saved next to the model for reproducibility."""
        d = asdict(self)
        d["model_dir"] = str(self.model_dir)
        return d


def resolve_path(value: str) -> Path:
    """Expand ${ENV_VARS} and make relative paths relative to the repo root."""
    expanded = os.path.expandvars(value)
    if "$" in expanded:
        raise ConfigError(
            f"Path '{value}' uses an environment variable that is not set. "
            "Copy .env.example to .env and fill it in."
        )
    path = Path(expanded)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _require(section: dict, key: str, kind: type | tuple[type, ...], where: str):
    if key not in section:
        raise ConfigError(f"Missing required config key '{where}.{key}'.")
    value = section[key]
    # bool is a subclass of int in Python; don't let `true` pass as a number.
    if isinstance(value, bool) or not isinstance(value, kind):
        kinds = kind if isinstance(kind, tuple) else (kind,)
        expected = " or ".join(k.__name__ for k in kinds)
        raise ConfigError(
            f"Config key '{where}.{key}' must be {expected}, got {type(value).__name__}."
        )
    return value


def load_config(path: str | Path = DEFAULT_CONFIG) -> Config:
    """Read the YAML file at `path` and return a validated Config."""
    load_dotenv(PROJECT_ROOT / ".env")  # no-op if .env doesn't exist

    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Config file {path} is not valid YAML: {exc}") from exc

    paths = raw.get("paths", {})
    data = raw.get("data", {})
    train = raw.get("train", {})

    train_cfg = TrainConfig(
        test_size=float(_require(train, "test_size", (int, float), "train")),
        max_iter=_require(train, "max_iter", int, "train"),
        min_accuracy=float(_require(train, "min_accuracy", (int, float), "train")),
    )
    if not 0 < train_cfg.test_size < 1:
        raise ConfigError("train.test_size must be between 0 and 1.")

    config = Config(
        seed=_require(raw, "seed", int, "root"),
        model_dir=resolve_path(_require(paths, "model_dir", str, "paths")),
        id_column=_require(data, "id_column", str, "data"),
        label_column=_require(data, "label_column", str, "data"),
        train=train_cfg,
    )
    logger.info("Loaded config from %s", path)
    return config
