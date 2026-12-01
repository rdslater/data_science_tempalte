"""Seeds and run metadata: the facts you need to reproduce a run later."""

import logging
import platform
import random
import subprocess
import uuid
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
import sklearn

from digits_demo.config import PROJECT_ROOT

logger = logging.getLogger(__name__)


def set_seeds(seed: int) -> None:
    """Seed Python and NumPy.

    scikit-learn has no global seed, so ALSO pass `random_state=seed` to every
    estimator and splitter. (PyTorch projects add torch.manual_seed(seed) here;
    exact GPU determinism is not guaranteed even then.)
    """
    random.seed(seed)
    np.random.seed(seed)
    logger.info("Random seed set to %d", seed)


def git_commit() -> str:
    """Current git commit, with '-dirty' if there are uncommitted changes."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_info() -> dict:
    """Identify this run: ID, time, code version and library versions."""
    return {
        "run_id": uuid.uuid4().hex[:12],
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": {
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
    }


def log_run_info(info: dict) -> None:
    logger.info(
        "Run %s | git %s | python %s | scikit-learn %s",
        info["run_id"],
        info["git_commit"],
        info["python"],
        info["versions"]["scikit-learn"],
    )
