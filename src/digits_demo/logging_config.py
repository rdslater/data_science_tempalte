"""Standard logging setup, shared by every entrypoint.

Rules for the team:
  * Call `setup_logging()` ONCE, at the top of an entrypoint's main().
  * Every other module only does:  logger = logging.getLogger(__name__)
  * Never use print() for status messages.
  * Never log data rows or cell values (PII). Log shapes, counts, column names.
"""

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from digits_demo.config import PROJECT_ROOT

LOG_FORMAT = "%(asctime)s | %(levelname)s | %(module)s | %(message)s"
_HANDLER_TAG = "_digits_demo_handler"


def setup_logging(level: str | None = None, log_dir: str | Path | None = None) -> Path:
    """Send logs to stdout and to a rotating file at logs/run.log.

    Args:
        level: DEBUG/INFO/WARNING/ERROR. Defaults to $LOG_LEVEL, then INFO.
        log_dir: Defaults to $LOG_DIR, then <repo>/logs.

    Returns:
        Path of the log file.
    """
    level = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    log_dir = Path(log_dir or os.getenv("LOG_DIR", PROJECT_ROOT / "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)  # logs/ is git-ignored, so create it
    log_file = log_dir / "run.log"

    root = logging.getLogger()
    root.setLevel(level)

    # Safe to call twice (e.g. in tests): remove only handlers WE added earlier.
    for handler in list(root.handlers):
        if getattr(handler, _HANDLER_TAG, False):
            root.removeHandler(handler)
            handler.close()

    formatter = logging.Formatter(LOG_FORMAT)

    console = logging.StreamHandler(sys.stdout)
    file_handler = RotatingFileHandler(
        log_file, maxBytes=5_000_000, backupCount=5, encoding="utf-8"
    )
    for handler in (console, file_handler):
        handler.setFormatter(formatter)
        setattr(handler, _HANDLER_TAG, True)
        root.addHandler(handler)

    # Route library warnings (e.g. scikit-learn) into the log instead of stderr.
    logging.captureWarnings(True)
    return log_file
