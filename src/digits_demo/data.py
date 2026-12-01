"""Data loading and fail-fast input validation.

The expected schema is NOT hard-coded in predict.py. train.py saves it in
models/metadata.json, and predict.py validates incoming data against that.
If someone retrains with different features, validation updates automatically.
"""

import logging
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from digits_demo.errors import DataValidationError

logger = logging.getLogger(__name__)

# Digits pixels are integers from 0 (white) to 16 (black).
PIXEL_MIN, PIXEL_MAX = 0, 16
_MAX_NAMES_IN_MESSAGE = 10


def load_digits_splits(test_size: float, seed: int):
    """Return (X_train, X_test, y_train, y_test) as pandas objects.

    In a real project this function reads from ${DATA_DIR} instead.
    The split is stratified and seeded, so it is identical on every machine.
    """
    digits = load_digits(as_frame=True)
    X, y = digits.data, digits.target
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def _short_list(names: list[str]) -> str:
    shown = names[:_MAX_NAMES_IN_MESSAGE]
    extra = len(names) - len(shown)
    return str(shown) + (f" (+{extra} more)" if extra else "")


def read_input_csv(path: Path) -> pd.DataFrame:
    """Read the prediction input, failing with a clear message if it can't."""
    if not path.is_file():
        raise DataValidationError(
            f"Input file not found: {path}. Check the --input path (relative to where you ran "
            "the command)."
        )
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError(f"Input file is empty: {path}") from exc
    except pd.errors.ParserError as exc:
        raise DataValidationError(f"Input file is not a valid CSV: {path}") from exc
    logger.info("Read input: %d rows x %d columns", len(df), df.shape[1])
    return df


def validate_features(df: pd.DataFrame, feature_columns: list[str], id_column: str) -> None:
    """Check the input against the schema saved at training time.

    Raises DataValidationError describing every problem it finds at once.
    PII rule: report column NAMES and row COUNTS, never cell values.
    """
    problems: list[str] = []

    if df.empty:
        raise DataValidationError("Input has a header but no rows.")

    required = [id_column, *feature_columns]
    missing = [c for c in required if c not in df.columns]
    if missing:
        # Stop here: other checks need these columns to exist.
        raise DataValidationError(
            f"Missing {len(missing)} required column(s): {_short_list(missing)}. "
            f"Input has columns: {_short_list(list(df.columns))}"
        )

    if df[id_column].isna().any():
        problems.append(f"{int(df[id_column].isna().sum())} row(s) have an empty '{id_column}'.")
    if df[id_column].duplicated().any():
        problems.append(
            f"{int(df[id_column].duplicated().sum())} duplicate '{id_column}' value(s)."
        )

    features = df[feature_columns]

    non_numeric = [c for c in feature_columns if not pd.api.types.is_numeric_dtype(features[c])]
    if non_numeric:
        problems.append(f"Non-numeric feature column(s): {_short_list(non_numeric)}.")
    else:
        null_cols = features.columns[features.isna().any()].tolist()
        if null_cols:
            n_rows = int(features.isna().any(axis=1).sum())
            problems.append(
                f"{n_rows} row(s) have missing values in column(s): {_short_list(null_cols)}."
            )
        out_of_range = (features < PIXEL_MIN) | (features > PIXEL_MAX)
        bad_cols = features.columns[out_of_range.any()].tolist()
        if bad_cols:
            problems.append(
                f"{int(out_of_range.any(axis=1).sum())} row(s) have values outside "
                f"[{PIXEL_MIN}, {PIXEL_MAX}] in column(s): {_short_list(bad_cols)}."
            )

    if problems:
        raise DataValidationError("Input validation failed: " + " ".join(problems))
    logger.info("Input validation passed (%d rows, %d features)", len(df), len(feature_columns))
