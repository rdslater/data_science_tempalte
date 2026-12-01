"""Regenerate data/sample_input.csv (the committed smoke-test file).

    python scripts/make_sample_input.py

The sample comes from the held-out TEST split (same seed as training), so the
smoke test never scores rows the model was trained on.

PII rule: sample files are always generated (synthetic or public data like
digits). Never copy rows from real data, not even "anonymized" ones.
"""

import logging

from digits_demo.config import PROJECT_ROOT, load_config
from digits_demo.data import load_digits_splits
from digits_demo.logging_config import setup_logging

logger = logging.getLogger(__name__)

N_ROWS = 25


def main() -> None:
    setup_logging()
    config = load_config()
    _, X_test, _, y_test = load_digits_splits(config.train.test_size, config.seed)
    sample = X_test.head(N_ROWS).astype(int).reset_index(drop=True)
    sample.insert(0, config.id_column, [f"sample_{i:03d}" for i in range(1, N_ROWS + 1)])
    sample[config.label_column] = y_test.head(N_ROWS).to_numpy()

    out = PROJECT_ROOT / "data" / "sample_input.csv"
    out.parent.mkdir(exist_ok=True)
    sample.to_csv(out, index=False)
    logger.info("Wrote %d rows to %s", len(sample), out)


if __name__ == "__main__":
    main()
