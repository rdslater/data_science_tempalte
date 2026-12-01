# digits-demo

Reference project for the team's reproducibility standard. It trains a simple
classifier on scikit-learn's built-in handwritten digits dataset and runs
predictions with standardized logging, validation and tests. **Copy this layout
for new projects.**

| | |
|---|---|
| **Owner** | _your name_ |
| **Problem** | Classify 8x8 handwritten digit images (0–9) |
| **Model** | StandardScaler + LogisticRegression (scikit-learn) |
| **Data** | `sklearn.datasets.load_digits` (public, no PII) |
| **Expected test accuracy** | ~0.97 (training refuses to save below 0.90) |

### Assumptions and known limitations
_Every project fills this in. Answer the questions people would otherwise ask the author._
- Input pixels are integers 0–16 (8x8 images flattened to 64 columns `pixel_<row>_<col>`).
- Every input row needs a unique `id`; predictions are returned with that id.
- Not designed for real-world scanned digits; it is a teaching example only.

---

## 1. Setup (one time, ~5 minutes)

**Prerequisite:** conda installed via [Miniforge](https://github.com/conda-forge/miniforge),
which uses the free conda-forge channel. Don't use Anaconda's `defaults` channel.

```bash
git clone <repo-url>
cd digits-demo

conda env create -f environment.yml                  # creates env "digits-demo"
conda activate digits-demo
pip install -e . --no-deps --no-build-isolation      # makes `digits_demo` importable
pre-commit install                                   # turns on the automatic checks for commits

cp .env.example .env                                 # optional for this demo
```

In VS Code: open the folder, accept the recommended extensions, then
**Ctrl/Cmd+Shift+P → "Python: Select Interpreter" → digits-demo**.

## 2. Smoke test: does it work? (~1 minute)

Run from the repo root with the env active:

```bash
python -m digits_demo.train --config configs/default.yaml

python -m digits_demo.predict \
    --input data/sample_input.csv \
    --output outputs/predictions.csv \
    --config configs/default.yaml
```

**Expected:** both end with `... finished successfully`. Training logs a test accuracy of
about 0.97. Prediction logs an accuracy of about 0.96 against the sample's labels and writes 25 rows to
`outputs/predictions.csv` with columns `id, predicted_label, confidence`.

**Negative test** (should fail clearly, with exit code 2):

```bash
python -m digits_demo.predict --input data/missing.csv --output outputs/x.csv
# ERROR | predict | Input file not found: data/missing.csv ...
```

## 3. Run the tests

```bash
pytest
```

This runs the smoke test and the negative tests automatically (the same ones GitLab CI runs).

---

## Project map: what goes where

```text
digits-demo/
├── README.md                 # this file: setup, run, assumptions
├── environment.yml           # conda env, every package pinned  ← THE dependency list
├── pyproject.toml            # makes src/ installable; ruff + pytest settings
├── .env.example              # template for local settings (copy to .env, never commit .env)
├── .gitignore                # keeps data, models, logs, .env out of git
├── .pre-commit-config.yaml   # checks run on every commit (lint, format, PII guard)
├── .gitlab-ci.yml            # the same checks + tests on every merge request
├── .vscode/                  # shared editor settings (ruff, pytest)
│
├── configs/default.yaml      # seed, paths, hyperparameters. No secrets.
├── data/sample_input.csv     # tiny generated sample for the smoke test. The ONLY data in git.
├── scripts/                  # one-off utilities (e.g. regenerate the sample)
├── notebooks/                # exploration only. Nothing in src/ may depend on a notebook.
│
├── src/digits_demo/          # all real code lives here
│   ├── config.py             # load + validate the YAML config
│   ├── logging_config.py     # setup_logging(): stdout + logs/run.log
│   ├── errors.py             # expected, user-fixable errors
│   ├── data.py               # loading + fail-fast input validation
│   ├── reproducibility.py    # seeds, git commit, library versions
│   ├── train.py              # entrypoint: python -m digits_demo.train
│   └── predict.py            # entrypoint: python -m digits_demo.predict
│
├── tests/                    # pytest: smoke test + negative tests
│
├── models/                   # (git-ignored) model.joblib + metadata.json
├── outputs/                  # (git-ignored) predictions
└── logs/                     # (git-ignored) run.log, created automatically
```

**Starting a new project from this one:** rename the folder `src/digits_demo` and
replace `digits_demo` everywhere (imports, `pyproject.toml` name, `environment.yml` name).

---

## Team rules (the short version)

### Dependencies
- **conda-forge only**, every package pinned in `environment.yml`.
- To add a package, edit `environment.yml` and then run `conda env update -f environment.yml --prune`.
  Never `conda install`/`pip install` something without recording it in the file.

### Data and PII
- **Real data never enters the repo.** It lives on secure storage; configs point to it as
  `${DATA_DIR}/...`, with `DATA_DIR` set in your own `.env`.
- The pre-commit hook **blocks** data and model files (`.csv`, `.parquet`, `.xlsx`, `.pkl`, `.joblib`, …)
  anywhere except `data/sample_input.csv`.
- Sample data is **generated** (synthetic or public), never copied from real data,
  not even "anonymized" rows.
- Notebook outputs are stripped automatically on commit (outputs often contain data).
- **Logs and error messages never contain cell values.** Log row counts and column names only.
  `logger.info(df.head())` is not allowed.

### Logging
- Entrypoints call `setup_logging()` once. All other modules: `logger = logging.getLogger(__name__)`.
- No `print()` for status messages. No bare `except: pass`.
- Format: `timestamp | LEVEL | module | message`, written to the terminal and `logs/run.log`.

### Errors and exit codes
| Exit code | Meaning | What you see |
|---|---|---|
| `0` | success | `... finished successfully` |
| `2` | expected, fixable problem (bad input, missing model, bad config) | one clear `ERROR` line saying what to fix |
| `1` | unexpected bug | `ERROR` with the full traceback in `logs/run.log` |

Raise the classes in `errors.py` for problems you can explain. Let everything else crash
to the top-level handler, which logs the traceback.

### Reproducibility
- Seeds come from the config. Also pass `random_state=config.seed` to every scikit-learn object.
- `models/metadata.json` records the feature schema, metrics, library versions, config
  and git commit for every trained model. `predict.py` validates input against it.
- Model files (`.joblib`/pickle) can run code when loaded. Only load models your team produced.

---

## Handoff checklist (done by the person *receiving* the project)

- [ ] Fresh clone + `conda env create` + editable install, using only this README
- [ ] Smoke test commands in section 2 succeed
- [ ] Negative test prints a clear error and exits with code 2; it also appears in `logs/run.log`
- [ ] `pytest` passes, and the GitLab pipeline is green
- [ ] No personal paths (`C:\Users\...`, `/Users/...`), credentials or data files in the repo
