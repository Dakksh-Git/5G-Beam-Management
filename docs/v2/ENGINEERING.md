# v2 Engineering Guide

## Setup
```
python -m venv .venv && .venv\Scripts\activate        # or source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the cu124 index for GPU
pip install -e ".[dev]"            # add ,serve / ,track when those layers land
pre-commit install
```
Exact working environment: `requirements-lock.txt`. Raw datasets live in `data/raw` (gitignored) or under
`BEAMMGMT_DATA_ROOT`.

## Tests
* `pytest -m "not data and not slow"` is what CI runs (no raw data, CPU only: `CUDA_VISIBLE_DEVICES=-1`).
* Scripts are imported by some tests: set `PYTHONPATH=scripts` (CI does).
* Marker `data`: needs raw datasets; auto-skipped by `tests/conftest.py` when `BEAMMGMT_DATA_ROOT`
  (or `data/raw`) is missing or empty. Marker `slow`: excluded from CI.
* All 139 existing tests are self-contained (synthetic fixtures), so they run identically with or without data.
* Every metric needs a golden-value test.

## Lint and types
* `ruff check .` (rules E, F, I, B, UP; line length 120). Do not run `ruff format` on v1 code.
* v1 (`src/beammgmt/{data,eval,models,train,utils}`, `scripts`) is frozen: style findings are silenced by
  per-file ignores in `pyproject.toml`, never by edits.
* `mypy src/beammgmt/v2` is strict for v2 and ignored for v1.

## CI
`.github/workflows/ci.yml`: push/PR on `v2` and `main`; Python 3.11-3.13; CPU torch; ruff, mypy, pytest with
coverage; 10 minute timeout.

## Layout
`src/beammgmt` (v1 subpackages + `v2/`), `tests`, `scripts` (experiment drivers), `configs`, `docs`, `outputs`
(committed result records), `demo`.

## Contribution rules (from docs/V2_CHARTER.md)
* v1 is frozen (tag `v1.0`): new work goes in `beammgmt.v2`; v1 behaviour stays reproducible.
* Designs are pre-registered before running; no result is claimed before its matched control, persistence
  check and confidence interval exist.
* Machine limits: at most 3 GPU jobs, never 2 image fine-tunes at once; CPU about 80% load.
* Do not commit raw data or files over 1 MB outside `outputs/`.
