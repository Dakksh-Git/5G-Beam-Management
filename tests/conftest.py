"""Shared pytest configuration.

Tests marked ``@pytest.mark.data`` need the raw datasets (gitignored, absent in CI).
They are skipped automatically when no data root is found. The root is taken from
``BEAMMGMT_DATA_ROOT`` if set, else ``<repo>/data/raw``. Currently all tests are
self-contained (synthetic fixtures), so nothing is marked yet.
"""

import os
from pathlib import Path

import pytest


def _data_root() -> Path:
    env = os.environ.get("BEAMMGMT_DATA_ROOT")
    return Path(env) if env else Path(__file__).resolve().parents[1] / "data" / "raw"


def pytest_collection_modifyitems(config, items):
    root = _data_root()
    if root.is_dir() and any(root.iterdir()):
        return
    skip = pytest.mark.skip(reason=f"raw data not found at {root} (set BEAMMGMT_DATA_ROOT)")
    for item in items:
        if "data" in item.keywords:
            item.add_marker(skip)
