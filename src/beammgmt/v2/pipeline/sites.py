"""E1 sites, horizons and epoch-budget grids (fixed by the pre-registration)."""

from __future__ import annotations

from dataclasses import dataclass

from beammgmt.v2.data.table import FrameTable, load_scenario, pool

HORIZONS: tuple[float, ...] = (0.1, 0.5, 1.0, 2.0)
SEQ_LEN = 8  # input window: the last 8 frames within 1.0 s (v1 seq_len; S9 runs ~7.7 Hz, the others 10 Hz)
WINDOW_S = 1.0
N_FOLDS = 5
N_SEEDS = 3
FOLD_SEED = 0
SELECT_FRAC = 0.15  # inner pass split share (v1 recipe v2)
INNER_SEED_BASE = 1000  # inner split seed = 1000 + fold, as in scripts/crossval.py


@dataclass(frozen=True)
class SiteSpec:
    name: str
    scenarios: tuple[str, ...]
    budgets: tuple[int, ...]


SITES: dict[str, SiteSpec] = {
    "S9": SiteSpec("S9", ("S9",), (10, 20, 40, 80)),
    "S31": SiteSpec("S31", ("S31",), (10, 20, 40, 80)),
    "S32+S33": SiteSpec("S32+S33", ("S32", "S33"), (5, 10, 20, 40, 80)),
    "S34": SiteSpec("S34", ("S34",), (5, 10, 20, 40, 80)),
}


def site_dirname(site: str) -> str:
    """Directory name of a site under outputs/v2/e1 (a plus sign is awkward in paths)."""
    return site.replace("+", "_")


def load_site_table(site: str) -> FrameTable:
    spec = SITES[site]
    tables = [load_scenario(s) for s in spec.scenarios]
    return tables[0] if len(tables) == 1 else pool(tables)


def horizon_tag(h: float) -> str:
    return f"{h:.1f}"
