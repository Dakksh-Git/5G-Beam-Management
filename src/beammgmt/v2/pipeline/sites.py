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

# E2b (docs/v2/experiments/E2_leave_one_site_out.md, "E2b site list", fixed before any E2 result): one site =
# one BS location; its scenarios are held out together. S35 is excluded (no link frames). The budgets field
# is unused by E2 (it trains on a pooled set with one grid). SITES (E1/E2/E3) is unchanged.
SITES_E2B: dict[str, SiteSpec] = {
    "tempe_s31": SiteSpec("tempe_s31", ("S1", "S2", "S31"), ()),
    "tempe_s3_s4": SiteSpec("tempe_s3_s4", ("S3", "S4"), ()),
    "tempe_s5": SiteSpec("tempe_s5", ("S5",), ()),
    "tempe_s6": SiteSpec("tempe_s6", ("S6",), ()),
    "az_s7": SiteSpec("az_s7", ("S7",), ()),
    "tempe_mcallister_s8s9": SiteSpec("tempe_mcallister_s8s9", ("S8", "S9"), ()),
    "S32+S33": SITES["S32+S33"],
    "S34": SITES["S34"],
}
E2B_FLAGGED: dict[str, str] = {  # fixed in advance: weak beam-vs-bearing fits, GPS calibration unreliable there
    "tempe_s3_s4": "S3/S4 beam-vs-bearing fits R2 0.59/0.85",
    "az_s7": "S7 beam-vs-bearing fit R2 0.64, 36% link frames, 5 Hz",
}


def site_spec(site: str) -> SiteSpec:
    """Spec of an E1 site or an E2b site."""
    return SITES[site] if site in SITES else SITES_E2B[site]


def site_dirname(site: str) -> str:
    """Directory name of a site under outputs/v2/e1 (a plus sign is awkward in paths)."""
    return site.replace("+", "_")


def load_site_table(site: str) -> FrameTable:
    spec = site_spec(site)
    tables = [load_scenario(s) for s in spec.scenarios]
    return tables[0] if len(tables) == 1 else pool(tables)


def horizon_tag(h: float) -> str:
    return f"{h:.1f}"
