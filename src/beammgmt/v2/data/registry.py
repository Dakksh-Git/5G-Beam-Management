"""Scenario registry: YAML-driven list of DeepSense6G scenarios, their sites and file locations."""

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_REGISTRY = REPO_ROOT / "configs" / "v2" / "scenarios.yaml"


def data_root() -> Path:
    """Raw-data root: env BEAMMGMT_DATA_ROOT, else <repo>/data/raw."""
    return Path(os.environ.get("BEAMMGMT_DATA_ROOT", REPO_ROOT / "data" / "raw"))


def cache_root() -> Path:
    """Where parsed per-scenario arrays are cached: env BEAMMGMT_CACHE_ROOT, else <repo>/data/processed/v2."""
    return Path(os.environ.get("BEAMMGMT_CACHE_ROOT", REPO_ROOT / "data" / "processed" / "v2"))


@dataclass(frozen=True)
class ScenarioSpec:
    id: str
    number: int
    path: str
    csv: str
    testbed: int
    site: str
    site_assumed: bool
    nominal_hz: float
    num_beams: int = 64
    layout: str = "csv_v1"  # "csv_v1" (S9, S31-S34 and S1-S8 column names) or "csv_s35" (S35 column names, see table.CSV_LAYOUTS)
    beam_base: int = 1  # base of the published beam column (1 = 1-based, as in S9); ignored if the CSV has none
    ue_loc_column: str | None = None  # force the UE-position column (default: unit2_loc_cal if present else unit2_loc)
    timestamp_resolution: str = "fraction"  # "fraction" (sub-second field present) or "seconds" (whole seconds only: sub-second times are spread, see table.py)
    site_evidence: str = ""  # free text: what the BS-position comparison showed (informational, never read by code)

    @property
    def directory(self) -> Path:
        return data_root() / self.path

    @property
    def csv_path(self) -> Path:
        return self.directory / self.csv

    def available(self) -> bool:
        return self.csv_path.exists()


def load_registry(path: str | Path | None = None) -> dict[str, ScenarioSpec]:
    with open(path or DEFAULT_REGISTRY, encoding="utf-8") as f:
        raw = yaml.safe_load(f)["scenarios"]
    return {sid: ScenarioSpec(id=sid, **cfg) for sid, cfg in raw.items()}


def get_scenario(scenario_id: str, path: str | Path | None = None) -> ScenarioSpec:
    reg = load_registry(path)
    if scenario_id not in reg:
        raise KeyError(f"unknown scenario {scenario_id!r}; registered: {sorted(reg)}")
    return reg[scenario_id]


def sites(registry: dict[str, ScenarioSpec] | None = None) -> dict[str, list[str]]:
    """site id -> scenario ids registered at it."""
    out: dict[str, list[str]] = {}
    for spec in (registry or load_registry()).values():
        out.setdefault(spec.site, []).append(spec.id)
    return out
