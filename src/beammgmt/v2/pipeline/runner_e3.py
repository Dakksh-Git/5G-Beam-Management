"""Orchestration of E3: train the arms A1..A4 (tf_beam_gps variants), score against the stored E1 control.

Layout under ``out_dir`` (default outputs/v2/e3)::

    <site>/scores_<arm>_h<horizon>.npz      same format as the E1 score files (arm = a1 .. a4)
    timings.jsonl, e3_results.json, logs/

The control is NOT retrained: it is read from ``<e1_dir>/<site>/scores_tf_beam_gps_h<horizon>.npz`` and every
arm's test frames must be exactly the control's (``t_idx`` / ``target_idx`` equality is asserted).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from beammgmt.v2.data.table import FrameTable
from beammgmt.v2.eval.metrics import rank_from_scores
from beammgmt.v2.models.zoo import ARM_NAMES, ARMS

from . import analysis as A
from . import analysis_e3 as E
from ._compat import Arr
from .features import build_inputs, make_windows
from .fit import run_learned
from .folds import check_no_leakage, make_folds
from .runner import is_done, save_scores
from .sites import N_FOLDS, N_SEEDS, SITES, horizon_tag, load_site_table, site_dirname

log = logging.getLogger("e3")
MODEL = "tf_beam_gps"
DEFAULT_E1_DIR = Path(r"C:\5G-Beam-Management\outputs\v2\e1")


@dataclass
class E3Config:
    out_dir: Path
    e1_dir: Path = DEFAULT_E1_DIR
    sites: tuple[str, ...] = tuple(SITES)
    horizons: tuple[float, ...] = A.HORIZONS
    arms: tuple[str, ...] = ARM_NAMES
    device: str = "cpu"
    n_folds: int = N_FOLDS
    n_seeds: int = N_SEEDS
    budget_override: tuple[int, ...] | None = None
    tables: dict[str, FrameTable] = field(default_factory=dict)  # preloaded tables (tests)


def arm_grid(site: str, arm: str) -> tuple[int, ...]:
    """Epoch-budget grid: the E1 grid, extended down by one step for A3 / A4 (E3 spec)."""
    base = SITES[site].budgets
    if not ARMS[arm].regularise:
        return base
    return (5, *base) if base[0] == 10 else (3, *base)


def score_path(cfg: E3Config, site: str, arm: str, h: float) -> Path:
    return cfg.out_dir / site_dirname(site) / f"scores_{arm}_h{horizon_tag(h)}.npz"


def control_path(cfg: E3Config, site: str, h: float) -> Path:
    return cfg.e1_dir / site_dirname(site) / f"scores_{MODEL}_h{horizon_tag(h)}.npz"


def run_horizon(cfg: E3Config, site: str, h: float, table: FrameTable) -> None:
    ws = make_windows(table, h)
    inp = build_inputs(ws)
    folds = make_folds(ws)[: cfg.n_folds]
    check_no_leakage(ws, folds)
    log.info("%s h=%s: %d windows, test sizes %s", site, h, len(ws), [len(f.test) for f in folds])
    for arm in cfg.arms:
        path = score_path(cfg, site, arm, h)
        if is_done(path, cfg.n_folds, cfg.n_seeds):
            log.info("%s h=%s %s: done, skipped", site, h, arm)
            continue
        grid = cfg.budget_override or arm_grid(site, arm)
        t0 = time.perf_counter()
        res = run_learned(MODEL, inp, folds, tuple(grid), cfg.n_seeds, cfg.device, arm=arm)
        save_scores(path, res.scores, res.window_pos, res.fold, res.seeds, ws, budgets=res.budgets,
                    budget_grid=res.budget_grid, select_loss=res.select_loss)
        wall = time.perf_counter() - t0
        rec = {"site": site, "horizon": h, "arm": arm, "seconds": wall, "stage_seconds": res.seconds,
               "budgets": res.budgets.tolist(), "grid": list(grid)}
        cfg.out_dir.mkdir(parents=True, exist_ok=True)
        with (cfg.out_dir / "timings.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        log.info("%s h=%s %s done in %.0fs, budgets %s", site, h, arm, wall, res.budgets.tolist())


def check_frames_match(ctrl: dict[str, Arr], arm: dict[str, Arr], strict: bool) -> Arr:
    """Window positions common to control and arm; asserts identical t_idx / target_idx on them (and, if
    ``strict``, that the two files hold exactly the same windows). Returns the sorted common positions."""
    common = np.intersect1d(ctrl["window_pos"], arm["window_pos"])
    if strict and not (len(common) == len(ctrl["window_pos"]) == len(arm["window_pos"])):
        raise AssertionError("arm and control do not score the same windows")
    if len(common) == 0:
        raise AssertionError("arm and control share no windows")
    for z in (ctrl, arm):
        if len(np.unique(z["window_pos"])) != len(z["window_pos"]):
            raise AssertionError("duplicate window_pos in a score file")
    ci = np.searchsorted(np.sort(ctrl["window_pos"]), common)
    ai = np.searchsorted(np.sort(arm["window_pos"]), common)
    co, ao = np.argsort(ctrl["window_pos"])[ci], np.argsort(arm["window_pos"])[ai]
    for key in ("t_idx", "target_idx"):
        if not np.array_equal(ctrl[key][co], arm[key][ao]):
            raise AssertionError(f"arm and control frames differ ({key})")
    return common


def assemble(cfg: E3Config, site: str, h: float, table: FrameTable) -> E.E3Data | None:
    ws = make_windows(table, h)
    inp = build_inputs(ws)
    keys = ("scores", "window_pos", "seed", "t_idx", "target_idx")
    files: dict[str, dict[str, Arr]] = {}
    cp = control_path(cfg, site, h)
    if cp.exists():
        z = np.load(cp)
        files[E.CONTROL] = {k: z[k] for k in keys}
    else:
        log.warning("%s h=%s: E1 control file %s missing, contrasts skipped", site, h, cp)
    for arm in cfg.arms:
        p = score_path(cfg, site, arm, h)
        if p.exists():
            z = np.load(p)
            files[arm] = {k: z[k] for k in keys}
    arms_present = [a for a in files if a != E.CONTROL]
    if not arms_present:
        return None
    strict = cfg.n_folds == N_FOLDS
    common: Arr | None = None
    ref = files[E.CONTROL] if E.CONTROL in files else files[arms_present[0]]
    for f in files.values():
        if f is ref:
            continue
        c = check_frames_match(ref, f, strict and E.CONTROL in files)
        common = c if common is None else np.intersect1d(common, c)
    pos = np.sort(ref["window_pos"] if common is None else common)
    rankings: dict[str, list[Arr]] = {}
    for m, f in files.items():
        wp = f["window_pos"]
        sorter = np.argsort(wp)
        order = sorter[np.searchsorted(wp, pos, sorter=sorter)]
        rankings[m] = [rank_from_scores(f["scores"][s][order]) for s in range(f["scores"].shape[0])]
    powers = inp.powers[pos]
    mask = A.link_valid_mask(ws.table.link[ws.target_idx[pos]], powers)
    base = A.HorizonData(h, powers, ws.pass_ids[pos], mask, rankings, ws.stats, len(ws), inp.padded_frac)
    return E.E3Data(base, inp.n_real[pos], inp.seq_len)


def analyse(cfg: E3Config, tables: dict[str, FrameTable]) -> dict[str, Any]:
    results: dict[str, Any] = {"spec": "docs/v2/experiments/E3_model_improvements.md", "sites": {}}
    per_site_rows: dict[str, list[dict[str, Any]]] = {}
    for site in cfg.sites:
        data: dict[float, E.E3Data] = {}
        for h in cfg.horizons:
            d = assemble(cfg, site, h, tables[site])
            if d is not None:
                data[h] = d
        if not data:
            continue
        has_control = any(E.CONTROL in d.base.rankings for d in data.values())
        contrasts = E.run_arm_contrasts(site, data) if has_control else []
        if not has_control:
            log.warning("%s: no E1 control files found, contrast step skipped", site)
        per_site_rows[site] = contrasts
        results["sites"][site] = {
            "horizons": {horizon_tag(h): E.summary(d, site) for h, d in data.items()},
            "contrasts": contrasts,
            "context": E.run_context(site, data) if has_control else [],
        }
    results["adoption"] = E.adoption(per_site_rows)
    return results


def write_results(cfg: E3Config, results: dict[str, Any], md_path: Path | None) -> None:
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "e3_results.json").write_text(json.dumps(results, indent=1, default=float))
    if md_path is not None:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(E.to_markdown(results), encoding="utf-8")


def run_all(cfg: E3Config, md_path: Path | None = None) -> dict[str, Any]:
    tables = dict(cfg.tables)
    for site in cfg.sites:
        if site not in tables:
            tables[site] = load_site_table(site)
        for h in cfg.horizons:
            run_horizon(cfg, site, h, tables[site])
    results = analyse(cfg, tables)
    write_results(cfg, results, md_path)
    return results
