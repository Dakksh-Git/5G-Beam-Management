# ruff: noqa: E501
"""E9: 3GPP-timed system replay (docs/v2/experiments/E9_system_replay.md).

Stages (resumable from the files under ``out_dir``, default outputs/v2/e9):

1. replays (CPU, a process pool):
   * the GPS realism grid: per site, condition (C1u, C1) and delay group, the grid arms on drives whose positions are
     delayed and noisy (``nr_system.degrade_gps``);
   * the network-side uplink condition C1u for every E7 and E8 arm (full run only).
2. analysis: regression of grid cell (0, 0) against E7/E8 C1, pooled grid contrasts with RR1-RR3, and the
   descriptive cost tables (RS symbols, airtime, crossover N*, UCI bits, latency, spectral efficiency) for the
   mappings C0 (reference), UE-DL (C1 replays) and NW-UL (C1u replays). Written to e9_results.json and the DRAFT.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from beammgmt.v2.deploy import nr_system as NR
from beammgmt.v2.deploy.hybrid import Hybrid
from beammgmt.v2.deploy.policy import Decision, PolicyConfig, full_sweep
from beammgmt.v2.deploy.replay import NUM_BEAMS, Adaptive, Context, Hold, Strategy, replay_drive
from beammgmt.v2.deploy.runtime import OnnxScorer
from beammgmt.v2.deploy.tracking import GeoPointer, Tracker
from beammgmt.v2.eval import metrics as M
from beammgmt.v2.eval import stats as S

from . import runner_e7 as E7
from . import runner_e8 as E8
from ._compat import Arr
from .analysis import ALPHA, N_BOOT, _boot_ci, _fmt
from .runner_e2 import Universe, build_universe
from .runner_e5 import FT, _strategy_base, drive_index, model_path, site_frames
from .runner_e7 import DELTA_DB, E7Config, ScenarioSpec, condition_cfg, scenario_specs, secondary
from .sites import site_dirname

log = logging.getLogger("e9")

SEED_BOOT = 20261120
DELAYS = (0, 1, 2, 5, 10)
SIGMAS = (0.0, 0.5, 1.0, 3.0, 5.0)
BIAS_SIGMAS = (1.0, 3.0)
GRID_CONDS = ("C1u", "C1")
OVERHEAD_TOL = 0.01  # a tolerated cell may raise the mean overhead by at most 1 percentage point
REF = "hold_local_n1+refresh10"
GRID_ARMS = ("hybu:K3", f"{FT}:K3", "trk:K3", "geo:K3")
COST_ARMS = ("full_sweep", REF, "hold_local_n2+refresh10", "hier_8x8", "geo:K3", "trk:K3", "trk:K5", f"{FT}:K3",
             f"{FT}:K5", f"{FT}:adaptive_A", "hybu:K3", "hybu:K5")
MAP_ARMS = ("full_sweep", REF, "hier_8x8", "trk:K3", f"{FT}:K3", "hybu:K3")
GPS_ARMS = ("geo:", "trk:", f"{FT}:", "hybu:")  # prefixes of arms that need the UE position (UE side in UE-DL)
LEARNED = (f"{FT}:", "hybu:")
PERIODS_MS = (20, 40, 80, 100, 160)
OFFSETS_DB = (0.0, 10.0, 20.0)
N_UES = (1, 4, 16, 64)
MAP_PERIODS_MS = (20, 100)
MAP_OFFSET_DB = 10.0
MUX = (1, 4)
MAPPINGS = {"C0": "C0", "UE-DL": "C1", "NW-UL": "C1u"}  # mapping -> replay condition


@dataclass(frozen=True)
class Cell:
    d: int
    sigma: float
    mode: str = "white"

    @property
    def key(self) -> str:
        return f"d{self.d}_s{self.sigma:g}_{self.mode}"

    @property
    def group(self) -> str:
        return f"d{self.d}_{self.mode}"


ZERO = Cell(0, 0.0)
NW_POINT = Cell(1, 0.5)


def fs_cells(smoke: bool = False) -> list[Cell]:
    """Amendment 2 (post hoc): exact-GPS references with forced full sweeps at frames 1..d, one per grid delay."""
    return [Cell(2, 0.0, "fs")] if smoke else [Cell(d, 0.0, "fs") for d in DELAYS[1:]]


class ForcedStart:
    """Exact GPS, but a full sweep at frames 1..d (what a d-frame GPS delay forces); the inner strategy still decides
    (and so keeps its state path) and learns from the forced sweep."""

    def __init__(self, inner: Strategy, d: int) -> None:
        self.inner, self.d, self.name = inner, d, inner.name

    def reset(self) -> None:
        self.inner.reset()

    def decide(self, ctx: Context) -> Decision:
        dec = self.inner.decide(ctx)
        if 1 <= ctx.j <= self.d:
            return full_sweep(None, PolicyConfig(num_beams=ctx.cfg.num_beams), "no_gps")
        return dec

    def feedback(self, ctx: Context, decision: Decision, swept_power: Arr) -> None:
        self.inner.feedback(ctx, decision, swept_power)


def all_cells() -> list[Cell]:
    return [Cell(d, s) for d in DELAYS for s in SIGMAS] + [Cell(0, s, "bias") for s in BIAS_SIGMAS]


@dataclass
class E9Config:
    out_dir: Path
    e7: E7Config
    e8_dir: Path  # the E8 output directory matching ``e7`` (its smoke directory for a smoke run)
    workers: int = 8
    smoke: bool = False  # smoke: the A_2 passes (via e7.smoke), cells (0, 0) and (2, 1) only, no C1u arm replays

    @property
    def e8(self) -> E8.E8Config:
        return E8.E8Config(self.e8_dir, self.e7)

    @property
    def sites(self) -> tuple[str, ...]:
        return self.e7.sites

    @property
    def cells(self) -> list[Cell]:
        return [ZERO, Cell(2, 1.0)] if self.smoke else all_cells()


# --------------------------------------------------------------------------- stage 1: replays


@dataclass
class GridJob:
    site: str
    cond: str
    group: str
    cells: list[Cell]
    scenarios: list[ScenarioSpec]
    models: dict[str, str]
    n_seeds: int = 3
    weight: float = field(default=1.0)


def grid_strategies(spec: ScenarioSpec, scorers: dict[str, OnnxScorer], n_seeds: int, with_ref: bool) -> list[Strategy]:
    """The grid arms, built exactly as in E7 (trk, geo, hold + refresh) and E8 (ft_2, hybu)."""
    g, a = spec.geometry, spec.alpha
    out: list[Strategy] = [Tracker(g, 3, a), GeoPointer(g, 3)]
    for k in range(n_seeds):
        ft = scorers[f"{FT}:s{k}"]
        out.append(Adaptive(ft, PolicyConfig(k_min=3, k_max=3, min_conf=0.0), f"{FT}:K3:s{k}"))
        out.append(Hybrid(ft, Tracker(g, 3, a), 3, "union", f"hybu:K3:s{k}"))
    if with_ref:
        out.append(Hold(1, refresh_every=10))
    return out


def replay_grid(job: GridJob) -> dict[str, Any]:
    import torch

    torch.set_num_threads(1)
    t0 = time.perf_counter()
    scorers = {k: OnnxScorer(v) for k, v in job.models.items()}
    res: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for spec in job.scenarios:
        rcfg = condition_cfg(job.cond, spec.noise_floor)
        for cell in job.cells:
            fs = cell.mode == "fs"
            drives = spec.drives if fs else [NR.degrade_gps(d, cell.d, cell.sigma, cell.mode) for d in spec.drives]
            for st0 in grid_strategies(spec, scorers, job.n_seeds, cell == ZERO or fs):
                st: Strategy = ForcedStart(st0, cell.d) if fs else st0
                rows = res.setdefault(cell.key, {}).setdefault(st.name, [])
                for d in drives:
                    r = replay_drive(d, st, rcfg)
                    rows.append({**r.as_dict(), "beams_swept": r.beams_swept, "eval_frames": r.eval_frames,
                                 "eval_loss": r.eval_loss, "eval_served": r.eval_served, "frame_swept": r.frame_swept, "scenario": spec.scenario,
                                 **secondary(d, r, spec.noise_floor)})
    return {"site": job.site, "cond": job.cond, "group": job.group, "seconds": time.perf_counter() - t0, "cells": res}


def grid_path(cfg: E9Config, site: str, cond: str, group: str) -> Path:
    return cfg.out_dir / "grid" / f"{site_dirname(site)}__{cond}__{group}.json"


def c1u_path(cfg: E9Config, site: str, arms: str) -> Path:
    return cfg.out_dir / "c1u" / f"{site_dirname(site)}__{arms}.json"


def _task(t: tuple[str, Any]) -> tuple[str, dict[str, Any]]:
    kind, job = t
    if kind == "grid":
        return kind, replay_grid(job)
    if kind == "e7":
        return kind, E7.replay_site(job)
    return kind, E8.replay_site(job)


def _site_weight(cfg: E9Config, site: str) -> float:
    p = E7.e7_replay_path(cfg.e7, site, "C1")
    return float(json.loads(p.read_text())["seconds"]) if p.exists() else 1.0


def run_replays(cfg: E9Config, u: Universe) -> None:
    e5 = cfg.e7.e5
    groups: dict[str, list[Cell]] = {}
    for c in cfg.cells + fs_cells(cfg.smoke):
        groups.setdefault(c.group, []).append(c)
    todo_grid = [(s, c, g) for s in cfg.sites for c in GRID_CONDS for g in groups if not grid_path(cfg, s, c, g).exists()]
    todo_arms = [] if cfg.smoke else [(s, a) for s in cfg.sites for a in ("e7arms", "e8arms") if not c1u_path(cfg, s, a).exists()]
    if not todo_grid and not todo_arms:
        return
    specs = scenario_specs(cfg.e7, u)
    for d in ("grid", "c1u"):
        (cfg.out_dir / d).mkdir(parents=True, exist_ok=True)
    models = {s: {f"{a}:s{k}": str(model_path(e5, s, a, k, ".int8.onnx")) for a in (FT, "loso") for k in range(e5.n_seeds)}
              for s in cfg.sites}
    tasks: list[tuple[float, tuple[str, Any]]] = []
    for s, cond, g in todo_grid:
        w = _site_weight(cfg, s) * len(groups[g])
        tasks.append((w, ("grid", GridJob(s, cond, g, groups[g], specs[s], models[s], e5.n_seeds, w))))
    for s, a in todo_arms:
        job = (E7.SiteJob if a == "e7arms" else E8.SiteJob)(s, "C1u", specs[s], models[s], e5.n_seeds)
        tasks.append((_site_weight(cfg, s) * 2, ("e7" if a == "e7arms" else "e8", job)))
    tasks.sort(key=lambda x: -x[0])  # longest first
    log.info("E9 replays: %d grid jobs, %d C1u arm jobs, %d workers", len(todo_grid), len(todo_arms), cfg.workers)
    with ProcessPoolExecutor(max_workers=min(cfg.workers, len(tasks))) as ex:
        for kind, r in ex.map(_task, [t for _, t in tasks]):
            if kind == "grid":
                grid_path(cfg, r["site"], r["cond"], r["group"]).write_text(json.dumps(r))
                log.info("grid %s %s %s done in %.0fs", r["site"], r["cond"], r["group"], r["seconds"])
            else:
                c1u_path(cfg, r["site"], f"{kind}arms").write_text(json.dumps(r))
                log.info("C1u %s arms %s done in %.0fs", kind, r["site"], r["seconds"])


# --------------------------------------------------------------------------- stage 2a: grid analysis


def load_grid(cfg: E9Config, site: str, cond: str) -> dict[str, Any] | None:
    """All grid cells of one site and condition as one replay dict; strategies renamed ``<arm>@<cell>[:s<k>]``."""
    results: dict[str, list[dict[str, Any]]] = {}
    groups = {c.group for c in cfg.cells + fs_cells(cfg.smoke)}
    for g in sorted(groups):
        p = grid_path(cfg, site, cond, g)
        if not p.exists():
            return None
        for key, strat in json.loads(p.read_text())["cells"].items():
            for name, rows in strat.items():
                base, seed = _strategy_base(name)
                results[f"{base}@{key}" + (f":s{seed}" if seed is not None else "")] = rows
    return {"site": site, "results": results}


def _swept(rep: dict[str, Any]) -> dict[str, Arr]:
    """Seed-mean beams measured at every frame (drives concatenated, drive order) per base strategy."""
    acc: dict[str, list[Arr]] = {}
    for name, rows in rep["results"].items():
        acc.setdefault(_strategy_base(name)[0], []).append(
            np.concatenate([np.asarray(r["frame_swept"], np.float64) for r in rows]))
    return {k: np.mean(np.stack(v), 0) for k, v in acc.items()}


def _frame_index(rep: dict[str, Any]) -> tuple[Arr, Arr]:
    """(frame index of every frame, frame index of every scored frame), drives concatenated in replay order."""
    rows = next(iter(rep["results"].values()))
    return (np.concatenate([np.arange(r["n_frames"]) for r in rows]),
            np.concatenate([np.asarray(r["eval_frames"], np.int64) for r in rows]))


def regression(cfg: E9Config, site: str, rep: dict[str, Any]) -> dict[str, Any]:
    """Grid cell (0, 0) under C1 must equal the E8 (hybu, ft_2, trk) and E7 (geo, hold + refresh) C1 replays."""
    p8, p7 = E8.e8_replay_path(cfg.e8, site, "C1"), E7.e7_replay_path(cfg.e7, site, "C1")
    if not (p8.exists() and p7.exists()):
        return {"checked": False}
    ref = json.loads(p8.read_text())["results"] | {k: v for k, v in json.loads(p7.read_text())["results"].items()
                                                   if k in ("geo:K3", REF)}
    out: dict[str, bool] = {}
    for name in [f"hybu:K3:s{k}" for k in range(cfg.e7.e5.n_seeds)] + [f"{FT}:K3:s{k}" for k in range(cfg.e7.e5.n_seeds)] + ["trk:K3", "geo:K3", REF]:
        base, seed = _strategy_base(name)
        mine = rep["results"].get(f"{base}@{ZERO.key}" + (f":s{seed}" if seed is not None else ""))
        theirs = ref.get(name)
        out[name] = bool(mine is not None and theirs is not None and len(mine) == len(theirs) and all(
            x["drive"] == y["drive"] and x["eval_frames"] == y["eval_frames"] and x["eval_loss"] == y["eval_loss"]
            and x["beams_swept"] == y["beams_swept"] for x, y in zip(mine, theirs, strict=True)))
    return {"checked": True, "identical": out, "all_identical": all(out.values())}


@dataclass
class _Pooled:
    """Grid frames pooled over sites: pass of every scored frame, frame index of every scored frame and of every
    frame, per-key losses and per-frame sweep counts."""

    g: Arr
    j: Arr
    fj: Arr
    loss: dict[str, Arr]
    swept: dict[str, Arr]

    def over(self, key: str, d: int) -> float:
        m = self.fj > d
        return float(self.swept[key][m].sum() / (m.sum() * NUM_BEAMS))

    def contrast(self, a: str, b: str, d: int, seed: int, n_tests: int) -> dict[str, Any]:
        m = self.j > d
        la, lb, g = self.loss[a][m], self.loss[b][m], self.g[m]
        ps = S.paired_contrast(la, lb, g, np.random.default_rng(seed), N_BOOT)
        lo, hi = _boot_ci(la - lb, g, np.random.default_rng(seed + 500_000), ALPHA / n_tests)
        return {"loss_db": float(la.mean()), "ref_loss_db": float(lb.mean()), "mean_db_diff": ps.mean,
                "ci_lo": ps.ci_lo, "ci_hi": ps.ci_hi, "ci_adj_lo": lo, "ci_adj_hi": hi,
                "p": float((ps.p * N_BOOT + 1) / (N_BOOT + 1)), "frames": int(m.sum()),
                "overhead": self.over(a, d), "ref_overhead": self.over(b, d)}


def grid_analysis(cfg: E9Config, u: Universe) -> dict[str, Any]:
    """Pooled grid contrasts. Amendment 1 (pre-registration section 10): for a cell with delay d, frames j <= d of every
    drive are excluded from the loss and the overhead of both sides of the contrast."""
    out: dict[str, Any] = {"conds": {}, "regression": {}, "cells": [c.key for c in cfg.cells]}
    for ci, cond in enumerate(GRID_CONDS):
        G: list[Arr] = []
        J: list[Arr] = []
        FJ: list[Arr] = []
        L: dict[str, list[Arr]] = {}
        W: dict[str, list[Arr]] = {}
        per_site: dict[str, Any] = {}
        for s in cfg.sites:
            rep = load_grid(cfg, s, cond)
            if rep is None:
                continue
            if cond == "C1":
                out["regression"][s] = regression(cfg, s, rep)
            f = site_frames(u, rep)
            fj, ej = _frame_index(rep)
            G.append(f.groups)
            J.append(ej)
            FJ.append(fj)
            for k, v in f.loss.items():
                L.setdefault(k, []).append(v)
            for k, w in _swept(rep).items():
                W.setdefault(k, []).append(w)
            per_site[s] = {k: {"loss_db": float(v.mean()), "overhead": f.pooled[k]["overhead"]} for k, v in f.loss.items()}
        if not G:
            continue
        g, j, fj = np.concatenate(G), np.concatenate(J), np.concatenate(FJ)
        loss = {k: np.concatenate(v) for k, v in L.items()}
        swept = {k: np.concatenate(v) for k, v in W.items()}

        pz = _Pooled(g, j, fj, loss, swept)
        cells = [c for c in cfg.cells if c != ZERO]
        arms: dict[str, Any] = {}
        for ai, arm in enumerate(GRID_ARMS):
            b = f"{arm}@{ZERO.key}"
            rows = []
            for i, c in enumerate(cells):
                r = pz.contrast(f"{arm}@{c.key}", b, c.d, SEED_BOOT + 1000 * ci + 100 * ai + i, len(cells))
                r["d_overhead"] = r["overhead"] - r["ref_overhead"]
                r["tolerated"] = bool(r["ci_adj_hi"] < DELTA_DB and r["d_overhead"] <= OVERHEAD_TOL)
                rows.append({"cell": c.key, "d": c.d, "sigma": c.sigma, "mode": c.mode} | r)
            arms[arm] = {"base_loss_db": float(loss[b].mean()), "base_overhead": pz.over(b, -1), "cells": rows,
                         "budget": budget(rows)}
        pays = []
        ref = f"{REF}@{ZERO.key}"
        for i, c in enumerate(cfg.cells):
            r = pz.contrast(f"hybu:K3@{c.key}", ref, c.d, SEED_BOOT + 20_000 + 1000 * ci + i, len(cfg.cells))
            pays.append({"cell": c.key} | r | {"gps_pays": bool(r["ci_adj_hi"] < DELTA_DB)})
        out["conds"][cond] = {"passes": int(len(np.unique(g))), "frames": int(len(g)), "ref_loss_db": float(loss[ref].mean()),
                              "ref_overhead": pz.over(ref, -1), "arms": arms, "gps_pays": pays, "per_site": per_site}
        if all(f"{GRID_ARMS[0]}@{c.key}" in loss for c in fs_cells(cfg.smoke)):
            out["conds"][cond]["corrected"] = corrected(cfg, pz, ci)
    out["summary"] = grid_summary(out)
    return out


def _ref_key(c: Cell) -> str:
    return ZERO.key if c.d == 0 else Cell(c.d, 0.0, "fs").key


def corrected(cfg: E9Config, pz: _Pooled, ci: int) -> dict[str, Any]:
    """Amendment 2 (post hoc, after the full results): a cell with delay d > 0 is compared with exact GPS plus the same
    forced full sweeps at frames 1..d (``fs`` cells), not with plain exact GPS, so both sides start identically."""
    cells = [c for c in cfg.cells if c != ZERO]
    arms: dict[str, Any] = {}
    for ai, arm in enumerate(GRID_ARMS):
        rows = []
        for i, c in enumerate(cells):
            r = pz.contrast(f"{arm}@{c.key}", f"{arm}@{_ref_key(c)}", c.d, SEED_BOOT + 300_000 + 1000 * ci + 100 * ai + i, len(cells))
            r["d_overhead"] = r["overhead"] - r["ref_overhead"]
            r["tolerated"] = bool(r["ci_adj_hi"] < DELTA_DB and r["d_overhead"] <= OVERHEAD_TOL)
            rows.append({"cell": c.key, "d": c.d, "sigma": c.sigma, "mode": c.mode, "ref": _ref_key(c)} | r)
        arms[arm] = {"cells": rows, "budget": budget(rows),
                     "fs_effect": {c.key: pz.contrast(f"{arm}@{c.key}", f"{arm}@{ZERO.key}", c.d, SEED_BOOT + 400_000 + 1000 * ci + 100 * ai + i, 1)
                                   for i, c in enumerate(fs_cells(cfg.smoke))}}
    pays = []
    for i, c in enumerate(cfg.cells):
        r = pz.contrast(f"hybu:K3@{c.key}", f"{REF}@{_ref_key(c)}", c.d, SEED_BOOT + 320_000 + 1000 * ci + i, len(cfg.cells))
        pays.append({"cell": c.key, "ref": _ref_key(c)} | r | {"gps_pays": bool(r["ci_adj_hi"] < DELTA_DB)})
    return {"arms": arms, "gps_pays": pays}


def budget(rows: list[dict[str, Any]]) -> dict[str, float]:
    """RR2: d* (sigma 0) and sigma* (delay 0), white error: the largest value with every smaller cell tolerated."""
    tol = {(r["d"], r["sigma"]): r["tolerated"] for r in rows if r["mode"] == "white"}
    d_star = 0
    for d in DELAYS[1:]:
        if tol.get((d, 0.0)) is not True:
            break
        d_star = d
    s_star = 0.0
    for s in SIGMAS[1:]:
        if tol.get((0, s)) is not True:
            break
        s_star = s
    return {"d_star_frames": float(d_star), "sigma_star_m": float(s_star)}


def grid_summary(g: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    c1u = g["conds"].get("C1u")
    if c1u:
        nw = next((r for r in c1u["arms"]["hybu:K3"]["cells"] if r["cell"] == NW_POINT.key), None)
        pay = next((r for r in c1u["gps_pays"] if r["cell"] == NW_POINT.key), None)
        if nw is None or pay is None:
            out["rr1_network_side"] = "n/a (cell not run)"
        else:
            out["rr1_network_side"] = ("supported" if nw["tolerated"] else
                                       "supported with a loss" if pay["gps_pays"] else "not supported")
        t = {a: {r["cell"] for r in c1u["arms"][a]["cells"] if r["tolerated"]} for a in ("trk:K3", f"{FT}:K3")}
        out["rr3_robust"] = ("trk:K3 more robust" if t["trk:K3"] > t[f"{FT}:K3"] else
                             f"{FT}:K3 more robust" if t[f"{FT}:K3"] > t["trk:K3"] else "no ordering")
        out["rr3_tolerated_cells"] = {a: sorted(v) for a, v in t.items()}
    out["rr2_budget"] = {c: {a: v["budget"] for a, v in e["arms"].items()} for c, e in g["conds"].items()}
    cor = {c: e["corrected"] for c, e in g["conds"].items() if "corrected" in e}
    if cor:  # amendment 2, post hoc: the same rules on the corrected contrasts
        o: dict[str, Any] = {"rr2_budget": {c: {a: v["budget"] for a, v in e["arms"].items()} for c, e in cor.items()}}
        if "C1u" in cor:
            nw = next((r for r in cor["C1u"]["arms"]["hybu:K3"]["cells"] if r["cell"] == NW_POINT.key), None)
            pay = next((r for r in cor["C1u"]["gps_pays"] if r["cell"] == NW_POINT.key), None)
            if nw is not None and pay is not None:
                o["rr1_network_side"] = "supported" if nw["tolerated"] else "supported with a loss" if pay["gps_pays"] else "not supported"
            t = {a: {r["cell"] for r in cor["C1u"]["arms"][a]["cells"] if r["tolerated"]} for a in ("trk:K3", f"{FT}:K3")}
            o["rr3_robust"] = ("trk:K3 more robust" if t["trk:K3"] > t[f"{FT}:K3"] else
                               f"{FT}:K3 more robust" if t[f"{FT}:K3"] > t["trk:K3"] else "no ordering")
            o["rr3_tolerated_cells"] = {a: sorted(v) for a, v in t.items()}
        out["corrected_post_hoc"] = o
    out["regression_all_identical"] = bool(g["regression"]) and all(r.get("all_identical") for r in g["regression"].values())
    return out


# --------------------------------------------------------------------------- stage 2b: cost tables


def arm_k(arm: str, kbar: float) -> int:
    m = re.search(r":K(\d+)", arm)
    if m:
        return int(m.group(1))
    if arm.startswith("hold_local_n"):
        return 2 * int(arm[len("hold_local_n")]) + 1
    if arm.startswith("hier_"):
        return 16
    if arm == "full_sweep":
        return NUM_BEAMS
    return max(1, round(kbar))  # adaptive: its mean set size (approximation, flagged in the table)


def _rep_results(cfg: E9Config, site: str, mapping: str) -> dict[str, list[dict[str, Any]]] | None:
    cond = MAPPINGS[mapping]
    if cond == "C1u":
        paths = [c1u_path(cfg, site, "e7arms"), c1u_path(cfg, site, "e8arms")]
    else:
        paths = [E7.e7_replay_path(cfg.e7, site, cond), E8.e8_replay_path(cfg.e8, site, cond)]
    if not all(p.exists() for p in paths):
        return None
    a, b = (dict(json.loads(p.read_text())["results"]) for p in paths)
    return a | {k: v for k, v in b.items() if k not in a}


def arm_metrics(u: Universe, rows_by_seed: list[list[dict[str, Any]]], nf: dict[str, float]) -> dict[str, Any]:
    """Seed-mean cost inputs and per-frame (seed-averaged) relative and absolute SE of one arm at one site."""
    kb, ff, losses = [], [], []
    rel: dict[float, list[Arr]] = {o: [] for o in OFFSETS_DB}
    se_abs: dict[float, list[Arr]] = {o: [] for o in OFFSETS_DB}
    for rows in rows_by_seed:
        frames = sum(r["n_frames"] for r in rows)
        kb.append(sum(r["beams_swept"] for r in rows) / frames)
        ff.append(sum(r["n_fallback"] + r["n_refresh"] for r in rows) / frames)
        losses.append(np.concatenate([np.asarray(r["eval_loss"]) for r in rows]))
        served_p, best_p, noise = [], [], []
        for r in rows:
            idx = drive_index(u.pooled, int(r["drive"].removeprefix("pass")))[np.asarray(r["eval_frames"], np.int64)]
            p = M.sanitize_powers(u.pooled.powers[idx]).astype(np.float64)
            served_p.append(p[np.arange(len(idx)), np.asarray(r["eval_served"], np.int64)])
            best_p.append(np.nanmax(np.where(np.isnan(p), -np.inf, p), axis=1))
            noise.append(np.full(len(idx), nf[r["scenario"]]))
        sp, bp, n0 = np.concatenate(served_p), np.concatenate(best_p), np.concatenate(noise)
        for o in OFFSETS_DB:
            s_served = NR.spectral_efficiency(NR.snr_lin(sp, n0, o))
            s_best = NR.spectral_efficiency(NR.snr_lin(bp, n0, o))
            rel[o].append(np.where(s_best > 0, s_served / np.maximum(s_best, 1e-12), 1.0))
            se_abs[o].append(s_served)
    return {"kbar": float(np.mean(kb)), "full_frac": float(np.mean(ff)), "loss_db": float(np.mean(np.stack(losses), 0).mean()),
            "frames": float(sum(r["n_frames"] for r in rows_by_seed[0])), "scored": float(len(losses[0])),
            "rel_se": {f"{o:g}": float(np.mean(np.stack(v), 0).mean()) for o, v in rel.items()},
            "se_bps_hz": {f"{o:g}": float(np.mean(np.stack(v), 0).mean()) for o, v in se_abs.items()}}


def cost_entry(arm: str, m: dict[str, Any], mapping: str) -> dict[str, Any]:
    """Deterministic 3GPP cost of one arm from its replay metrics (pre-registration section 8)."""
    k = arm_k(arm, m["kbar"])
    gps = arm.startswith(GPS_ARMS)
    learned = arm.startswith(LEARNED)
    e: dict[str, Any] = {"k": k, "k_approx": arm.endswith("adaptive_A"), "rs_symbols_per_occasion": m["kbar"],
                         "airtime_single_ue": {f"{p}": NR.airtime(m["kbar"], p) for p in PERIODS_MS},
                         "crossover_dl_csirs": NR.crossover_dl(m["kbar"], 1), "crossover_dl_ssb": NR.crossover_dl(m["kbar"], 4),
                         "crossover_ul": {f"M{x}": NR.crossover_ul(m["kbar"], x) for x in MUX},
                         "latency_ms": m["full_frac"] * NR.latency_ms(NUM_BEAMS, False) + (1 - m["full_frac"]) * NR.latency_ms(k, learned)}
    if mapping == "UE-DL":
        bits, reports = NR.uci_bits(k, 1.0 if arm == "full_sweep" else m["full_frac"], ue_side=gps)
        e |= {"uci_bits": bits, "report_rounds": reports}
    elif mapping == "NW-UL":
        e |= {"uci_bits": 0.0, "report_rounds": 0.0}
    return e


def net_rel_se(arm: str, m: dict[str, Any], mapping: str, n_ue: int, period_ms: float, offset: float, mux: int = 1) -> float:
    """Mean relative SE x (1 - RS airtime) of a cell of N UEs: a full sweep is shared, every other arm UE-specific."""
    if arm == "full_sweep":
        sym = NR.shared_symbols("UL" if mapping == "NW-UL" else "DL", n_ue, 1, mux)
    else:
        sym = NR.specific_symbols(n_ue, m["kbar"])
    eta = NR.airtime(sym, period_ms)
    return float(m["rel_se"][f"{offset:g}"] * (1.0 - eta)) if eta < 1 else float("nan")


def cost_analysis(cfg: E9Config, u: Universe) -> dict[str, Any]:
    nf = {str(sc): float(M.noise_floor(u.pooled.powers[u.pooled.scenario == sc])) for sc in np.unique(u.pooled.scenario)}
    out: dict[str, Any] = {"mappings": {}}
    for mapping in MAPPINGS:
        sites: dict[str, Any] = {}
        for s in cfg.sites:
            res = _rep_results(cfg, s, mapping)
            if res is None:
                continue
            arms: dict[str, Any] = {}
            for arm in COST_ARMS:
                seeded = [res[k] for k in sorted(res) if _strategy_base(k)[0] == arm and _strategy_base(k)[1] is not None]
                rows = seeded or ([res[arm]] if arm in res else [])
                if rows:
                    m = arm_metrics(u, rows, nf)
                    arms[arm] = m | {"cost": cost_entry(arm, m, mapping)}
            sites[s] = {"arms": arms, "map": operating_map(arms, mapping)}
        if sites:
            pooled = pool_sites(sites, mapping)
            out["mappings"][mapping] = {"cond": MAPPINGS[mapping], "sites": sites, "pooled": pooled,
                                        "pooled_map": operating_map(pooled, mapping)}
    return out


def pool_sites(sites: dict[str, Any], mapping: str) -> dict[str, Any]:
    """Frame-weighted pooling over sites (kbar and full_frac by frames, loss and SE by scored frames)."""
    out: dict[str, Any] = {}
    arms = {a for v in sites.values() for a in v["arms"]}
    for arm in COST_ARMS:
        if arm not in arms:
            continue
        ms = [v["arms"][arm] for v in sites.values() if arm in v["arms"]]
        fw, sw = np.array([m["frames"] for m in ms]), np.array([m["scored"] for m in ms])
        def wavg(key: str, w: Arr, ms: list[dict[str, Any]] = ms) -> float:
            return float(np.dot([m[key] for m in ms], w) / w.sum())
        m = {"kbar": wavg("kbar", fw), "full_frac": wavg("full_frac", fw), "loss_db": wavg("loss_db", sw),
             "frames": float(fw.sum()), "scored": float(sw.sum()),
             "rel_se": {o: float(np.dot([x["rel_se"][o] for x in ms], sw) / sw.sum()) for o in ms[0]["rel_se"]},
             "se_bps_hz": {o: float(np.dot([x["se_bps_hz"][o] for x in ms], sw) / sw.sum()) for o in ms[0]["se_bps_hz"]}}
        out[arm] = m | {"cost": cost_entry(arm, m, mapping)}
    return out


def operating_map(arms: dict[str, Any], mapping: str) -> list[dict[str, Any]]:
    rows = []
    for mux in (MUX if mapping == "NW-UL" else (1,)):
        for p in MAP_PERIODS_MS:
            for n in N_UES:
                vals = {a: net_rel_se(a, arms[a], mapping, n, p, MAP_OFFSET_DB, mux) for a in MAP_ARMS if a in arms}
                ok = {a: v for a, v in vals.items() if not math.isnan(v)}
                best = max(ok, key=lambda a: ok[a]) if ok else None
                rows.append({"mux": mux, "period_ms": p, "n_ue": n, "best": best, "net_rel_se": vals})
    return rows


# --------------------------------------------------------------------------- report


def analyse(cfg: E9Config, u: Universe) -> dict[str, Any]:
    return {"spec": "docs/v2/experiments/E9_system_replay.md", "smoke": cfg.smoke, "delta_db": DELTA_DB,
            "overhead_tol": OVERHEAD_TOL, "nw_point": NW_POINT.key, "grid": grid_analysis(cfg, u),
            "cost": {} if cfg.smoke else cost_analysis(cfg, u),
            "constants": {"symbols_per_ms": NR.SYMBOLS_PER_MS, "rs_symbols_per_slot": NR.RS_SYMBOLS_PER_SLOT,
                          "full_report_bits": NR.FULL_REPORT_BITS, "infer_p95_ms": NR.INFER_P95_MS,
                          "se_max": NR.SE_MAX, "shannon_alpha": NR.SHANNON_ALPHA}}


def to_markdown(r: dict[str, Any]) -> str:
    g, sm = r["grid"], r["grid"]["summary"]
    out = ["# E9 results DRAFT (tables only, no interpretation)" + (" — SMOKE (adaptation passes, not analysed)" if r["smoke"] else ""), "",
           "Generated by `scripts/v2_run_e9.py` from `docs/v2/experiments/E9_system_replay.md`. E7 test drives, lag 1 "
           "frame (0.1 s). C1u = network-side uplink (1 dB error, no report quantisation); C1 = UE-side (1 dB error + NR "
           f"L1-RSRP). Grid contrasts pooled over sites, pass bootstrap, Bonferroni over cells. delta = {r['delta_db']} dB; a "
           f"tolerated cell also raises overhead by at most {100 * r['overhead_tol']:g} pp.", "",
           "## Reading rules (pre-registered)", "",
           f"* **RR1 network-side placement** (C1u, hybu:K3 at {r['nw_point']}): **{sm.get('rr1_network_side', 'n/a')}**",
           f"* **RR2 GPS budget** (d* frames at sigma 0, sigma* m at delay 0): {json.dumps(sm.get('rr2_budget', {}))}",
           f"* **RR3 robustness** (C1u, trk:K3 vs {FT}:K3): **{sm.get('rr3_robust', 'n/a')}**",
           f"* Regression (cell (0,0) under C1 identical to E7/E8): {sm.get('regression_all_identical')}",
           f"* **Corrected, POST HOC (amendment 2; delay cells against exact GPS + forced start sweeps):** {json.dumps(sm.get('corrected_post_hoc', {}))}", ""]
    for cond, e in g["conds"].items():
        out += [f"## Grid, {cond} ({e['passes']} passes, {e['frames']} scored frames; reference {REF}: "
                f"{_fmt(e['ref_loss_db'], 4)} dB at overhead {_fmt(e['ref_overhead'])})", ""]
        for arm, a in e["arms"].items():
            out += [f"### {arm} (exact GPS: {_fmt(a['base_loss_db'], 4)} dB, overhead {_fmt(a['base_overhead'])}; budget {a['budget']})", "",
                    "| cell | loss (dB) | diff vs exact | CI adj | overhead | d overhead | tolerated |", "|---|---|---|---|---|---|---|"]
            for x in a["cells"]:
                out.append(f"| {x['cell']} | {_fmt(x['loss_db'], 4)} | {_fmt(x['mean_db_diff'], 4)} | [{_fmt(x['ci_adj_lo'], 4)}, "
                           f"{_fmt(x['ci_adj_hi'], 4)}] | {_fmt(x['overhead'])} | {_fmt(x['d_overhead'])} | {x['tolerated']} |")
            out.append("")
        if "corrected" in e:
            cor = e["corrected"]
            out += [f"### Corrected (amendment 2, POST HOC): delay cells against exact GPS + the same forced start sweeps ({cond})", "",
                    "| arm | cell | ref | diff | CI adj | d overhead | tolerated |", "|---|---|---|---|---|---|---|"]
            for arm, a in cor["arms"].items():
                for x in a["cells"]:
                    if x["d"] > 0:
                        out.append(f"| {arm} | {x['cell']} | {x['ref']} | {_fmt(x['mean_db_diff'], 4)} | [{_fmt(x['ci_adj_lo'], 4)}, "
                                   f"{_fmt(x['ci_adj_hi'], 4)}] | {_fmt(x['d_overhead'])} | {x['tolerated']} |")
            out += ["", "Effect of the forced start sweeps alone (fs cell minus exact GPS, frames j > d; exploratory):", "",
                    "| arm | " + " | ".join(cor["arms"][GRID_ARMS[0]]["fs_effect"]) + " |", "|---|" + "---|" * len(cor["arms"][GRID_ARMS[0]]["fs_effect"])]
            for arm, a in cor["arms"].items():
                out.append(f"| {arm} | " + " | ".join(_fmt(v["mean_db_diff"], 3) for v in a["fs_effect"].values()) + " |")
            out += ["", "| GPS still pays (corrected) cell | ref | diff | CI adj | pays |", "|---|---|---|---|---|"]
            for x in cor["gps_pays"]:
                out.append(f"| {x['cell']} | {x['ref']} | {_fmt(x['mean_db_diff'], 4)} | [{_fmt(x['ci_adj_lo'], 4)}, {_fmt(x['ci_adj_hi'], 4)}] | {x['gps_pays']} |")
            out.append("")
        out += ["### GPS still pays (hybu:K3 at the cell minus hold +/-1 + refresh 10)", "",
                "| cell | diff | CI adj | hybu overhead | pays |", "|---|---|---|---|---|"]
        for x in e["gps_pays"]:
            out.append(f"| {x['cell']} | {_fmt(x['mean_db_diff'], 4)} | [{_fmt(x['ci_adj_lo'], 4)}, {_fmt(x['ci_adj_hi'], 4)}] | "
                       f"{_fmt(x['overhead'])} | {x['gps_pays']} |")
        out.append("")
    for mapping, e in r.get("cost", {}).get("mappings", {}).items():
        out += [f"## Cost and spectral efficiency, {mapping} (replays {e['cond']}), pooled over sites", "",
                "| arm | K | RS sym/occasion | airtime 1 UE @20/100 ms | N* DL CSI-RS | N* DL SSB | N* UL M1/M4 | UCI bits | report rounds | latency ms | loss dB | rel SE 0/10/20 dB | SE b/s/Hz @10 dB |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for arm, m in e["pooled"].items():
            c = m["cost"]
            ul = "/".join("all" if v is None else str(v) for v in c["crossover_ul"].values())
            out.append(f"| {arm} | {c['k']}{'~' if c['k_approx'] else ''} | {_fmt(c['rs_symbols_per_occasion'], 2)} | "
                       f"{_fmt(100 * c['airtime_single_ue']['20'], 3)}% / {_fmt(100 * c['airtime_single_ue']['100'], 3)}% | "
                       f"{c['crossover_dl_csirs']} | {c['crossover_dl_ssb']} | {ul} | {_fmt(c.get('uci_bits', float('nan')), 1)} | "
                       f"{_fmt(c.get('report_rounds', float('nan')), 2)} | {_fmt(c['latency_ms'], 3)} | {_fmt(m['loss_db'], 3)} | "
                       f"{' / '.join(_fmt(v, 4) for v in m['rel_se'].values())} | {_fmt(m['se_bps_hz']['10'], 3)} |")
        out += ["", f"Operating map (pooled; best net relative SE at offset +{MAP_OFFSET_DB:g} dB; full sweep shared, others UE-specific):", "",
                "| mux | period ms | N UEs | best | " + " | ".join(MAP_ARMS) + " |", "|---|---|---|---|" + "---|" * len(MAP_ARMS)]
        for x in e["pooled_map"]:
            out.append(f"| {x['mux']} | {x['period_ms']} | {x['n_ue']} | {x['best']} | "
                       + " | ".join(_fmt(x['net_rel_se'].get(a, float('nan')), 4) for a in MAP_ARMS) + " |")
        out += ["", "Per-site best arm (period 100 ms, mux 1):", "", "| site | N=1 | N=4 | N=16 | N=64 |", "|---|---|---|---|---|"]
        for s, v in e["sites"].items():
            best = {x["n_ue"]: x["best"] for x in v["map"] if x["period_ms"] == 100 and x["mux"] == 1}
            out.append(f"| {s} | " + " | ".join(str(best.get(n)) for n in N_UES) + " |")
        out.append("")
    return "\n".join(out) + "\n"


def run_all(cfg: E9Config, md_path: Path | None = None, analyse_only: bool = False) -> dict[str, Any]:
    u = build_universe(cfg.e7.e5.e4().e2())
    if not analyse_only:
        run_replays(cfg, u)
    res = analyse(cfg, u)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "e9_results.json").write_text(json.dumps(res, indent=1, default=float))
    if md_path is not None:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(to_markdown(res), encoding="utf-8")
    return res
