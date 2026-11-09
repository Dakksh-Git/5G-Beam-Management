# ruff: noqa: E501
"""E11: coverage-guaranteed beam shortlist (docs/v2/experiments/E11_conformal_shortlist.md).

Stages (resumable, default outputs/v2/e11):

1. calibration (CPU, one process per site): the seed-mean ft_2 scorer in a K=1 closed loop (amendment 1) on passes 3-4 (C1);
   nonconformity s = 1 - max p over the beams within 1 dB of the true best, on every scored frame.
2. replays (CPU, one process per site): conformal arms (split; ACI with audits every R frames), fixed K = 1..8 and
   policy A with the seed-mean scorer, hold + refresh and the union hybrid as context, on the E7 test drives under C1.
3. analysis: realised coverage (with pass-bootstrap CIs), overhead and loss per site; RR1 validity, RR2 efficiency.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from beammgmt.v2.deploy.conformal import Calibrator, Conformal, MeanScorer, good_beams, nonconformity
from beammgmt.v2.deploy.hybrid import Hybrid
from beammgmt.v2.deploy.policy import PolicyConfig
from beammgmt.v2.deploy.replay import NUM_BEAMS, Adaptive, Hold, Strategy, replay_drive
from beammgmt.v2.deploy.runtime import OnnxScorer
from beammgmt.v2.deploy.tracking import Tracker
from beammgmt.v2.eval import metrics as M

from ._compat import Arr
from .analysis import _boot_ci, _fmt
from .runner_e2 import Universe, build_universe
from .runner_e5 import FT, OP_A, model_path
from .runner_e7 import E7Config, ScenarioSpec, condition_cfg, scenario_specs
from .sites import site_dirname

log = logging.getLogger("e11")

COND = "C1"
TARGETS = (0.10, 0.05)
RS = (10, 20, 50)
KS_FIXED = tuple(range(1, 9))
TOL = 0.02
R_MAIN = 20
MIN_VALID = 7
MIN_EFFICIENT = 5
SEED_BOOT = 20261123
SMOKE_SITES = ("S34", "tempe_s5")
REF = "hold_local_n1+refresh10"


@dataclass
class E11Config:
    out_dir: Path
    e7: E7Config
    workers: int = 8
    smoke: bool = False

    @property
    def sites(self) -> tuple[str, ...]:
        return SMOKE_SITES if self.smoke else self.e7.sites

    @property
    def rs(self) -> tuple[int, ...]:
        return (10,) if self.smoke else RS


def _tag(t: float) -> str:
    return f"a{round(t * 100):02d}"


def _scorer(models: list[str]) -> MeanScorer:
    return MeanScorer([OnnxScorer(m) for m in models])


# --------------------------------------------------------------------------- stage 1: calibration


@dataclass
class CalJob:
    site: str
    scenarios: list[ScenarioSpec]
    models: list[str]


def calibrate_site(job: CalJob) -> dict[str, Any]:
    import torch

    torch.set_num_threads(1)
    t0 = time.perf_counter()
    cal = Calibrator(_scorer(job.models), k=1)  # amendment 1: the worst-case (K=1) history loop
    scores: list[float] = []
    for spec in job.scenarios:
        rcfg = condition_cfg(COND, spec.noise_floor)
        for d in spec.drives:
            r = replay_drive(d, cal, rcfg)
            p = M.sanitize_powers(d.powers)
            for j in r.eval_frames:
                probs = cal.probs.get((d.name, j))
                if probs is not None:
                    scores.append(nonconformity(probs, good_beams(p[j])))
    return {"site": job.site, "seconds": time.perf_counter() - t0, "n": len(scores), "scores": sorted(scores),
            "drives": sum(len(s.drives) for s in job.scenarios)}


def cal_path(cfg: E11Config, site: str) -> Path:
    return cfg.out_dir / "calibration" / f"{site_dirname(site)}.json"


# --------------------------------------------------------------------------- stage 2: replays


@dataclass
class SiteJob:
    site: str
    scenarios: list[ScenarioSpec]
    models: list[str]
    cal: list[float]
    rs: tuple[int, ...]


def replay_site(job: SiteJob) -> dict[str, Any]:
    import torch

    torch.set_num_threads(1)
    t0 = time.perf_counter()
    ms = _scorer(job.models)
    cal = np.asarray(job.cal)
    conformal: list[Conformal] = []
    for t in TARGETS:  # one object per site: the ACI state runs across the site's drives in order
        conformal.append(Conformal(ms, cal, t, None, f"cp_split:{_tag(t)}"))
        conformal += [Conformal(ms, cal, t, R, f"aci:{_tag(t)}:R{R}") for R in job.rs]
    res: dict[str, list[dict[str, Any]]] = {}
    for spec in job.scenarios:
        rcfg = condition_cfg(COND, spec.noise_floor)
        per: list[Strategy] = [Hold(1, refresh_every=10), Hold(2, refresh_every=10)]
        per += [Adaptive(ms, PolicyConfig(k_min=K, k_max=K, min_conf=0.0), f"{FT}m:K{K}") for K in KS_FIXED]
        per.append(Adaptive(ms, PolicyConfig(**OP_A), f"{FT}m:adaptive_A"))  # type: ignore[arg-type]
        per += [Hybrid(ms, Tracker(spec.geometry, K, spec.alpha), K, "union", f"hybum:K{K}") for K in (3, 5)]
        for st in [*per, *conformal]:
            rows = res.setdefault(st.name, [])
            for d in spec.drives:
                r = replay_drive(d, st, rcfg)
                rows.append({**r.as_dict(), "beams_swept": r.beams_swept, "eval_frames": r.eval_frames,
                             "eval_loss": r.eval_loss, "eval_covered": r.eval_covered, "scenario": spec.scenario})
    traces = {c.name: c.alpha_trace for c in conformal if c.audit_every}
    return {"site": job.site, "seconds": time.perf_counter() - t0, "results": res, "alpha_trace": traces}


def replay_out(cfg: E11Config, site: str) -> Path:
    return cfg.out_dir / "replay" / f"{site_dirname(site)}.json"


def run_stages(cfg: E11Config, u: Universe) -> None:
    e5 = cfg.e7.e5
    models = {s: [str(model_path(e5, s, FT, k, ".int8.onnx")) for k in range(e5.n_seeds)] for s in cfg.sites}
    todo_cal = [s for s in cfg.sites if not cal_path(cfg, s).exists()]
    if todo_cal:
        fresh = scenario_specs(dataclasses.replace(cfg.e7, smoke=False, drive_set="fresh"), u)
        (cfg.out_dir / "calibration").mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(max_workers=min(cfg.workers, len(todo_cal))) as ex:
            for r in ex.map(calibrate_site, [CalJob(s, fresh[s], models[s]) for s in todo_cal]):
                cal_path(cfg, r["site"]).write_text(json.dumps(r))
                log.info("calibration %s: %d scores from %d drives in %.0fs", r["site"], r["n"], r["drives"], r["seconds"])
    todo = [s for s in cfg.sites if not replay_out(cfg, s).exists()]
    if not todo:
        return
    specs = scenario_specs(cfg.e7, u)
    (cfg.out_dir / "replay").mkdir(parents=True, exist_ok=True)
    jobs = [SiteJob(s, specs[s], models[s], json.loads(cal_path(cfg, s).read_text())["scores"], cfg.rs) for s in todo]
    with ProcessPoolExecutor(max_workers=min(cfg.workers, len(jobs))) as ex:
        for r in ex.map(replay_site, jobs):
            replay_out(cfg, r["site"]).write_text(json.dumps(r))
            log.info("replay %s done in %.0fs", r["site"], r["seconds"])


# --------------------------------------------------------------------------- stage 3: analysis


def arm_stats(rows: list[dict[str, Any]], seed: int) -> dict[str, float]:
    cov = np.concatenate([np.asarray(r["eval_covered"], np.float64) for r in rows])
    g = np.concatenate([np.full(len(r["eval_covered"]), int(r["drive"].removeprefix("pass"))) for r in rows])
    lo, hi = _boot_ci(cov, g, np.random.default_rng(seed), 0.05)
    frames = sum(r["n_frames"] for r in rows)
    return {"coverage": float(cov.mean()), "cov_lo": lo, "cov_hi": hi, "frames": float(len(cov)),
            "overhead": sum(r["beams_swept"] for r in rows) / (frames * NUM_BEAMS),
            "loss_db": float(np.concatenate([np.asarray(r["eval_loss"]) for r in rows]).mean()),
            "refresh_frac": sum(r["n_refresh"] for r in rows) / frames, "fallback_frac": sum(r["n_fallback"] for r in rows) / frames}


def regression(cfg: E11Config, site: str, rep: dict[str, Any]) -> bool | None:
    p = cfg.e7.out_dir / "replay" / f"{site_dirname(site)}__{COND}.json"
    if not p.exists():
        return None
    theirs = json.loads(p.read_text())["results"].get(REF)
    mine = rep["results"].get(REF)
    return bool(theirs is not None and mine is not None and len(mine) == len(theirs) and all(
        x["drive"] == y["drive"] and x["eval_frames"] == y["eval_frames"] and x["eval_loss"] == y["eval_loss"]
        for x, y in zip(mine, theirs, strict=True)))


def analyse(cfg: E11Config) -> dict[str, Any]:
    out: dict[str, Any] = {"spec": "docs/v2/experiments/E11_conformal_shortlist.md", "smoke": cfg.smoke, "cond": COND,
                           "targets": TARGETS, "tol": TOL, "sites": {}}
    for s in cfg.sites:
        p = replay_out(cfg, s)
        if not p.exists():
            continue
        rep = json.loads(p.read_text())
        cal = json.loads(cal_path(cfg, s).read_text())
        arms = {n: arm_stats(rows, SEED_BOOT + i) for i, (n, rows) in enumerate(sorted(rep["results"].items()))}
        site: dict[str, Any] = {"arms": arms, "n_cal": cal["n"], "regression_ref_identical": regression(cfg, s, rep),
                                "final_alpha": {k: (v[-1] if v else None) for k, v in rep["alpha_trace"].items()},
                                "audits": {k: len(v) for k, v in rep["alpha_trace"].items()}}
        r = min((x for x in cfg.rs), key=lambda x: abs(x - R_MAIN))
        site["rr1"] = {_tag(t): bool(arms[f"aci:{_tag(t)}:R{r}"]["coverage"] >= 1 - t - TOL) for t in TARGETS}
        aci = arms[f"aci:{_tag(0.10)}:R{r}"]
        ok = [K for K in KS_FIXED if arms[f"{FT}m:K{K}"]["coverage"] >= aci["coverage"]]
        k_cmp = min(ok) if ok else None
        site["rr2"] = {"comparator_k": k_cmp, "aci_overhead": aci["overhead"],
                       "comparator_overhead": arms[f"{FT}m:K{k_cmp}"]["overhead"] if k_cmp else None,
                       "efficient": bool(k_cmp is None or aci["overhead"] < arms[f"{FT}m:K{k_cmp}"]["overhead"])}
        out["sites"][s] = site
    n = len(cfg.sites)
    sites = out["sites"]
    out["summary"] = {
        "rr1_valid_sites": {_tag(t): [s for s, v in sites.items() if v["rr1"][_tag(t)]] for t in TARGETS},
        "rr1_valid": all(sum(v["rr1"][_tag(t)] for v in sites.values()) >= MIN_VALID for t in TARGETS) and len(sites) == n,
        "rr2_efficient_sites": [s for s, v in sites.items() if v["rr2"]["efficient"]],
        "rr2_efficient": sum(v["rr2"]["efficient"] for v in sites.values()) >= MIN_EFFICIENT and len(sites) == n,
        "regression_all_identical": all(v["regression_ref_identical"] for v in sites.values()),
    }
    return out


def to_markdown(r: dict[str, Any]) -> str:
    sm = r["summary"]
    out = ["# E11 results DRAFT (tables only, no interpretation)" + (" — SMOKE (not analysed)" if r["smoke"] else ""), "",
           "Generated by `scripts/v2_run_e11.py` from `docs/v2/experiments/E11_conformal_shortlist.md`. E7 test drives, C1, lag 1. "
           "Coverage = the swept set holds a beam within 1 dB of the true best, on scored link frames. Overhead includes audits.", "",
           "## Reading rules (pre-registered)", "",
           f"* **RR1 validity** (ACI R={R_MAIN}, coverage >= 1 - alpha - {TOL}): valid sites {json.dumps(sm['rr1_valid_sites'])}. "
           f"**Valid: {'yes' if sm['rr1_valid'] else 'no'}** (needs >= {MIN_VALID} for both targets).",
           f"* **RR2 efficiency** (alpha 0.10, R={R_MAIN}, vs the cheapest fixed K with at least its coverage): efficient at "
           f"{', '.join(sm['rr2_efficient_sites']) or '-'}. **Efficient: {'yes' if sm['rr2_efficient'] else 'no'}** (needs >= {MIN_EFFICIENT}).",
           f"* Regression ({REF} = E7 C1 per drive): {sm['regression_all_identical']}", ""]
    for s, v in r["sites"].items():
        out += [f"## {s} ({v['n_cal']} calibration scores; RR2 comparator K={v['rr2']['comparator_k']}; final alpha {json.dumps(v['final_alpha'])})", "",
                "| arm | coverage | 95% CI | overhead | loss (dB) | audits+refresh | fallbacks |", "|---|---|---|---|---|---|---|"]
        for n, m in sorted(v["arms"].items(), key=lambda kv: kv[1]["overhead"]):
            out.append(f"| {n} | {_fmt(m['coverage'], 3)} | [{_fmt(m['cov_lo'], 3)}, {_fmt(m['cov_hi'], 3)}] | {_fmt(m['overhead'])} | "
                       f"{_fmt(m['loss_db'], 3)} | {_fmt(m['refresh_frac'])} | {_fmt(m['fallback_frac'])} |")
        out.append("")
    return "\n".join(out) + "\n"


def run_all(cfg: E11Config, md_path: Path | None = None, analyse_only: bool = False) -> dict[str, Any]:
    if not analyse_only:
        run_stages(cfg, build_universe(cfg.e7.e5.e4().e2()))
    res = analyse(cfg)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "e11_results.json").write_text(json.dumps(res, indent=1, default=float))
    if md_path is not None:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(to_markdown(res), encoding="utf-8")
    return res


_ = Arr  # re-exported type for callers
