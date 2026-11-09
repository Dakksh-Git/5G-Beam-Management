# ruff: noqa: E501
"""E7: baseline suite and measurement robustness (docs/v2/experiments/E7_baseline_suite.md).

Stages (resumable from the files under ``out_dir``, default outputs/v2/e7):

1. selection (CPU, main process): per scenario, the tracker gain alpha on the A_2 adaptation passes (K=3, C0) and the
   popularity set (most frequent best beams of the A_2 link frames). No test drive is used.
2. replay (CPU, one process per site x condition): every arm over the E5 test drives (or, for the smoke run, the A_2
   passes) under C0 (exact) and C1 (1 dB error + NR L1-RSRP quantisation).
3. analysis: sanity checks against E5, families T and R per condition, verdicts with the 0.1 dB smallest effect of
   interest, reading rules RR1-RR3, pooled and secondary tables. Written to e7_results.json and the DRAFT.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from beammgmt.v2.deploy.policy import PolicyConfig
from beammgmt.v2.deploy.replay import (
    Adaptive,
    Drive,
    DriveResult,
    FullSweep,
    Hold,
    ReplayConfig,
    Strategy,
    drive_seed,
    drives_from_table,
    pool,
    replay_drive,
)
from beammgmt.v2.deploy.runtime import OnnxScorer
from beammgmt.v2.deploy.tracking import (
    TRACKER_ALPHAS,
    Geometry,
    GeoPointer,
    Hierarchical,
    HoldTrigger,
    Popularity,
    RandomK,
    Tracker,
)
from beammgmt.v2.eval import metrics as M
from beammgmt.v2.eval import stats as S

from ._compat import Arr
from .analysis import ALPHA, N_BOOT, _boot_ci, _fmt
from .runner_e2 import Universe, build_horizon, build_universe
from .runner_e4 import make_split
from .runner_e5 import FT, OP_A, E5Config, H, SiteFrames, model_path, replay_path, site_frames
from .siteagnostic import with_positions
from .sites import site_dirname

log = logging.getLogger("e7")

DELTA_DB = 0.1  # smallest effect of interest (E7 section 7)
SEED_MEAS = 20261114
SEED_BOOT = 20261115
SIGMA_C1_DB = 1.0
N_ADAPT_SEL = 2  # A_2: the passes ft_2 was fine-tuned on
MIN_NOT_WORSE = 6
MIN_PRACTICAL = 3
CONDITIONS = ("C0", "C1")
KS_MODEL = (3, 5)
REFRESH = (10, 20)


def condition_cfg(cond: str, noise_floor: float) -> ReplayConfig:
    if cond == "C0":
        return ReplayConfig(noise_floor=noise_floor, lag=1)
    if cond == "C1":
        return ReplayConfig(noise_floor=noise_floor, lag=1, meas_sigma_db=SIGMA_C1_DB, nr_quant=True, meas_seed=SEED_MEAS)
    if cond == "C1u":  # E9 network-side uplink: the C1 error draw without report quantisation
        return ReplayConfig(noise_floor=noise_floor, lag=1, meas_sigma_db=SIGMA_C1_DB, nr_quant=False, meas_seed=SEED_MEAS)
    raise ValueError(cond)


@dataclass
class E7Config:
    out_dir: Path
    e5: E5Config
    workers: int = 8
    smoke: bool = False  # smoke: the A_2 adaptation passes (2 per scenario) instead of the test drives
    drive_set: str = "test"  # "test" (E5 test drives) or "fresh" (passes 3-4 of each scenario, A_4 minus A_2: E8b)

    @property
    def sites(self) -> tuple[str, ...]:
        return self.e5.sites


# --------------------------------------------------------------------------- stage 1: selection


@dataclass
class ScenarioSpec:
    scenario: str
    noise_floor: float
    geometry: Geometry
    alpha: float
    alpha_losses: dict[str, float]
    popular: list[int]
    drives: list[Drive] = field(repr=False)


def _geometry(u: Universe, sc: str) -> Geometry:
    c = u.features.calibrations[sc]
    return Geometry(float(c.theta), float(c.b), float(c.a), float(c.boresight_rad))


def select_alpha(geo: Geometry, drives: list[Drive], noise_floor: float) -> tuple[float, dict[str, float]]:
    """Tracker gain with the lowest pooled K=3 link-frame loss under C0 on the adaptation drives (ties: smaller)."""
    cfg = condition_cfg("C0", noise_floor)
    losses: dict[str, float] = {}
    for a in TRACKER_ALPHAS:
        p = pool([replay_drive(d, Tracker(geo, 3, a), cfg) for d in drives])
        losses[f"{a:g}"] = float(p["mean_loss_db"])
    best = min(TRACKER_ALPHAS, key=lambda a: (losses[f"{a:g}"], a))
    return float(best), losses


def popular_beams(drives: list[Drive], k: int = 3) -> list[int]:
    counts = np.zeros(64, dtype=np.int64)
    for d in drives:
        p = M.sanitize_powers(d.powers)
        ok = d.link & np.isfinite(p).any(axis=1)
        b = np.nanargmax(np.where(np.isnan(p[ok]), -np.inf, p[ok]), axis=1) if ok.any() else np.zeros(0, np.int64)
        counts += np.bincount(b, minlength=64)
    return [int(x) for x in np.lexsort((np.arange(64), -counts))[:k]]


def scenario_specs(cfg: E7Config, u: Universe) -> dict[str, list[ScenarioSpec]]:
    hz = build_horizon(u, H)
    tab = with_positions(u.pooled, u.features.pos_calibrated)
    out: dict[str, list[ScenarioSpec]] = {}
    for s in cfg.sites:
        sp = make_split(u, hz, s, cfg.e5.e4().n_grid)
        test_uids = np.unique(hz.ws.pass_ids[sp.test])
        adapt = np.asarray(sp.adapt_passes[N_ADAPT_SEL])
        specs = []
        for sc in dict.fromkeys(tab.scenario[u.site_of_frame == s].tolist()):
            m = tab.scenario == sc
            mine = np.unique(tab.pass_uid[m])
            nf = float(M.noise_floor(tab.powers[m]))
            geo = _geometry(u, str(sc))
            a_drives = drives_from_table(tab, np.intersect1d(adapt, mine))
            alpha, losses = select_alpha(geo, a_drives, nf)
            pop = popular_beams(a_drives)
            if cfg.smoke:
                run = a_drives
            elif cfg.drive_set == "fresh":
                fresh = np.setdiff1d(np.asarray(sp.adapt_passes[4]), adapt)
                run = drives_from_table(tab, np.intersect1d(fresh, mine))
            else:
                run = drives_from_table(tab, np.intersect1d(test_uids, mine))
            specs.append(ScenarioSpec(str(sc), nf, geo, alpha, losses, pop, run))
            log.info("%s %s: alpha %.1f (A_2 losses %s), pop3 %s, %d drives", s, sc, alpha, losses, pop, len(run))
        out[s] = specs
    return out


# --------------------------------------------------------------------------- stage 2: replay


@dataclass
class SiteJob:
    site: str
    cond: str
    scenarios: list[ScenarioSpec]
    models: dict[str, str]  # "<arm>:s<seed>" -> INT8 path
    n_seeds: int


def strategies_for(job: SiteJob, spec: ScenarioSpec, scorers: dict[str, OnnxScorer]) -> list[Strategy]:
    out: list[Strategy] = [FullSweep(), Hold(1), Hold(2)]
    out += [Hold(n, refresh_every=r) for n in (1, 2) for r in REFRESH]
    out += [HoldTrigger(1), HoldTrigger(2), Hierarchical(), RandomK(3), Popularity(np.array(spec.popular))]
    out += [GeoPointer(spec.geometry, k) for k in (1, 3, 5)]
    out += [Tracker(spec.geometry, k, spec.alpha) for k in KS_MODEL]
    for k in range(job.n_seeds):
        ft, lo = scorers[f"{FT}:s{k}"], scorers[f"loso:s{k}"]
        out += [Adaptive(ft, PolicyConfig(k_min=K, k_max=K, min_conf=0.0), f"{FT}:K{K}:s{k}") for K in KS_MODEL]
        out.append(Adaptive(ft, PolicyConfig(**OP_A), f"{FT}:adaptive_A:s{k}"))  # type: ignore[arg-type]
        out.append(Adaptive(lo, PolicyConfig(k_min=3, k_max=3, min_conf=0.0), f"loso:K3:s{k}"))
    return out


def secondary(drive: Drive, r: DriveResult, noise_floor: float) -> dict[str, float]:
    """Noise-subtracted dB loss and relative spectral-efficiency loss summed over the scored frames (E7 section 6)."""
    if not r.eval_frames:
        return {"ns_loss_sum": 0.0, "se_loss_sum": 0.0}
    p = M.sanitize_powers(drive.powers)
    fr = np.asarray(r.eval_frames)
    best = np.nanmax(np.where(np.isnan(p[fr]), -np.inf, p[fr]), axis=1)
    got = p[fr, np.asarray(r.eval_served)]
    def ns(x: Arr) -> Arr:
        return np.asarray(np.maximum(x - noise_floor, 0.01 * noise_floor))

    ns_loss = 10 * np.log10(ns(best) / ns(got))
    se_b, se_g = np.log2(1 + ns(best) / noise_floor), np.log2(1 + ns(got) / noise_floor)
    return {"ns_loss_sum": float(ns_loss.sum()), "se_loss_sum": float((1 - se_g / se_b).sum())}


def replay_site(job: SiteJob) -> dict[str, Any]:
    import torch

    torch.set_num_threads(1)
    t0 = time.perf_counter()
    scorers = {k: OnnxScorer(v) for k, v in job.models.items()}
    res: dict[str, list[dict[str, Any]]] = {}
    err_hash: dict[str, str] = {}
    for spec in job.scenarios:
        rcfg = condition_cfg(job.cond, spec.noise_floor)
        for st in strategies_for(job, spec, scorers):
            rows = res.setdefault(st.name, [])
            for d in spec.drives:
                r = replay_drive(d, st, rcfg)
                rows.append({**r.as_dict(), "beams_swept": r.beams_swept, "eval_frames": r.eval_frames,
                             "eval_loss": r.eval_loss, "eval_served": r.eval_served, "scenario": spec.scenario,
                             **secondary(d, r, spec.noise_floor)})
        if rcfg.meas_sigma_db > 0:
            for d in spec.drives:  # the common error matrix every strategy saw (sanity 3)
                e = drive_seed(rcfg, d.name).normal(0.0, rcfg.meas_sigma_db, (len(d), rcfg.num_beams))
                err_hash[d.name] = hashlib.sha1(e.tobytes()).hexdigest()[:12]
    return {"site": job.site, "cond": job.cond, "seconds": time.perf_counter() - t0, "results": res,
            "err_hash": err_hash, "alpha": {s.scenario: s.alpha for s in job.scenarios},
            "alpha_losses": {s.scenario: s.alpha_losses for s in job.scenarios},
            "popular": {s.scenario: s.popular for s in job.scenarios}}


def e7_replay_path(cfg: E7Config, site: str, cond: str) -> Path:
    return cfg.out_dir / "replay" / f"{site_dirname(site)}__{cond}.json"


def run_replays(cfg: E7Config, u: Universe) -> None:
    todo = [(s, c) for s in cfg.sites for c in CONDITIONS if not e7_replay_path(cfg, s, c).exists()]
    if not todo:
        return
    specs = scenario_specs(cfg, u)
    (cfg.out_dir / "replay").mkdir(parents=True, exist_ok=True)
    jobs = [SiteJob(s, c, specs[s], {f"{a}:s{k}": str(model_path(cfg.e5, s, a, k, ".int8.onnx")) for a in (FT, "loso")
                                     for k in range(cfg.e5.n_seeds)}, cfg.e5.n_seeds) for s, c in todo]
    with ProcessPoolExecutor(max_workers=min(cfg.workers, len(jobs))) as ex:
        for r in ex.map(replay_site, jobs):
            e7_replay_path(cfg, r["site"], r["cond"]).write_text(json.dumps(r))
            log.info("replay %s %s done in %.0fs", r["site"], r["cond"], r["seconds"])


# --------------------------------------------------------------------------- stage 3: analysis


def contrast_specs() -> list[tuple[str, int, str, str]]:
    t = [("T", K, f"{FT}:K{K}", f"trk:K{K}") for K in KS_MODEL]
    r = [("R", 3, f"{FT}:K3", "hold_local_n1+refresh10"), ("R", 5, f"{FT}:K5", "hold_local_n2+refresh10"),
         ("R", 5, f"{FT}:K5", "hier_8x8")]
    return t + r


def verdict(r: dict[str, Any], delta: float = DELTA_DB) -> str:
    lo, hi = r["ci_adj_lo"], r["ci_adj_hi"]
    if r["reject_holm"] and r["mean_db_diff"] < 0:
        return "better (practical)" if hi < -delta else "better (< delta)"
    if r["reject_holm"] and r["mean_db_diff"] > 0:
        return "worse (practical)" if lo > delta else "worse (< delta)"
    if -delta < lo and hi < delta:
        return "equivalent"
    return "unresolved"


def not_worse(r: dict[str, Any], delta: float = DELTA_DB) -> bool:
    v = r["verdict"]
    return bool(v.startswith("better") or v == "equivalent" or (v == "unresolved" and r["ci_adj_hi"] < delta))


def run_contrasts(site: str, cond: str, f: SiteFrames, seed: int = SEED_BOOT) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, (fam, K, a, b) in enumerate(contrast_specs()):
        if a not in f.loss or b not in f.loss:
            continue
        ps = S.paired_contrast(f.loss[a], f.loss[b], f.groups, np.random.default_rng(seed + i), N_BOOT)
        p = (ps.p * N_BOOT + 1) / (N_BOOT + 1)  # Monte-Carlo p as (b+1)/(B+1)
        rows.append({"site": site, "cond": cond, "family": fam, "k": K, "a": a, "b": b, "mean_db_diff": ps.mean,
                     "ci_lo": ps.ci_lo, "ci_hi": ps.ci_hi, "p": float(p), "n_passes": ps.n_passes,
                     "n_frames": int(len(f.groups)), "_i": i})
    for fam in ("T", "R"):
        sel = [r for r in rows if r["family"] == fam]
        adj, rej = S.holm([r["p"] for r in sel], ALPHA)
        for r, pa, rj in zip(sel, adj, rej, strict=True):
            r["p_holm"], r["reject_holm"], r["family_size"] = float(pa), bool(rj), len(sel)
            lo, hi = _boot_ci(f.loss[r["a"]] - f.loss[r["b"]], f.groups,
                              np.random.default_rng(seed + 10_000 + r["_i"]), ALPHA / len(sel))
            r["ci_adj_lo"], r["ci_adj_hi"] = lo, hi
            r["verdict"] = verdict(r)
            r["not_worse"] = not_worse(r)
    for r in rows:
        r.pop("_i")
    return rows


def sanity_vs_e5(cfg: E7Config, site: str, rep: dict[str, Any]) -> dict[str, Any]:
    """C0 per-drive losses of the E5 arms must equal the E5 replay exactly (same drives, frames and losses)."""
    p = replay_path(cfg.e5, site)
    if not p.exists():
        return {"checked": False, "reason": "no E5 replay"}
    e5 = json.loads(p.read_text())["results"]
    names = ["hold_local_n1", "hold_local_n2"] + [f"{FT}:K{K}:s{k}" for K in KS_MODEL for k in range(cfg.e5.n_seeds)]
    out: dict[str, Any] = {"checked": True, "identical": {}}
    for n in names:
        a, b = rep["results"].get(n), e5.get(n)
        out["identical"][n] = bool(a is not None and b is not None and len(a) == len(b) and all(
            x["drive"] == y["drive"] and x["eval_frames"] == y["eval_frames"] and x["eval_loss"] == y["eval_loss"]
            for x, y in zip(a, b, strict=True)))
    out["all_identical"] = all(out["identical"].values())
    return out


def pooled_secondary(rep: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Seed-mean noise-subtracted loss and SE loss per strategy (descriptive)."""
    from .runner_e5 import _strategy_base

    acc: dict[str, list[tuple[float, float]]] = {}
    for name, drives in rep["results"].items():
        ne = sum(d["n_eval"] for d in drives)
        if not ne:
            continue
        acc.setdefault(_strategy_base(name)[0], []).append(
            (sum(d["ns_loss_sum"] for d in drives) / ne, sum(d["se_loss_sum"] for d in drives) / ne))
    return {k: {"ns_loss_db": float(np.mean([x[0] for x in v])), "se_loss": float(np.mean([x[1] for x in v]))}
            for k, v in acc.items()}


def summary(sites: dict[str, Any], n_sites: int) -> dict[str, Any]:
    def pick(site: str, cond: str, fam: str, k: int, b: str) -> dict[str, Any] | None:
        for r in sites[site]["conds"].get(cond, {}).get("contrasts", []):
            if r["family"] == fam and r["k"] == k and r["b"] == b:
                return dict(r)
        return None

    t = {s: pick(s, "C1", "T", 3, "trk:K3") for s in sites}
    rr1_nw = [s for s, r in t.items() if r and r["not_worse"]]
    rr1_pr = [s for s, r in t.items() if r and r["verdict"] == "better (practical)"]
    r2 = {s: pick(s, "C1", "R", 3, "hold_local_n1+refresh10") for s in sites}
    rr2_nw = [s for s, r in r2.items() if r and r["not_worse"]]
    flips = []
    for s in sites:
        for fam, k, b in [(x[0], x[1], x[3]) for x in contrast_specs()]:
            a0, a1 = pick(s, "C0", fam, k, b), pick(s, "C1", fam, k, b)
            if a0 and a1:
                s0 = a0["verdict"].split(" ")[0]
                s1 = a1["verdict"].split(" ")[0]
                if {s0, s1} == {"better", "worse"}:
                    flips.append(f"{s} {fam} K{k} vs {b}: {a0['verdict']} -> {a1['verdict']}")
    return {
        "rr1_sites_not_worse": rr1_nw, "rr1_sites_practically_better": rr1_pr,
        "rr1_learned_justified_over_tracking": len(rr1_nw) >= MIN_NOT_WORSE and len(rr1_pr) >= MIN_PRACTICAL and len(sites) == n_sites,
        "rr2_sites_not_worse_vs_refresh": rr2_nw,
        "rr2_matches_resweeping_tracker": len(rr2_nw) >= MIN_NOT_WORSE and len(sites) == n_sites,
        "rr3_sign_flips_c0_c1": flips, "delta_db": DELTA_DB, "sites_present": len(sites), "sites_expected": n_sites,
    }


def analyse(cfg: E7Config, u: Universe) -> dict[str, Any]:
    results: dict[str, Any] = {"spec": "docs/v2/experiments/E7_baseline_suite.md", "smoke": cfg.smoke, "horizon": H,
                               "delta_db": DELTA_DB, "c1": {"sigma_db": SIGMA_C1_DB, "nr_quant": True, "seed": SEED_MEAS},
                               "sites": {}}
    for s in cfg.sites:
        site: dict[str, Any] = {"conds": {}}
        for c in CONDITIONS:
            p = e7_replay_path(cfg, s, c)
            if not p.exists():
                continue
            rep = json.loads(p.read_text())
            f = site_frames(u, rep)
            site["alpha"], site["alpha_losses"], site["popular"] = rep["alpha"], rep["alpha_losses"], rep["popular"]
            entry: dict[str, Any] = {"n_drives": len(next(iter(rep["results"].values()))), "n_frames_scored": int(len(f.groups)),
                                     "pooled": f.pooled, "secondary": pooled_secondary(rep), "fallback_reasons": f.reasons,
                                     "contrasts": run_contrasts(s, c, f), "replay_seconds": rep["seconds"]}
            if c == "C0" and not cfg.smoke:
                entry["sanity_vs_e5"] = sanity_vs_e5(cfg, s, rep)
            if c == "C1":
                entry["err_hash_drives"] = len(rep["err_hash"])
            site["conds"][c] = entry
        if site["conds"]:
            results["sites"][s] = site
    results["summary"] = summary(results["sites"], len(cfg.sites))
    return results


def to_markdown(r: dict[str, Any]) -> str:
    sm = r["summary"]
    out = ["# E7 results DRAFT (tables only, no interpretation)" + (" — SMOKE (adaptation passes, not analysed)" if r["smoke"] else ""), "",
           "Generated by `scripts/v2_run_e7.py` from `docs/v2/experiments/E7_baseline_suite.md`. Closed-loop replay of the "
           "E5 test drives (lag 1 frame, Delta = 0.1 s). C0 = exact powers; C1 = 1 dB measurement error + NR L1-RSRP "
           "quantisation (served beam = best observed, loss scored on true powers). Learned arms average 3 seeds per frame. "
           f"Smallest effect of interest delta = {sm['delta_db']} dB.", "",
           "## Reading rules (pre-registered)", "",
           f"* **RR1** (C1, K=3, ft_2 vs tracker): not worse at {len(sm['rr1_sites_not_worse'])} sites "
           f"({', '.join(sm['rr1_sites_not_worse']) or '-'}); practically better at {len(sm['rr1_sites_practically_better'])} "
           f"({', '.join(sm['rr1_sites_practically_better']) or '-'}). **Learned predictor justified over non-learned "
           f"tracking: {'yes' if sm['rr1_learned_justified_over_tracking'] else 'no'}** (needs >= {MIN_NOT_WORSE} and >= {MIN_PRACTICAL}).",
           f"* **RR2** (C1, ft_2 K=3 vs hold +/-1 + refresh 10): not worse at {len(sm['rr2_sites_not_worse_vs_refresh'])} sites "
           f"({', '.join(sm['rr2_sites_not_worse_vs_refresh']) or '-'}). **Matches a re-sweeping tracker: "
           f"{'yes' if sm['rr2_matches_resweeping_tracker'] else 'no'}**.",
           f"* **RR3** sign flips between C0 and C1: {'; '.join(sm['rr3_sign_flips_c0_c1']) or 'none'}.", "",
           "## Contrasts (negative = ft_2 better; CI adj = Bonferroni within the family)", "",
           "| site | cond | family | K | contrast | mean dB diff | 95% CI | CI adj | p | p Holm | passes | verdict |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, v in r["sites"].items():
        for c in CONDITIONS:
            for x in v["conds"].get(c, {}).get("contrasts", []):
                out.append(f"| {s} | {c} | {x['family']} | {x['k']} | {x['a']} - {x['b']} | {_fmt(x['mean_db_diff'], 4)} | "
                           f"[{_fmt(x['ci_lo'], 4)}, {_fmt(x['ci_hi'], 4)}] | [{_fmt(x['ci_adj_lo'], 4)}, {_fmt(x['ci_adj_hi'], 4)}] | "
                           f"{_fmt(x['p'], 4)} | {_fmt(x['p_holm'], 4)} | {x['n_passes']} | {x['verdict']} |")
    for s, v in r["sites"].items():
        out += ["", f"## {s}", "", f"Tracker gain per scenario (A_2, K=3, C0): {v.get('alpha')}; A_2 losses {v.get('alpha_losses')}; "
                f"popularity sets {v.get('popular')}.", ""]
        for c in CONDITIONS:
            e = v["conds"].get(c)
            if not e:
                continue
            out += [f"### {c} ({e['n_drives']} drives, {e['n_frames_scored']} scored link frames)", "",
                    "| strategy | overhead | loss (dB) | outage | noise-subtracted loss (dB) | SE loss | fallbacks |", "|---|---|---|---|---|---|---|"]
            for name, m in sorted(e["pooled"].items(), key=lambda kv: kv[1]["overhead"]):
                sec = e["secondary"].get(name, {})
                out.append(f"| {name} | {_fmt(m['overhead'])} | {_fmt(m['loss_db'])} | {_fmt(m['outage'])} | "
                           f"{_fmt(sec.get('ns_loss_db', float('nan')))} | {_fmt(sec.get('se_loss', float('nan')), pct=True)} | {_fmt(m['fallbacks'], 1)} |")
            if "sanity_vs_e5" in e:
                sv = e["sanity_vs_e5"]
                out += ["", f"Sanity vs E5 (C0 per-drive losses identical): {sv.get('all_identical')}", ""]
            out.append("")
    return "\n".join(out) + "\n"


def run_all(cfg: E7Config, md_path: Path | None = None, analyse_only: bool = False) -> dict[str, Any]:
    u = build_universe(cfg.e5.e4().e2())
    if not analyse_only:
        run_replays(cfg, u)
    results = analyse(cfg, u)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "e7_results.json").write_text(json.dumps(results, indent=1, default=float))
    if md_path is not None:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(to_markdown(results), encoding="utf-8")
    return results

