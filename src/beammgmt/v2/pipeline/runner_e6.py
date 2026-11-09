# ruff: noqa: E501
"""E6: drift monitor on healthy vs broken models (docs/v2/experiments/E6_drift_monitor.md).

Reuses the E5 drives, models and replay. Per held-out site, adaptive policy A with three models (healthy: the
site's own ft_2; broken: the ft_2 of the next site in SITES_E2B order; unadapted: the site's loso) x three monitors
(none; M0 = the shipped DriftMonitor of E5; M1 = LossMonitor) x 3 seeds. Families B (broken + M1 - broken + none)
and H (healthy + M1 - healthy + none), one Holm family of 2 per site.
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from beammgmt.v2.deploy.monitor import DriftMonitor, LossMonitor, Monitor, MonitorConfig
from beammgmt.v2.deploy.policy import PolicyConfig
from beammgmt.v2.deploy.replay import Adaptive, Drive, ReplayConfig, Strategy, replay_drive
from beammgmt.v2.deploy.runtime import OnnxScorer
from beammgmt.v2.eval import stats as S

from .analysis import ALPHA, N_BOOT, TIE_MDE_DB, _boot_ci, _fmt
from .runner_e2 import build_universe
from .runner_e5 import FT, OP_A, E5Config, SiteJob, _result_dict, model_path, site_frames, site_jobs
from .runner_e5 import replay_path as e5_replay_path
from .sites import site_dirname

log = logging.getLogger("e6")
SEED = 20261112
CONDITIONS = ("healthy", "broken", "unadapted")
MONITORS = ("none", "M0", "M1")
MIN_B, MAX_OVERHEAD_PP, MIN_OVERHEAD_SITES = 6, 0.02, 7
FLAGS = {"tempe_s3_s4": "S3/S4 beam-vs-bearing fits R2 0.59/0.85", "az_s7": "S7 beam-vs-bearing fit R2 0.64, 36% link frames, 5 Hz"}


def broken_pairs(sites: tuple[str, ...]) -> dict[str, str]:
    """Site i is replayed with the ft_2 model of site i + 1 (wrapping)."""
    return {s: sites[(i + 1) % len(sites)] for i, s in enumerate(sites)}


def make_monitor(name: str) -> Monitor | None:
    if name == "none":
        return None
    if name == "M0":
        return DriftMonitor(MonitorConfig(reference_size=150, window=300, n_bins=5, check_every=25, flag_streams=("loss_db",)))
    return LossMonitor()


def jobs_e6(cfg: E5Config, u: Any) -> list[SiteJob]:
    jobs = site_jobs(cfg, u)
    pair = broken_pairs(cfg.sites)
    for j in jobs:
        for k in range(cfg.n_seeds):
            j.models[f"broken:s{k}"] = str(model_path(cfg, pair[j.site], FT, k, ".int8.onnx"))
    return jobs


def strategies_e6(job: SiteJob) -> list[Strategy]:
    key = {"healthy": FT, "broken": "broken", "unadapted": "loso"}
    out: list[Strategy] = []
    for cond in CONDITIONS:
        for k in range(job.n_seeds):
            sc = OnnxScorer(job.models[f"{key[cond]}:s{k}"])
            for mon in MONITORS:
                out.append(Adaptive(sc, PolicyConfig(**OP_A), f"{cond}+{mon}:s{k}", monitor=make_monitor(mon)))  # type: ignore[arg-type]
    return out


def replay_site_e6(job: SiteJob) -> dict[str, Any]:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    res: dict[str, list[dict[str, Any]]] = {}
    for st in strategies_e6(job):
        rows: list[dict[str, Any]] = []
        for sc, nf, drives in job.scenarios:
            rc = ReplayConfig(noise_floor=nf, lag=1)
            for d in drives:
                rows.append({**_result_dict(replay_drive(d, st, rc)), "scenario": sc})
        res[st.name] = rows
    return {"site": job.site, "seconds": time.perf_counter() - t0, "results": res}


def replay_path(out: Path, site: str) -> Path:
    return out / "replay" / f"{site_dirname(site)}.json"


def verdict(r: dict[str, Any]) -> str:
    if r["reject_holm"]:
        return "better" if r["mean_db_diff"] < 0 else "worse"
    return "ties" if r["mde"] <= TIE_MDE_DB else "unresolved"


def contrasts(site: str, loss: dict[str, Any], groups: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, (fam, a, b) in enumerate((("B", "broken+M1", "broken+none"), ("H", "healthy+M1", "healthy+none"))):
        ps = S.paired_contrast(loss[a], loss[b], groups, np.random.default_rng(SEED + i), N_BOOT)
        diff = loss[a] - loss[b]
        rows.append({"site": site, "family": fam, "a": a, "b": b, "mean_db_diff": ps.mean, "ci_lo": ps.ci_lo, "ci_hi": ps.ci_hi,
                     "p": ps.p, "n_passes": ps.n_passes, "mde": float(S.mde_per_site(diff, groups)["mde"]), "_i": i})
    adj, rej = S.holm([r["p"] for r in rows], ALPHA)
    for r, pa, rj in zip(rows, adj, rej, strict=True):
        r["p_holm"], r["reject_holm"] = float(pa), bool(rj)
        lo, hi = _boot_ci(loss[r["a"]] - loss[r["b"]], groups, np.random.default_rng(SEED + 10_000 + r["_i"]), ALPHA / 2)
        r["ci_adj_lo"], r["ci_adj_hi"] = lo, hi
        r["verdict"] = verdict(r)
        r.pop("_i")
    return rows


def sanity_vs_e5(cfg: E5Config, site: str, rep: dict[str, Any]) -> dict[str, Any]:
    """healthy+none / healthy+M0 against E5's ft_2:adaptive_A / ft_2:adaptive_A+monitor, per seed, frame by frame."""
    p = e5_replay_path(cfg, site)
    if not p.exists():
        return {"e5_replay": "absent"}
    e5 = json.loads(p.read_text())["results"]
    out: dict[str, Any] = {}
    for mine, theirs in (("healthy+none", "ft_2:adaptive_A"), ("healthy+M0", "ft_2:adaptive_A+monitor")):
        same = []
        for k in range(cfg.n_seeds):
            a = [x for d in rep["results"][f"{mine}:s{k}"] for x in d["eval_loss"]]
            b = [x for d in e5[f"{theirs}:s{k}"] for x in d["eval_loss"]]
            sa = [d["beams_swept"] for d in rep["results"][f"{mine}:s{k}"]]
            sb = [d["beams_swept"] for d in e5[f"{theirs}:s{k}"]]
            same.append(a == b and sa == sb)
        out[mine] = all(same)
    return out


def analyse(cfg: E5Config, out: Path, u: Any) -> dict[str, Any]:
    pair = broken_pairs(cfg.sites)
    res: dict[str, Any] = {"spec": "docs/v2/experiments/E6_drift_monitor.md", "broken_pairs": pair, "operating_point_A": OP_A,
                           "flags": {s: w for s, w in FLAGS.items() if s in cfg.sites}, "sites": {}}
    for s in cfg.sites:
        p = replay_path(out, s)
        if not p.exists():
            continue
        rep = json.loads(p.read_text())
        f = site_frames(u, rep)
        drift = {b: f.reasons.get(b, {}).get("drift", 0.0) / f.pooled[b]["frames"] for b in f.pooled}
        res["sites"][s] = {"pooled": f.pooled, "drift_frac": drift, "contrasts": contrasts(s, f.loss, f.groups),
                           "sanity_vs_e5": sanity_vs_e5(cfg, s, rep), "replay_seconds": rep["seconds"]}
    b_ok = [s for s, v in res["sites"].items() if any(c["family"] == "B" and c["verdict"] == "better" for c in v["contrasts"])]
    h_bad = [s for s, v in res["sites"].items() if any(c["family"] == "H" and c["verdict"] == "worse" for c in v["contrasts"])]
    ov = {s: v["pooled"]["healthy+M1"]["overhead"] - v["pooled"]["healthy+none"]["overhead"] for s, v in res["sites"].items()}
    ov_ok = [s for s, x in ov.items() if x <= MAX_OVERHEAD_PP]
    full = len(res["sites"]) == len(cfg.sites)
    res["summary"] = {"B_better_sites": b_ok, "H_worse_sites": h_bad, "healthy_overhead_increase": ov, "overhead_ok_sites": ov_ok,
                      "replace_M0_with_M1": full and len(b_ok) >= MIN_B and not h_bad and len(ov_ok) >= MIN_OVERHEAD_SITES,
                      "sites_present": len(res["sites"]), "sites_expected": len(cfg.sites)}
    return res


def to_markdown(r: dict[str, Any]) -> str:
    sm = r["summary"]
    out = ["# E6 results DRAFT (tables only, no interpretation)", "",
           "Generated by `scripts/v2_run_e6.py` from `docs/v2/experiments/E6_drift_monitor.md`. Closed-loop replay of the E4 test passes "
           "(as E5) with adaptive policy A; healthy = the site's ft_2, broken = the ft_2 of another site "
           f"({', '.join(f'{a} <- {b}' for a, b in r['broken_pairs'].items())}), unadapted = the site's loso. Monitors: none, M0 (shipped "
           "DriftMonitor), M1 (window 30, on 1.0 dB, off 0.5 dB). Learned strategies averaged over 3 seeds per frame.", ""]
    for s, why in r.get("flags", {}).items():
        out.append(f"* **Flag (fixed in advance), {s}:** {why}.")
    out += ["", "## Reading rule (pre-registered)", "",
            f"* B 'better' (M1 rescues a broken model): {len(sm['B_better_sites'])} sites ({', '.join(sm['B_better_sites']) or '-'}); needs >= {MIN_B}",
            f"* H 'worse' (M1 harms a healthy model): {', '.join(sm['H_worse_sites']) or 'none'}; needs none",
            f"* healthy overhead increase <= {MAX_OVERHEAD_PP * 100:g} pp: {len(sm['overhead_ok_sites'])} sites; needs >= {MIN_OVERHEAD_SITES}",
            f"* **replace M0 with M1: {'yes' if sm['replace_M0_with_M1'] else 'no'}** ({sm['sites_present']} of {sm['sites_expected']} sites present)", "",
            "## Contrasts (negative = first better)", "",
            "| site | family | contrast | mean dB diff | 95% CI | CI (Bonferroni 2) | p | p Holm | MDE | passes | verdict |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, v in r["sites"].items():
        for c in v["contrasts"]:
            out.append(f"| {s} | {c['family']} | {c['a']} - {c['b']} | {_fmt(c['mean_db_diff'], 4)} | [{_fmt(c['ci_lo'], 4)}, {_fmt(c['ci_hi'], 4)}] | "
                       f"[{_fmt(c['ci_adj_lo'], 4)}, {_fmt(c['ci_adj_hi'], 4)}] | {_fmt(c['p'], 4)} | {_fmt(c['p_holm'], 4)} | {_fmt(c['mde'], 4)} | {c['n_passes']} | {c['verdict']} |")
    for s, v in r["sites"].items():
        out += ["", f"## {s}", "", "| model + monitor | overhead | loss (dB) | outage | frames under drift fallback |", "|---|---|---|---|---|"]
        for name, m in v["pooled"].items():
            out.append(f"| {name} | {_fmt(m['overhead'])} | {_fmt(m['loss_db'])} | {_fmt(m['outage'])} | {_fmt(v['drift_frac'][name], pct=True)} |")
        out.append(f"\nSanity, identical to E5 frame by frame: {v['sanity_vs_e5']}")
    return "\n".join(out) + "\n"


def run_all(cfg: E5Config, out: Path, md_path: Path | None, workers: int = 8, analyse_only: bool = False) -> dict[str, Any]:
    u = build_universe(cfg.e4().e2())
    if not analyse_only:
        jobs = [j for j in jobs_e6(cfg, u) if not replay_path(out, j.site).exists()]
        if jobs:
            (out / "replay").mkdir(parents=True, exist_ok=True)
            with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
                for r in ex.map(replay_site_e6, jobs):
                    replay_path(out, r["site"]).write_text(json.dumps(r))
                    log.info("replay %s done in %.0fs", r["site"], r["seconds"])
    res = analyse(cfg, out, u)
    out.mkdir(parents=True, exist_ok=True)
    (out / "e6_results.json").write_text(json.dumps(res, indent=1, default=float))
    if md_path is not None:
        md_path.write_text(to_markdown(res), encoding="utf-8")
    return res


# --------------------------------------------------------------------------- E6b: rotated-array fault


SEED_B = 20261113
MIN_F = 6


def rotate_drive(d: Drive, deg: float) -> Drive:
    """The drive with every position rotated about the BS by ``deg`` (compass sense: bearing + deg). Beams, powers,
    link and time are the SAME arrays, so only the model's GPS input changes."""
    r = np.radians(deg)
    e, n = d.pos[:, 0], d.pos[:, 1]
    pos = np.column_stack([e * np.cos(r) + n * np.sin(r), n * np.cos(r) - e * np.sin(r)])
    return Drive(d.name, d.powers, pos, d.gps_valid, d.t_s, d.link)


def jobs_e6b(cfg: E5Config, u: Any, deg: float) -> list[SiteJob]:
    jobs = site_jobs(cfg, u)
    for j in jobs:
        rotated = []
        for sc, nf, drives in j.scenarios:
            rd = [rotate_drive(d, deg) for d in drives]
            for a, b in zip(drives, rd, strict=True):
                if not (a.powers is b.powers and a.link is b.link and a.t_s is b.t_s and a.gps_valid is b.gps_valid):
                    raise AssertionError("the fault must change positions only")
            rotated.append((sc, nf, rd))
        j.scenarios = rotated
    return jobs


def replay_site_e6b(job: SiteJob) -> dict[str, Any]:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    res: dict[str, list[dict[str, Any]]] = {}
    for k in range(job.n_seeds):
        sc = OnnxScorer(job.models[f"{FT}:s{k}"])
        for mon in ("none", "M1", "M0"):
            st = Adaptive(sc, PolicyConfig(**OP_A), f"fault+{mon}:s{k}", monitor=make_monitor(mon))  # type: ignore[arg-type]
            rows: list[dict[str, Any]] = []
            for scn, nf, drives in job.scenarios:
                rc = ReplayConfig(noise_floor=nf, lag=1)
                for d in drives:
                    rows.append({**_result_dict(replay_drive(d, st, rc)), "scenario": scn})
            res[st.name] = rows
    return {"site": job.site, "seconds": time.perf_counter() - t0, "results": res}


def analyse_e6b(cfg: E5Config, out: Path, u: Any, deg: float, e6_out: Path) -> dict[str, Any]:
    e6_file = e6_out / "e6_results.json"
    e6 = json.loads(e6_file.read_text()) if e6_file.exists() else {"sites": {}}
    res: dict[str, Any] = {"spec": "docs/v2/experiments/E6b_monitor_fault.md", "fault_deg": deg, "sites": {}}
    for s in cfg.sites:
        p = replay_path(out, s)
        if not p.exists():
            continue
        f = site_frames(u, json.loads(p.read_text()))
        a, b = f.loss["fault+M1"], f.loss["fault+none"]
        ps = S.paired_contrast(a, b, f.groups, np.random.default_rng(SEED_B), N_BOOT)
        c: dict[str, Any] = {"site": s, "family": "F", "a": "fault+M1", "b": "fault+none", "mean_db_diff": ps.mean,
                             "ci_lo": ps.ci_lo, "ci_hi": ps.ci_hi, "p": ps.p, "n_passes": ps.n_passes,
                             "mde": float(S.mde_per_site(a - b, f.groups)["mde"])}
        c["reject"] = bool(c["p"] <= ALPHA)
        if c["reject"]:
            c["verdict"] = "better" if c["mean_db_diff"] < 0 else "worse"
        else:
            c["verdict"] = "ties" if c["mde"] <= TIE_MDE_DB else "unresolved"
        drift = {n: f.reasons.get(n, {}).get("drift", 0.0) / f.pooled[n]["frames"] for n in f.pooled}
        healthy = e6["sites"].get(s, {}).get("pooled", {}).get("healthy+none", {})
        res["sites"][s] = {"pooled": f.pooled, "drift_frac": drift, "contrast": c,
                           "fault_hurts": {"healthy_none_loss_db": healthy.get("loss_db", float("nan")),
                                           "fault_none_loss_db": f.pooled["fault+none"]["loss_db"]}}
    better = [s for s, v in res["sites"].items() if v["contrast"]["verdict"] == "better"]
    res["summary"] = {"F_better_sites": better, "M1_validated": len(res["sites"]) == len(cfg.sites) and len(better) >= MIN_F,
                      "sites_present": len(res["sites"]), "sites_expected": len(cfg.sites)}
    return res


def to_markdown_e6b(r: dict[str, Any]) -> str:
    sm = r["summary"]
    out = ["# E6b results DRAFT (tables only, no interpretation)", "",
           f"Generated by `scripts/v2_run_e6.py --fault-deg {r['fault_deg']:g}` from `docs/v2/experiments/E6b_monitor_fault.md`. "
           f"Every test-drive position rotated by +{r['fault_deg']:g} deg about the BS; the site's own ft_2 (INT8, 3 seeds averaged "
           "per frame), adaptive policy A.", "", "## Reading rule (pre-registered)", "",
           f"* F 'better' (M1 rescues the faulty deployment): {len(sm['F_better_sites'])} sites "
           f"({', '.join(sm['F_better_sites']) or '-'}); needs >= {MIN_F}",
           f"* **M1 validated: {'yes' if sm['M1_validated'] else 'no'}** ({sm['sites_present']} of {sm['sites_expected']} sites present)",
           "", "## Family F and whether the fault hurts", "",
           "| site | fault+M1 - fault+none (dB) | 95% CI | p | MDE | passes | verdict | healthy+none loss (E6) | fault+none loss |",
           "|---|---|---|---|---|---|---|---|---|"]
    for s, v in r["sites"].items():
        c, fh = v["contrast"], v["fault_hurts"]
        out.append(f"| {s} | {_fmt(c['mean_db_diff'], 4)} | [{_fmt(c['ci_lo'], 4)}, {_fmt(c['ci_hi'], 4)}] | {_fmt(c['p'], 4)} | "
                   f"{_fmt(c['mde'], 4)} | {c['n_passes']} | {c['verdict']} | {_fmt(fh['healthy_none_loss_db'])} | {_fmt(fh['fault_none_loss_db'])} |")
    for s, v in r["sites"].items():
        out += ["", f"## {s}", "", "| strategy | overhead | loss (dB) | outage | frames under drift fallback |", "|---|---|---|---|---|"]
        for n, m in v["pooled"].items():
            out.append(f"| {n} | {_fmt(m['overhead'])} | {_fmt(m['loss_db'])} | {_fmt(m['outage'])} | {_fmt(v['drift_frac'][n], pct=True)} |")
    return "\n".join(out) + "\n"


def run_e6b(cfg: E5Config, out: Path, md_path: Path | None, deg: float, e6_out: Path, workers: int = 8,
            analyse_only: bool = False) -> dict[str, Any]:
    u = build_universe(cfg.e4().e2())
    if not analyse_only:
        jobs = [j for j in jobs_e6b(cfg, u, deg) if not replay_path(out, j.site).exists()]
        if jobs:
            (out / "replay").mkdir(parents=True, exist_ok=True)
            with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
                for r in ex.map(replay_site_e6b, jobs):
                    replay_path(out, r["site"]).write_text(json.dumps(r))
                    log.info("E6b replay %s done in %.0fs", r["site"], r["seconds"])
    res = analyse_e6b(cfg, out, u, deg, e6_out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "e6b_results.json").write_text(json.dumps(res, indent=1, default=float))
    if md_path is not None:
        md_path.write_text(to_markdown_e6b(res), encoding="utf-8")
    return res
