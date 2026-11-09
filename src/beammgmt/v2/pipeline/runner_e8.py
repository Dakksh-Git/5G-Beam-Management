# ruff: noqa: E501
"""E8: physics-anchored hybrid (docs/v2/experiments/E8_hybrid.md).

Same drives, conditions, tracker gains and statistics as E7 (``runner_e7``). Stages: replay (one process per site x
condition), then analysis: sanity against the E7 replays, families Hm / Ht / Hl, reading rules RR1-RR3, and the
descriptive "how much is geometry" share. Written to e8_results.json and the DRAFT.
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from beammgmt.v2.deploy.hybrid import Hybrid
from beammgmt.v2.deploy.policy import PolicyConfig
from beammgmt.v2.deploy.replay import Adaptive, Strategy, replay_drive
from beammgmt.v2.deploy.runtime import OnnxScorer
from beammgmt.v2.deploy.tracking import Tracker
from beammgmt.v2.eval import stats as S

from ._compat import Arr
from .analysis import ALPHA, N_BOOT, _boot_ci, _fmt
from .runner_e2 import Universe, build_universe
from .runner_e5 import FT, H, SiteFrames, model_path, site_frames
from .runner_e7 import (
    CONDITIONS,
    DELTA_DB,
    E7Config,
    ScenarioSpec,
    condition_cfg,
    e7_replay_path,
    not_worse,
    scenario_specs,
    secondary,
    verdict,
)
from .sites import site_dirname

log = logging.getLogger("e8")
SEED_BOOT = 20261117
KS = (3, 5)
MIN_PRACTICAL = 6
MIN_NO_REGRET = 7
MIN_LABEL_FREE = 4


@dataclass
class E8Config:
    out_dir: Path
    e7: E7Config

    @property
    def sites(self) -> tuple[str, ...]:
        return self.e7.sites


@dataclass
class SiteJob:
    site: str
    cond: str
    scenarios: list[ScenarioSpec]
    models: dict[str, str]
    n_seeds: int


def strategies_for(job: SiteJob, spec: ScenarioSpec, scorers: dict[str, OnnxScorer]) -> list[Strategy]:
    g, a = spec.geometry, spec.alpha
    out: list[Strategy] = [Tracker(g, K, a) for K in KS]
    for k in range(job.n_seeds):
        ft, lo = scorers[f"{FT}:s{k}"], scorers[f"loso:s{k}"]
        out += [Adaptive(ft, PolicyConfig(k_min=K, k_max=K, min_conf=0.0), f"{FT}:K{K}:s{k}") for K in KS]
        out.append(Adaptive(lo, PolicyConfig(k_min=3, k_max=3, min_conf=0.0), f"loso:K3:s{k}"))
        out += [Hybrid(ft, Tracker(g, K, a), K, "fuse", f"hyb:K{K}:s{k}") for K in KS]
        out += [Hybrid(ft, Tracker(g, K, a), K, "union", f"hybu:K{K}:s{k}") for K in KS]
        out.append(Hybrid(lo, Tracker(g, 3, a), 3, "fuse", f"hybl:K3:s{k}"))
    return out


def replay_site(job: SiteJob) -> dict[str, Any]:
    import torch

    torch.set_num_threads(1)
    t0 = time.perf_counter()
    scorers = {k: OnnxScorer(v) for k, v in job.models.items()}
    res: dict[str, list[dict[str, Any]]] = {}
    for spec in job.scenarios:
        rcfg = condition_cfg(job.cond, spec.noise_floor)
        for st in strategies_for(job, spec, scorers):
            rows = res.setdefault(st.name, [])
            for d in spec.drives:
                r = replay_drive(d, st, rcfg)
                rows.append({**r.as_dict(), "beams_swept": r.beams_swept, "eval_frames": r.eval_frames,
                             "eval_loss": r.eval_loss, "eval_served": r.eval_served, "scenario": spec.scenario,
                             **secondary(d, r, spec.noise_floor)})
    return {"site": job.site, "cond": job.cond, "seconds": time.perf_counter() - t0, "results": res,
            "alpha": {s.scenario: s.alpha for s in job.scenarios}}


def e8_replay_path(cfg: E8Config, site: str, cond: str) -> Path:
    return cfg.out_dir / "replay" / f"{site_dirname(site)}__{cond}.json"


def run_replays(cfg: E8Config, u: Universe) -> None:
    todo = [(s, c) for s in cfg.sites for c in CONDITIONS if not e8_replay_path(cfg, s, c).exists()]
    if not todo:
        return
    specs = scenario_specs(cfg.e7, u)
    (cfg.out_dir / "replay").mkdir(parents=True, exist_ok=True)
    e5 = cfg.e7.e5
    jobs = [SiteJob(s, c, specs[s], {f"{a}:s{k}": str(model_path(e5, s, a, k, ".int8.onnx")) for a in (FT, "loso")
                                     for k in range(e5.n_seeds)}, e5.n_seeds) for s, c in todo]
    with ProcessPoolExecutor(max_workers=min(cfg.e7.workers, len(jobs))) as ex:
        for r in ex.map(replay_site, jobs):
            e8_replay_path(cfg, r["site"], r["cond"]).write_text(json.dumps(r))
            log.info("replay %s %s done in %.0fs", r["site"], r["cond"], r["seconds"])


def contrast_specs(cond: str) -> list[tuple[str, int, str, str]]:
    out = [("Hm", K, f"hyb:K{K}", f"{FT}:K{K}") for K in KS] + [("Ht", K, f"hyb:K{K}", f"trk:K{K}") for K in KS]
    if cond == "C1":
        out.append(("Hl", 3, "hybl:K3", "loso:K3"))
    return out


def run_contrasts(site: str, cond: str, f: SiteFrames, seed: int = SEED_BOOT) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, (fam, K, a, b) in enumerate(contrast_specs(cond)):
        ps = S.paired_contrast(f.loss[a], f.loss[b], f.groups, np.random.default_rng(seed + i), N_BOOT)
        rows.append({"site": site, "cond": cond, "family": fam, "k": K, "a": a, "b": b, "mean_db_diff": ps.mean,
                     "ci_lo": ps.ci_lo, "ci_hi": ps.ci_hi, "p": float((ps.p * N_BOOT + 1) / (N_BOOT + 1)),
                     "n_passes": ps.n_passes, "n_frames": int(len(f.groups)), "_i": i})
    for fam in ("Hm", "Ht", "Hl"):
        sel = [r for r in rows if r["family"] == fam]
        if not sel:
            continue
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


def sanity_vs_e7(cfg: E8Config, site: str, cond: str, rep: dict[str, Any]) -> dict[str, Any]:
    p = e7_replay_path(cfg.e7, site, cond)
    if not p.exists():
        return {"checked": False}
    e7 = json.loads(p.read_text())["results"]
    names = [f"trk:K{K}" for K in KS] + [f"{FT}:K{K}:s{k}" for K in KS for k in range(cfg.e7.e5.n_seeds)] + \
        [f"loso:K3:s{k}" for k in range(cfg.e7.e5.n_seeds)]
    same = {n: bool(n in rep["results"] and n in e7 and all(
        x["drive"] == y["drive"] and x["eval_loss"] == y["eval_loss"] and x["beams_swept"] == y["beams_swept"]
        for x, y in zip(rep["results"][n], e7[n], strict=True))) for n in names}
    return {"checked": True, "identical": same, "all_identical": all(same.values())}


def geometry_share(f: SiteFrames, rep7: dict[str, Any] | None) -> float | None:
    """(loss_random3 - loss_trk) / (loss_random3 - loss_ft_2) at K=3 (descriptive; random3 from the E7 replay)."""
    if rep7 is None:
        return None
    r3 = np.concatenate([np.asarray(d["eval_loss"]) for d in rep7["results"]["random3"]]).mean()
    t, m = f.loss["trk:K3"].mean(), f.loss[f"{FT}:K3"].mean()
    return float((r3 - t) / (r3 - m)) if r3 != m else None


def summary(sites: dict[str, Any], n_sites: int) -> dict[str, Any]:
    def pick(s: str, fam: str, k: int) -> dict[str, Any] | None:
        for r in sites[s]["conds"].get("C1", {}).get("contrasts", []):
            if r["family"] == fam and r["k"] == k:
                return dict(r)
        return None

    nw_both, pr_one, nw_model, lf = [], [], [], []
    for s in sites:
        m, t, lab = pick(s, "Hm", 3), pick(s, "Ht", 3), pick(s, "Hl", 3)
        if m and t and m["not_worse"] and t["not_worse"]:
            nw_both.append(s)
        if (m and m["verdict"] == "better (practical)") or (t and t["verdict"] == "better (practical)"):
            pr_one.append(s)
        if m and m["not_worse"]:
            nw_model.append(s)
        if lab and lab["verdict"] == "better (practical)":
            lf.append(s)
    full = len(sites) == n_sites
    return {"rr1_not_worse_than_both": nw_both, "rr1_practically_better_than_one": pr_one,
            "rr1_dominates": full and len(nw_both) == n_sites and len(pr_one) >= MIN_PRACTICAL,
            "rr2_not_worse_than_model": nw_model, "rr2_no_regret": full and len(nw_model) >= MIN_NO_REGRET,
            "rr3_label_free_practically_better": lf, "rr3_label_free_substitutes": len(lf) >= MIN_LABEL_FREE,
            "delta_db": DELTA_DB, "sites_present": len(sites), "sites_expected": n_sites}


def analyse(cfg: E8Config, u: Universe) -> dict[str, Any]:
    out: dict[str, Any] = {"spec": "docs/v2/experiments/E8_hybrid.md", "smoke": cfg.e7.smoke, "horizon": H, "sites": {}}
    for s in cfg.sites:
        site: dict[str, Any] = {"conds": {}}
        for c in CONDITIONS:
            p = e8_replay_path(cfg, s, c)
            if not p.exists():
                continue
            rep = json.loads(p.read_text())
            f = site_frames(u, rep)
            p7 = e7_replay_path(cfg.e7, s, c)
            rep7 = json.loads(p7.read_text()) if p7.exists() and not cfg.e7.smoke else None
            site["alpha"] = rep["alpha"]
            site["conds"][c] = {"n_drives": len(next(iter(rep["results"].values()))), "n_frames_scored": int(len(f.groups)),
                                "pooled": f.pooled, "contrasts": run_contrasts(s, c, f),
                                "geometry_share_k3": geometry_share(f, rep7), "replay_seconds": rep["seconds"],
                                **({} if cfg.e7.smoke else {"sanity_vs_e7": sanity_vs_e7(cfg, s, c, rep)})}
        if site["conds"]:
            out["sites"][s] = site
    out["summary"] = summary(out["sites"], len(cfg.sites))
    return out


SEED_POOLED = 20261118
POOLED_ARMS = ("hybu:K3", f"{FT}:K3", "trk:K3")


def analyse_pooled(cfg: E8Config, u: Universe) -> dict[str, Any]:
    """E8b (docs/v2/experiments/E8b_union_confirm.md): contrasts pooled over all sites, the pass as the unit."""
    out: dict[str, Any] = {"spec": "docs/v2/experiments/E8b_union_confirm.md", "conds": {}, "per_site": {}}
    for ci, c in enumerate(CONDITIONS):
        loss: dict[str, list[Arr]] = {a: [] for a in POOLED_ARMS}
        groups: list[Arr] = []
        drives = 0
        for s in cfg.sites:
            p = e8_replay_path(cfg, s, c)
            if not p.exists():
                continue
            rep = json.loads(p.read_text())
            f = site_frames(u, rep)
            drives += len(next(iter(rep["results"].values())))
            groups.append(f.groups)
            for a in POOLED_ARMS:
                loss[a].append(f.loss[a])
            out["per_site"].setdefault(s, {})[c] = {a: float(f.loss[a].mean()) for a in POOLED_ARMS} | {
                "passes": int(len(np.unique(f.groups))), "frames": int(len(f.groups))}
        g = np.concatenate(groups)
        L = {a: np.concatenate(v) for a, v in loss.items()}
        rows: list[dict[str, Any]] = []
        for i, b in enumerate((f"{FT}:K3", "trk:K3")):
            ps = S.paired_contrast(L["hybu:K3"], L[b], g, np.random.default_rng(SEED_POOLED + 100 * ci + i), N_BOOT)
            rows.append({"a": "hybu:K3", "b": b, "mean_db_diff": ps.mean, "ci_lo": ps.ci_lo, "ci_hi": ps.ci_hi,
                         "p": float((ps.p * N_BOOT + 1) / (N_BOOT + 1)), "n_passes": ps.n_passes, "_i": i})
        adj, rej = S.holm([r["p"] for r in rows], ALPHA)
        for r, pa, rj in zip(rows, adj, rej, strict=True):
            lo, hi = _boot_ci(L[r["a"]] - L[r["b"]], g, np.random.default_rng(SEED_POOLED + 10_000 + 100 * ci + r["_i"]),
                              ALPHA / len(rows))
            r.update({"p_holm": float(pa), "reject_holm": bool(rj), "ci_adj_lo": lo, "ci_adj_hi": hi})
            r["verdict"] = verdict(r)
            r.pop("_i")
        out["conds"][c] = {"drives": drives, "passes": int(len(np.unique(g))), "frames": int(len(g)),
                           "mean_loss": {a: float(v.mean()) for a, v in L.items()}, "contrasts": rows}
    c1 = {r["b"]: r for r in out["conds"].get("C1", {}).get("contrasts", [])}
    m, t = c1.get(f"{FT}:K3"), c1.get("trk:K3")
    out["confirmed"] = bool(m and t and m["ci_adj_hi"] < DELTA_DB and t["reject_holm"] and t["mean_db_diff"] < 0)
    return out


def to_markdown(r: dict[str, Any]) -> str:
    sm = r["summary"]
    out = ["# E8 results DRAFT (tables only, no interpretation)" + (" — SMOKE" if r["smoke"] else ""), "",
           "Generated by `scripts/v2_run_e8.py` from `docs/v2/experiments/E8_hybrid.md`. E7 drives and conditions "
           "(C0 exact; C1 1 dB error + NR L1-RSRP quantisation). `hyb` = fusion of the ft_2 softmax with the tracker "
           "prior (sigma 2 beams), `hybu` = union, `hybl` = fusion with loso. Learned arms average 3 seeds per frame.", "",
           "## Reading rules (pre-registered, C1, K=3)", "",
           f"* **RR1 dominance:** not worse than both at {len(sm['rr1_not_worse_than_both'])} sites "
           f"({', '.join(sm['rr1_not_worse_than_both']) or '-'}); practically better than one at "
           f"{len(sm['rr1_practically_better_than_one'])} ({', '.join(sm['rr1_practically_better_than_one']) or '-'}). "
           f"**Dominates: {'yes' if sm['rr1_dominates'] else 'no'}** (needs 8 and >= {MIN_PRACTICAL}).",
           f"* **RR2 no-regret vs ft_2:** not worse at {len(sm['rr2_not_worse_than_model'])} sites "
           f"({', '.join(sm['rr2_not_worse_than_model']) or '-'}). **No-regret: {'yes' if sm['rr2_no_regret'] else 'no'}** "
           f"(needs >= {MIN_NO_REGRET}).",
           f"* **RR3 label-free:** hybl practically better than loso at {len(sm['rr3_label_free_practically_better'])} sites "
           f"({', '.join(sm['rr3_label_free_practically_better']) or '-'}). **Substitutes: "
           f"{'yes' if sm['rr3_label_free_substitutes'] else 'no'}** (needs >= {MIN_LABEL_FREE}).", "",
           "## Contrasts (negative = hybrid better)", "",
           "| site | cond | family | K | contrast | mean dB diff | CI adj | p Holm | passes | verdict |", "|---|---|---|---|---|---|---|---|---|---|"]
    for s, v in r["sites"].items():
        for c in CONDITIONS:
            for x in v["conds"].get(c, {}).get("contrasts", []):
                out.append(f"| {s} | {c} | {x['family']} | {x['k']} | {x['a']} - {x['b']} | {_fmt(x['mean_db_diff'], 4)} | "
                           f"[{_fmt(x['ci_adj_lo'], 4)}, {_fmt(x['ci_adj_hi'], 4)}] | {_fmt(x['p_holm'], 4)} | {x['n_passes']} | {x['verdict']} |")
    out += ["", "## Pooled loss (dB) and overhead per site", ""]
    for s, v in r["sites"].items():
        for c in CONDITIONS:
            e = v["conds"].get(c)
            if not e:
                continue
            gs = e.get("geometry_share_k3")
            out += [f"### {s} {c} ({e['n_drives']} drives; geometry share at K=3: {_fmt(gs) if gs is not None else '-'}"
                    + (f"; identical to E7: {e['sanity_vs_e7'].get('all_identical')}" if "sanity_vs_e7" in e else "") + ")", "",
                    "| strategy | overhead | loss (dB) | outage |", "|---|---|---|---|"]
            for n, m in sorted(e["pooled"].items()):
                out.append(f"| {n} | {_fmt(m['overhead'])} | {_fmt(m['loss_db'])} | {_fmt(m['outage'])} |")
            out.append("")
    return "\n".join(out) + "\n"


def run_all(cfg: E8Config, md_path: Path | None = None, analyse_only: bool = False) -> dict[str, Any]:
    u = build_universe(cfg.e7.e5.e4().e2())
    if not analyse_only:
        run_replays(cfg, u)
    res = analyse(cfg, u)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "e8_results.json").write_text(json.dumps(res, indent=1, default=float))
    if md_path is not None:
        md_path.write_text(to_markdown(res), encoding="utf-8")
    return res
