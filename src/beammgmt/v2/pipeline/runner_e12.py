# ruff: noqa: E501
"""E12: spatially grouped hold-out and session-split adaptation (docs/v2/experiments/E12_spatial_session.md).

Stages (resumable from the files under ``out_dir``, default outputs/v2/e12):

1. models (GPU, one process):
   * ``losog``: the E2b fold code with the exclusion set widened to the held-out site's spatial group; the budget is
     selected on the inner pass split (E2 rule), then refit with 3 seeds;
   * ``ft2g``: ``losog`` plus the ft_2 fine-tune on A_2;
   * ``ft2s``: the E5 ``loso`` base fine-tuned on the A_2 windows of the adaptation scenario only.
   All three are exported to INT8 ONNX.
2. replays (CPU, one process per site x condition): new and reference arms at K=3 on the E7 test drives, C0 and C1.
3. analysis: regression against E7/E8, families G, S and P, reading rules RR1-RR4. Written to e12_results.json and
   the DRAFT.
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
import torch

from beammgmt.v2.data.windows import WindowSet
from beammgmt.v2.deploy.export import export_onnx, quantize_int8
from beammgmt.v2.deploy.hybrid import Hybrid
from beammgmt.v2.deploy.policy import PolicyConfig
from beammgmt.v2.deploy.replay import Adaptive, Hold, Strategy, replay_drive
from beammgmt.v2.deploy.runtime import OnnxScorer
from beammgmt.v2.deploy.tracking import Tracker
from beammgmt.v2.eval import metrics as M
from beammgmt.v2.eval import stats as S
from beammgmt.v2.models.zoo import MODEL_MODALITIES, build_model

from . import _compat
from ._compat import Arr
from .analysis import ALPHA, N_BOOT, _boot_ci, _fmt, link_valid_mask
from .features import to_window_table
from .fit import NUM_BEAMS, predict_sets, refit, select_epoch_budgets
from .folds import Fold
from .folds_e2 import _cal, check_loso
from .runner_e2 import BUDGET_GRID, Horizon, Universe, build_horizon, build_universe
from .runner_e4 import ZOO, check_split, e2b_budget, make_split
from .runner_e4 import score_path as e4_score_path
from .runner_e5 import FT, N_ADAPT, H, SiteFrames, model_path, site_frames, state_dict_from_flat
from .runner_e7 import DELTA_DB, E7Config, ScenarioSpec, condition_cfg, not_worse, scenario_specs, verdict
from .runner_e10 import finetune
from .sites import INNER_SEED_BASE, SELECT_FRAC, site_dirname, site_spec

log = logging.getLogger("e12")

GROUPS: dict[str, tuple[str, ...]] = {  # section 3: single linkage of BS positions at 200 m
    "tempe_central": ("tempe_s31", "tempe_s5", "tempe_mcallister_s8s9"),
    "tempe_west": ("S32+S33", "S34"),
}
SPATIAL: tuple[str, ...] = tuple(s for g in GROUPS.values() for s in g)
SESSION_ADAPT: dict[str, str] = {"tempe_s31": "S1", "tempe_s3_s4": "S3", "tempe_mcallister_s8s9": "S8", "S32+S33": "S32"}
SMOKE_SPATIAL, SMOKE_SESSION = ("S34",), ("tempe_s3_s4",)
CONDITIONS = ("C0", "C1")
SEED_BOOT = 20261124
LINK_M = 200.0
RR1_MIN, RR3_MIN, RR4_MIN = 4, 3, 3


def group_of(site: str) -> tuple[str, ...]:
    return next((g for g in GROUPS.values() if site in g), (site,))


@dataclass
class E12Config:
    out_dir: Path
    e7: E7Config
    device: str = "cuda"
    workers: int = 8
    smoke: bool = False  # S34 + tempe_s3_s4, 1 seed, budget 2, 20 steps, A_2 drives (via e7.smoke)

    @property
    def spatial(self) -> tuple[str, ...]:
        return SMOKE_SPATIAL if self.smoke else SPATIAL

    @property
    def session(self) -> tuple[str, ...]:
        return SMOKE_SESSION if self.smoke else tuple(SESSION_ADAPT)

    @property
    def sites(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self.spatial, *self.session)))

    @property
    def n_seeds(self) -> int:
        return 1 if self.smoke else self.e7.e5.n_seeds

    @property
    def ft_steps(self) -> int:
        return 20 if self.smoke else 200


def arm_path(cfg: E12Config, site: str, arm: str, seed: int, ext: str = ".pt") -> Path:
    if arm in (FT, "loso"):
        return model_path(cfg.e7.e5, site, arm, seed, ext)
    return cfg.out_dir / "models" / site_dirname(site) / f"{arm}_seed{seed}{ext}"


def site_arms(cfg: E12Config, site: str) -> list[str]:
    return [FT, "loso"] + (["ft2g", "losog"] if site in cfg.spatial else []) + (["ft2s"] if site in cfg.session else [])


# --------------------------------------------------------------------------- folds


def make_group_folds(ws: WindowSet, site_of_window: Arr, held_out: list[str], cal_pass: dict[str, Any],
                     select_frac: float = SELECT_FRAC) -> list[Fold]:
    """``folds_e2.make_loso_folds`` with the training set = every site OUTSIDE the held-out site's group (same inner
    split rule and seeds 1000 + 10 i + j over the remaining training sites; same test set)."""
    pid = ws.pass_ids
    sites = list(dict.fromkeys(site_of_window.tolist()))
    folds: list[Fold] = []
    for i, s in enumerate(held_out):
        excl = group_of(s)
        train = np.flatnonzero(~np.isin(site_of_window, excl))
        fit_parts, sel_parts = [], []
        for j, o in enumerate(x for x in sites if x not in excl):
            idx = np.flatnonzero(site_of_window == o)
            fit, sel = _compat.inner_pass_split(idx, pid, select_frac, INNER_SEED_BASE + 10 * i + j)
            fit_parts.append(np.asarray(fit))
            sel_parts.append(np.asarray(sel))
        test = np.flatnonzero((site_of_window == s) & ~np.isin(pid, _cal(cal_pass[s])))
        folds.append(Fold(i, train, test, np.sort(np.concatenate(fit_parts)), np.sort(np.concatenate(sel_parts))))
    return folds


def check_group_folds(ws: WindowSet, site_of_window: Arr, folds: list[Fold], held_out: list[str], cal_pass: dict[str, Any]) -> None:
    check_loso(ws, site_of_window, folds, held_out, cal_pass)
    for fd, s in zip(folds, held_out, strict=True):
        for name, idx in (("train", fd.train), ("fit", fd.fit), ("select", fd.select)):
            if np.isin(site_of_window[idx], group_of(s)).any():
                raise AssertionError(f"{s}: a window of its group {group_of(s)} is in {name}")


def session_windows(u: Universe, hz: Horizon, site: str, w: Arr) -> Arr:
    """The windows of ``w`` whose target frame belongs to the site's adaptation scenario."""
    sc = u.pooled.scenario[hz.ws.target_idx[w]]
    return np.asarray(w[sc == SESSION_ADAPT[site]])


# --------------------------------------------------------------------------- stage 1: models


def _save(cfg: E12Config, site: str, arm: str, sds: list[dict[str, torch.Tensor]]) -> None:
    for k, sd in enumerate(sds):
        p = arm_path(cfg, site, arm, k)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(sd, p)


def _open(cfg: E12Config, site: str, arm: str, scores: Arr, pos: Arr) -> None:
    p = cfg.out_dir / "models" / site_dirname(site) / f"open_{arm}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, scores=scores, window_pos=pos)


def _new_arms(cfg: E12Config) -> list[tuple[str, str]]:
    return [(s, a) for s in cfg.spatial for a in ("losog", "ft2g")] + [(s, "ft2s") for s in cfg.session]


def train_models(cfg: E12Config, u: Universe) -> dict[str, Any]:
    report_path = cfg.out_dir / "models" / "models.json"
    S_ = cfg.n_seeds
    if report_path.exists() and all(arm_path(cfg, s, a, k).exists() for s, a in _new_arms(cfg) for k in range(S_)):
        return dict(json.loads(report_path.read_text()))
    e4 = cfg.e7.e5.e4()
    hz = build_horizon(u, H)
    inp = hz.inp_cal
    table = to_window_table(inp, MODEL_MODALITIES[ZOO], cfg.device)
    report: dict[str, Any] = {"steps": cfg.ft_steps, "seeds": S_, "groups": {k: list(v) for k, v in GROUPS.items()},
                              "spatial": {}, "session": {}}
    splits = {s: make_split(u, hz, s, e4.n_grid) for s in cfg.sites}
    for s, sp in splits.items():
        check_split(u, hz, s, sp)

    # spatial: grouped LOSO base (budget selection + refit), then the ft_2 fine-tune
    held = list(cfg.spatial)
    cal = u.features.cal_passes
    folds = make_group_folds(hz.ws, hz.site_of_window, held, cal)
    check_group_folds(hz.ws, hz.site_of_window, folds, held, cal)
    for f, s in zip(folds, held, strict=True):
        for idx in (*splits[s].adapt.values(), splits[s].test):
            if np.isin(idx, f.train).any():
                raise AssertionError(f"{s}: held-out windows reach base training")
    grid = (2,) if cfg.smoke else BUDGET_GRID
    t0 = time.perf_counter()
    budgets, sel_losses = select_epoch_budgets(ZOO, table, inp, folds, grid, cfg.device)
    t_sel = time.perf_counter() - t0
    t0 = time.perf_counter()
    eng, rep = refit(ZOO, table, inp, folds, budgets, S_, cfg.device)
    t_refit = time.perf_counter() - t0
    log.info("grouped base: budgets %s (select %.0fs, refit %.0fs)", dict(zip(held, budgets.tolist(), strict=True)), t_sel, t_refit)
    pos, fold_id, scores = predict_sets(eng, table, [splits[s].test for s in held], rep, S_)
    flat, bufs = eng.flat.detach().cpu(), {k: v.detach().cpu() for k, v in eng.buffers.items()}
    del eng
    base: dict[str, list[dict[str, torch.Tensor]]] = {s: [] for s in held}
    for j, (fi, seed) in enumerate(rep):
        base[held[fi]].append(state_dict_from_flat(build_model(ZOO, NUM_BEAMS, inp.seq_len, inp.gps_dim, seed=seed), flat[j],
                                                  {k: v[j] for k, v in bufs.items()}))
    for i, s in enumerate(held):
        m = fold_id == i
        _open(cfg, s, "losog", scores[:, m], pos[m])
        _save(cfg, s, "losog", base[s])
        sp = splits[s]
        t0 = time.perf_counter()
        sc, sds, facts = finetune(ZOO, table, inp, [sp.adapt[N_ADAPT]] * S_, sp.test, base[s], cfg.ft_steps, cfg.device)
        _save(cfg, s, "ft2g", sds)
        _open(cfg, s, "ft2g", sc, sp.test)
        excluded = [x for x in group_of(s) if x != s]
        report["spatial"][s] = {"group": list(group_of(s)), "also_excluded": excluded, "budget": int(budgets[i]),
                                "budget_e2b": None if cfg.smoke else e2b_budget(e4, s, H),
                                "select_loss": dict(zip(map(str, grid), sel_losses[i].tolist(), strict=True)),
                                "n_train": int(len(folds[i].train)), "ft2g": facts | {"seconds": time.perf_counter() - t0}}
        log.info("%s: losog/ft2g done (budget %d, %d training windows)", s, budgets[i], len(folds[i].train))
    report["seconds"] = {"select": t_sel, "refit": t_refit}

    # session: the E5 loso base fine-tuned on the adaptation scenario's A_2 only
    for s in cfg.session:
        sp = splits[s]
        w_all = sp.adapt[N_ADAPT]
        w = session_windows(u, hz, s, w_all)
        if not len(w) or not np.isin(w, w_all).all():
            raise AssertionError(f"{s}: session windows are not a subset of A_2")
        lbase = [torch.load(model_path(cfg.e7.e5, s, "loso", k), map_location="cpu", weights_only=True) for k in range(S_)]
        sc, sds, facts = finetune(ZOO, table, inp, [w] * S_, sp.test, lbase, cfg.ft_steps, cfg.device)
        _save(cfg, s, "ft2s", sds)
        _open(cfg, s, "ft2s", sc, sp.test)
        entry: dict[str, Any] = {"adapt_scenario": SESSION_ADAPT[s], "n_windows": int(len(w)), "n_windows_full_a2": int(len(w_all)),
                                 "ft2s": facts}
        # recipe check: the plain ft_2 fine-tune from the same base reproduces the E4 ft_2 logits
        p = e4_score_path(e4, s, FT, H)
        if p.exists() and not cfg.smoke:
            sc0, _, _ = finetune(ZOO, table, inp, [w_all] * S_, sp.test, lbase, cfg.ft_steps, cfg.device)
            entry["ft_2_recipe_max_abs_logit_diff_vs_e4"] = float(np.abs(np.load(p)["scores"][:S_] - sc0).max())
        report["session"][s] = entry
        log.info("%s: ft2s done on %s (%d of %d A_2 windows)", s, SESSION_ADAPT[s], len(w), len(w_all))
    del table
    if cfg.device.startswith("cuda"):
        torch.cuda.empty_cache()
    report_path.write_text(json.dumps(report, indent=1))
    return report


def export_models(cfg: E12Config, seq_len: int, gps_dim: int) -> None:
    for s, a in _new_arms(cfg):
        for k in range(cfg.n_seeds):
            fp, q = arm_path(cfg, s, a, k, ".onnx"), arm_path(cfg, s, a, k, ".int8.onnx")
            if fp.exists() and q.exists():
                continue
            m = build_model(ZOO, NUM_BEAMS, seq_len, gps_dim, seed=k)
            m.load_state_dict(torch.load(arm_path(cfg, s, a, k), map_location="cpu", weights_only=True), strict=True)
            export_onnx(m.eval(), MODEL_MODALITIES[ZOO], fp, seq_len, gps_dim)
            quantize_int8(fp, q)


# --------------------------------------------------------------------------- stage 2: replays


@dataclass
class SiteJob:
    site: str
    cond: str
    scenarios: list[ScenarioSpec]
    models: dict[str, str]  # "<arm>:s<seed>" -> INT8 path
    arms: list[str]
    n_seeds: int


def strategies_for(job: SiteJob, spec: ScenarioSpec, scorers: dict[str, OnnxScorer]) -> list[Strategy]:
    out: list[Strategy] = [Hold(1, refresh_every=10), Tracker(spec.geometry, 3, spec.alpha)]
    hyb = {FT: "hybu", "ft2g": "hybug", "ft2s": "hybus"}
    for k in range(job.n_seeds):
        for a in job.arms:
            out.append(Adaptive(scorers[f"{a}:s{k}"], PolicyConfig(k_min=3, k_max=3, min_conf=0.0), f"{a}:K3:s{k}"))
            if a in hyb:
                out.append(Hybrid(scorers[f"{a}:s{k}"], Tracker(spec.geometry, 3, spec.alpha), 3, "union", f"{hyb[a]}:K3:s{k}"))
    return out


def replay_site(job: SiteJob) -> dict[str, Any]:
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
                             "eval_loss": r.eval_loss, "eval_served": r.eval_served, "scenario": spec.scenario})
    return {"site": job.site, "cond": job.cond, "seconds": time.perf_counter() - t0, "results": res}


def e12_replay_path(cfg: E12Config, site: str, cond: str) -> Path:
    return cfg.out_dir / "replay" / f"{site_dirname(site)}__{cond}.json"


def run_replays(cfg: E12Config, u: Universe) -> None:
    todo = [(s, c) for s in cfg.sites for c in CONDITIONS if not e12_replay_path(cfg, s, c).exists()]
    if not todo:
        return
    specs = scenario_specs(cfg.e7, u)
    (cfg.out_dir / "replay").mkdir(parents=True, exist_ok=True)
    jobs = []
    for s, c in todo:
        arms = site_arms(cfg, s)
        models = {f"{a}:s{k}": str(arm_path(cfg, s, a, k, ".int8.onnx")) for a in arms for k in range(cfg.n_seeds)}
        jobs.append(SiteJob(s, c, specs[s], models, arms, cfg.n_seeds))
    jobs.sort(key=lambda j: -sum(len(sp.drives) for sp in j.scenarios) * len(j.arms))
    with ProcessPoolExecutor(max_workers=min(cfg.workers, len(jobs))) as ex:
        for r in ex.map(replay_site, jobs):
            e12_replay_path(cfg, r["site"], r["cond"]).write_text(json.dumps(r))
            log.info("replay %s %s done in %.0fs", r["site"], r["cond"], r["seconds"])


# --------------------------------------------------------------------------- stage 3: analysis

FAMILY_G = [("hybug:K3", "hybu:K3"), ("ft2g:K3", f"{FT}:K3"), ("losog:K3", "loso:K3")]
FAMILY_S = [("ft2s:K3", "loso:K3"), ("ft2s:K3", f"{FT}:K3"), ("hybus:K3", "hybu:K3")]
FAMILY_P = [("hybug:K3", "ft2g:K3"), ("hybug:K3", "trk:K3")]


def contrasts(label: str, specs: list[tuple[str, str]], loss: dict[str, Arr], groups: Arr, seed: int) -> list[dict[str, Any]]:
    """Paired pass-bootstrap contrasts a - b, Holm over ``specs``, Bonferroni-adjusted CI, E7 verdicts."""
    rows: list[dict[str, Any]] = []
    for i, (a, b) in enumerate(specs):
        if a not in loss or b not in loss:
            continue
        ps = S.paired_contrast(loss[a], loss[b], groups, np.random.default_rng(seed + i), N_BOOT)
        rows.append({"family": label, "a": a, "b": b, "mean_db_diff": ps.mean, "ci_lo": ps.ci_lo, "ci_hi": ps.ci_hi,
                     "p": float((ps.p * N_BOOT + 1) / (N_BOOT + 1)), "n_passes": ps.n_passes, "n_frames": int(len(groups)), "_i": i})
    adj, rej = S.holm([r["p"] for r in rows], ALPHA) if rows else (np.zeros(0), np.zeros(0, bool))
    for r, pa, rj in zip(rows, adj, rej, strict=True):
        lo, hi = _boot_ci(loss[r["a"]] - loss[r["b"]], groups, np.random.default_rng(seed + 10_000 + r["_i"]), ALPHA / len(rows))
        r.update({"p_holm": float(pa), "reject_holm": bool(rj), "ci_adj_lo": lo, "ci_adj_hi": hi, "family_size": len(rows)})
        r["verdict"] = verdict(r)
        r["not_worse"] = not_worse(r)
    for r in rows:
        r.pop("_i")
    return rows


def _subset(f: SiteFrames, keep: Arr) -> tuple[dict[str, Arr], Arr]:
    return {k: v[keep] for k, v in f.loss.items()}, f.groups[keep]


def regression(cfg: E12Config, site: str, cond: str, rep: dict[str, Any]) -> dict[str, Any]:
    """Reference arms per drive: E7 (hold+refresh10, trk:K3, ft_2:K3, loso:K3) and E8 (hybu:K3), exactly."""
    e7 = cfg.e7.out_dir / "replay" / f"{site_dirname(site)}__{cond}.json"
    e8 = cfg.e7.e5.out_dir.parent / ("e8/smoke" if cfg.smoke else "e8") / "replay" / f"{site_dirname(site)}__{cond}.json"
    seeds = range(cfg.n_seeds)
    names = {e7: ["hold_local_n1+refresh10", "trk:K3", *(f"{FT}:K3:s{k}" for k in seeds), *(f"loso:K3:s{k}" for k in seeds)],
             e8: [f"hybu:K3:s{k}" for k in seeds]}
    out: dict[str, bool] = {}
    for p, ns in names.items():
        if not p.exists():
            continue
        theirs = json.loads(p.read_text())["results"]
        for n in ns:
            a, b = rep["results"].get(n), theirs.get(n)
            out[f"{p.parent.parent.name}:{n}"] = bool(a is not None and b is not None and len(a) == len(b) and all(
                x["drive"] == y["drive"] and x["eval_frames"] == y["eval_frames"] and x["eval_loss"] == y["eval_loss"]
                for x, y in zip(a, b, strict=True)))
    return {"identical": out, "all_identical": bool(out) and all(out.values())}


def open_loop(cfg: E12Config, u: Universe, hz: Horizon, site: str, f: SiteFrames, keep: Arr | None = None) -> dict[str, Any]:
    """K=1/3 loss on the E4 test windows (genie histories), on the frames the closed loop scores (descriptive)."""
    e4 = cfg.e7.e5.e4()
    rows = f.rows if keep is None else f.rows[keep]
    out: dict[str, Any] = {}
    for a in site_arms(cfg, site):
        p = e4_score_path(e4, site, a, H) if a in (FT, "loso") else cfg.out_dir / "models" / site_dirname(site) / f"open_{a}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        tgt = hz.ws.target_idx[z["window_pos"]]
        _, ia, _ = np.intersect1d(tgt, rows, return_indices=True)
        if not len(ia):
            continue
        wp = z["window_pos"][ia]
        powers = hz.inp_cal.powers[wp]
        mask = link_valid_mask(hz.ws.table.link[hz.ws.target_idx[wp]], powers)
        sc = z["scores"][: cfg.n_seeds]
        out[a] = {f"K{K}": float(np.nanmean(np.mean([M.served_loss_db(powers, M.rank_from_scores(sc[s][ia]), K)
                                                     for s in range(sc.shape[0])], axis=0)[mask])) for K in (1, 3)}
        out[a]["windows"] = int(mask.sum())
    return out


def summary(sites: dict[str, Any], pooled: dict[str, Any], cfg: E12Config) -> dict[str, Any]:
    def pick(s: str, fam: str, a: str) -> dict[str, Any] | None:
        for r in sites.get(s, {}).get("conds", {}).get("C1", {}).get(fam, []):
            if r["a"] == a:
                return dict(r)
        return None

    def pick_b(s: str, fam: str, a: str, b: str) -> dict[str, Any] | None:
        for r in sites.get(s, {}).get("conds", {}).get("C1", {}).get(fam, []):
            if r["a"] == a and r["b"] == b:
                return dict(r)
        return None

    hyb = [s for s in cfg.spatial if (r := pick_b(s, "G", "hybug:K3", "hybu:K3")) and r["not_worse"]]
    ft = [s for s in cfg.spatial if (r := pick_b(s, "G", "ft2g:K3", f"{FT}:K3")) and r["not_worse"]]
    both = [s for s in hyb if s in ft]
    p1 = {r["b"]: r for r in pooled.get("C1", {}).get("P", [])}
    rr2 = bool(p1 and p1["ft2g:K3"]["ci_adj_hi"] < DELTA_DB and p1["trk:K3"]["reject_holm"] and p1["trk:K3"]["mean_db_diff"] < 0)
    tr = [s for s in cfg.session if (r := pick_b(s, "S", "ft2s:K3", "loso:K3")) and r["reject_holm"] and r["mean_db_diff"] < 0]
    hs = [s for s in cfg.session if (r := pick(s, "S", "hybus:K3")) and r["not_worse"]]
    return {"rr1_hybug_not_worse": hyb, "rr1_ft2g_not_worse": ft, "rr1_both": both,
            "rr1_robust_to_spatial_grouping": len(both) >= RR1_MIN and len(cfg.spatial) == len(SPATIAL),
            "rr2_union_default_without_neighbours": rr2,
            "rr3_ft2s_better_than_loso": tr, "rr3_adaptation_transfers": len(tr) >= RR3_MIN and len(cfg.session) == len(SESSION_ADAPT),
            "rr4_hybus_not_worse": hs, "rr4_one_session_suffices": len(hs) >= RR4_MIN and len(cfg.session) == len(SESSION_ADAPT),
            "delta_db": DELTA_DB}


def analyse(cfg: E12Config, u: Universe) -> dict[str, Any]:
    hz = build_horizon(u, H)
    results: dict[str, Any] = {"spec": "docs/v2/experiments/E12_spatial_session.md", "smoke": cfg.smoke, "delta_db": DELTA_DB,
                               "groups": {k: list(v) for k, v in GROUPS.items()}, "link_m": LINK_M,
                               "session_adapt": dict(SESSION_ADAPT), "sites": {}}
    mp = cfg.out_dir / "models" / "models.json"
    if mp.exists():
        results["models"] = json.loads(mp.read_text())
    pool_loss: dict[str, dict[str, list[Arr]]] = {c: {} for c in CONDITIONS}
    pool_groups: dict[str, list[Arr]] = {c: [] for c in CONDITIONS}
    for s in cfg.sites:
        site: dict[str, Any] = {"conds": {}, "scenarios": list(site_spec(s).scenarios)}
        for i_c, c in enumerate(CONDITIONS):
            p = e12_replay_path(cfg, s, c)
            if not p.exists():
                continue
            rep = json.loads(p.read_text())
            f = site_frames(u, rep)
            e: dict[str, Any] = {"pooled": f.pooled, "n_frames": int(len(f.groups)), "regression": regression(cfg, s, c, rep)}
            seed = SEED_BOOT + 1000 * i_c + 100 * cfg.sites.index(s)
            if s in cfg.spatial:
                e["G"] = contrasts("G", FAMILY_G, f.loss, f.groups, seed)
                keys = ("hybug:K3", "ft2g:K3", "trk:K3")
                if all(k in f.loss for k in keys):
                    for k in keys:
                        pool_loss[c].setdefault(k, []).append(f.loss[k])
                    pool_groups[c].append(f.groups)
            if s in cfg.session:
                keep = u.pooled.scenario[f.rows] != SESSION_ADAPT[s]
                loss, groups = _subset(f, keep)
                e["S"] = contrasts("S", FAMILY_S, loss, groups, seed + 50)
                e["session_frames"] = int(keep.sum())
                e["session_loss_db"] = {k: float(v.mean()) for k, v in loss.items() if len(v)}
                if c == "C0":
                    site["open_loop_session"] = open_loop(cfg, u, hz, s, f, keep)
            if c == "C0":
                site["open_loop"] = open_loop(cfg, u, hz, s, f)
            site["conds"][c] = e
        if site["conds"]:
            results["sites"][s] = site
    pooled: dict[str, Any] = {}
    for i_c, c in enumerate(CONDITIONS):
        if pool_groups[c] and len(pool_groups[c]) == len(cfg.spatial):
            loss = {k: np.concatenate(v) for k, v in pool_loss[c].items()}
            groups = np.concatenate(pool_groups[c])
            pooled[c] = {"P": contrasts("P", FAMILY_P, loss, groups, SEED_BOOT + 9000 + i_c),
                         "loss_db": {k: float(v.mean()) for k, v in loss.items()}, "n_frames": int(len(groups))}
    results["pooled_spatial"] = pooled
    results["summary"] = summary(results["sites"], pooled, cfg)
    results["regression_all_identical"] = all(v["regression"]["all_identical"] for st in results["sites"].values() for v in st["conds"].values())
    return results


def to_markdown(r: dict[str, Any]) -> str:
    sm = r["summary"]
    out = ["# E12 results DRAFT (tables only, no interpretation)" + (" — SMOKE (not analysed)" if r["smoke"] else ""), "",
           "Generated by `scripts/v2_run_e12.py` from `docs/v2/experiments/E12_spatial_session.md`. E7 test drives, lag 1, "
           "C0 exact and C1 (1 dB error + NR L1-RSRP). Learned arms average their seeds per frame. Negative = the first arm "
           f"better. Groups (BS single linkage at {r['link_m']:g} m): "
           + "; ".join(f"{k}: {', '.join(v)}" for k, v in r["groups"].items()) + ".", "",
           "## Reading rules (pre-registered, C1)", "",
           f"* **RR1 spatial robustness:** hybug not worse than hybu at {len(sm['rr1_hybug_not_worse'])} "
           f"({', '.join(sm['rr1_hybug_not_worse']) or '-'}); ft2g not worse than ft_2 at {len(sm['rr1_ft2g_not_worse'])} "
           f"({', '.join(sm['rr1_ft2g_not_worse']) or '-'}); both at {len(sm['rr1_both'])}. **Robust: "
           f"{'yes' if sm['rr1_robust_to_spatial_grouping'] else 'no'}** (needs >= {RR1_MIN} of 5).",
           f"* **RR2 union default without neighbours (pooled):** **{'yes' if sm['rr2_union_default_without_neighbours'] else 'no'}**.",
           f"* **RR3 session transfer:** ft2s better than loso at {len(sm['rr3_ft2s_better_than_loso'])} "
           f"({', '.join(sm['rr3_ft2s_better_than_loso']) or '-'}). **Transfers: {'yes' if sm['rr3_adaptation_transfers'] else 'no'}** "
           f"(needs >= {RR3_MIN} of 4).",
           f"* **RR4 one session suffices:** hybus not worse than hybu at {len(sm['rr4_hybus_not_worse'])} "
           f"({', '.join(sm['rr4_hybus_not_worse']) or '-'}). **Suffices: {'yes' if sm['rr4_one_session_suffices'] else 'no'}** "
           f"(needs >= {RR4_MIN} of 4).",
           f"* Regression (reference arms = E7/E8 per drive): {r['regression_all_identical']}", "",
           "## Contrasts", "", "| site | cond | family | contrast | mean dB diff | CI adj | p Holm | passes | verdict |",
           "|---|---|---|---|---|---|---|---|---|"]
    for s, v in r["sites"].items():
        for c in CONDITIONS:
            for fam in ("G", "S"):
                for x in v["conds"].get(c, {}).get(fam, []):
                    out.append(f"| {s} | {c} | {fam} | {x['a']} - {x['b']} | {_fmt(x['mean_db_diff'], 4)} | [{_fmt(x['ci_adj_lo'], 4)}, "
                               f"{_fmt(x['ci_adj_hi'], 4)}] | {_fmt(x['p_holm'], 4)} | {x['n_passes']} | {x['verdict']} |")
    for c, e in r.get("pooled_spatial", {}).items():
        for x in e["P"]:
            out.append(f"| pooled (5 spatial) | {c} | P | {x['a']} - {x['b']} | {_fmt(x['mean_db_diff'], 4)} | [{_fmt(x['ci_adj_lo'], 4)}, "
                       f"{_fmt(x['ci_adj_hi'], 4)}] | {_fmt(x['p_holm'], 4)} | {x['n_passes']} | {x['verdict']} |")
    m = r.get("models", {})
    if m.get("spatial"):
        out += ["", "## Grouped bases", "", "| site | excluded with it | budget (E2b) | training windows |", "|---|---|---|---|"]
        for s, x in m["spatial"].items():
            out.append(f"| {s} | {', '.join(x['also_excluded']) or '-'} | {x['budget']} ({x['budget_e2b']}) | {x['n_train']} |")
    if m.get("session"):
        out += ["", "## Session adaptation", "", "| site | adapted on | windows (of A_2) | ft_2 recipe check (max abs logit diff vs E4) |", "|---|---|---|---|"]
        for s, x in m["session"].items():
            out.append(f"| {s} | {x['adapt_scenario']} | {x['n_windows']} ({x['n_windows_full_a2']}) | {x.get('ft_2_recipe_max_abs_logit_diff_vs_e4', '-')} |")
    out += ["", "## Open loop (C0 frames, genie histories; descriptive)", "", "| site | subset | arm | K1 | K3 | windows |", "|---|---|---|---|---|---|"]
    for s, v in r["sites"].items():
        for sub, key in (("all", "open_loop"), ("test sessions", "open_loop_session")):
            for a, o in v.get(key, {}).items():
                out.append(f"| {s} | {sub} | {a} | {_fmt(o['K1'], 3)} | {_fmt(o['K3'], 3)} | {o['windows']} |")
    out += ["", "## Pooled loss per site (dB; overhead)", ""]
    for s, v in r["sites"].items():
        for c in CONDITIONS:
            e = v["conds"].get(c)
            if not e:
                continue
            out += [f"### {s} {c} ({e['n_frames']} scored frames)", "", "| strategy | overhead | loss (dB) | outage | test-session loss (dB) |", "|---|---|---|---|---|"]
            for n, x in sorted(e["pooled"].items()):
                out.append(f"| {n} | {_fmt(x['overhead'])} | {_fmt(x['loss_db'])} | {_fmt(x['outage'])} | "
                           f"{_fmt(e.get('session_loss_db', {}).get(n, float('nan')))} |")
            out.append("")
    return "\n".join(out) + "\n"


def run_all(cfg: E12Config, md_path: Path | None = None, analyse_only: bool = False) -> dict[str, Any]:
    u = build_universe(cfg.e7.e5.e4().e2())
    if not analyse_only:
        rep = train_models(cfg, u)
        hz = build_horizon(u, H)
        export_models(cfg, int(hz.inp_cal.seq_len), int(hz.inp_cal.gps_dim))
        log.info("models ready: spatial %s, session %s", list(rep.get("spatial", {})), list(rep.get("session", {})))
        run_replays(cfg, u)
    res = analyse(cfg, u)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "e12_results.json").write_text(json.dumps(res, indent=1, default=float))
    if md_path is not None:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(to_markdown(res), encoding="utf-8")
    return res
