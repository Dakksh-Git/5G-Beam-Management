# ruff: noqa: E501
"""Orchestration of E4 (site adaptation, TR 38.843 Case 2A): docs/v2/experiments/E4_site_adaptation.md.

Layout under ``out_dir`` (default outputs/v2/e4)::

    <held-out site>/scores_<arm>_h<horizon>.npz   arms: loso, ft_1, ft_2, ft_4, scratch_1, scratch_2, scratch_4
    logs/ timings.jsonl e4_results.json

Per horizon the E2b universe (8 sites, per-scenario calibration) is rebuilt. The ``loso`` base of every held-out
site is refit in ONE ``BatchedTrainer`` (8 sites x 3 seeds, the E1/E2 refit path) for the budget E2b chose, read
from the E2b score files. ``ft_N`` copies the base weights of (site, seed) into a fresh engine and fine-tunes them
on the adaptation windows A_N (the first N passes of every scenario of the site); ``scratch_N`` trains a fresh
model on A_N alone. Every arm is scored on the same test windows: the site's windows outside A_4.
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from beammgmt.v2.data.table import FrameTable
from beammgmt.v2.eval import metrics as M
from beammgmt.v2.models.zoo import MODEL_MODALITIES, build_model

from . import _compat
from . import analysis_e2 as A2
from . import analysis_e4 as A
from ._compat import Arr
from .analysis import HORIZONS, HorizonData, link_valid_mask, model_rows
from .baselines import deterministic_rankings
from .features import to_window_table
from .fit import BATCH, GRAD_CLIP, NUM_BEAMS, WEIGHT_DECAY, predict_sets, refit
from .folds_e2 import check_loso, make_loso_folds
from .runner import is_done, save_scores
from .runner_e2 import (
    E2Config,
    Horizon,
    Universe,
    _align,
    _e1_reference,
    build_horizon,
    build_universe,
    sanity_row,
)
from .runner_e2 import score_path as e2_score_path
from .sites import N_SEEDS, SITES_E2B, horizon_tag, site_dirname

log = logging.getLogger("e4")
ZOO = "tf_beam_gps"
N_GRID = (1, 2, 4)
FT_LR, FT_STEPS = 1e-4, 200
SCRATCH_LR, SCRATCH_STEPS = 1e-3, 1000
E2B_FLAGS = {"tempe_s3_s4": "S3/S4 beam-vs-bearing fits R2 0.59/0.85", "az_s7": "S7 beam-vs-bearing fit R2 0.64, 36% link frames, 5 Hz"}


@dataclass
class E4Config:
    out_dir: Path
    e2b_dir: Path  # E2b score files: the base budgets, and the loso sanity check
    sites: tuple[str, ...] = tuple(SITES_E2B)
    pool_sites: tuple[str, ...] = tuple(SITES_E2B)
    horizons: tuple[float, ...] = HORIZONS
    device: str = "cpu"
    n_seeds: int = N_SEEDS
    n_grid: tuple[int, ...] = N_GRID
    e1_dir: Path | None = None
    tables: dict[str, FrameTable] = field(default_factory=dict)  # preloaded standalone site tables (tests)
    ft_steps: int = FT_STEPS
    scratch_steps: int = SCRATCH_STEPS
    base_budget: int | None = None  # smoke runs only: override the E2b budgets of the base refit

    def e2(self) -> E2Config:
        """The E2b universe this experiment adapts from."""
        return E2Config(out_dir=self.e2b_dir, sites=self.sites, pool_sites=self.pool_sites, horizons=self.horizons,
                        device=self.device, n_seeds=self.n_seeds, e1_dir=self.e1_dir, tables=self.tables,
                        per_scenario_calibration=True)


def arms(n_grid: tuple[int, ...]) -> list[str]:
    return ["loso", *(f"ft_{n}" for n in n_grid), *(f"scratch_{n}" for n in n_grid)]


def score_path(cfg: E4Config, site: str, arm: str, h: float) -> Path:
    return cfg.out_dir / site_dirname(site) / f"scores_{arm}_h{horizon_tag(h)}.npz"


# --------------------------------------------------------------------------- adaptation split


def adaptation_passes(table: FrameTable, site_of_frame: Arr, site: str, n: int) -> Arr:
    """A_n: the first n passes (lowest ``pass_uid``, the E2 'first pass in time' rule) of every scenario of
    ``site``, from the frames of the pooled table. A_1 is the E2b calibration pass set."""
    rows = np.flatnonzero(site_of_frame == site)
    out: list[int] = []
    for sc in dict.fromkeys(table.scenario[rows].tolist()):
        uids = np.unique(table.pass_uid[rows[table.scenario[rows] == sc]])
        if len(uids) <= max(N_GRID):
            raise ValueError(f"{site}/{sc}: {len(uids)} passes, too few for A_{max(N_GRID)} plus a test set")
        out += uids[:n].tolist()
    return np.array(sorted(out), dtype=np.int64)


@dataclass
class Split:
    adapt: dict[int, Arr]  # N -> window indices of A_N
    test: Arr  # window indices of the site outside A_max
    adapt_passes: dict[int, Arr]


def make_split(u: Universe, hz: Horizon, site: str, n_grid: tuple[int, ...]) -> Split:
    pid = hz.ws.pass_ids
    mine = hz.site_of_window == site
    passes = {n: adaptation_passes(u.pooled, u.site_of_frame, site, n) for n in n_grid}
    adapt = {n: np.flatnonzero(mine & np.isin(pid, p)) for n, p in passes.items()}
    test = np.flatnonzero(mine & ~np.isin(pid, passes[max(n_grid)]))
    return Split(adapt, test, passes)


def check_split(u: Universe, hz: Horizon, site: str, sp: Split) -> None:
    """Raise if an adaptation or test window leaves the site, or adaptation and test share a pass."""
    pid = hz.ws.pass_ids
    cal = np.atleast_1d(np.asarray(u.features.cal_passes[site], dtype=np.int64))
    if 1 in sp.adapt_passes and not np.array_equal(np.sort(cal), sp.adapt_passes[1]):
        raise AssertionError(f"{site}: A_1 is not the E2b calibration pass set")
    for n, idx in sp.adapt.items():
        if not (hz.site_of_window[idx] == site).all():
            raise AssertionError(f"{site}: A_{n} holds another site")
        if set(pid[idx].tolist()) & set(pid[sp.test].tolist()):
            raise AssertionError(f"{site}: A_{n} and the test set share a pass")
    if not (hz.site_of_window[sp.test] == site).all():
        raise AssertionError(f"{site}: test holds another site")
    ns = sorted(sp.adapt)
    for a, b in zip(ns, ns[1:], strict=False):
        if not set(sp.adapt[a].tolist()) <= set(sp.adapt[b].tolist()):
            raise AssertionError(f"{site}: A_{a} is not inside A_{b}")


def adaptation_cost(table: FrameTable, passes: Arr) -> dict[str, float]:
    """Labelled frames and seconds of driving (sum over passes of last minus first timestamp) of a pass set."""
    m = np.isin(table.pass_uid, passes)
    secs = 0.0
    for p in passes:
        t = table.t_s[table.pass_uid == p]
        secs += float(t.max() - t.min()) if len(t) else 0.0
    return {"passes": int(len(passes)), "frames": int(m.sum()), "link_frames": int((m & table.link).sum()), "seconds": secs}


# --------------------------------------------------------------------------- training


def epochs_for(steps: int, n_windows: int) -> int:
    return max(1, math.ceil(steps / max(1, math.ceil(n_windows / BATCH))))


def e2b_budget(cfg: E4Config, site: str, h: float) -> int:
    p = e2_score_path(cfg.e2(), site, A2.CAL, h)
    if not p.exists():
        raise FileNotFoundError(f"E2b score file {p} is absent; E4 needs the E2b budgets")
    return int(np.load(p)["budgets"][0])


def _engine(models: list[Any], lr: float, device: str) -> Any:
    return _compat.BatchedTrainer(models, lr=lr, weight_decay=WEIGHT_DECAY, grad_clip=GRAD_CLIP, device=device)


def train_arm(
    cfg: E4Config, table: Any, inp: Any, train_idx: Arr, test_idx: Arr, base: tuple[torch.Tensor, dict[str, torch.Tensor]] | None,
    out_weights: list[Any] | None = None,
) -> tuple[Arr, dict[str, Any]]:
    """Fine-tune (``base`` = (flat weights, buffers) of the site's seed replicas) or train from scratch (``base``
    None) one replica per seed on ``train_idx``; returns ((S, n_test, 64) scores, facts)."""
    S = cfg.n_seeds
    models = [build_model(ZOO, NUM_BEAMS, inp.seq_len, inp.gps_dim, seed=s) for s in range(S)]
    lr, steps = (FT_LR, cfg.ft_steps) if base is not None else (SCRATCH_LR, cfg.scratch_steps)
    eng = _engine(models, lr, cfg.device)
    if base is not None:
        flat, buffers = base
        if flat.shape != eng.flat.shape:
            raise AssertionError("base weights do not match the architecture")
        with torch.no_grad():
            eng.flat.copy_(flat)
        eng.buffers = {k: v.clone() for k, v in buffers.items()}
    ep = epochs_for(steps, len(train_idx))
    res = eng.fit(table, [train_idx] * S, epochs=ep, batch_size=BATCH, seeds=list(range(S)))
    tl = np.asarray(res.train_loss, dtype=np.float64)  # (epochs, S)
    rep = [(0, s) for s in range(S)]
    _, _, scores = predict_sets(eng, table, [test_idx], rep, S)
    if out_weights is not None:  # E5: the trained (flat weights, buffers) of the seed replicas, on the CPU
        out_weights.append((eng.flat.detach().cpu().clone(), {k: v.detach().cpu().clone() for k, v in eng.buffers.items()}))
    del eng, models
    return scores, {"epochs": ep, "steps_per_epoch": math.ceil(len(train_idx) / BATCH), "n_train": int(len(train_idx)),
                    "train_loss_first": tl[0].tolist(), "train_loss_last": tl[-1].tolist(), "lr": lr}


def run_horizon(cfg: E4Config, u: Universe, h: float) -> Horizon:
    hz = build_horizon(u, h)
    held = list(cfg.sites)
    cal_pass = u.features.cal_passes
    folds = make_loso_folds(hz.ws, hz.site_of_window, held, cal_pass)
    check_loso(hz.ws, hz.site_of_window, folds, held, cal_pass)
    splits = {s: make_split(u, hz, s, cfg.n_grid) for s in held}
    for s, sp in splits.items():
        check_split(u, hz, s, sp)
        # the base never sees the held-out site: neither its adaptation nor its test windows
        f = folds[held.index(s)]
        for idx in (*sp.adapt.values(), sp.test):
            if np.isin(idx, f.train).any():
                raise AssertionError(f"{s}: held-out windows reach base training")
    log.info("h=%s: test sizes %s; adaptation sizes %s", h, {s: len(sp.test) for s, sp in splits.items()},
             {s: {n: len(a) for n, a in sp.adapt.items()} for s, sp in splits.items()})

    todo = {s: [a for a in arms(cfg.n_grid) if not is_done(score_path(cfg, s, a, h), 1, cfg.n_seeds)] for s in held}
    if not any(todo.values()):
        log.info("h=%s: done, skipped", h)
        return hz
    inp = hz.inp_cal
    table = to_window_table(inp, MODEL_MODALITIES[ZOO], cfg.device)

    def save(site: str, arm: str, scores: Arr, pos: Arr, **extra: Any) -> None:
        sp = splits[site]
        save_scores(score_path(cfg, site, arm, h), scores, pos, np.zeros(len(pos), np.int64), np.arange(cfg.n_seeds), hz.ws,
                    site_offset=u.offset[site], adapt_passes=sp.adapt_passes[max(cfg.n_grid)], **extra)

    base: dict[str, tuple[torch.Tensor, dict[str, torch.Tensor]]] = {}
    if any(a == "loso" or a.startswith("ft_") for arms_ in todo.values() for a in arms_):
        budgets = np.array([cfg.base_budget or e2b_budget(cfg, s, h) for s in held], dtype=np.int64)
        t0 = time.perf_counter()
        eng, rep = refit(ZOO, table, inp, folds, budgets, cfg.n_seeds, cfg.device)
        log.info("h=%s loso base refit (budgets %s) in %.0fs", h, dict(zip(held, budgets.tolist(), strict=True)), time.perf_counter() - t0)
        for i, s in enumerate(held):
            rows = [j for j, (f, _) in enumerate(rep) if f == i]
            base[s] = (eng.flat.detach()[rows].clone(), {k: v[rows].clone() for k, v in eng.buffers.items()})
        tests = [splits[s].test for s in held]
        pos, fold_id, scores = predict_sets(eng, table, tests, rep, cfg.n_seeds)
        for i, s in enumerate(held):
            if "loso" in todo[s]:
                m = fold_id == i
                save(s, "loso", scores[:, m], pos[m], budgets=budgets[i:i + 1])
        del eng
    for s in held:
        sp = splits[s]
        for a in todo[s]:
            if a == "loso":
                continue
            n = int(a.split("_")[1])
            t0 = time.perf_counter()
            sc, facts = train_arm(cfg, table, inp, sp.adapt[n], sp.test, base[s] if a.startswith("ft_") else None)
            save(s, a, sc, sp.test, facts=json.dumps(facts))
            first, last = float(np.mean(facts["train_loss_first"])), float(np.mean(facts["train_loss_last"]))
            log.info("h=%s %s %s: %d windows, %d epochs, train loss %.4f -> %.4f (%.0fs)", h, s, a, facts["n_train"],
                     facts["epochs"], first, last, time.perf_counter() - t0)
    del table, base
    if cfg.device.startswith("cuda"):
        torch.cuda.empty_cache()
    return hz


# --------------------------------------------------------------------------- analysis


def assemble(cfg: E4Config, u: Universe, hz: Horizon, site: str) -> tuple[HorizonData | None, HorizonData | None, dict[str, Any]]:
    files: dict[str, dict[str, Any]] = {}
    for a in arms(cfg.n_grid):
        p = score_path(cfg, site, a, hz.h)
        if p.exists():
            z = np.load(p)
            files[a] = {k: z[k] for k in ("scores", "window_pos", "seed")}
            if "facts" in z:
                files[a]["facts"] = json.loads(str(z["facts"]))
    if not files:
        return None, None, {}
    pos = np.sort(np.array(list(set.intersection(*(set(f["window_pos"].tolist()) for f in files.values())))))
    inp = hz.inp_zs
    rankings: dict[str, list[Arr]] = {}
    for a, f in files.items():
        order = _align(f, pos)
        rankings[a] = [M.rank_from_scores(f["scores"][s][order]) for s in range(f["scores"].shape[0])]
    for m, r in deterministic_rankings(inp, pos).items():
        rankings[m] = [r]
    powers = inp.powers[pos]
    mask = link_valid_mask(hz.ws.table.link[hz.ws.target_idx[pos]], powers)
    main = HorizonData(hz.h, powers, hz.ws.pass_ids[pos], mask, rankings, hz.ws.stats, len(hz.ws), inp.padded_frac)
    extra: dict[str, Any] = {"_pos": pos, "training": {a: f["facts"] for a, f in files.items() if "facts" in f}}
    # sanity: the refit base against the E2b calibrated scores on the same test windows
    p2 = e2_score_path(cfg.e2(), site, A2.CAL, hz.h)
    if p2.exists() and "loso" in rankings:
        z = np.load(p2)
        f2 = {k: z[k] for k in ("scores", "window_pos")}
        common = np.intersect1d(pos, f2["window_pos"])
        rows = np.searchsorted(pos, common)
        order = _align(f2, common)
        sub = A2.subset(main, rows)
        e2b = [M.rank_from_scores(f2["scores"][s][order]) for s in range(f2["scores"].shape[0])]
        sub.rankings = {"loso": sub.rankings["loso"], "e2b_cal": e2b}
        k1 = {m: float(np.nanmean(A.seed_avg_db(sub, m, 1)[sub.mask])) for m in ("loso", "e2b_cal")}
        extra["loso_vs_e2b"] = {"windows": int(len(common)), "loso_k1_db": k1["loso"], "e2b_cal_k1_db": k1["e2b_cal"],
                                "diff_db": k1["loso"] - k1["e2b_cal"]}
    gdata = None
    ref, why = _e1_reference(cfg.e2(), u, hz, site)
    if ref is not None and A.FT_MAX(cfg.n_grid) in rankings:
        common = np.intersect1d(pos, ref["window_pos"])
        rows = np.searchsorted(pos, common)
        order = _align({"window_pos": ref["window_pos"]}, common)
        gdata = A2.subset(main, rows)
        gdata.rankings[A2.E1REF] = [M.rank_from_scores(ref["scores"][s][order]) for s in range(ref["scores"].shape[0])]
        extra["e1_reference"] = {"e1_site": ref["e1_site"], "matched_windows": int(len(common)),
                                 "n_link_frames": int(gdata.mask.sum()),
                                 "models": {m: model_rows(gdata, m) for m in (A2.E1REF, "loso", A.FT_MAX(cfg.n_grid))}}
    else:
        extra["e1_reference_missing"] = why
    return main, gdata, extra


def analyse(cfg: E4Config, u: Universe, hzs: dict[float, Horizon]) -> dict[str, Any]:
    results: dict[str, Any] = {"spec": "docs/v2/experiments/E4_site_adaptation.md", "n_grid": list(cfg.n_grid),
                               "recipe": {"ft_lr": FT_LR, "ft_steps": cfg.ft_steps, "scratch_lr": SCRATCH_LR,
                                          "scratch_steps": cfg.scratch_steps, "batch": BATCH, "weight_decay": WEIGHT_DECAY},
                               "flags": {s: w for s, w in E2B_FLAGS.items() if s in cfg.sites}, "sites": {}, "sanity": []}
    for site in cfg.sites:
        data: dict[float, HorizonData] = {}
        gdata: dict[float, HorizonData] = {}
        horizons: dict[str, Any] = {}
        cost = {str(n): adaptation_cost(u.pooled, adaptation_passes(u.pooled, u.site_of_frame, site, n)) for n in cfg.n_grid}
        for h in cfg.horizons:
            hz = hzs.get(h) or build_horizon(u, h)
            d, g, extra = assemble(cfg, u, hz, site)
            if d is None:
                continue
            pos = extra.pop("_pos")
            data[h] = d
            if g is not None:
                gdata[h] = g
            horizons[horizon_tag(h)] = A.horizon_summary(d, site, extra)
            if "hold" in d.rankings:
                results["sanity"].append(sanity_row(u, hz, site, d, pos))
        if not data:
            continue
        results["sites"][site] = {"adaptation_cost": cost, "horizons": horizons,
                                  "contrasts": A.run_contrasts(site, data, gdata, cfg.n_grid)}
    results["summary"] = A.summary(results["sites"], cfg.n_grid, len(cfg.sites))
    return results


def write_results(cfg: E4Config, results: dict[str, Any], md_path: Path | None) -> None:
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "e4_results.json").write_text(json.dumps(results, indent=1, default=float))
    if md_path is not None:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(A.to_markdown(results), encoding="utf-8")


def run_all(cfg: E4Config, md_path: Path | None = None, analyse_only: bool = False) -> dict[str, Any]:
    u = build_universe(cfg.e2())
    hzs = {h: (build_horizon(u, h) if analyse_only else run_horizon(cfg, u, h)) for h in cfg.horizons}
    results = analyse(cfg, u, hzs)
    write_results(cfg, results, md_path)
    return results
