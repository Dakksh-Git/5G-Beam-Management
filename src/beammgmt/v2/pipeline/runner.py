"""Orchestration of E1: per (site, horizon) windows and folds, learned cells, baselines, score files, analysis.

Layout under ``out_dir`` (default outputs/v2/e1)::

    <site>/scores_<model>_h<horizon>.npz    learned: tf_gps, tf_beam, tf_beam_gps; baselines: gps_knn, gbm
    logs/                                   run logs
    e1_results.json                         metrics, contrasts (Holm per site), MDE

A score file holds, for the test windows of the folds that were run: ``scores`` (S, n, 64) (logits for learned
models, probabilities / votes for baselines; S = seeds, 1 for baselines), and per-window ids ``window_pos``
(index into the (site, horizon) WindowSet), ``fold``, ``t_idx`` / ``target_idx`` (rows of the site FrameTable),
``frame_row`` (CSV index of the current frame), ``pass_uid``, ``scenario``, ``seed`` (S,). Every test frame
appears exactly once per seed. A finished unit (file present with the requested folds/seeds) is skipped.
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
from beammgmt.v2.data.windows import WindowSet

from ._compat import Arr
from .analysis import HORIZONS, LEARNED, HorizonData, horizon_summary, link_valid_mask, run_contrasts, to_markdown
from .baselines import deterministic_rankings, run_trained_baselines
from .features import WindowInputs, build_inputs, make_windows
from .fit import run_learned
from .folds import Fold, check_no_leakage, make_folds
from .sites import N_FOLDS, N_SEEDS, SITES, horizon_tag, load_site_table, site_dirname

log = logging.getLogger("e1")
TRAINED_BASELINES = ("gps_knn", "gbm")


@dataclass
class RunConfig:
    out_dir: Path
    sites: tuple[str, ...] = tuple(SITES)
    horizons: tuple[float, ...] = HORIZONS
    models: tuple[str, ...] = LEARNED
    device: str = "cpu"
    n_folds: int = N_FOLDS
    n_seeds: int = N_SEEDS
    budget_override: tuple[int, ...] | None = None
    baselines: bool = True
    tables: dict[str, FrameTable] = field(default_factory=dict)  # preloaded tables (tests)


def score_path(cfg: RunConfig, site: str, model: str, h: float) -> Path:
    return cfg.out_dir / site_dirname(site) / f"scores_{model}_h{horizon_tag(h)}.npz"


def save_scores(path: Path, scores: Arr, pos: Arr, fold: Arr, seeds: Arr, ws: WindowSet, **extra: Any) -> None:
    tab = ws.table
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp, scores=scores.astype(np.float32), window_pos=pos, fold=fold, seed=seeds,
        t_idx=ws.t_idx[pos], target_idx=ws.target_idx[pos], frame_row=tab.row[ws.t_idx[pos]],
        pass_uid=ws.pass_ids[pos], scenario=ws.scenarios[pos], horizon=np.float64(ws.horizon_s), **extra,
    )
    tmp.replace(path)


def is_done(path: Path, n_folds: int, n_seeds: int) -> bool:
    if not path.exists():
        return False
    try:
        z = np.load(path)
        return len(np.unique(z["fold"])) == n_folds and len(z["seed"]) == n_seeds
    except Exception:  # truncated / unreadable file: redo
        return False


def _timings_path(cfg: RunConfig) -> Path:
    return cfg.out_dir / "timings.jsonl"


def run_horizon(cfg: RunConfig, site: str, h: float, table: FrameTable) -> dict[str, Any]:
    """Compute every missing unit of one (site, horizon). Returns window/fold facts for the logs."""
    ws = make_windows(table, h)
    inp = build_inputs(ws)
    folds = make_folds(ws)[: cfg.n_folds]
    check_no_leakage(ws, folds)
    info = {"site": site, "horizon": h, "windows": len(ws), "padded_frac": inp.padded_frac, **ws.stats,
            "test_per_fold": [len(f.test) for f in folds]}
    log.info("%s h=%s: %d windows (%.1f%% padded), %d passes, folds test sizes %s", site, h, len(ws),
             100 * inp.padded_frac, len(np.unique(ws.pass_ids)), info["test_per_fold"])
    pos = np.concatenate([f.test for f in folds])
    fold_id = np.concatenate([np.full(len(f.test), f.fold) for f in folds])

    if cfg.baselines and any(not is_done(score_path(cfg, site, b, h), cfg.n_folds, 1) for b in TRAINED_BASELINES):
        t0 = time.perf_counter()
        for name, sc in run_trained_baselines(ws, inp, folds).items():
            save_scores(score_path(cfg, site, name, h), sc[None], pos, fold_id, np.zeros(1, np.int64), ws)
        log.info("%s h=%s baselines done (%.0fs)", site, h, time.perf_counter() - t0)

    grid = cfg.budget_override or SITES[site].budgets
    for model in cfg.models:
        path = score_path(cfg, site, model, h)
        if is_done(path, cfg.n_folds, cfg.n_seeds):
            log.info("%s h=%s %s: done, skipped", site, h, model)
            continue
        t0 = time.perf_counter()
        res = run_learned(model, inp, folds, tuple(grid), cfg.n_seeds, cfg.device)
        save_scores(path, res.scores, res.window_pos, res.fold, res.seeds, ws, budgets=res.budgets,
                    budget_grid=res.budget_grid, select_loss=res.select_loss)
        wall = time.perf_counter() - t0
        rec = {"site": site, "horizon": h, "model": model, "seconds": wall, "stage_seconds": res.seconds,
               "budgets": res.budgets.tolist(), "n_train": [len(f.train) for f in folds]}
        with _timings_path(cfg).open("a") as f:
            f.write(json.dumps(rec) + "\n")
        log.info("%s h=%s %s done in %.0fs, budgets %s", site, h, model, wall, res.budgets.tolist())
    return info


def assemble(cfg: RunConfig, site: str, h: float, table: FrameTable) -> HorizonData | None:
    """Load the saved scores of a (site, horizon) and align them on the windows every available model scored."""
    ws = make_windows(table, h)
    inp = build_inputs(ws)
    files: dict[str, dict[str, Arr]] = {}
    for m in (*LEARNED, *TRAINED_BASELINES):
        p = score_path(cfg, site, m, h)
        if p.exists():
            z = np.load(p)
            files[m] = {k: z[k] for k in ("scores", "window_pos", "seed")}
    if not files:
        return None
    common = None
    for f in files.values():
        common = f["window_pos"] if common is None else np.intersect1d(common, f["window_pos"])
    assert common is not None
    pos = np.sort(common)
    rankings: dict[str, list[Arr]] = {}
    from beammgmt.v2.eval.metrics import rank_from_scores

    for m, f in files.items():
        wp = f["window_pos"]
        sorter = np.argsort(wp)
        order = sorter[np.searchsorted(wp, pos, sorter=sorter)]
        rankings[m] = [rank_from_scores(f["scores"][s][order]) for s in range(f["scores"].shape[0])]
    for m, r in deterministic_rankings(inp, pos).items():
        rankings[m] = [r]
    powers = inp.powers[pos]
    mask = link_valid_mask(ws.table.link[ws.target_idx[pos]], powers)
    return HorizonData(h, powers, ws.pass_ids[pos], mask, rankings, ws.stats, len(ws), inp.padded_frac)


def analyse(cfg: RunConfig, tables: dict[str, FrameTable]) -> dict[str, Any]:
    results: dict[str, Any] = {"spec": "docs/v2/experiments/E1_protocolA_benchmark.md", "sites": {}}
    for site in cfg.sites:
        data: dict[float, HorizonData] = {}
        for h in cfg.horizons:
            d = assemble(cfg, site, h, tables[site])
            if d is not None:
                data[h] = d
        if not data:
            continue
        results["sites"][site] = {
            "horizons": {horizon_tag(h): horizon_summary(d, site) for h, d in data.items()},
            "contrasts": run_contrasts(site, data),
        }
    return results


def write_results(cfg: RunConfig, results: dict[str, Any], md_path: Path | None) -> None:
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "e1_results.json").write_text(json.dumps(results, indent=1, default=float))
    if md_path is not None:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(to_markdown(results), encoding="utf-8")


def run_all(cfg: RunConfig, md_path: Path | None = None) -> dict[str, Any]:
    tables = dict(cfg.tables)
    for site in cfg.sites:
        if site not in tables:
            tables[site] = load_site_table(site)
        for h in cfg.horizons:
            run_horizon(cfg, site, h, tables[site])
    results = analyse(cfg, tables)
    write_results(cfg, results, md_path)
    return results


__all__ = ["RunConfig", "run_all", "run_horizon", "assemble", "analyse", "score_path", "is_done", "Fold",
           "WindowInputs"]
