"""Train one (site, horizon, learned model) cell: budget selection, refit, predict every test frame.

Recipe (v2, `scripts/crossval.py --recipe v2 --budget-grid`), batched:

1. Budget selection. For every outer fold f and every budget b of the site's grid one replica (seed 0) is
   trained for exactly b cosine epochs on the fold's *fit* passes and scored on its *select* passes (the inner
   pass split of the training fold); all (fold x budget) replicas run in ONE ``BatchedTrainer``. Per fold the
   budget with the lowest FINAL selection loss wins (``select_budgets``). Test passes are never read.
2. Refit. For every fold and seed, one replica trained on ALL training passes of the fold for its fold's
   chosen budget; the 5 folds x 3 seeds = 15 replicas run in ONE ``BatchedTrainer``.
3. Predict. The final-epoch logits (all 64 scores) of every replica on its fold's test windows.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from beammgmt.v2.eval.metrics import sanitize_powers
from beammgmt.v2.models.zoo import A3_WEIGHT_DECAY, ARMS, EDB_CE_WEIGHT, MODEL_MODALITIES, build_model

from . import _compat
from ._compat import Arr
from .features import WindowInputs, to_window_table
from .folds import Fold

log = logging.getLogger("e1")
NUM_BEAMS = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH = 128
GRAD_CLIP = 1.0


@dataclass
class CellResult:
    scores: Arr  # (S, n_test, 64) float32 logits; row j is window `window_pos[j]`, same for every seed
    window_pos: Arr  # (n_test,) index into the WindowSet
    fold: Arr  # (n_test,)
    seeds: Arr  # (S,)
    budgets: Arr  # (F,) chosen epoch budget per fold
    budget_grid: Arr  # (B,)
    select_loss: Arr  # (F, B) final selection loss per fold and budget (nan if no selection ran)
    seconds: dict[str, float]


def _cuda_sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def arm_weight_decay(arm: str | None) -> float:
    return A3_WEIGHT_DECAY if arm is not None and ARMS[arm].regularise else WEIGHT_DECAY


def dB_loss_table(powers: Arr) -> Arr:
    """(N, 64) float32: dB loss of serving each beam in the frame, ``10 log10(max_j p_j / p_i)`` after the metrics
    floor rule (unmeasured beams are floored at the frame's weakest measured power; 0 for the best beam).
    Frames with no measured beam have no defined loss and get 0 (the CE term still trains on them)."""
    p = sanitize_powers(powers)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = 10.0 * np.log10(np.nanmax(np.where(np.isnan(p), -np.inf, p), axis=1, keepdims=True) / p)
    return np.nan_to_num(np.where(np.isfinite(out), out, 0.0), nan=0.0).astype(np.float32)


def select_epoch_budgets(
    name: str, table: Any, inp: WindowInputs, folds: list[Fold], grid: tuple[int, ...], device: str,
    arm: str | None = None, loss_table: Any = None,
) -> tuple[Arr, Arr]:
    """Stage 1. Returns (chosen budget per fold, (F, B) selection losses)."""
    if len(grid) == 1:
        return np.full(len(folds), grid[0], dtype=np.int64), np.full((len(folds), 1), np.nan)
    models, fit_sets, sel_sets, epochs, groups = [], [], [], [], []
    for fd in folds:
        for b in grid:
            models.append(build_model(name, NUM_BEAMS, inp.seq_len, inp.gps_dim, seed=0, arm=arm))
            fit_sets.append(fd.fit)
            sel_sets.append(fd.select)
            epochs.append(b)
            groups.append(fd.fold)
    eng = _compat.BatchedTrainer(models, lr=LR, weight_decay=arm_weight_decay(arm), grad_clip=GRAD_CLIP, device=device)
    res = eng.fit(table, fit_sets, epochs=epochs, batch_size=BATCH, seeds=[0] * len(models), select_sets=sel_sets,
                  **extra_fit(loss_table))
    chosen = _compat.select_budgets(res, groups, epochs)
    budgets = np.array([chosen[fd.fold][0] for fd in folds], dtype=np.int64)
    losses = np.array([[chosen[fd.fold][1][b] for b in grid] for fd in folds], dtype=np.float64)
    del eng, models
    return budgets, losses


def extra_fit(loss_table: Any) -> dict[str, Any]:
    return {} if loss_table is None else {"loss_table": loss_table, "ce_weight": EDB_CE_WEIGHT}


def run_learned(
    name: str, inp: WindowInputs, folds: list[Fold], grid: tuple[int, ...], n_seeds: int, device: str,
    arm: str | None = None,
) -> CellResult:
    if [fd.fold for fd in folds] != list(range(len(folds))):
        raise ValueError("folds must be the leading folds 0..n-1")
    mods = MODEL_MODALITIES[name]
    table = to_window_table(inp, mods, device)
    secs: dict[str, float] = {}
    loss_table = None
    if arm is not None and ARMS[arm].expected_db_loss:
        loss_table = torch.from_numpy(dB_loss_table(inp.powers)).to(device)

    t0 = time.perf_counter()
    budgets, losses = select_epoch_budgets(name, table, inp, folds, grid, device, arm, loss_table)
    _cuda_sync(device)
    secs["select"] = time.perf_counter() - t0
    log.info("%s budgets per fold %s (%.0fs)", name, budgets.tolist(), secs["select"])

    t0 = time.perf_counter()
    eng, rep = refit(name, table, inp, folds, budgets, n_seeds, device, arm, loss_table)
    secs["refit"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    test_sets = [folds[f].test for f in range(len(folds))]
    pos, fold_id, scores = predict_sets(eng, table, test_sets, rep, n_seeds)
    secs["predict"] = time.perf_counter() - t0
    del eng, table
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return CellResult(scores, pos, fold_id, np.arange(n_seeds), budgets, np.array(grid), losses, secs)


def refit(
    name: str, table: Any, inp: WindowInputs, folds: list[Fold], budgets: Arr, n_seeds: int, device: str,
    arm: str | None = None, loss_table: Any = None,
) -> tuple[Any, list[tuple[int, int]]]:
    """Stage 2. One replica per (fold, seed), trained on the fold's training windows for its budget, all in ONE
    ``BatchedTrainer`` (replica order: folds, then seeds). Returns (engine, [(fold, seed)] per replica)."""
    models, sets, epochs, seeds, rep = [], [], [], [], []
    for fd in folds:
        for s in range(n_seeds):
            models.append(build_model(name, NUM_BEAMS, inp.seq_len, inp.gps_dim, seed=s, arm=arm))
            sets.append(fd.train)
            epochs.append(int(budgets[fd.fold]))
            seeds.append(s)
            rep.append((fd.fold, s))
    eng = _compat.BatchedTrainer(models, lr=LR, weight_decay=arm_weight_decay(arm), grad_clip=GRAD_CLIP, device=device)
    fit_res = eng.fit(table, sets, epochs=epochs, batch_size=BATCH, seeds=seeds, **extra_fit(loss_table))
    first, last = float(np.nanmean(fit_res.train_loss[0])), float(np.nanmean(fit_res.train_loss[-1]))
    log.info("%s[%s] refit train loss, first -> last epoch: %.4f -> %.4f", name, arm, first, last)
    _cuda_sync(device)
    return eng, rep


def predict_sets(
    eng: Any, table: Any, test_sets: list[Arr], rep: list[tuple[int, int]], n_seeds: int,
) -> tuple[Arr, Arr, Arr]:
    """Stage 3. Final-epoch logits of replica (f, s) on ``test_sets[f]``. Returns (window positions, fold of each
    position, (S, n, 64) scores), positions concatenated in fold order."""
    _, out = eng.predict(table, [test_sets[f] for f, _ in rep], return_logits=True, which="final")
    pos = np.concatenate(test_sets)
    fold_id = np.concatenate([np.full(len(t), f) for f, t in enumerate(test_sets)])
    scores = np.zeros((n_seeds, len(pos), NUM_BEAMS), dtype=np.float32)
    start = np.concatenate([[0], np.cumsum([len(t) for t in test_sets])]).astype(int)
    for (f, s), (logits, _tgt) in zip(rep, out, strict=True):
        scores[s, start[f] : start[f + 1]] = logits.float().cpu().numpy()
    return pos, fold_id, scores
