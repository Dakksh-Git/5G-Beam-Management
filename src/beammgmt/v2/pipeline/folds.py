"""Fold plan of one (site, horizon): outer pass-grouped folds and the inner pass split of each training fold."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from beammgmt.v2.data.windows import WindowSet

from . import _compat
from ._compat import Arr
from .sites import FOLD_SEED, INNER_SEED_BASE, N_FOLDS, SELECT_FRAC


@dataclass
class Fold:
    fold: int
    train: Arr  # indices into the WindowSet
    test: Arr
    fit: Arr  # train minus select (budget probes train on this)
    select: Arr  # inner pass split, inside train only (budget selection)


def make_folds(
    ws: WindowSet, n_folds: int = N_FOLDS, seed: int = FOLD_SEED, select_frac: float = SELECT_FRAC,
) -> list[Fold]:
    """5 pass-grouped folds (``pass_kfold``, seed 0); the inner split of fold f uses seed 1000 + f (v1 recipe v2)."""
    out: list[Fold] = []
    pass_ids = ws.pass_ids
    for f, (tr, te) in enumerate(_compat.pass_kfold(ws, n_folds, seed)):
        fit, sel = _compat.inner_pass_split(tr, pass_ids, select_frac, INNER_SEED_BASE + f)
        out.append(Fold(f, np.asarray(tr), np.asarray(te), np.asarray(fit), np.asarray(sel)))
    return out


def check_no_leakage(ws: WindowSet, folds: list[Fold]) -> None:
    """Raise if any pass is shared between train and test, between fit and select, or if select leaves train."""
    pid = ws.pass_ids
    all_test: list[Arr] = []
    for fd in folds:
        if set(pid[fd.train].tolist()) & set(pid[fd.test].tolist()):
            raise AssertionError(f"fold {fd.fold}: train and test share a pass")
        if set(pid[fd.fit].tolist()) & set(pid[fd.select].tolist()):
            raise AssertionError(f"fold {fd.fold}: fit and select share a pass")
        if not set(fd.select.tolist()) <= set(fd.train.tolist()) or not set(fd.fit.tolist()) <= set(fd.train.tolist()):
            raise AssertionError(f"fold {fd.fold}: inner split leaves the training fold")
        all_test.append(fd.test)
    cat = np.concatenate(all_test)
    if len(np.unique(cat)) != len(cat):
        raise AssertionError("a window is a test sample of two folds")
