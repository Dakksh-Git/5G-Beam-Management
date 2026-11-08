"""E2 fold plan: one fold per held-out site, trained on every other site, scored without the calibration pass."""

from __future__ import annotations

import numpy as np

from beammgmt.v2.data.windows import WindowSet

from . import _compat
from ._compat import Arr
from .folds import Fold
from .sites import INNER_SEED_BASE, SELECT_FRAC

CalPass = int | tuple[int, ...]


def _cal(c: CalPass) -> Arr:
    """Calibration pass uid(s) of a site as an array (E2: one pass; E2b: one per scenario)."""
    return np.atleast_1d(np.asarray(c, dtype=np.int64))


def make_loso_folds(
    ws: WindowSet, site_of_window: Arr, held_out: list[str], cal_pass: dict[str, CalPass],
    select_frac: float = SELECT_FRAC,
) -> list[Fold]:
    """Fold i holds out ``held_out[i]``.

    * train: all windows of the other sites; fit/select: the inner pass split (``select_frac`` of the passes)
      applied separately within each training site (stratified by site), seed 1000 + i + site rank;
    * test: windows of the held-out site, minus the windows of its calibration pass (``cal_pass[site]``: the
      first pass in time, or of each of its scenarios in E2b), which no predictor is scored on.
    """
    pid = ws.pass_ids
    sites = list(dict.fromkeys(site_of_window.tolist()))
    folds: list[Fold] = []
    for i, s in enumerate(held_out):
        train = np.flatnonzero(site_of_window != s)
        fit_parts, sel_parts = [], []
        for j, o in enumerate(x for x in sites if x != s):
            idx = np.flatnonzero(site_of_window == o)
            fit, sel = _compat.inner_pass_split(idx, pid, select_frac, INNER_SEED_BASE + 10 * i + j)
            fit_parts.append(np.asarray(fit))
            sel_parts.append(np.asarray(sel))
        test = np.flatnonzero((site_of_window == s) & ~np.isin(pid, _cal(cal_pass[s])))
        folds.append(Fold(i, train, test, np.sort(np.concatenate(fit_parts)), np.sort(np.concatenate(sel_parts))))
    return folds


def check_loso(
    ws: WindowSet, site_of_window: Arr, folds: list[Fold], held_out: list[str], cal_pass: dict[str, CalPass],
) -> None:
    """Raise if a held-out-site frame reaches training or budget selection, or the calibration pass is scored."""
    pid = ws.pass_ids
    for fd, s in zip(folds, held_out, strict=True):
        for name, idx in (("train", fd.train), ("fit", fd.fit), ("select", fd.select)):
            if (site_of_window[idx] == s).any():
                raise AssertionError(f"held-out site {s}: its windows are in {name}")
            if set(_cal(cal_pass[s]).tolist()) & set(pid[idx].tolist()):
                raise AssertionError(f"held-out site {s}: calibration pass is in {name}")
            # the target frame of a training window must not be a held-out frame either
            if (ws.table.pass_uid[ws.target_idx[idx]] != pid[idx]).any():
                raise AssertionError("a window target leaves its pass")
        if not (site_of_window[fd.test] == s).all():
            raise AssertionError(f"held-out site {s}: test holds another site")
        if np.isin(pid[fd.test], _cal(cal_pass[s])).any():
            raise AssertionError(f"held-out site {s}: the calibration pass is scored")
        if set(pid[fd.fit].tolist()) & set(pid[fd.select].tolist()):
            raise AssertionError(f"held-out site {s}: fit and select share a pass")
        if not set(fd.select.tolist()) <= set(fd.train.tolist()) or not set(fd.fit.tolist()) <= set(fd.train.tolist()):
            raise AssertionError(f"held-out site {s}: inner split leaves the training set")
