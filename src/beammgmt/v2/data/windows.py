"""Horizon-in-seconds (input window, target) samples and the v2 split protocols.

Sample definition, for a frame i of pass P (the "current" frame, time t_i):

* input window = the frames of P with t_i - window_s <= t_j <= t_i (so up to 1 s of past, current frame
  included; at most `max_frames` if given). Windows never cross a pass boundary. `min_frames` drops
  samples whose window is shorter (a pass start); the default 1 keeps every frame.
* target = the frame j of P (j > i) whose time is nearest to t_i + horizon_s, accepted only if
  |t_j - (t_i + horizon_s)| <= tol_frac * period_s (half a sampling period, period_s = the scenario's
  measured median dt). Otherwise the sample is dropped. Ties go to the earlier frame.
* Duplicate time stamps (dt == 0 occurs in S31-S34) are legal: they only make the nearest-frame choice
  ambiguous between equal times, resolved by the earlier index.

Drop accounting per horizon (`WindowSet.stats`): candidates (windows satisfying min_frames), kept,
dropped, and dropped split into "past pass end" (t_i + h beyond the last frame by more than the
tolerance) versus "gap" (inside the pass but no frame within tolerance, i.e. a timing gap).

Splits: `pass_kfold` reuses v1's `kfold_indices` on the pass ids, so with the same seed the passes land in
the same folds as v1 whenever the set of passes holding at least one sample is the same (true for a
10 Hz scenario at 0.1 s with min_frames == seq_len). `leave_one_site_out` holds out every sample of one site.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from beammgmt.data.splitting import kfold_indices

from .table import FrameTable, pass_bounds


@dataclass
class WindowSet:
    table: FrameTable
    horizon_s: float
    window_s: float
    t_idx: npt.NDArray[Any]  # (n,) current frame (row in table)
    win_start: npt.NDArray[Any]  # (n,) first frame of the input window; window = table rows win_start..t_idx
    target_idx: npt.NDArray[Any]  # (n,) target frame (row in table)
    stats: dict[str, Any]

    def __len__(self) -> int:
        return len(self.t_idx)

    @property
    def pass_ids(self) -> npt.NDArray[Any]:
        return np.asarray(self.table.pass_uid[self.t_idx])

    @property
    def sites(self) -> npt.NDArray[Any]:
        return np.asarray(self.table.site[self.t_idx])

    @property
    def scenarios(self) -> npt.NDArray[Any]:
        return np.asarray(self.table.scenario[self.t_idx])

    def window_frames(self, k: int) -> npt.NDArray[Any]:
        return np.arange(self.win_start[k], self.t_idx[k] + 1)


def build_windows(
    table: FrameTable,
    horizon_s: float,
    window_s: float = 1.0,
    min_frames: int = 1,
    max_frames: int | None = None,
    tol_frac: float = 0.5,
) -> WindowSet:
    if horizon_s <= 0:
        raise ValueError("horizon_s must be positive")
    t_all, period = table.t_s, table.period_s
    bounds = pass_bounds(table.pass_uid)
    t_idx: list[npt.NDArray[Any]] = []
    w_start: list[npt.NDArray[Any]] = []
    tgt: list[npt.NDArray[Any]] = []
    cand = past_end = gap = 0
    for a, b in zip(bounds[:-1], bounds[1:]):
        t = t_all[a:b]
        if np.any(np.diff(t) < 0):
            raise ValueError(f"time goes backwards inside pass {table.pass_uid[a]}")
        n = b - a
        i = np.arange(n)
        ws = np.searchsorted(t, t - window_s - 1e-9, side="left")
        if max_frames is not None:
            ws = np.maximum(ws, i - max_frames + 1)
        eligible = (i - ws + 1) >= min_frames
        want = t + horizon_s
        hi = np.searchsorted(t, want, side="left")  # first frame with t >= want
        lo = np.clip(hi - 1, 0, n - 1)
        hi = np.clip(hi, 0, n - 1)
        pick = np.where(np.abs(t[lo] - want) <= np.abs(t[hi] - want), lo, hi)  # tie -> earlier
        tol = tol_frac * period[a:b] + 1e-9
        near = np.abs(t[pick] - want) <= tol
        ok = near & (pick > i)
        cand += int(eligible.sum())
        lost = eligible & ~ok
        beyond = want > t[-1] + tol
        past_end += int((lost & beyond).sum())
        gap += int((lost & ~beyond).sum())
        keep = eligible & ok
        t_idx.append(a + i[keep])
        w_start.append(a + ws[keep])
        tgt.append(a + pick[keep])
    t_arr, ws_arr, tgt_arr = (np.concatenate(x) if x else np.zeros(0, int) for x in (t_idx, w_start, tgt))
    stats = {
        "horizon_s": horizon_s,
        "candidates": cand,
        "kept": int(len(t_arr)),
        "dropped": cand - int(len(t_arr)),
        "dropped_past_pass_end": past_end,
        "dropped_gap": gap,
        "drop_frac": (cand - len(t_arr)) / cand if cand else 0.0,
    }
    return WindowSet(table, horizon_s, window_s, t_arr.astype(np.int64), ws_arr.astype(np.int64), tgt_arr.astype(np.int64), stats)


class _Groups:
    """Shim giving v1's kfold_indices the `group_ids` it looks for."""

    def __init__(self, group_ids: npt.NDArray[Any]) -> None:
        self.group_ids = np.asarray(group_ids, dtype=np.int64)


def pass_kfold(ws: WindowSet, n_folds: int = 5, seed: int = 0, mask: npt.NDArray[Any] | None = None
) -> list[tuple[npt.NDArray[Any], npt.NDArray[Any]]]:
    """Pass-grouped K-fold over samples: list of (train_idx, val_idx) into the WindowSet.

    `mask` restricts to a subset (e.g. one site's samples, Protocol A per site); indices stay global.
    Delegates to v1 `kfold_indices` (np.unique of the pass ids, shuffled with default_rng(seed), array_split),
    so folds equal v1's for the same pass set. v1 groups are `seq_index`, ours `pass_uid`: the shuffle acts on the
    sorted unique ids, and uid order == seq order within a scenario, so within one scenario the folds match.
    """
    sel = np.arange(len(ws)) if mask is None else np.flatnonzero(mask)
    folds = kfold_indices(_Groups(ws.pass_ids[sel]), n_folds, seed)  # type: ignore[arg-type]  # v1 duck-types group_ids
    return [(sel[tr], sel[va]) for tr, va in folds]


def leave_one_site_out(ws: WindowSet) -> dict[str, tuple[npt.NDArray[Any], npt.NDArray[Any]]]:
    """site -> (train_idx, test_idx): train on every other site, test on the held-out site."""
    sites = ws.sites
    return {s: (np.flatnonzero(sites != s), np.flatnonzero(sites == s)) for s in np.unique(sites)}
