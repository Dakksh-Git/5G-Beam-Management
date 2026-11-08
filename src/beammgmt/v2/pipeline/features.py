"""Per-sample model inputs and targets from a ``WindowSet`` (keeps v1 semantics).

* beam history: the beam index (argmax) of each of the last ``seq_len`` frames of the window, oldest first,
  the current frame last. A pass start has fewer real frames than ``seq_len``; the missing early steps repeat
  the window's first real beam (the nearest thing to "no change"), and ``n_real`` records how many are real.
* GPS history: v1 ``geo_features`` of the causal position of the same frames (fixed-scale geometry, validity
  flag last). Missing early steps point at an all-zero pad row, i.e. position 0, no displacement and
  validity flag 0 ("no fix"), which is the model's existing way to read "unknown" (masking by the data).
* target: the beam of the target frame (``WindowSet.target_idx``).
* ``powers``: the 64 powers of the target frame, for scoring.

Windows are built by ``build_windows(..., window_s=1.0, max_frames=seq_len, min_frames=1)``: causal history
within 1 s, capped at ``seq_len`` frames, every frame kept as a sample. v1 only had full 8-frame windows, so
v2 adds the first <= 7 frames of each pass (reported via ``padded_frac``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from beammgmt.v2.data.windows import WindowSet

from . import _compat
from ._compat import Arr
from .sites import SEQ_LEN, WINDOW_S


@dataclass
class WindowInputs:
    beam_hist: Arr  # (N, L) int64
    steps: Arr  # (N, L) int64, row into gps_side (the last row is the all-zero pad row)
    gps_side: Arr  # (F + 1, D) float32
    target: Arr  # (N,) int64
    powers: Arr  # (N, 64) float32, power vector of the target frame
    n_real: Arr  # (N,) int64, number of real (non-pad) history steps
    seq_len: int

    def __len__(self) -> int:
        return int(len(self.target))

    @property
    def gps_dim(self) -> int:
        return int(self.gps_side.shape[1])

    @property
    def padded_frac(self) -> float:
        return float(np.mean(self.n_real < self.seq_len)) if len(self) else 0.0


def make_windows(table: Any, horizon_s: float, seq_len: int = SEQ_LEN, window_s: float = WINDOW_S) -> WindowSet:
    ws: WindowSet = _compat.build_windows(table, horizon_s, window_s=window_s, min_frames=1, max_frames=seq_len)
    return ws


def build_inputs(ws: WindowSet, seq_len: int = SEQ_LEN) -> WindowInputs:
    tab = ws.table
    n_frames = len(tab)
    geo = _compat.geo_features(tab.pos_causal, tab.gps_valid, tab.pass_uid).astype(np.float32)
    gps_side = np.concatenate([geo, np.zeros((1, geo.shape[1]), np.float32)], axis=0)

    offsets = np.arange(seq_len, dtype=np.int64) - (seq_len - 1)  # -(L-1) .. 0
    frames = ws.t_idx[:, None] + offsets[None, :]  # (N, L)
    real = frames >= ws.win_start[:, None]
    beam_hist = tab.beam[np.where(real, frames, ws.win_start[:, None])].astype(np.int64)
    steps = np.where(real, frames, n_frames).astype(np.int64)
    return WindowInputs(
        beam_hist=beam_hist, steps=steps, gps_side=gps_side,
        target=tab.beam[ws.target_idx].astype(np.int64),
        powers=tab.powers[ws.target_idx], n_real=real.sum(axis=1).astype(np.int64), seq_len=seq_len,
    )


def to_window_table(inp: WindowInputs, modalities: tuple[str, ...], device: str) -> Any:
    """The engine's ``WindowTable`` for a model with these input modalities.

    A "gps"-only model still receives a dict (the model ignores the unused beam key); a "beam"-only model
    gets the bare history tensor, as in v1."""
    hist = torch.from_numpy(inp.beam_hist).to(device)
    tgt = torch.from_numpy(inp.target).to(device)
    if "gps" not in modalities:
        return _compat.WindowTable(hist, tgt)
    steps = torch.from_numpy(inp.steps).to(device)
    return _compat.WindowTable(hist, tgt, steps, {"gps": torch.from_numpy(inp.gps_side).to(device)})
