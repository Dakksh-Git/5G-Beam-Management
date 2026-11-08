"""Model inputs from a raw observation history (the deployment-side twin of ``pipeline.features``).

``pipeline.features.build_inputs`` builds training windows from a whole table; at run time only the last few
observations exist, so this builds the same two tensors from lists:

* beam (L,) int64: beam of each of the last L frames, oldest first; early missing steps repeat the first real beam.
* gps (L, D) float32: v1 ``geo_features`` of the causal positions; missing early steps are all-zero rows
  (validity flag 0 = "no fix"), exactly the training-time pad.

Up to L + 1 frames are accepted so that the displacement feature of the oldest step is computed from the frame
before it, as in training (where the displacement is a backward difference over the whole table).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from beammgmt.v2.pipeline._compat import Arr, geo_features
from beammgmt.v2.pipeline.sites import SEQ_LEN


def build_model_inputs(
    beam_hist: Sequence[int], positions: Arr | Sequence[Sequence[float]], gps_valid: Sequence[bool] | Arr,
    seq_len: int = SEQ_LEN,
) -> tuple[Arr, Arr]:
    """(beam (L,), gps (L, D)) from <= L + 1 recent frames (oldest first; the last is the current frame)."""
    beams = np.asarray(beam_hist, dtype=np.int64)
    pos = np.nan_to_num(np.asarray(positions, dtype=np.float64).reshape(-1, 2))
    valid = np.asarray(gps_valid, dtype=bool)
    m = len(beams)
    if m == 0 or len(pos) != m or len(valid) != m:
        raise ValueError("beam_hist, positions and gps_valid must be non-empty and the same length")
    geo = geo_features(pos, valid, np.zeros(m, dtype=np.int64))  # (m, D)
    beams, geo = beams[-seq_len:], geo[-seq_len:]
    n = len(beams)
    out_beam = np.full(seq_len, beams[0], dtype=np.int64)
    out_beam[seq_len - n :] = beams
    out_gps = np.zeros((seq_len, geo.shape[1]), dtype=np.float32)
    out_gps[seq_len - n :] = geo
    return out_beam, out_gps


def gps_dim() -> int:
    """Width of the GPS feature vector (queried from ``geo_features`` so it cannot drift from v1)."""
    d: Any = geo_features(np.zeros((1, 2)), np.ones(1, dtype=bool), np.zeros(1, dtype=np.int64))
    return int(d.shape[1])
