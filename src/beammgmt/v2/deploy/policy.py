"""Confidence-adaptive sweep policy with a safe fallback to the full sweep.

Pure functions, no I/O. Given the 64 model scores of a frame and the validity of the inputs they were computed
from, ``decide`` returns the beams to sweep:

* the smallest K whose cumulative softmax mass reaches ``mass`` (clipped to ``[k_min, k_max]``), the K beams
  being the K best-scored beams; or
* the FULL sweep (all ``num_beams`` beams, still ordered by score when the scores are usable) whenever

  - the inputs are invalid or stale (``validate_inputs`` returned a reason, or the caller passes one),
  - the scores are not finite or have the wrong shape,
  - the top-1 probability is below ``min_conf`` (the model does not know), or
  - the drift monitor asked for a fallback (``force_reason``).

Guarantee (tested): an invalid input or a forced reason NEVER yields a partial sweep, whatever the scores are.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

Arr = npt.NDArray[Any]

NUM_BEAMS = 64


@dataclass(frozen=True)
class PolicyConfig:
    num_beams: int = NUM_BEAMS
    mass: float = 0.9  # cumulative softmax mass the swept set must cover
    k_min: int = 1
    k_max: int = 16
    min_conf: float = 0.15  # top-1 probability below this -> full sweep
    temperature: float = 1.0
    max_gps_age_s: float = 0.5  # newest valid fix older than this is stale
    requires_gps: bool = True  # False for a beam-history-only model

    def __post_init__(self) -> None:
        if not (0.0 < self.mass <= 1.0):
            raise ValueError("mass must be in (0, 1]")
        if not (1 <= self.k_min <= self.k_max <= self.num_beams):
            raise ValueError("need 1 <= k_min <= k_max <= num_beams")
        if not (0.0 <= self.min_conf <= 1.0):
            raise ValueError("min_conf must be in [0, 1]")
        if self.temperature <= 0.0:
            raise ValueError("temperature must be > 0")


@dataclass(frozen=True)
class Decision:
    beams: Arr  # (K,) int64 beam ids to sweep, best-scored first
    k: int
    confidence: float  # top-1 softmax probability (NaN if scores unusable)
    fallback: bool
    reason: str  # "" when adaptive; otherwise why the full sweep was chosen


def softmax(scores: Arr, temperature: float = 1.0) -> Arr:
    """Numerically stable softmax over the last axis."""
    z = np.asarray(scores, dtype=np.float64) / temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return np.asarray(e / e.sum(axis=-1, keepdims=True))


def adaptive_k(probs: Arr, mass: float, k_min: int, k_max: int) -> int:
    """Smallest K with cumulative mass of the K largest probabilities >= ``mass``, clipped to [k_min, k_max]."""
    p = np.sort(np.asarray(probs, dtype=np.float64))[::-1]
    csum = np.cumsum(p)
    k = int(np.searchsorted(csum, mass - 1e-12) + 1)
    return int(min(max(k, k_min), k_max))


def validate_inputs(
    beam_hist: Sequence[Any] | Arr | None,
    positions: Sequence[Any] | Arr | None,
    gps_valid: Sequence[Any] | Arr | None,
    gps_age_s: float | None,
    cfg: PolicyConfig,
    seq_len: int | None = None,
) -> str:
    """Return "" if the inputs are usable, else a short machine-readable reason (any reason => full sweep).

    Checks: non-empty beam history, ids integral in [0, num_beams), at most ``seq_len + 1`` frames; and, when the
    model needs GPS, matching finite positions, at least one valid fix, and a fix no older than ``max_gps_age_s``."""
    if beam_hist is None or len(beam_hist) == 0:
        return "no_history"
    if seq_len is not None and len(beam_hist) > seq_len + 1:
        return "history_too_long"
    for b in beam_hist:
        if isinstance(b, bool) or not isinstance(b, int | np.integer):
            return "bad_beam"
        if b < 0 or b >= cfg.num_beams:
            return "bad_beam"
    if not cfg.requires_gps:
        return ""
    if positions is None or gps_valid is None or len(positions) != len(beam_hist) or len(gps_valid) != len(beam_hist):
        return "gps_shape"
    for pos, v in zip(positions, gps_valid, strict=True):
        if not bool(v):
            continue  # the position of a frame flagged "no fix" is never read
        try:
            ok = len(pos) == 2 and all(math.isfinite(float(c)) for c in pos)
        except (TypeError, ValueError):
            return "bad_gps"
        if not ok:
            return "bad_gps"
    if not any(bool(v) for v in gps_valid):
        return "no_gps_fix"
    if not bool(gps_valid[-1]):
        return "gps_stale"
    if gps_age_s is None or not math.isfinite(gps_age_s) or gps_age_s < 0 or gps_age_s > cfg.max_gps_age_s:
        return "gps_stale"
    return ""


def full_sweep(scores: Arr | None, cfg: PolicyConfig, reason: str, confidence: float = float("nan")) -> Decision:
    """All beams, ordered by score when the scores are finite and well shaped (otherwise by index)."""
    ids: Arr = np.arange(cfg.num_beams, dtype=np.int64)
    if scores is not None:
        s = np.asarray(scores, dtype=np.float64)
        if s.shape == (cfg.num_beams,) and np.isfinite(s).all():
            ids = np.argsort(-s, kind="stable").astype(np.int64)
    return Decision(ids, cfg.num_beams, confidence, True, reason)


def decide(scores: Arr | None, cfg: PolicyConfig, invalid_reason: str = "", force_reason: str = "") -> Decision:
    """The sweep set for one frame. ``invalid_reason`` / ``force_reason`` non-empty => full sweep, always."""
    if invalid_reason:
        return full_sweep(None, cfg, invalid_reason)
    if force_reason:
        conf = float("nan")
        if scores is not None:
            s0 = np.asarray(scores, dtype=np.float64)
            if s0.shape == (cfg.num_beams,) and np.isfinite(s0).all():
                conf = float(softmax(s0, cfg.temperature).max())
        return full_sweep(scores, cfg, force_reason, conf)
    if scores is None:
        return full_sweep(None, cfg, "no_scores")
    s = np.asarray(scores, dtype=np.float64)
    if s.shape != (cfg.num_beams,) or not np.isfinite(s).all():
        return full_sweep(None, cfg, "bad_scores")
    p = softmax(s, cfg.temperature)
    conf = float(p.max())
    if conf < cfg.min_conf:
        return full_sweep(s, cfg, "low_confidence", conf)
    k = adaptive_k(p, cfg.mass, cfg.k_min, cfg.k_max)
    order = np.argsort(-s, kind="stable")[:k].astype(np.int64)
    return Decision(order, k, conf, False, "")
