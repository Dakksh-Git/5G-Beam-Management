"""E8 physics-anchored hybrids (docs/v2/experiments/E8_hybrid.md): a learned scorer plus the self-calibrating tracker.

* ``Hybrid(mode="fuse")``: rank beams by ``log p_model(b) - (b - c)^2 / (2 sigma^2)``, with ``c`` the tracker centre;
  sweep the top K (lambda = 1, sigma = 2 beams, fixed a priori).
* ``Hybrid(mode="union")``: the tracker's nearest ceil(K/3) beams, then the model's ranking fills the rest.

The tracker keeps its own state and learns from the hybrid's observed sweep. A model input that fails validation
falls back to a full sweep (as ``Adaptive``); without a usable position the hybrid uses the model alone.
"""

from __future__ import annotations

import math

import numpy as np

from beammgmt.v2.pipeline._compat import Arr

from .inputs import build_model_inputs
from .policy import Decision, PolicyConfig, decide, softmax, validate_inputs
from .replay import Context, _Base
from .runtime import ScoreFn
from .tracking import Tracker, nearest_beams

__all__ = ["Hybrid", "SIGMA_BEAMS", "fused_ranking", "union_ranking"]

SIGMA_BEAMS = 2.0


def fused_ranking(scores: Arr, centre: float | None, sigma: float = SIGMA_BEAMS) -> Arr:
    """Beams ranked by log-softmax of the scores plus a Gaussian log-prior around ``centre`` (model alone if None)."""
    s = np.asarray(scores, dtype=np.float64)
    logp = np.log(np.maximum(softmax(s), 1e-300))
    if centre is not None and math.isfinite(centre) and math.isfinite(sigma):
        logp = logp - (np.arange(s.size) - centre) ** 2 / (2.0 * sigma**2)
    return np.argsort(-logp, kind="stable").astype(np.int64)


def union_ranking(scores: Arr, centre: float | None, k: int) -> Arr:
    """The tracker's nearest ceil(k/3) beams first, then the model's ranking without duplicates."""
    model = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable").astype(np.int64)
    if centre is None or not math.isfinite(centre):
        return model
    head = nearest_beams(centre, math.ceil(k / 3), model.size)
    rest = model[~np.isin(model, head)]
    return np.concatenate([head, rest])


class Hybrid(_Base):
    def __init__(self, scorer: ScoreFn, tracker: Tracker, k: int, mode: str = "fuse", label: str | None = None,
                 sigma: float = SIGMA_BEAMS) -> None:
        super().__init__()
        if mode not in ("fuse", "union"):
            raise ValueError(mode)
        self.scorer, self.trk, self.k, self.mode, self.sigma = scorer, tracker, k, mode, sigma
        self.policy = PolicyConfig(k_min=k, k_max=k, min_conf=0.0)
        self.name = label or f"{'hyb' if mode == 'fuse' else 'hybu'}:K{k}"
        self.last_tracker: int | None = None  # the tracker's own beam in the last union decision (for display)

    def reset(self) -> None:
        self.trk.reset()

    def decide(self, ctx: Context) -> Decision:
        self.trk._centre = float("nan")
        self.last_tracker = None
        pre = self._preamble(ctx)
        if pre is not None:
            return pre
        beams, pos, valid, age, lead = ctx.history()
        reason = validate_inputs(beams[lead:], pos[lead:], valid[lead:], age, self.policy, ctx.cfg.seq_len)
        if reason:
            return decide(None, self.policy, invalid_reason=reason)
        b, g = build_model_inputs(beams, pos, valid, ctx.cfg.seq_len, lead=lead)
        scores = np.asarray(self.scorer(b, g), dtype=np.float64)
        c = self.trk.centre_for(ctx)
        rank = fused_ranking(scores, c, self.sigma) if self.mode == "fuse" else union_ranking(scores, c, self.k)
        if self.mode == "union" and c is not None and math.isfinite(c):
            self.last_tracker = int(nearest_beams(c, 1, scores.size)[0])
        conf = float(np.max(softmax(scores)))
        return Decision(rank[: self.k].copy(), self.k, conf, False, "")

    def feedback(self, ctx: Context, decision: Decision, swept_power: Arr) -> None:
        self.trk.feedback(ctx, decision, swept_power)
