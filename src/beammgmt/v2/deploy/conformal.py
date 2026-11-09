"""E11 conformal beam shortlist (docs/v2/experiments/E11_conformal_shortlist.md).

Score p = the mean softmax of several scorers. Nonconformity of a frame: s = 1 - max_{b in G} p_b, with G the beams
within ``COVER_DB`` of the best. The shortlist at threshold q is {b : p_b >= 1 - q} (top-1 if empty), so it covers G
exactly when s <= q. Split calibration gives q(alpha) from calibration scores; adaptive conformal inference (ACI)
updates alpha only at audit frames (a full sweep every R frames), from the OBSERVED sweep.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from beammgmt.v2.pipeline._compat import Arr

from .inputs import build_model_inputs
from .policy import Decision, PolicyConfig, decide, full_sweep, softmax, validate_inputs
from .replay import COVER_DB, Context, _Base
from .runtime import ScoreFn

__all__ = ["GAMMA", "ALPHA_CLIP", "MeanScorer", "nonconformity", "q_alpha", "shortlist", "aci_update", "Conformal",
           "Calibrator"]

GAMMA = 0.05
ALPHA_CLIP = (-0.5, 1.5)


class MeanScorer:
    """log of the mean softmax of several scorers (so a softmax of the output is the mean probability)."""

    def __init__(self, scorers: Sequence[ScoreFn]) -> None:
        self.scorers = list(scorers)

    def __call__(self, beam: Arr, gps: Arr) -> Arr:
        p = np.mean([softmax(np.asarray(s(beam, gps), np.float64)) for s in self.scorers], axis=0)
        return np.asarray(np.log(np.maximum(p, 1e-300)))


def good_beams(power: Arr, cover_db: float = COVER_DB) -> Arr:
    """Mask of the beams within ``cover_db`` of the strongest (NaN = not measured)."""
    x = np.where(np.isnan(power), -np.inf, np.asarray(power, np.float64))
    return np.asarray(x >= x.max() * 10.0 ** (-cover_db / 10.0))


def nonconformity(p: Arr, good: Arr) -> float:
    return float(1.0 - np.max(np.asarray(p)[np.asarray(good, bool)]))


def q_alpha(cal_sorted: Arr, alpha: float) -> float:
    """Finite-sample split-conformal threshold: the ceil((n+1)(1-alpha))-th smallest score; +inf (full sweep) when that
    rank exceeds n or alpha <= 0; -inf (top-1) when the rank is below 1."""
    n = len(cal_sorted)
    if alpha <= 0 or n == 0:
        return math.inf
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return math.inf
    if k < 1:
        return -math.inf
    return float(cal_sorted[k - 1])


def shortlist(p: Arr, q: float) -> Arr:
    """{b : p_b >= 1 - q} ordered by p (top-1 if empty)."""
    p = np.asarray(p, np.float64)
    order = np.argsort(-p, kind="stable")
    keep = order[p[order] >= 1.0 - q]
    return np.asarray(keep if keep.size else order[:1], dtype=np.int64)


def aci_update(alpha: float, err: bool, target: float, gamma: float = GAMMA) -> float:
    return float(np.clip(alpha + gamma * (target - float(err)), *ALPHA_CLIP))


class _Scored(_Base):
    """Shared input handling: the model's mean probabilities for the frame, or a fallback decision."""

    def __init__(self, scorer: MeanScorer) -> None:
        super().__init__()
        self.scorer = scorer
        self.pc = PolicyConfig(k_min=1, k_max=64, min_conf=0.0)

    def _probs(self, ctx: Context) -> tuple[Arr | None, Decision | None]:
        pre = self._preamble(ctx)
        if pre is not None:
            return None, pre
        beams, pos, valid, age, lead = ctx.history()
        reason = validate_inputs(beams[lead:], pos[lead:], valid[lead:], age, self.pc, ctx.cfg.seq_len)
        if reason:
            return None, decide(None, self.pc, invalid_reason=reason)
        b, g = build_model_inputs(beams, pos, valid, ctx.cfg.seq_len, lead=lead)
        return softmax(self.scorer(b, g)), None


class Conformal(_Scored):
    """Split conformal shortlist; with ``audit_every`` an ACI update from every audit (full) sweep. The alpha state is
    NOT reset between drives (one deployed cell); build a new object per site."""

    def __init__(self, scorer: MeanScorer, cal_sorted: Arr, target: float, audit_every: int | None, label: str,
                 gamma: float = GAMMA) -> None:
        super().__init__(scorer)
        self.cal, self.target, self.audit_every = np.sort(cal_sorted), target, audit_every
        self.gamma, self.name = gamma, label
        self.alpha = target
        self.alpha_trace: list[float] = []
        self._p: Arr | None = None

    def decide(self, ctx: Context) -> Decision:
        p, fb = self._probs(ctx)
        self._p = p
        if fb is not None:
            return fb
        assert p is not None
        if self.audit_every and ctx.j % self.audit_every == 0:
            return full_sweep(np.log(np.maximum(p, 1e-300)), self.pc, "refresh", float(p.max()))
        s = shortlist(p, q_alpha(self.cal, self.alpha))
        return Decision(s, int(s.size), float(p.max()), False, "")

    def feedback(self, ctx: Context, decision: Decision, swept_power: Arr) -> None:
        if decision.reason != "refresh" or self._p is None or not self.audit_every:
            return
        full = np.full(ctx.cfg.num_beams, np.nan)
        full[decision.beams] = swept_power
        err = nonconformity(self._p, good_beams(full)) > q_alpha(self.cal, self.alpha)
        self.alpha = aci_update(self.alpha, err, self.target, self.gamma)
        self.alpha_trace.append(self.alpha)


class Calibrator(_Scored):
    """The K=3 closed loop of the mean scorer, recording the model's probabilities at every frame it scored."""

    def __init__(self, scorer: MeanScorer, k: int = 3) -> None:
        super().__init__(scorer)
        self.k, self.name = k, f"calib:K{k}"
        self.probs: dict[tuple[str, int], Arr] = {}

    def decide(self, ctx: Context) -> Decision:
        p, fb = self._probs(ctx)
        if fb is not None:
            return fb
        assert p is not None
        self.probs[(ctx.drive.name, ctx.j)] = p
        order = np.argsort(-p, kind="stable")[: self.k].astype(np.int64)
        return Decision(order, self.k, float(p.max()), False, "")
