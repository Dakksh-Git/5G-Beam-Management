"""E13 BM-Case2 with a fixed Set B (docs/v2/experiments/E13_fixed_setb_case2.md).

Every frame sweeps a fixed, uniformly spaced Set B plus K more beams. The model input is the GPS track plus the
**measured** Set-B powers of the past frames, never the beams the strategy served, so its history cannot depend on
its own earlier choices (no exposure bias by construction).

* ``setb_features``: f_b = clip(1 + (x_b - max_B x) / 30, 0, 1), x in dB; frames without a measurement read 0.
* ``SetB(mode="model")``: B + the top K of the model's ranking outside B.
* ``SetB(mode="hold")``: B + the K beams nearest the last served beam outside B (no model).
* ``SetB(mode="only")``: B alone (no model).

At run time the features come from the strategy's own **observed** sweep (noisy and NR-quantised under C1), recorded
in ``feedback``; frames that were not measurable keep zeros, as in training.
"""

from __future__ import annotations

import numpy as np

from beammgmt.v2.eval.baselines import hold_ranking
from beammgmt.v2.eval.metrics import sanitize_powers, valid_frames
from beammgmt.v2.pipeline._compat import Arr

from .inputs import build_model_inputs
from .policy import Decision, PolicyConfig, decide, softmax, validate_inputs
from .replay import Context, _Base
from .runtime import ScoreFn

__all__ = ["SETS", "RANGE_DB", "SetB", "history_idx", "setb_features", "table_features"]

SETS: dict[int, Arr] = {8: np.arange(4, 64, 8, dtype=np.int64), 16: np.arange(2, 64, 4, dtype=np.int64)}
RANGE_DB = 30.0


def setb_features(p_b: Arr) -> Arr:
    """(n, |B|) linear Set-B powers (already through the floor rule) -> (n, |B|) float32 features in [0, 1]."""
    x = 10.0 * np.log10(np.maximum(np.asarray(p_b, dtype=np.float64), 1e-30))
    f = np.clip(1.0 + (x - x.max(axis=-1, keepdims=True)) / RANGE_DB, 0.0, 1.0)
    return np.asarray(f, dtype=np.float32)


def table_features(powers: Arr, beams: Arr) -> Arr:
    """Per-frame Set-B features of a frame table: (F, 64) linear powers -> (F, |B|); unmeasurable frames are zeros."""
    ok = np.asarray(valid_frames(powers), dtype=bool)
    out = np.zeros((len(powers), len(beams)), dtype=np.float32)
    if ok.any():
        out[ok] = setb_features(sanitize_powers(powers[ok])[:, beams])
    return out


def history_idx(ctx: Context) -> tuple[Arr, int]:
    """Frame indices of ``ctx.history()`` (oldest first, the lead frame included) and ``lead``: the same window rule."""
    cur, d = ctx.cur, ctx.drive
    lo = cur
    edge = ctx.cfg.window_s + 1e-9
    while lo > 0 and cur - lo < ctx.cfg.seq_len - 1 and d.t_s[cur] - d.t_s[lo - 1] <= edge:
        lo -= 1
    lead = 1 if lo > 0 else 0
    return np.arange(lo - lead, cur + 1), lead


class SetB(_Base):
    def __init__(self, beams: Arr, k: int, mode: str, scorer: ScoreFn | None = None, label: str | None = None) -> None:
        super().__init__()
        if mode not in ("model", "hold", "only") or (mode == "model") != (scorer is not None):
            raise ValueError(f"mode {mode!r} with scorer {'set' if scorer is not None else 'None'}")
        self.B = np.asarray(beams, dtype=np.int64)
        self.k = 0 if mode == "only" else int(k)
        self.mode, self.scorer = mode, scorer
        self.policy = PolicyConfig(k_min=max(1, self.k), k_max=max(1, self.k), min_conf=0.0)
        tag = {"model": f"K{self.k}", "hold": f"hold{self.k}", "only": "only"}[mode]
        self.name = label or f"sb{len(self.B)}:{tag}"
        self._obs: Arr | None = None
        self._drive = ""

    def reset(self) -> None:
        self._obs, self._drive = None, ""

    def _observed(self, ctx: Context) -> Arr:
        if self._obs is None or self._drive != ctx.drive.name:
            self._obs, self._drive = np.zeros((len(ctx.drive), len(self.B)), np.float32), ctx.drive.name
        return self._obs

    def _extra(self, order: Arr) -> Arr:
        return np.asarray(order[~np.isin(order, self.B)][: self.k], dtype=np.int64)

    def decide(self, ctx: Context) -> Decision:
        obs = self._observed(ctx)
        pre = self._preamble(ctx)
        if pre is not None:
            return pre
        conf = float("nan")
        extra: Arr
        if self.mode == "only":
            extra = np.zeros(0, np.int64)
        elif self.mode == "hold":
            extra = self._extra(hold_ranking(np.array([ctx.served[ctx.cur]]), ctx.cfg.num_beams)[0])
        else:
            beams, pos, valid, age, lead = ctx.history()
            reason = validate_inputs(beams[lead:], pos[lead:], valid[lead:], age, self.policy, ctx.cfg.seq_len)
            if reason:
                return decide(None, self.policy, invalid_reason=reason)
            b, g = build_model_inputs(beams, pos, valid, ctx.cfg.seq_len, lead=lead)
            idx, ld = history_idx(ctx)
            f = obs[idx[ld:]][-ctx.cfg.seq_len:]
            fb = np.zeros((ctx.cfg.seq_len, len(self.B)), np.float32)
            fb[ctx.cfg.seq_len - len(f):] = f
            assert self.scorer is not None
            scores = np.asarray(self.scorer(b, np.concatenate([g, fb], axis=1)), dtype=np.float64)
            extra = self._extra(np.argsort(-scores, kind="stable"))
            conf = float(np.max(softmax(scores)))
        sweep = np.concatenate([extra, self.B])
        return Decision(sweep, int(sweep.size), conf, False, "")

    def feedback(self, ctx: Context, decision: Decision, swept_power: Arr) -> None:
        """Record this frame's observed Set-B powers (every sweep, a full-sweep fallback included, contains B)."""
        obs = self._observed(ctx)
        pos = {int(b): i for i, b in enumerate(decision.beams)}
        if all(int(b) in pos for b in self.B):
            obs[ctx.j] = setb_features(np.asarray(swept_power)[[pos[int(b)] for b in self.B]][None])[0]
