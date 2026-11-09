"""Per-UE closed-loop sessions for the service: the replay strategies, driven one frame at a time.

A deployed beam manager is stateful: the union hybrid's tracker learns an offset from each sweep, and the hold and
refresh strategies count frames. ``UESession`` keeps one UE's history as a growing ``replay.Drive`` and calls the
**same strategy objects** the closed-loop replay evaluated. Replaying a recorded drive through a session therefore
gives exactly the replay's decisions (tests/v2/test_deploy_session.py checks it frame by frame).

Protocol per frame j (lag 1, as in the replay):

1. ``decide(t_s)``: the time of the occasion to be served. The strategy sees fixes and served beams up to frame
   j - 1 and returns the beams to sweep.
2. ``report(position, gps_valid, swept)``: the UE's fix at frame j (east/north metres, rotated to the model frame by
   the caller) and the **observed** powers of the swept beams. The served beam is the best observed one. A report
   without powers marks the frame unmeasurable: the previous beam is kept and the strategy gets no feedback, as in
   the replay.

Fallback ladder (life-cycle management, ``deploy.lcm``), chosen once at load time:
``hybu`` (model + tracker) -> ``model`` (no calibrated geometry) -> ``tracker`` (no usable model) -> ``hold``
(hold +/-1 + full refresh every 10 frames). Per frame, a missing history or an invalid model input is a full sweep,
exactly the evaluated behaviour.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from beammgmt.v2.pipeline._compat import Arr

from .hybrid import Hybrid
from .policy import Decision, PolicyConfig
from .replay import Adaptive, Context, Drive, FullSweep, Hold, ReplayConfig, Strategy
from .runtime import ScoreFn
from .tracking import Geometry, Tracker

__all__ = ["LEVELS", "SessionStore", "UESession", "make_strategy"]

LEVELS = ("hybu", "model", "tracker", "hold", "full")
HOLD_REFRESH = 10
MAX_FRAMES = 36_000  # one hour at 10 Hz; a longer session restarts with a full sweep


def make_strategy(level: str, k: int = 3, scorer: ScoreFn | None = None, geometry: Geometry | None = None,
                  alpha: float = 0.3) -> Strategy:
    """The evaluated strategy behind each ladder level (E8 union hybrid, E5 fixed-K model, E7 tracker, E7 hold)."""
    if level == "hybu":
        if scorer is None or geometry is None:
            raise ValueError("hybu needs a model and a calibrated geometry")
        return Hybrid(scorer, Tracker(geometry, 3, alpha), k, "union", f"hybu:K{k}")
    if level == "model":
        if scorer is None:
            raise ValueError("model needs a scorer")
        return Adaptive(scorer, PolicyConfig(k_min=k, k_max=k, min_conf=0.0), f"model:K{k}")
    if level == "tracker":
        if geometry is None:
            raise ValueError("tracker needs a calibrated geometry")
        return Tracker(geometry, k, alpha)
    if level == "hold":
        return Hold(1, refresh_every=HOLD_REFRESH)
    if level == "full":
        return FullSweep()
    raise ValueError(f"unknown level {level!r}; known {LEVELS}")


class UESession:
    """One UE's closed loop. Not thread-safe by itself: ``SessionStore`` serialises access per UE."""

    def __init__(self, name: str, strategy: Strategy, cfg: ReplayConfig, max_frames: int = MAX_FRAMES) -> None:
        self.name, self.strategy, self.cfg, self.max_frames = name, strategy, cfg, max_frames
        self.lock = threading.Lock()
        self.last_used = time.monotonic()
        self._reset()

    def _reset(self) -> None:
        self.strategy.reset()
        cap = 256
        self.t = np.zeros(cap)
        self.pos = np.zeros((cap, 2))
        self.valid = np.zeros(cap, dtype=bool)
        self.served = np.zeros(cap, dtype=np.int64)
        self.n = 0  # frames decided so far
        self.pending: tuple[Context, Decision] | None = None

    def _grow(self) -> None:
        if self.n < len(self.t):
            return
        cap = 2 * len(self.t)
        self.t = np.resize(self.t, cap)
        self.pos = np.resize(self.pos, (cap, 2))
        self.valid = np.resize(self.valid, cap)
        self.served = np.resize(self.served, cap)

    def _ctx(self, j: int) -> Context:
        m = j + 1
        drive = Drive(self.name, np.zeros((m, self.cfg.num_beams)), self.pos[:m], self.valid[:m], self.t[:m],
                      np.ones(m, dtype=bool))
        return Context(drive, self.cfg, j, self.served)

    def decide(self, t_s: float) -> Decision:
        if self.pending is not None:  # the previous frame was never reported: treat it as unmeasurable
            self.report(None, False, None)
        if self.n >= self.max_frames:
            self._reset()
        if self.n and t_s < self.t[self.n - 1]:
            raise ValueError("time went backwards")
        self._grow()
        j = self.n
        self.t[j], self.pos[j], self.valid[j] = t_s, (0.0, 0.0), False
        self.n += 1
        ctx = self._ctx(j)
        dec = self.strategy.decide(ctx)
        self.pending = (ctx, dec)
        self.last_used = time.monotonic()
        return dec

    def report(self, position: Any, gps_valid: bool, swept: dict[int, float] | None) -> dict[str, Any]:
        if self.pending is None:
            raise ValueError("report without a pending decision")
        ctx, dec = self.pending
        self.pending = None
        j = ctx.j
        ok_pos = position is not None and len(position) == 2 and all(np.isfinite(float(c)) for c in position)
        self.valid[j] = bool(gps_valid) and ok_pos
        self.pos[j] = (float(position[0]), float(position[1])) if ok_pos else (0.0, 0.0)
        self.last_used = time.monotonic()
        if not swept:
            self.served[j] = self.served[j - 1] if j else int(dec.beams[0])
            return {"served": int(self.served[j]), "measured": False}
        missing = [int(b) for b in dec.beams if int(b) not in swept]
        if missing:
            raise ValueError(f"powers missing for swept beams {missing[:8]}")
        p: Arr = np.array([max(float(swept[int(b)]), 0.0) for b in dec.beams])
        self.served[j] = int(dec.beams[int(np.argmax(p))])
        self.strategy.feedback(self._ctx(j), dec, p)
        return {"served": int(self.served[j]), "measured": True}


@dataclass
class SessionStore:
    """UE id -> session, created on first use with ``factory``; idle sessions expire after ``ttl_s``."""

    factory: Any  # () -> Strategy
    cfg: ReplayConfig
    ttl_s: float = 60.0
    max_sessions: int = 10_000
    sessions: dict[str, UESession] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def get(self, ue: str) -> UESession:
        now = time.monotonic()
        with self.lock:
            s = self.sessions.get(ue)
            if s is None:
                for k in [k for k, v in self.sessions.items() if now - v.last_used > self.ttl_s]:
                    del self.sessions[k]
                if len(self.sessions) >= self.max_sessions:
                    raise RuntimeError("too many active UE sessions")
                s = self.sessions[ue] = UESession(ue, self.factory(), self.cfg)
            return s

    def drop(self, ue: str) -> bool:
        with self.lock:
            return self.sessions.pop(ue, None) is not None

    def __len__(self) -> int:
        return len(self.sessions)
