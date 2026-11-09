"""Non-learned closed-loop strategies for E7 (docs/v2/experiments/E7_baseline_suite.md, section 4.2).

All of them plug into ``deploy.replay.replay_drive`` like the learned ``Adaptive`` strategy, see only what a deployed
system knows (causal GPS fixes, the beams they served, the OBSERVED powers of the beams they swept) and start every
drive with a full sweep (``_preamble``).

Geometry: ``beam = a * sin(beta - theta) + b`` is the scenario's first-pass calibration (``siteagnostic.Calibration``),
with ``beta`` the compass bearing of the user from the BS in raw east/north. The replay drives carry positions rotated
to the calibrated boresight (the frame the E5 models use), so ``beta = beta_cal + boresight``.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np

from beammgmt.v2.eval.baselines import hold_ranking
from beammgmt.v2.eval.metrics import sanitize_powers
from beammgmt.v2.pipeline._compat import Arr

from .policy import Decision, PolicyConfig, full_sweep
from .replay import Context, _Base, drive_seed, observe

__all__ = ["Geometry", "GeoPointer", "Tracker", "HoldTrigger", "Hierarchical", "RandomK", "Popularity",
           "nearest_beams", "GPS_MAX_AGE_S", "TRACKER_ALPHAS", "TRIGGER_DB"]

GPS_MAX_AGE_S = 0.5  # the models' max_gps_age_s: an older newest valid fix means no usable position
TRACKER_ALPHAS = (0.1, 0.3, 0.6, 1.0)  # E7 section 4.3 grid; chosen per scenario on the A_2 adaptation passes
TRIGGER_DB = 3.0


@dataclass(frozen=True)
class Geometry:
    """Inverse of the first-pass calibration, in the boresight-rotated position frame of the replay drives."""

    theta: float  # radians
    b: float
    a: float
    boresight: float  # radians: the rotation applied to the replay positions

    def centre(self, pos_cal: Arr) -> float:
        """Fractional beam index pointing at a (rotated-frame) position."""
        beta = float(np.arctan2(pos_cal[0], pos_cal[1])) + self.boresight
        return float(self.a * np.sin(beta - self.theta) + self.b)


def nearest_beams(centre: float, k: int, num_beams: int) -> Arr:
    """The k beams nearest a fractional centre (clipped to the codebook), nearest first, stable."""
    c = float(np.clip(centre, 0, num_beams - 1))
    return np.argsort(np.abs(np.arange(num_beams) - c), kind="stable")[:k].astype(np.int64)


def _fixes(ctx: Context) -> tuple[int | None, int | None]:
    """(newest valid fix, the one before it) at or before the newest observed frame, inside the history window; the
    newest must be at most ``GPS_MAX_AGE_S`` old, the previous within ``window_s`` of it."""
    d, cur = ctx.drive, ctx.cur
    valid = np.flatnonzero(d.gps_valid[: cur + 1])
    if valid.size == 0 or d.t_s[cur] - d.t_s[valid[-1]] > GPS_MAX_AGE_S:
        return None, None
    f = int(valid[-1])
    g = int(valid[-2]) if valid.size > 1 and d.t_s[f] - d.t_s[valid[-2]] <= ctx.cfg.window_s + 1e-9 else None
    return f, g


class GeoPointer(_Base):
    """Memoryless GPS pointer at the newest valid fix (no extrapolation): the K beams nearest the calibrated centre."""

    def __init__(self, geo: Geometry, k: int) -> None:
        super().__init__()
        self.geo, self.k = geo, k
        self.name = f"geo:K{k}"

    def decide(self, ctx: Context) -> Decision:
        pre = self._preamble(ctx)
        if pre is not None:
            return pre
        f, _ = _fixes(ctx)
        if f is None:
            return full_sweep(None, PolicyConfig(num_beams=ctx.cfg.num_beams), "no_gps")
        c = self.geo.centre(ctx.drive.pos[f])
        return Decision(nearest_beams(c, self.k, ctx.cfg.num_beams), self.k, float("nan"), False, "")


class Tracker(_Base):
    """Self-calibrating tracker (E7 section 4.2): constant-velocity extrapolation of the newest two valid fixes to the
    served frame's time, centre = pointer + offset; the offset is set by full sweeps and nudged by the sub-beam peak
    estimated from each K-sweep (gain ``alpha``). ``alpha = 0``, ``extrapolate = False`` and ``anchor = False`` (no
    re-anchoring at full sweeps) reduce it to the pointer; the E7 arm uses ``anchor = True``."""

    def __init__(self, geo: Geometry, k: int, alpha: float, extrapolate: bool = True, label: str | None = None,
                 anchor: bool = True) -> None:
        super().__init__()
        self.geo, self.k, self.alpha, self.extrapolate, self.anchor = geo, k, alpha, extrapolate, anchor
        self.name = label or f"trk:K{k}"
        self.offset: float | None = None
        self._centre = float("nan")
        self._pointer = float("nan")

    def reset(self) -> None:
        self.offset = None

    def _pointer_at(self, ctx: Context) -> float | None:
        f, g = _fixes(ctx)
        if f is None:
            return None
        d = ctx.drive
        pos = d.pos[f]
        if self.extrapolate and g is not None and d.t_s[f] > d.t_s[g]:
            pos = pos + (d.pos[f] - d.pos[g]) * (d.t_s[ctx.j] - d.t_s[f]) / (d.t_s[f] - d.t_s[g])
        return self.geo.centre(pos)

    def centre_for(self, ctx: Context) -> float | None:
        """The tracker centre for the frame being served (pointer + offset), or None without a usable position. It
        is remembered for the offset update in ``feedback``, so call it once per frame before deciding."""
        self._pointer = self._centre = float("nan")
        ptr = self._pointer_at(ctx)
        if ptr is None:
            return None
        self._pointer = ptr
        self._centre = ptr + (self.offset or 0.0)
        return self._centre

    def decide(self, ctx: Context) -> Decision:
        self._pointer = self._centre = float("nan")
        pre = self._preamble(ctx)
        if pre is not None:
            return pre
        c = self.centre_for(ctx)
        if c is None:
            return full_sweep(None, PolicyConfig(num_beams=ctx.cfg.num_beams), "no_gps")
        return Decision(nearest_beams(c, self.k, ctx.cfg.num_beams), self.k, float("nan"), False, "")

    def feedback(self, ctx: Context, decision: Decision, swept_power: Arr) -> None:
        served = int(decision.beams[int(np.argmax(swept_power))])
        if decision.fallback:  # a full sweep: re-anchor the offset on the user's position at this frame
            d, j = ctx.drive, ctx.j
            if self.anchor and d.gps_valid[j]:
                self.offset = served - self.geo.centre(d.pos[j])
            return
        if decision.beams.size < 3 or not np.isfinite(self._centre):
            return
        db = {int(b): 10.0 * np.log10(max(float(p), 1e-30)) for b, p in zip(decision.beams, swept_power, strict=True)}
        contiguous = int(decision.beams.max()) - int(decision.beams.min()) + 1 == decision.beams.size
        est = float(served)
        lo, hi = served - 1, served + 1
        if lo in db and hi in db:
            den = db[lo] - 2 * db[served] + db[hi]
            if den < 0:
                est = served + 0.5 * (db[lo] - db[hi]) / den
        elif contiguous and lo not in db and served > 0:
            est = served - 1.0  # served at the lower edge of a contiguous sweep: the peak is probably beyond it
        elif contiguous and hi not in db and served < ctx.cfg.num_beams - 1:
            est = served + 1.0
        self.offset = (self.offset or 0.0) + self.alpha * (est - self._centre)


class HoldTrigger(_Base):
    """Hold +/- n around the last served beam; a full sweep at the next frame when the observed served power falls
    more than ``trigger_db`` below the best power observed at the last full sweep."""

    def __init__(self, n_neighbours: int, trigger_db: float = TRIGGER_DB) -> None:
        super().__init__()
        self.n, self.trigger_db = n_neighbours, trigger_db
        self.name = f"hold_local_n{n_neighbours}+trig{trigger_db:g}"
        self.ref: float | None = None
        self.pending = False

    def reset(self) -> None:
        self.ref, self.pending = None, False

    def decide(self, ctx: Context) -> Decision:
        pre = self._preamble(ctx)
        if pre is not None:
            return pre
        if self.pending:
            self.pending = False
            return full_sweep(None, PolicyConfig(num_beams=ctx.cfg.num_beams), "trigger")
        k = 2 * self.n + 1
        last = np.array([ctx.served[ctx.cur]], dtype=np.int64)
        return Decision(hold_ranking(last, ctx.cfg.num_beams)[0, :k].astype(np.int64), k, float("nan"), False, "")

    def feedback(self, ctx: Context, decision: Decision, swept_power: Arr) -> None:
        got = 10.0 * np.log10(max(float(np.max(swept_power)), 1e-30))
        if decision.fallback:
            self.ref = got
        elif self.ref is not None and got < self.ref - self.trigger_db:
            self.pending = True


class Hierarchical(_Base):
    """Two-stage search inside one frame: 8 wide beams (each = mean linear power of 8 consecutive narrow beams, an
    optimistic emulation), then the 8 narrow beams of the best wide beam. Memoryless. The wide stage is measured under
    the replay's measurement model with its own seeded errors; ``extra_measurements`` adds its 8 beams to the
    overhead."""

    def __init__(self, groups: int = 8) -> None:
        super().__init__()
        self.groups = groups
        self.name = f"hier_{groups}x{groups}"
        self.extra_measurements = groups
        self._drive = ""
        self._err: Arr | None = None

    def decide(self, ctx: Context) -> Decision:
        pre = self._preamble(ctx)
        if pre is not None:
            return pre
        n = ctx.cfg.num_beams
        size = n // self.groups
        p = sanitize_powers(ctx.drive.powers[ctx.j][None, :])[0]
        wide = np.array([np.nanmean(p[g * size:(g + 1) * size]) if np.isfinite(p[g * size:(g + 1) * size]).any()
                         else 0.0 for g in range(self.groups)])
        if not ctx.cfg.exact:
            if self._drive != ctx.drive.name:
                self._drive = ctx.drive.name
                self._err = drive_seed(ctx.cfg, ctx.drive.name, 1).normal(0.0, ctx.cfg.meas_sigma_db or 0.0,
                                                                          (len(ctx.drive), self.groups))
            assert self._err is not None
            wide = observe(np.maximum(wide, 1e-30), self._err[ctx.j], ctx.cfg)
        g = int(np.argmax(wide))
        return Decision(np.arange(g * size, (g + 1) * size, dtype=np.int64), size, float("nan"), False, "")


class RandomK(_Base):
    """K beams drawn uniformly per frame (floor), seeded per drive."""

    def __init__(self, k: int, seed: int = 20261116) -> None:
        super().__init__()
        self.k, self.seed = k, seed
        self.name = f"random{k}"
        self._rng = np.random.default_rng(seed)

    def decide(self, ctx: Context) -> Decision:
        if ctx.j == 0:
            self._rng = np.random.default_rng([self.seed, zlib.crc32(ctx.drive.name.encode())])
        pre = self._preamble(ctx)
        if pre is not None:
            return pre
        beams = self._rng.choice(ctx.cfg.num_beams, self.k, replace=False).astype(np.int64)
        return Decision(beams, self.k, float("nan"), False, "")


class Popularity(_Base):
    """A fixed set: the K most frequent best beams of the scenario's adaptation passes (floor)."""

    def __init__(self, beams: Arr) -> None:
        super().__init__()
        self.beams = np.asarray(beams, dtype=np.int64)
        self.name = f"pop{len(self.beams)}"

    def decide(self, ctx: Context) -> Decision:
        pre = self._preamble(ctx)
        if pre is not None:
            return pre
        return Decision(self.beams.copy(), int(self.beams.size), float("nan"), False, "")
