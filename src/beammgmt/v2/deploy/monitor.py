"""Drift monitor: rolling statistics of inputs, prediction confidence and realised loss vs a reference window.

TR 38.843 model monitoring asks for input/output-side monitoring that can trigger a fallback (LCM). Here each
named scalar stream (an input feature such as range or speed, the top-1 confidence, the realised dB loss on the
swept beams) is compared, over a sliding ``window`` of recent samples, with a ``reference`` set of the first
``reference_size`` samples (or one passed explicitly):

* PSI (population stability index) on reference-quantile bins: sum (a - e) ln(a / e); rule of thumb
  < 0.1 stable, 0.1 - 0.25 moderate, > 0.25 major shift.
* two-sample KS statistic and p-value (scipy), reported but NOT used for the flag (consecutive frames are
  strongly autocorrelated, so the p-value is optimistic).

``drifting`` is true while any stream's PSI exceeds ``psi_threshold``; it clears only after ``recovery``
consecutive checks all below ``0.5 * psi_threshold`` (hysteresis, so the fallback does not flap). The realised
loss stream is a one-sided check: only an INCREASE in loss is a problem, so it is flagged when its window mean
exceeds the reference mean by ``loss_margin_db``, in addition to PSI.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from scipy import stats

from beammgmt.v2.pipeline._compat import Arr

_EPS = 1e-4


class Monitor(Protocol):
    """What the policy needs of a drift monitor (``DriftMonitor``, ``LossMonitor``)."""

    drifting: bool

    def update(self, sample: dict[str, float]) -> bool: ...

    def snapshot(self) -> dict[str, Any]: ...


def psi(reference: Arr, current: Arr, n_bins: int = 10) -> float:
    """Population stability index of ``current`` against ``reference`` on reference-quantile bins."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if ref.size == 0 or cur.size == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, n_bins + 1)[1:-1]))
    e = np.bincount(np.searchsorted(edges, ref, side="right"), minlength=len(edges) + 1) / ref.size
    a = np.bincount(np.searchsorted(edges, cur, side="right"), minlength=len(edges) + 1) / cur.size
    e, a = np.maximum(e, _EPS), np.maximum(a, _EPS)
    return float(np.sum((a - e) * np.log(a / e)))


def ks(reference: Arr, current: Arr) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov (statistic, p-value)."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if ref.size == 0 or cur.size == 0:
        return float("nan"), float("nan")
    r = stats.ks_2samp(ref, cur)
    return float(r.statistic), float(r.pvalue)


@dataclass
class MonitorConfig:
    reference_size: int = 300
    window: int = 150
    n_bins: int = 10
    psi_threshold: float = 0.25
    loss_margin_db: float = 2.0
    recovery: int = 3
    check_every: int = 10  # evaluate the statistics every this many ``update`` calls once the window is full
    loss_stream: str = "loss_db"
    flag_streams: tuple[str, ...] | None = None  # None: all streams can flag; else only these


@dataclass
class StreamState:
    psi: float = float("nan")
    ks_stat: float = float("nan")
    ks_p: float = float("nan")
    ref_mean: float = float("nan")
    cur_mean: float = float("nan")
    flagged: bool = False


@dataclass
class DriftMonitor:
    cfg: MonitorConfig = field(default_factory=MonitorConfig)
    reference: dict[str, list[float]] = field(default_factory=dict)
    recent: dict[str, deque[float]] = field(default_factory=dict)
    state: dict[str, StreamState] = field(default_factory=dict)
    drifting: bool = False
    n_updates: int = 0
    n_drift_checks: int = 0
    _calm: int = 0
    _fixed: set[str] = field(default_factory=set)

    def set_reference(self, ref: dict[str, Any]) -> None:
        """Fix the reference of the named streams explicitly (e.g. from training windows); other streams still
        collect their own reference from their first ``reference_size`` samples."""
        for k, v in ref.items():
            self.reference[k] = [float(x) for x in np.asarray(v, dtype=np.float64).ravel()]
            self._fixed.add(k)

    def update(self, sample: dict[str, float]) -> bool:
        """Add one observation of any subset of streams (named scalars; NaN allowed). Returns ``drifting``.

        Each stream fills its own reference first (``reference_size`` samples), then its sliding window."""
        self.n_updates += 1
        for k, x in sample.items():
            x = float(x)
            ref = self.reference.setdefault(k, [])
            if k not in self._fixed and len(ref) < self.cfg.reference_size:
                ref.append(x)
            else:
                self.recent.setdefault(k, deque(maxlen=self.cfg.window)).append(x)
        ready = [k for k, r in self.reference.items() if k in self._fixed or len(r) >= self.cfg.reference_size]
        full = bool(ready) and all(len(self.recent.get(k, ())) >= self.cfg.window for k in ready)
        if full and self.n_updates % self.cfg.check_every == 0:
            self._check(ready)
        return self.drifting

    def _check(self, streams: list[str]) -> None:
        self.n_drift_checks += 1
        any_flag, all_calm = False, True
        for k in streams:
            ref = self.reference[k]
            cur = np.asarray(self.recent[k], dtype=np.float64)
            r = np.asarray(ref, dtype=np.float64)
            st = StreamState(psi=psi(r, cur, self.cfg.n_bins))
            st.ks_stat, st.ks_p = ks(r, cur)
            st.ref_mean, st.cur_mean = float(np.nanmean(r)), float(np.nanmean(cur))
            over = st.psi > self.cfg.psi_threshold
            if k == self.cfg.loss_stream:
                over = over or (st.cur_mean - st.ref_mean) > self.cfg.loss_margin_db
            st.flagged = bool(over)
            self.state[k] = st
            if self.cfg.flag_streams is not None and k not in self.cfg.flag_streams:
                continue
            any_flag |= st.flagged
            all_calm &= not math.isnan(st.psi) and st.psi < 0.5 * self.cfg.psi_threshold
        if any_flag:
            self.drifting, self._calm = True, 0
        elif self.drifting:
            self._calm = self._calm + 1 if all_calm else 0
            if self._calm >= self.cfg.recovery:
                self.drifting, self._calm = False, 0

    def reset_window(self) -> None:
        """Forget the recent window (e.g. after a model swap); the reference stays."""
        self.recent.clear()
        self.drifting, self._calm = False, 0

    def snapshot(self) -> dict[str, Any]:
        return {
            "drifting": self.drifting, "n_updates": self.n_updates, "n_checks": self.n_drift_checks,
            "reference_ready": bool(self.reference)
            and all(k in self._fixed or len(r) >= self.cfg.reference_size for k, r in self.reference.items()),
            "streams": {k: {"psi": s.psi, "ks_stat": s.ks_stat, "ks_p": s.ks_p, "ref_mean": s.ref_mean,
                            "cur_mean": s.cur_mean, "flagged": s.flagged} for k, s in self.state.items()},
        }


@dataclass(frozen=True)
class LossMonitorConfig:
    window: int = 30  # model decisions in the moving mean
    on_db: float = 1.0  # flag when the window mean of the observable loss exceeds this
    off_db: float = 0.5  # clear when it falls below this (hysteresis)
    stream: str = "loss_db"


@dataclass
class LossMonitor:
    """E6 monitor M1: a windowed mean of the observable loss (dB gap between the model's top-1 and the best SWEPT
    beam, no oracle) against fixed thresholds. No learned reference and no PSI: the loss stream is mostly exactly
    0 dB, which makes quantile-bin statistics unstable (docs/v2/experiments/E6_drift_monitor.md)."""

    cfg: LossMonitorConfig = field(default_factory=LossMonitorConfig)
    recent: deque[float] = field(default_factory=deque)
    drifting: bool = False
    n_updates: int = 0
    n_raised: int = 0

    def update(self, sample: dict[str, float]) -> bool:
        self.n_updates += 1
        x = float(sample.get(self.cfg.stream, float("nan")))
        if not math.isfinite(x):
            return self.drifting
        self.recent.append(x)
        if len(self.recent) > self.cfg.window:
            self.recent.popleft()
        if len(self.recent) == self.cfg.window:
            m = float(np.mean(self.recent))
            if not self.drifting and m > self.cfg.on_db:
                self.drifting, self.n_raised = True, self.n_raised + 1
            elif self.drifting and m < self.cfg.off_db:
                self.drifting = False
        return self.drifting

    def snapshot(self) -> dict[str, Any]:
        return {"drifting": self.drifting, "n_updates": self.n_updates, "n_raised": self.n_raised,
                "window_mean_db": float(np.mean(self.recent)) if self.recent else float("nan")}
