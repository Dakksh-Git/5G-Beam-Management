"""Closed-loop replay of a drive, frame by frame.

At frame j the strategy decides which beams to sweep using ONLY what a deployed system knows:
the beam it SERVED at earlier frames (the best of the beams it actually swept, never the genie best), the
causal GPS fixes, and time. It then measures the power of the swept beams, serves the best of them and the
loop moves on, so a wrong sweep shapes the next input and errors can compound (a one-beam hold never
recovers; a hold + local sweep follows at most n beams per frame).

``lag`` is the number of frames between the newest observation and the frame being served (1 = the model's
Delta of about one frame at 10 Hz, the S34 horizon 0.1 s).

Per drive: mean overhead (beams swept / num_beams), mean dB loss against the oracle best beam and outage
fraction (served-beam SNR < ``link_db``) over link frames, and the number of fallbacks to a full sweep
(``refresh`` sweeps, scheduled every ``refresh_every`` frames, are counted apart).

Measurement model (E7, docs/v2/experiments/E7_baseline_suite.md): by default the strategy observes the exact power of
every swept beam (the E5 harness, bit-identical). With ``meas_sigma_db > 0`` each beam measurement gets Gaussian
error in dB from one seeded matrix per drive (common to every strategy), and with ``nr_quant`` the swept set is
reported as NR L1-RSRP (strongest at 1 dB, others 2 dB differential, floored 30 dB below). The served beam is
the best OBSERVED one; the loss is always scored on the true powers.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from beammgmt.v2.eval.baselines import hold_ranking
from beammgmt.v2.eval.metrics import sanitize_powers, valid_frames
from beammgmt.v2.pipeline._compat import Arr

from .inputs import build_model_inputs
from .monitor import Monitor
from .policy import Decision, PolicyConfig, decide, full_sweep, validate_inputs
from .runtime import ScoreFn

NUM_BEAMS = 64
COVER_DB = 1.0  # E11 coverage event: the swept set holds a beam within this many dB of the best


@dataclass
class Drive:
    """One drive past the BS: arrays over its T contiguous frames."""

    name: str
    powers: Arr  # (T, 64) linear
    pos: Arr  # (T, 2) causal position, metres
    gps_valid: Arr  # (T,) bool
    t_s: Arr  # (T,)
    link: Arr  # (T,) bool: strongest beam >= link_db above the scenario noise floor

    def __len__(self) -> int:
        return int(self.powers.shape[0])


@dataclass(frozen=True)
class ReplayConfig:
    num_beams: int = NUM_BEAMS
    seq_len: int = 8
    window_s: float = 1.0
    lag: int = 1
    link_db: float = 3.0
    noise_floor: float = 1.0  # linear power; scenario noise floor for the outage test
    meas_sigma_db: float = 0.0  # E7 C1: Gaussian measurement error (dB) per beam measurement; 0 = exact (E5)
    nr_quant: bool = False  # E7 C1: report the swept set as NR L1-RSRP (1 dB absolute, 2 dB differential, 30 dB range)
    meas_seed: int = 0

    @property
    def exact(self) -> bool:
        return self.meas_sigma_db == 0.0 and not self.nr_quant


def drive_seed(cfg: ReplayConfig, name: str, stream: int = 0) -> np.random.Generator:
    """Seeded generator of one drive (common random numbers: every strategy draws the same errors)."""
    return np.random.default_rng([cfg.meas_seed, zlib.crc32(name.encode()), stream])


def nr_l1rsrp(db: Arr) -> Arr:
    """NR L1-RSRP report of one measurement set (dB): the strongest at 1 dB resolution, the others as a differential to
    it in 2 dB steps, at most 30 dB below (TS 38.133 reporting ranges; arbitrary absolute offset)."""
    x = np.asarray(db, dtype=np.float64)
    s = float(np.max(x))
    diff = np.minimum(2.0 * np.round((s - x) / 2.0), 30.0)
    return np.asarray(np.round(s) - diff)


def observe(true_lin: Arr, err_db: Arr | None, cfg: ReplayConfig) -> Arr:
    """Observed linear powers of a measurement set under the configured measurement model (exact: unchanged)."""
    if cfg.exact:
        return true_lin
    db = 10.0 * np.log10(np.maximum(true_lin, 1e-30))
    if err_db is not None and cfg.meas_sigma_db > 0:
        db = db + err_db
    if cfg.nr_quant:
        db = nr_l1rsrp(db)
    return np.asarray(10.0 ** (db / 10.0))


@dataclass
class Context:
    drive: Drive
    cfg: ReplayConfig
    j: int  # frame being served
    served: Arr  # (T,) int64, valid for indices < j
    err_db: Arr | None = None  # (T, num_beams) measurement errors of this drive (E7 C1), None when exact

    @property
    def cur(self) -> int:
        return self.j - self.cfg.lag

    def history(self) -> tuple[list[int], Arr, Arr, float, int]:
        """(served beams, positions, gps_valid, age in s of the newest valid fix, lead), observed frames, oldest first.

        The history window is the last <= ``seq_len`` frames within ``window_s`` of the newest (the training window).
        When the drive has a frame before the window it is prepended (``lead`` = 1) whatever its age: training takes the
        displacement of the oldest step from the previous frame of the pass, not only from one inside the window."""
        cur, d = self.cur, self.drive
        lo = cur
        edge = self.cfg.window_s + 1e-9  # the make_windows tolerance
        while lo > 0 and cur - lo < self.cfg.seq_len - 1 and d.t_s[cur] - d.t_s[lo - 1] <= edge:
            lo -= 1
        lead = 1 if lo > 0 else 0
        idx = np.arange(lo - lead, cur + 1)
        valid_idx = idx[d.gps_valid[idx]]
        age = float(d.t_s[cur] - d.t_s[valid_idx[-1]]) if valid_idx.size else float("inf")
        return [int(b) for b in self.served[idx]], d.pos[idx], d.gps_valid[idx], age, lead


class Strategy(Protocol):
    name: str

    def reset(self) -> None: ...
    def decide(self, ctx: Context) -> Decision: ...
    def feedback(self, ctx: Context, decision: Decision, swept_power: Arr) -> None: ...


class _Base:
    name = "base"

    def __init__(self, refresh_every: int | None = None) -> None:
        self.refresh_every = refresh_every

    def reset(self) -> None:
        return None

    def feedback(self, ctx: Context, decision: Decision, swept_power: Arr) -> None:
        return None

    def decide(self, ctx: Context) -> Decision:
        raise NotImplementedError

    def _preamble(self, ctx: Context) -> Decision | None:
        pc = PolicyConfig(num_beams=ctx.cfg.num_beams)
        if ctx.cur < 0:
            return full_sweep(None, pc, "no_history")
        if self.refresh_every and ctx.j % self.refresh_every == 0:
            return full_sweep(None, pc, "refresh")
        return None


class FullSweep(_Base):
    name = "full_sweep"

    def decide(self, ctx: Context) -> Decision:
        n = ctx.cfg.num_beams
        return Decision(np.arange(n, dtype=np.int64), n, float("nan"), False, "")


class Hold(_Base):
    """Sample-and-hold (``n_neighbours`` = 0, K = 1) or hold + local sweep (K = 2n + 1) around the last served beam."""

    def __init__(self, n_neighbours: int = 0, refresh_every: int | None = None) -> None:
        super().__init__(refresh_every)
        self.n = n_neighbours
        self.name = "sample_and_hold" if n_neighbours == 0 else f"hold_local_n{n_neighbours}"
        if refresh_every:
            self.name += f"+refresh{refresh_every}"

    def decide(self, ctx: Context) -> Decision:
        pre = self._preamble(ctx)
        if pre is not None:
            return pre
        k = 2 * self.n + 1
        last = np.array([ctx.served[ctx.cur]], dtype=np.int64)
        beams = hold_ranking(last, ctx.cfg.num_beams)[0, :k].astype(np.int64)
        return Decision(beams, k, float("nan"), False, "")


class Adaptive(_Base):
    """Learned scores + adaptive K with fallback (``policy.decide``); optional drift monitor (kept across drives)."""

    def __init__(
        self, scorer: ScoreFn, policy: PolicyConfig, label: str = "adaptive_k", refresh_every: int | None = None,
        monitor: Monitor | None = None,
    ) -> None:
        super().__init__(refresh_every)
        self.scorer, self.policy, self.monitor = scorer, policy, monitor
        self.name = label + (f"+refresh{refresh_every}" if refresh_every else "")

    def decide(self, ctx: Context) -> Decision:
        pre = self._preamble(ctx)
        if pre is not None:
            return pre
        beams, pos, valid, age, lead = ctx.history()
        reason = validate_inputs(beams[lead:], pos[lead:], valid[lead:], age, self.policy, ctx.cfg.seq_len)
        if reason:
            return decide(None, self.policy, invalid_reason=reason)
        b, g = build_model_inputs(beams, pos, valid, ctx.cfg.seq_len, lead=lead)
        scores = self.scorer(b, g)
        force = "drift" if (self.monitor is not None and self.monitor.drifting) else ""
        return decide(scores, self.policy, force_reason=force)

    def feedback(self, ctx: Context, decision: Decision, swept_power: Arr) -> None:
        """Feed the monitor: inputs, confidence and the realised loss of the predicted top-1 among the swept beams."""
        if self.monitor is None or ctx.cur < 0 or decision.beams.size == 0 or not np.isfinite(decision.confidence):
            return
        _, pos, valid, _, _ = ctx.history()
        p_top1 = float(swept_power[0])  # the sweep set is ordered best-scored first
        loss = float(10.0 * np.log10(max(float(swept_power.max()), 1e-30) / max(p_top1, 1e-30)))
        step = float(np.hypot(*(pos[-1] - pos[-2]))) if len(pos) > 1 and valid[-1] and valid[-2] else float("nan")
        rng = float(np.hypot(*pos[-1])) if valid[-1] else float("nan")
        self.monitor.update({"range_m": rng, "step_m": step, "confidence": decision.confidence, "loss_db": loss})


@dataclass
class DriveResult:
    drive: str
    strategy: str
    n_frames: int
    n_eval: int  # link frames scored
    beams_swept: int
    loss_sum_db: float
    n_outage: int
    n_fallback: int
    n_refresh: int
    reasons: dict[str, int] = field(default_factory=dict)
    eval_frames: list[int] = field(default_factory=list)  # frame index of every scored (link) frame
    eval_loss: list[float] = field(default_factory=list)  # its dB loss against the oracle best beam
    eval_served: list[int] = field(default_factory=list)  # the beam served on every scored frame
    frame_swept: list[int] = field(default_factory=list)  # beams measured at every frame (E9 overhead masks)
    eval_covered: list[bool] = field(default_factory=list)  # E11: a swept beam within COVER_DB of the best (scored)

    @property
    def mean_overhead(self) -> float:
        return self.beams_swept / (self.n_frames * NUM_BEAMS) if self.n_frames else float("nan")

    @property
    def mean_loss_db(self) -> float:
        return self.loss_sum_db / self.n_eval if self.n_eval else float("nan")

    @property
    def outage_frac(self) -> float:
        return self.n_outage / self.n_eval if self.n_eval else float("nan")

    def as_dict(self) -> dict[str, Any]:
        return {"drive": self.drive, "strategy": self.strategy, "n_frames": self.n_frames, "n_eval": self.n_eval,
                "mean_overhead": self.mean_overhead, "mean_loss_db": self.mean_loss_db,
                "outage_frac": self.outage_frac, "n_fallback": self.n_fallback, "n_refresh": self.n_refresh,
                "reasons": dict(self.reasons)}


def replay_drive(drive: Drive, strategy: Strategy, cfg: ReplayConfig) -> DriveResult:
    """Closed-loop replay of one drive with one strategy."""
    t = len(drive)
    p = sanitize_powers(drive.powers)
    ok = valid_frames(drive.powers)
    best = np.max(np.where(np.isnan(p), -np.inf, p), axis=1)
    served = np.zeros(t, dtype=np.int64)
    err = None if cfg.meas_sigma_db == 0.0 else drive_seed(cfg, drive.name).normal(0.0, cfg.meas_sigma_db,
                                                                                     (t, cfg.num_beams))
    extra = int(getattr(strategy, "extra_measurements", 0))  # e.g. the wide beams of a hierarchical search
    strategy.reset()
    res = DriveResult(drive.name, strategy.name, t, 0, 0, 0.0, 0, 0, 0)
    for j in range(t):
        ctx = Context(drive, cfg, j, served, err)
        dec = strategy.decide(ctx)
        if dec.beams.size == 0 or dec.beams.min() < 0 or dec.beams.max() >= cfg.num_beams:
            raise ValueError(f"{strategy.name}: invalid sweep set at frame {j}")
        n_swept = int(dec.beams.size) + (extra if not dec.fallback else 0)
        res.beams_swept += n_swept
        res.frame_swept.append(n_swept)
        if dec.fallback:
            if dec.reason == "refresh":
                res.n_refresh += 1
            else:
                res.n_fallback += 1
                res.reasons[dec.reason] = res.reasons.get(dec.reason, 0) + 1
        if not ok[j]:  # nothing measurable this frame: keep the previous beam
            served[j] = served[j - 1] if j else int(dec.beams[0])
            continue
        swept_power = p[j, dec.beams]
        if not cfg.exact:
            swept_power = observe(swept_power, None if err is None else err[j, dec.beams], cfg)
        served[j] = int(dec.beams[int(np.argmax(swept_power))])
        strategy.feedback(ctx, dec, swept_power)
        if drive.link[j]:
            res.n_eval += 1
            loss = float(10.0 * np.log10(best[j] / p[j, served[j]]))
            res.loss_sum_db += loss
            res.eval_frames.append(j)
            res.eval_loss.append(loss)
            res.eval_served.append(int(served[j]))
            sw = p[j, dec.beams]
            top = np.max(np.where(np.isnan(sw), -np.inf, sw))
            res.eval_covered.append(bool(top >= best[j] * 10.0 ** (-COVER_DB / 10.0)))
            snr = 10.0 * np.log10(max(float(p[j, served[j]]), 1e-30) / cfg.noise_floor)
            res.n_outage += int(snr < cfg.link_db)
    return res


def pool(results: list[DriveResult]) -> dict[str, Any]:
    """Frame-weighted pooling of per-drive results for one strategy."""
    n = sum(r.n_frames for r in results)
    ne = sum(r.n_eval for r in results)
    return {
        "strategy": results[0].strategy, "n_drives": len(results), "n_frames": n, "n_eval": ne,
        "mean_overhead": sum(r.beams_swept for r in results) / (n * NUM_BEAMS) if n else float("nan"),
        "mean_loss_db": sum(r.loss_sum_db for r in results) / ne if ne else float("nan"),
        "outage_frac": sum(r.n_outage for r in results) / ne if ne else float("nan"),
        "n_fallback": sum(r.n_fallback for r in results), "n_refresh": sum(r.n_refresh for r in results),
    }


def compare(
    drives: list[Drive], strategies: list[Strategy], cfg: ReplayConfig,
) -> tuple[dict[str, list[DriveResult]], list[dict[str, Any]]]:
    """Replay every strategy over every drive; returns per-drive results and the pooled table."""
    per: dict[str, list[DriveResult]] = {}
    for s in strategies:
        per[s.name] = [replay_drive(d, s, cfg) for d in drives]
    return per, [pool(v) for v in per.values()]


def drives_from_table(table: Any, pass_uids: Arr | None = None) -> list[Drive]:
    """Split a ``FrameTable`` into drives (one per pass), optionally only the given passes."""
    uids = np.unique(table.pass_uid) if pass_uids is None else np.unique(pass_uids)
    out: list[Drive] = []
    for u in uids:
        m = table.pass_uid == u
        pos = np.asarray(table.pos_causal[m], np.float64)
        out.append(Drive(f"pass{int(u)}", table.powers[m].astype(np.float64), pos,
                         np.asarray(table.gps_valid[m], bool), np.asarray(table.t_s[m], np.float64),
                         np.asarray(table.link[m], bool)))
    return out
