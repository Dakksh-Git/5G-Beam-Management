"""FastAPI inference service: ONNX model + confidence policy + drift monitor.

* ``POST /predict``  window of past observations -> ranked beams to sweep, K, confidence, fallback flag.
  Malformed or stale observations (any JSON body) never raise: they return the FULL sweep, ``fallback: true``.
* ``POST /feedback`` after the sweep, the measured powers of the swept beams -> realised loss, fed to the monitor.
* ``GET /health``    liveness and model identity.
* ``GET /metrics``   request / fallback counts, latency histogram, K histogram, drift state.

Request body of ``/predict`` (history oldest first, the last entry is the newest observation; at most
``seq_len + 1`` entries)::

    {"beams": [12, 12, 13], "positions": [[3.1, 20.0], [3.4, 20.1], [3.8, 20.2]],
     "gps_valid": [true, true, true], "gps_age_s": 0.04}

``beams`` are the beams the system SERVED (best of what it swept); ``positions`` are metres east/north of the
base station. A beam-only model ignores positions.

Position frame: the E5 models were trained on positions rotated to the scenario's calibrated boresight
(``siteagnostic.rotate_positions`` with ``Calibration.boresight_rad``), not on raw east/north. Pass
``boresight_deg`` (the scenario's stored calibration, ``outputs/v2/e2b/e2_results.json`` -> ``calibration``) and the
service rotates the east/north positions itself. ``boresight_deg=None`` means the client already sends positions in
the model's frame (the tests' untrained models, or a client that applies the calibration).
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import Body, FastAPI
from pydantic import BaseModel

from beammgmt.v2.pipeline.siteagnostic import rotate_positions
from beammgmt.v2.pipeline.sites import SEQ_LEN

from .inputs import build_model_inputs
from .monitor import Monitor
from .policy import Decision, PolicyConfig, decide, validate_inputs
from .runtime import OnnxScorer

LATENCY_BUCKETS_MS: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0)


class PredictRequest(BaseModel):
    beams: list[Any] | None = None
    positions: list[Any] | None = None
    gps_valid: list[Any] | None = None
    gps_age_s: float | None = None


class FeedbackRequest(BaseModel):
    top1: int  # the beam the service ranked first
    swept: dict[str, float]  # beam id -> measured linear power, for the beams that were swept


def _json_safe(x: Any) -> Any:
    """NaN / inf are not valid JSON: map them to null."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_json_safe(v) for v in x]
    return x


class ServiceState:
    """Model, policy, monitor and counters behind the endpoints (thread-safe)."""

    def __init__(
        self, model_path: str | Path, policy: PolicyConfig, monitor: Monitor | None = None,
        seq_len: int = SEQ_LEN, model_name: str = "", boresight_deg: float | None = None,
    ) -> None:
        self.scorer = OnnxScorer(model_path)
        self.boresight_deg = boresight_deg
        # no monitor by default: E6 (docs/v2/experiments/E6_drift_monitor.md) did not validate one, so a drift
        # fallback is opt-in (pass a monitor, or --monitor in scripts/v2_serve.py)
        self.policy, self.monitor, self.seq_len = policy, monitor, seq_len
        self.model_name = model_name or Path(model_path).name
        self.lock = threading.Lock()  # counters and the monitor (its update is not thread-safe)
        self.n_requests = 0
        self.n_fallback = 0
        self.fallback_reasons: dict[str, int] = {}
        self.k_hist: dict[int, int] = {}
        self.lat_counts = [0] * (len(LATENCY_BUCKETS_MS) + 1)
        self.lat_sum_ms = 0.0
        self.started = time.time()

    def predict(self, req: PredictRequest) -> tuple[Decision, float]:
        t0 = time.perf_counter()
        reason = validate_inputs(req.beams, req.positions, req.gps_valid, req.gps_age_s, self.policy, self.seq_len)
        dec: Decision
        if reason:
            dec = decide(None, self.policy, invalid_reason=reason)
        else:
            assert req.beams is not None
            pos: Any = req.positions if self.policy.requires_gps else [[0.0, 0.0]] * len(req.beams)
            valid: Any = req.gps_valid if self.policy.requires_gps else [True] * len(req.beams)
            flags = [bool(v) for v in valid]
            if self.policy.requires_gps and self.boresight_deg is not None:
                pos = rotate_positions(np.asarray(pos, dtype=np.float64), np.asarray(flags, dtype=bool),
                                       math.radians(self.boresight_deg)).tolist()
            b, g = build_model_inputs([int(x) for x in req.beams], pos, flags, self.seq_len)
            scores = self.scorer(b, g)
            with self.lock:
                force = "drift" if self.monitor is not None and self.monitor.drifting else ""
            dec = decide(scores, self.policy, force_reason=force)
            has_track = req.positions is not None and len(req.positions) > 1
            if self.monitor is not None and has_track and np.isfinite(dec.confidence):
                p = np.nan_to_num(np.asarray(req.positions, dtype=np.float64))
                with self.lock:
                    self.monitor.update({"range_m": float(np.hypot(*p[-1])),
                                         "step_m": float(np.hypot(*(p[-1] - p[-2]))),
                                         "confidence": dec.confidence})
        ms = (time.perf_counter() - t0) * 1e3
        with self.lock:
            self.n_requests += 1
            if dec.fallback:
                self.n_fallback += 1
                self.fallback_reasons[dec.reason] = self.fallback_reasons.get(dec.reason, 0) + 1
            self.k_hist[dec.k] = self.k_hist.get(dec.k, 0) + 1
            self.lat_counts[int(np.searchsorted(LATENCY_BUCKETS_MS, ms, side="left"))] += 1
            self.lat_sum_ms += ms
        return dec, ms

    def feedback(self, fb: FeedbackRequest) -> dict[str, Any]:
        powers = {int(k): float(v) for k, v in fb.swept.items()}
        if fb.top1 not in powers or not powers or min(powers.values()) < 0:
            return {"accepted": False, "reason": "top1 not among swept beams or negative power"}
        best = max(powers.values())
        loss = float(10.0 * np.log10(max(best, 1e-30) / max(powers[fb.top1], 1e-30)))
        if self.monitor is None:
            return {"accepted": True, "loss_db": loss, "drifting": False, "monitor": "off"}
        with self.lock:
            self.monitor.update({"loss_db": loss})
            drifting = self.monitor.drifting
        return {"accepted": True, "loss_db": loss, "drifting": drifting}

    def metrics(self) -> dict[str, Any]:
        with self.lock:
            edges = [*LATENCY_BUCKETS_MS, math.inf]
            cum, acc = [], 0
            for c in self.lat_counts:
                acc += c
                cum.append(acc)
            return {
                "requests": self.n_requests, "fallbacks": self.n_fallback,
                "fallback_rate": self.n_fallback / self.n_requests if self.n_requests else None,
                "fallback_reasons": dict(self.fallback_reasons),
                "k_histogram": {str(k): v for k, v in sorted(self.k_hist.items())},
                "latency_ms": {"buckets_le": [("inf" if math.isinf(e) else e) for e in edges], "cumulative": cum,
                               "sum": self.lat_sum_ms, "count": self.n_requests},
                "drift": (_json_safe(self.monitor.snapshot()) if self.monitor is not None
                          else {"enabled": False, "drifting": False}),
                "uptime_s": time.time() - self.started,
            }


def create_app(
    model_path: str | Path, policy: PolicyConfig | None = None, monitor: Monitor | None = None,
    seq_len: int = SEQ_LEN, model_name: str = "", boresight_deg: float | None = None,
) -> FastAPI:
    """Build the app around an ONNX file. ``policy.requires_gps`` must match the exported model's inputs.
    ``boresight_deg``: see the module docstring (position frame)."""
    pol = policy or PolicyConfig()
    state = ServiceState(model_path, pol, monitor, seq_len, model_name, boresight_deg)
    app = FastAPI(title="beam-prediction service", version="0.1")
    app.state.service = state

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model": state.model_name, "inputs": state.scorer.input_names,
                "num_beams": pol.num_beams, "seq_len": seq_len, "monitor": state.monitor is not None,
                "positions": (f"east/north, rotated by boresight {state.boresight_deg:.2f} deg"
                              if state.boresight_deg is not None else "model frame (no rotation)"),
                "drifting": state.monitor is not None and state.monitor.drifting}

    @app.post("/predict")
    def predict(body: Any = Body(default=None)) -> dict[str, Any]:  # noqa: B008
        # any JSON shape is accepted: a body that does not parse into a request is invalid input => full sweep
        try:
            req = PredictRequest.model_validate(body)
        except ValueError:
            req = PredictRequest(beams=[])
        dec, ms = state.predict(req)
        resp: dict[str, Any] = _json_safe({"beams": [int(b) for b in dec.beams], "k": dec.k,
                                           "confidence": dec.confidence, "fallback": dec.fallback,
                                           "reason": dec.reason, "latency_ms": ms})
        return resp

    @app.post("/feedback")
    def feedback(fb: FeedbackRequest) -> dict[str, Any]:
        out: dict[str, Any] = _json_safe(state.feedback(fb))
        return out

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        return state.metrics()

    return app
