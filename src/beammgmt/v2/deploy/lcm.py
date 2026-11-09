"""Model life-cycle management: a JSON sidecar per ONNX model, an applicability check at load, the fallback ladder.

Sidecar ``<model>.onnx.json`` (schema ``beammgmt.lcm/1``, written by ``scripts/v2_lcm_sidecars.py``):

* identity: ``model_id`` (first 16 hex of the file SHA-256), ``file_sha256``, ``arch``, ``inputs``, ``seq_len``,
  ``gps_dim``, ``num_beams``, ``horizon_s``, ``codebook``;
* scope: ``site`` and, per scenario of the site, the calibration (``theta_deg``, ``a``, ``b``, ``boresight_deg``) and
  the tracker gain chosen on its adaptation passes;
* provenance: training protocol and passes, the data-manifest SHA-256, the code commit, the parity report;
* validation: the evaluated closed-loop losses at the site and the recommended policy.

``check`` lists every reason a model must not be served for a request (wrong file, codebook, window, inputs, or a
scenario outside the model's site). ``select_level`` walks the ladder hybu -> model -> tracker -> hold: a model that
fails its check is never served, but the scenario's calibration can still drive the non-learned tracker.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .tracking import Geometry

__all__ = ["SCHEMA", "Applicability", "check", "file_sha256", "geometry_for", "load", "select_level", "sidecar_path",
           "write"]

SCHEMA = "beammgmt.lcm/1"
REQUIRED = ("schema", "model_id", "file_sha256", "arch", "inputs", "seq_len", "gps_dim", "num_beams", "horizon_s",
            "site", "scenarios")


def sidecar_path(model: str | Path) -> Path:
    return Path(str(model) + ".json")


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(model: str | Path, meta: dict[str, Any]) -> Path:
    sha = file_sha256(model)
    doc = {"schema": SCHEMA, "model_id": sha[:16], "file_sha256": sha, **meta}
    missing = [k for k in REQUIRED if k not in doc]
    if missing:
        raise ValueError(f"sidecar fields missing: {missing}")
    p = sidecar_path(model)
    p.write_text(json.dumps(doc, indent=1, sort_keys=True))
    return p


def load(model: str | Path) -> dict[str, Any] | None:
    p = sidecar_path(model)
    return dict(json.loads(p.read_text())) if p.exists() else None


@dataclass
class Applicability:
    ok: bool
    reasons: list[str]

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "reasons": list(self.reasons)}


def check(sidecar: dict[str, Any] | None, model: str | Path, input_names: list[str], scenario: str | None,
          num_beams: int, seq_len: int, gps_dim: int, verify_hash: bool = True) -> Applicability:
    """Every reason the model must not serve ``scenario`` (an empty list = applicable)."""
    if sidecar is None:
        return Applicability(False, ["no sidecar"])
    r: list[str] = []
    if sidecar.get("schema") != SCHEMA:
        r.append(f"schema {sidecar.get('schema')!r} != {SCHEMA}")
    r += [f"sidecar field missing: {k}" for k in REQUIRED if k not in sidecar]
    if r:
        return Applicability(False, r)
    if verify_hash and file_sha256(model) != sidecar["file_sha256"]:
        r.append("model file does not match the sidecar hash")
    if int(sidecar["num_beams"]) != num_beams:
        r.append(f"codebook size {sidecar['num_beams']} != {num_beams}")
    if int(sidecar["seq_len"]) != seq_len:
        r.append(f"window {sidecar['seq_len']} != {seq_len}")
    if sorted(sidecar["inputs"]) != sorted(input_names):
        r.append(f"inputs {sidecar['inputs']} != graph inputs {input_names}")
    if "gps" in input_names and int(sidecar["gps_dim"]) != gps_dim:
        r.append(f"gps_dim {sidecar['gps_dim']} != {gps_dim}")
    if scenario is None:
        r.append("no scenario given (the model is site-specific)")
    elif scenario not in sidecar["scenarios"]:
        scs = ", ".join(sidecar["scenarios"])
        r.append(f"scenario {scenario} is outside the model's site {sidecar['site']} ({scs})")
    return Applicability(not r, r)


def geometry_for(cal: dict[str, Any] | None) -> tuple[Geometry, float] | None:
    """(tracker geometry, tracker gain) from one scenario's calibration entry, or None if it is incomplete."""
    if not cal:
        return None
    try:
        g = Geometry(math.radians(float(cal["theta_deg"])), float(cal["b"]), float(cal["a"]),
                     math.radians(float(cal["boresight_deg"])))
        alpha = float(cal.get("tracker_alpha", 0.3))
    except (KeyError, TypeError, ValueError):
        return None
    vals = (g.theta, g.b, g.a, g.boresight, alpha)
    return (g, alpha) if all(math.isfinite(v) for v in vals) else None


def select_level(model_ok: bool, has_geometry: bool, requested: str = "hybu") -> str:
    """The highest ladder level at or below ``requested`` that the loaded artefacts support."""
    ladder = ["hybu", "model", "tracker", "hold"]
    start = ladder.index(requested) if requested in ladder else 0
    for lv in ladder[start:]:
        if lv == "hybu" and model_ok and has_geometry:
            return lv
        if lv == "model" and model_ok:
            return lv
        if lv == "tracker" and has_geometry:
            return lv
        if lv == "hold":
            return lv
    return "hold"
