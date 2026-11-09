"""Run the beam-prediction service (ONNX + confidence policy + drift monitor).

    python scripts/v2_serve.py --model outputs/v2/e5/models/S34/ft_2_seed0.int8.onnx --scenario S34 --port 8000
    curl -X POST localhost:8000/predict -H 'content-type: application/json' \
         -d '{"beams":[10,11,11],"positions":[[3,20],[3.4,20],[3.9,20]],"gps_valid":[true,true,true],"gps_age_s":0.05}'

A beam-only model (no "gps" input in the graph) is detected from the file and served with ``requires_gps=False``.

Positions are sent as metres east/north of the base station. A GPS model was trained on positions rotated to its
scenario's calibrated boresight, so it needs that calibration: ``--scenario S34`` reads it from
``outputs/v2/e2b/e2_results.json``, ``--boresight-deg`` gives it directly, and ``--positions-in-model-frame`` declares
that the client applies it. A GPS model started with none of these refuses to start (a silent frame mismatch is a
larger fault than the 30 deg rotation tested in E6b).

Life-cycle management (deploy.lcm): a model with a sidecar (``<model>.json``, scripts/v2_lcm_sidecars.py) is
checked at start: file hash, codebook, window, inputs, and that ``--scenario`` lies inside the model's site. The
per-UE API (/ue/{id}/decide, /ue/{id}/report) then runs the highest level of the ladder the artefacts support:
``--policy hybu`` (default, the E8 union hybrid: model + the scenario's tracker) -> model -> tracker -> hold +/-1 +
refresh 10. A model that fails its check is never served (``/predict`` answers with a full sweep), but the scenario's
calibration still drives the tracker. ``--require-sidecar`` refuses to serve an unmanaged model at all.

The drift monitor is OFF by default (E6, docs/v2/experiments/E6_drift_monitor.md). ``--monitor loss`` turns on the
LossMonitor (windowed observable loss, 1.0 / 0.5 dB). E6b (E6b_monitor_fault.md, a simulated 30 deg calibration
error) met its pre-registered rule at 6 of 8 sites, but at one of them the fault had not raised the loss, so it rescued
5; the rescue is partial and costs 13-19 pp more overhead while active, and no overhead-matched control was run
(docs/v2/REVIEW_20261109.md). Treat it as an experimental opt-in.
``--monitor psi`` is the original DriftMonitor flagging on the realised loss; it is not validated.
"""

import argparse
import json
import sys
from pathlib import Path

import uvicorn

from beammgmt.v2.deploy import lcm
from beammgmt.v2.deploy.inputs import gps_dim
from beammgmt.v2.deploy.monitor import DriftMonitor, LossMonitor, Monitor, MonitorConfig
from beammgmt.v2.deploy.policy import PolicyConfig
from beammgmt.v2.deploy.runtime import OnnxScorer
from beammgmt.v2.deploy.service import SessionSetup, create_app
from beammgmt.v2.pipeline.sites import SEQ_LEN


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--mass", type=float, default=0.9)
    ap.add_argument("--k-max", type=int, default=16)
    ap.add_argument("--min-conf", type=float, default=0.15)
    ap.add_argument("--max-gps-age", type=float, default=0.5)
    ap.add_argument("--monitor", choices=("off", "loss", "psi"), default="off",
                    help="drift fallback; loss = opt-in tested in E6b, psi = unvalidated")
    frame = ap.add_mutually_exclusive_group()
    frame.add_argument("--scenario", help="scenario id (e.g. S34): use its stored boresight calibration")
    frame.add_argument("--boresight-deg", type=float, help="calibrated boresight bearing of the BS, degrees")
    frame.add_argument("--positions-in-model-frame", action="store_true",
                       help="the client already sends positions rotated to the calibrated boresight")
    ap.add_argument("--policy", choices=("hybu", "model", "tracker", "hold"), default="hybu",
                    help="per-UE policy to aim for; the life-cycle ladder steps down when an artefact is missing")
    ap.add_argument("--k", type=int, default=3, help="beams swept per frame by the per-UE policy")
    ap.add_argument("--require-sidecar", action="store_true", help="refuse a model without a life-cycle sidecar")
    ap.add_argument("--cors", nargs="*", default=["http://127.0.0.1:8791", "http://localhost:8791"],
                    help="browser origins allowed to call the API (the demo's live mode); none: no CORS")
    ap.add_argument("--calibration-file", default=str(Path(__file__).resolve().parents[1] / "outputs" / "v2" / "e2b"
                                                     / "e2_results.json"))
    a = ap.parse_args()
    names = OnnxScorer(a.model).input_names
    needs_gps = "gps" in names
    boresight: float | None = a.boresight_deg
    sidecar = lcm.load(a.model)
    if sidecar is None and a.require_sidecar:
        sys.exit(f"no life-cycle sidecar {lcm.sidecar_path(a.model)} (scripts/v2_lcm_sidecars.py)")
    appl = lcm.check(sidecar, a.model, names, a.scenario, 64, SEQ_LEN, gps_dim()) if sidecar is not None else None
    model_ok = appl.ok if appl is not None else True
    cal = sidecar["scenarios"].get(a.scenario) if sidecar is not None and a.scenario else None
    geo = lcm.geometry_for(cal)
    if cal is not None and boresight is None:
        boresight = float(cal["boresight_deg"])
    if a.scenario and boresight is None:
        cal = json.loads(Path(a.calibration_file).read_text())["calibration"]
        if a.scenario not in cal:
            sys.exit(f"no calibration for scenario {a.scenario} in {a.calibration_file}")
        boresight = float(cal[a.scenario]["boresight_deg"])
    if needs_gps and boresight is None and not a.positions_in_model_frame:
        sys.exit("this model takes GPS: give --scenario, --boresight-deg or --positions-in-model-frame")
    policy = PolicyConfig(mass=a.mass, k_max=a.k_max, min_conf=a.min_conf, max_gps_age_s=a.max_gps_age,
                          requires_gps=needs_gps)
    monitor: Monitor | None = None
    if a.monitor == "loss":
        monitor = LossMonitor()
    elif a.monitor == "psi":
        monitor = DriftMonitor(MonitorConfig(flag_streams=("loss_db",)))
    level = lcm.select_level(model_ok, geo is not None, a.policy)
    info = {"managed": sidecar is not None, "applicability": appl.as_dict() if appl is not None else None,
            "model_id": sidecar.get("model_id") if sidecar else None, "site": sidecar.get("site") if sidecar else None,
            "scenario": a.scenario, "recommended_policy": sidecar.get("recommended_policy") if sidecar else None,
            "requested_policy": a.policy, "level": level}
    print(f"life-cycle: {json.dumps(info)}", flush=True)
    setup = SessionSetup(level, a.k, geo[0] if geo else None, geo[1] if geo else 0.3, info)
    rotate = boresight if (needs_gps or geo is not None) else None
    uvicorn.run(create_app(a.model, policy, monitor, boresight_deg=rotate, session=setup, cors_origins=a.cors or None),
                host=a.host, port=a.port)


if __name__ == "__main__":
    main()
