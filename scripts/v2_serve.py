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

from beammgmt.v2.deploy.monitor import DriftMonitor, LossMonitor, Monitor, MonitorConfig
from beammgmt.v2.deploy.policy import PolicyConfig
from beammgmt.v2.deploy.runtime import OnnxScorer
from beammgmt.v2.deploy.service import create_app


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
    ap.add_argument("--calibration-file", default=str(Path(__file__).resolve().parents[1] / "outputs" / "v2" / "e2b"
                                                     / "e2_results.json"))
    a = ap.parse_args()
    needs_gps = "gps" in OnnxScorer(a.model).input_names
    boresight: float | None = a.boresight_deg
    if a.scenario:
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
    uvicorn.run(create_app(a.model, policy, monitor, boresight_deg=boresight if needs_gps else None),
                host=a.host, port=a.port)


if __name__ == "__main__":
    main()
