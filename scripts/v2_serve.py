"""Run the beam-prediction service (ONNX + confidence policy + drift monitor).

    python scripts/v2_serve.py --model outputs/v2/deploy/tf_beam_gps.int8.onnx --port 8000
    curl -X POST localhost:8000/predict -H 'content-type: application/json' \
         -d '{"beams":[10,11,11],"positions":[[3,20],[3.4,20],[3.9,20]],"gps_valid":[true,true,true],"gps_age_s":0.05}'

A beam-only model (no "gps" input in the graph) is detected from the file and served with ``requires_gps=False``.

The drift monitor is OFF by default (E6, docs/v2/experiments/E6_drift_monitor.md). ``--monitor loss`` turns on the
LossMonitor (windowed observable loss, 1.0 / 0.5 dB), validated against a simulated array rotation in E6b
(E6b_monitor_fault.md: 6 of 8 sites; partial rescue, 13-19 pp more overhead while active) and the recommended opt-in.
``--monitor psi`` is the original DriftMonitor flagging on the realised loss; it is not validated.
"""

import argparse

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
    ap.add_argument("--monitor", choices=("off", "loss", "psi"), default="off", help="drift fallback; loss = validated opt-in (E6b), psi = unvalidated")
    a = ap.parse_args()
    needs_gps = "gps" in OnnxScorer(a.model).input_names
    policy = PolicyConfig(mass=a.mass, k_max=a.k_max, min_conf=a.min_conf, max_gps_age_s=a.max_gps_age,
                          requires_gps=needs_gps)
    monitor: Monitor | None = None
    if a.monitor == "loss":
        monitor = LossMonitor()
    elif a.monitor == "psi":
        monitor = DriftMonitor(MonitorConfig(flag_streams=("loss_db",)))
    uvicorn.run(create_app(a.model, policy, monitor), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
