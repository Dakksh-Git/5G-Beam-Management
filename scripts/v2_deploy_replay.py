"""Closed-loop replay comparison on the held-out S34 drives of fold 0 (Delta = 0.1 s, lag 1 frame).

Uses the ONNX models written by scripts/v2_export.py (their training excluded these passes).

    python scripts/v2_deploy_replay.py --models outputs/v2/deploy --out outputs/v2/deploy/replay_report.json
"""

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np

from beammgmt.v2.deploy.monitor import DriftMonitor, MonitorConfig
from beammgmt.v2.deploy.policy import PolicyConfig
from beammgmt.v2.deploy.replay import Adaptive, FullSweep, Hold, ReplayConfig, Strategy, compare, drives_from_table
from beammgmt.v2.deploy.runtime import OnnxScorer
from beammgmt.v2.eval.metrics import noise_floor
from beammgmt.v2.pipeline.features import make_windows
from beammgmt.v2.pipeline.folds import make_folds
from beammgmt.v2.pipeline.sites import load_site_table

log = logging.getLogger("v2_deploy_replay")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="outputs/v2/deploy")
    ap.add_argument("--out", default="outputs/v2/deploy/replay_report.json")
    ap.add_argument("--variant", default="int8", choices=["int8", "onnx"])
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    table = load_site_table("S34")
    ws = make_windows(table, 0.1)
    fd = make_folds(ws)[0]
    drives = drives_from_table(table, np.unique(ws.pass_ids[fd.test]))
    cfg = ReplayConfig(noise_floor=noise_floor(table.powers), lag=1)
    log.info("%d held-out drives, %d frames", len(drives), sum(len(d) for d in drives))

    # monitor reference for the input streams: range and per-frame step of the TRAINING passes (confidence and the
    # realised loss collect their own reference from the first 150 closed-loop samples)
    tr = drives_from_table(table, np.unique(ws.pass_ids[fd.train]))
    train_ref = {
        "range_m": np.concatenate([np.hypot(*d.pos.T)[d.gps_valid] for d in tr]),
        "step_m": np.concatenate([np.hypot(*np.diff(d.pos, axis=0).T)[d.gps_valid[1:] & d.gps_valid[:-1]] for d in tr]),
    }
    strategies: list[Strategy] = [FullSweep(), Hold(0), Hold(2), Hold(2, refresh_every=20)]
    ops = {"A": PolicyConfig(mass=0.9, k_max=16, min_conf=0.15), "B": PolicyConfig(mass=0.95, k_max=24, min_conf=0.10),
           "C": PolicyConfig(mass=0.8, k_max=8, min_conf=0.25)}
    for name in ("tf_gps", "tf_beam_gps"):
        path = Path(a.models) / (f"{name}.int8.onnx" if a.variant == "int8" else f"{name}.onnx")
        sc = OnnxScorer(path)
        for tag, pol in ops.items():
            strategies.append(Adaptive(sc, pol, f"{name}:adaptive_{tag}"))
        strategies.append(Adaptive(sc, ops["A"], f"{name}:adaptive_A", refresh_every=20))
        # flag on the realised loss only: PSI on range / speed against the pooled training reference false-alarms
        # on 300-frame windows (a drive is non-stationary in range; see docs/v2/DEPLOYMENT.md), so they are only reported
        for label, flags in (("loss", ("loss_db",)), ("inputs+loss", ("range_m", "step_m", "loss_db"))):
            mon = DriftMonitor(MonitorConfig(reference_size=150, window=300, n_bins=5, check_every=25, flag_streams=flags))
            mon.set_reference(train_ref)
            strategies.append(Adaptive(sc, ops["A"], f"{name}:adaptive_A+monitor[{label}]", monitor=mon))
    per, pooled = compare(drives, strategies, cfg)
    for r in pooled:
        log.info("%-34s overhead %.3f  loss %.2f dB  outage %.3f  fallbacks %d  refreshes %d", r["strategy"],
                 r["mean_overhead"], r["mean_loss_db"], r["outage_frac"], r["n_fallback"], r["n_refresh"])
    rep: dict[str, Any] = {
        "note": "engineering replay on an untuned small-budget model; held-out fold-0 passes of S34, lag 1 frame",
        "model_variant": a.variant, "n_drives": len(drives), "policy_operating_points": {k: vars(v) for k, v in ops.items()},
        "pooled": pooled, "per_drive": {k: [r.as_dict() for r in v] for k, v in per.items()},
    }
    Path(a.out).write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
