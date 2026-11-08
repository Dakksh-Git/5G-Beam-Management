"""Exploratory (2026-11-08): does gated GPS + camera fusion avoid the camera's harm on the new sites?

gate_gps_cam (outputs/gate/s{n}, run_unit.ps1 gate_s*) has a GPS branch and a camera branch with a learned
per-sample gate. It is compared, frame by frame, with the reference runs on the same folds, recipe, budget
grid and camera features (_camprob_oof_fold):
  S32-S34: outputs/crossval_s{n}/rescored_conf_{a,b}_frames.npz (the confirmatory runs, labels *_conf)
  S31, S9: outputs/crossval_s31/ and outputs/crossval/ rescored_v2g_{a,b}_frames.npz (labels *_v2g)
Contrasts (pass-level, scripts/compare_models.pass_stats): gate - tf_gps (does the gate lose GPS's lead?),
gate - tf_all_camprob (early fusion), gate - tf_image_camprob (camera only).

    PYTHONPATH="src;scripts" python scripts/gate_analysis.py 34 33 32 31 9
"""

import argparse
import json
from pathlib import Path

import numpy as np

from compare_models import pass_stats, per_frame_scores

SC = {"9": "scenario9.csv", "31": "scenario31_dev.csv", "32": "scenario32_dev.csv", "33": "scenario33_dev.csv",
      "34": "scenario34.csv"}
GATE = "gate_gps_cam_gate"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenarios", nargs="+")
    ap.add_argument("--out", default="outputs/gate/gate_analysis.json")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    rows = []
    for n in args.scenarios:
        base, tag = (Path("outputs/crossval_s" + n), "conf") if n in ("32", "33", "34") else \
            (Path("outputs/crossval_s31") if n == "31" else Path("outputs/crossval"), "v2g")
        ref = {k: np.load(base / f"rescored_{tag}_{k}_frames.npz") for k in ("a", "b")}
        gate = np.load(f"outputs/gate/s{n}/rescored_gate_frames.npz")
        npz = {GATE: gate, f"tf_gps_{tag}": ref["a"], f"tf_beam_{tag}": ref["a"],
               f"tf_all_camprob_{tag}": ref["b"], f"tf_image_camprob_{tag}": ref["b"]}
        for h in (1, 5):
            cache, groups, link, _ = per_frame_scores(f"data/raw/deepsense6g/scenario{n}", SC[n], h, npz, seeds=3)
            means = {lab: {"top1_all": float(c["top1"].mean()), "db_link": float(c["db"][link].mean())} for lab, c in cache.items()}
            print(f"\n== S{n} h{h}  " + "  ".join(f"{lab.rsplit('_', 1)[0]} top1 {100 * m['top1_all']:.1f} dB {m['db_link']:.3f}"
                                                  for lab, m in means.items()))
            for other in ("tf_gps", "tf_all_camprob", "tf_image_camprob", "tf_beam"):
                b = f"{other}_{tag}"
                for metric, mask in (("db", link), ("top1", np.ones(len(link), bool))):
                    d = cache[GATE][metric][mask] - cache[b][metric][mask]
                    if metric == "top1":
                        d = 100 * d
                    obs, lo, hi, p, n_pass = pass_stats(d, groups[mask], rng, n_boot=10000)
                    unit = "dB (link)" if metric == "db" else "pts top-1"
                    print(f"   gate - {other:17} {obs:+.3f} [{lo:+.3f}, {hi:+.3f}] p {p:.4f}  {unit}")
                    rows.append({"scenario": n, "horizon": h, "a": GATE, "b": b, "metric": metric, "diff": obs,
                                 "ci": [lo, hi], "p": p, "passes": n_pass})
            rows.append({"scenario": n, "horizon": h, "means": means})
    Path(args.out).write_text(json.dumps(rows, indent=1, default=float))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
