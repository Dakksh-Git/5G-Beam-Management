"""Pass-level paired comparison of BM-Case2 closed-loop arms (per-frame files of crossval_case2 --frames-dir).

An arm is `config@metric`, metric = m0 / m1 / m2 / m4 (Set B + top-M measured, serve the strongest)
or `refine` (Set B + a +/- r window). Seeds are averaged per frame first; frames inside a drive pass
are correlated, so the 95% CI resamples whole passes and the p-value is a paired sign-flip test over
passes (scripts/compare_models.pass_stats). Reports the dB-loss difference A - B on all and link frames.

    python scripts/compare_case2.py --frames-dir outputs/crossval_s31/frames_case2 \\
        --pair c2_rsrp_gps_k8@m2:setb_now_k8@m2 --pair c2_rsrp_gps_k8@m2:refine_now_k8@refine
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from compare_models import pass_stats


def load_arm(frames_dir: Path, arm: str, horizon: int, folds: int):
    """Per-frame dB loss over all folds (seeds averaged), with pass ids and link flags."""
    config, metric = arm.split("@")
    key = "loss_refine" if metric == "refine" else f"loss_{metric}"
    loss, groups, link = [], [], []
    for f in range(folds):
        files = sorted(frames_dir.glob(f"{config}_h{horizon}_f{f}_s*.npz"))
        files = [p for p in files if re.fullmatch(rf"{re.escape(config)}_h{horizon}_f{f}_s\d+\.npz", p.name)]
        if not files:
            raise SystemExit(f"{arm} h{horizon} fold {f}: no frames files in {frames_dir}")
        zs = [np.load(p) for p in files]
        loss.append(np.mean([z[key] for z in zs], axis=0))
        groups.append(zs[0]["groups"])
        link.append(zs[0]["link"])
    return np.concatenate(loss), np.concatenate(groups), np.concatenate(link), len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--pair", action="append", required=True, help="A:B with A, B = config@metric; reports A - B")
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 5])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    fdir = Path(args.frames_dir)
    rng = np.random.default_rng(0)
    rows = []
    for h in args.horizons:
        print(f"\n== h{h}: closed-loop dB loss A - B, pass-level 95% bootstrap CI and sign-flip p ==")
        for pair in args.pair:
            a, b = pair.split(":")
            la, ga, link, sa = load_arm(fdir, a, h, args.folds)
            lb, gb, _, sb = load_arm(fdir, b, h, args.folds)
            assert np.array_equal(ga, gb), "arms cover different frames"
            for stratum, mask in (("all", np.ones(len(la), bool)), ("link", link.astype(bool))):
                obs, lo, hi, p, n_pass = pass_stats(la[mask] - lb[mask], ga[mask], rng)
                print(f"  {a} - {b} {stratum:4}: {obs:+.4f} dB CI [{lo:+.4f}, {hi:+.4f}] p={p:.4f} "
                      f"({n_pass} passes; A {la[mask].mean():.4f} [{sa} seeds], B {lb[mask].mean():.4f} [{sb}])")
                rows.append({"horizon": h, "a": a, "b": b, "stratum": stratum, "diff_db": obs, "ci": [lo, hi], "p": p,
                             "passes": n_pass, "a_mean": float(la[mask].mean()), "b_mean": float(lb[mask].mean())})
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
