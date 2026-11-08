"""Exploratory (2026-11-08): soft labels vs label smoothing vs hard targets (docs/EXPLORATORY_RESULTS.md section 5).

Reads outputs/soft_labels/s{n}/rescored_{hard,mix,ls}_frames.npz (labels tf_gps_<arm>, tf_beam_<arm>) and scores
them frame by frame on the same folds (scripts/compare_models.per_frame_scores). Contrasts per scenario, horizon
and model, pass-level (compare_models.pass_stats):
  primary  mix - ls   (does the power information help beyond the same smoothing mass?)
  primary  mix - hard
  context  ls  - hard
on link-frame dB loss (lower is better) and top-1 over all frames (higher is better).
Reading rule (pre-registered): a soft-label benefit is claimed only where mix beats ls.

Sanity: the retrained `hard` arm is also compared with the reference hard run of the same scenario
(S9/S31: rescored_v2g_a, same device; S32-S34: rescored_conf_a, GPU vs this CPU run), to show how much
run-to-run / device noise there is.

    PYTHONPATH="src;scripts" python scripts/soft_label_analysis.py 9 31
"""

import argparse
import json
from pathlib import Path

import numpy as np

from compare_models import pass_stats, per_frame_scores

SC = {"9": "scenario9.csv", "31": "scenario31_dev.csv", "32": "scenario32_dev.csv", "33": "scenario33_dev.csv",
      "34": "scenario34.csv"}
REF = {"9": ("outputs/crossval", "v2g"), "31": ("outputs/crossval_s31", "v2g"), "32": ("outputs/crossval_s32", "conf"),
       "33": ("outputs/crossval_s33", "conf"), "34": ("outputs/crossval_s34", "conf")}
CONTRASTS = (("mix", "ls", "primary"), ("mix", "hard", "primary"), ("ls", "hard", "context"))
MODELS = ("tf_gps", "tf_beam")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenarios", nargs="+")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out or f"outputs/soft_labels/analysis_s{'_'.join(args.scenarios)}.json")
    rng = np.random.default_rng(0)
    rows = []
    for n in args.scenarios:
        d = Path(f"outputs/soft_labels/s{n}")
        arm_npz = {a: np.load(d / f"rescored_{a}_frames.npz") for a in ("hard", "mix", "ls")}
        ref_dir, tag = REF[n]
        ref = np.load(Path(ref_dir) / f"rescored_{tag}_a_frames.npz")
        npz = {f"{m}_{a}": z for a, z in arm_npz.items() for m in MODELS}
        npz.update({f"{m}_{tag}": ref for m in MODELS})
        for h in (1, 5):
            cache, groups, link, _ = per_frame_scores(f"data/raw/deepsense6g/scenario{n}", SC[n], h, npz, seeds=3)
            allf = np.ones(len(link), bool)
            print(f"\n== S{n} h{h}  ({len(np.unique(groups))} passes, {int(link.sum())} link frames)")
            for m in MODELS:
                means = {a: {"top1_all": float(cache[f"{m}_{a}"]["top1"].mean()),
                             "db_link": float(cache[f"{m}_{a}"]["db"][link].mean())} for a in ("hard", "mix", "ls", tag)}
                print(f"  {m:8} " + "  ".join(f"{a} top1 {100 * v['top1_all']:.2f} dB {v['db_link']:.3f}"
                                              for a, v in means.items()))
                rows.append({"scenario": n, "horizon": h, "model": m, "means": means})
                for a, b, kind in CONTRASTS + (("hard", tag, "sanity"),):
                    for metric, mask in (("db", link), ("top1", allf)):
                        diff = cache[f"{m}_{a}"][metric][mask] - cache[f"{m}_{b}"][metric][mask]
                        if metric == "top1":
                            diff = 100 * diff
                        obs, lo, hi, p, n_pass = pass_stats(diff, groups[mask], rng, n_boot=10000)
                        unit = "dB (link)" if metric == "db" else "pts top-1"
                        print(f"    {kind:7} {a:>4} - {b:<4} {obs:+.3f} [{lo:+.3f}, {hi:+.3f}] p {p:.4f}  {unit}")
                        rows.append({"scenario": n, "horizon": h, "model": m, "a": a, "b": b, "kind": kind,
                                     "metric": metric, "diff": obs, "ci": [lo, hi], "p": p, "passes": n_pass})
    out.write_text(json.dumps(rows, indent=1, default=float))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
