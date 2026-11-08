"""Exploratory: does the camera's advantage on S9 survive at the new scenarios' training-set size?

S9 (136 passes) is where the camera was the best input; S32/S34 train on about 12/25 passes per
fold. outputs/run_s9_small_*.ps1 retrain the WHOLE camera pipeline (cross-fitted fine-tune,
camera log-probs, sequence models) on N training passes per fold, N = 12, 25, 50, plus a
full-data reference on the same recipe. Validation folds are S9's usual ones for every N, so the
per-frame comparisons pair across N.

    PYTHONPATH="src;scripts" python scripts/s9_small_data.py n12 n25 n50 full
"""

import argparse
import json
from pathlib import Path

import numpy as np

from compare_models import pass_stats, per_frame_scores

SC = ("data/raw/deepsense6g/scenario9", "scenario9.csv")
CONTRASTS = [("tf_all_camprob", "tf_gps"), ("tf_all_camprob", "tf_beam"), ("tf_image_camprob", "tf_beam"),
             ("tf_image_camprob", "tf_gps")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--out", default="outputs/s9_small/s9_small_data.json")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    out = []
    for h in (1, 5):
        print(f"\n===== horizon {h}")
        for tag in args.tags:
            d = Path("outputs/s9_small") / tag
            files = {"a": np.load(d / "rescored_a_frames.npz"), "b": np.load(d / "rescored_b_frames.npz")}
            npz = {f"tf_gps_{tag}": files["a"], f"tf_beam_{tag}": files["a"],
                   f"tf_image_camprob_{tag}": files["b"], f"tf_all_camprob_{tag}": files["b"]}
            cache, groups, link, _ = per_frame_scores(*SC, h, npz, seeds=3)
            means = {lab.rsplit("_", 1)[0]: {"top1_all": float(c["top1"].mean()), "top1_link": float(c["top1"][link].mean()),
                                             "db_link": float(c["db"][link].mean())} for lab, c in cache.items()}
            print(f"-- {tag}: " + "  ".join(f"{m} top1 {100 * v['top1_all']:.1f} dB {v['db_link']:.3f}" for m, v in means.items()))
            row = {"tag": tag, "horizon": h, "means": means, "contrasts": []}
            for a, b in CONTRASTS:
                for metric, scale in (("db", 1), ("top1", 100)):
                    diff = cache[f"{a}_{tag}"][metric][link] - cache[f"{b}_{tag}"][metric][link]
                    obs, lo, hi, p, npass = pass_stats(diff, groups[link], rng, n_boot=10000)
                    rel = obs / cache[f"{b}_{tag}"]["db"][link].mean() if metric == "db" else None
                    row["contrasts"].append({"a": a, "b": b, "metric": metric, "diff": obs, "ci": [lo, hi], "p": p,
                                             "rel": rel, "passes": npass})
                    rel_s = f" ({100 * rel:+.0f}%)" if rel is not None else ""
                    print(f"   link {metric:>4} {a:>16} - {b:<8}: {scale * obs:+.3f}{rel_s} [{scale * lo:+.3f}, {scale * hi:+.3f}] p {p:.4f}")
            out.append(row)
    Path(args.out).write_text(json.dumps(out, indent=1, default=float))  # pass_stats returns numpy float32


if __name__ == "__main__":
    main()
