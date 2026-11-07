"""Exploratory: how much a random (leaky) split inflates scores, against the pass-grouped split.

Every window is held out exactly once under both schemes (5-fold each), so each frame has one
prediction per scheme. The per-frame difference random - grouped (seeds averaged) is tested with
the same pass-bootstrap CI and pass sign-flip p as the confirmatory analysis. The training runs
come from outputs/run_split_control.ps1; the grouped runs are the existing reference results.

    PYTHONPATH="src;scripts" python scripts/split_inflation.py 34 33 32 31 9
"""

import argparse
import json
from pathlib import Path

import numpy as np

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset
from compare_models import frame_db_loss, noise_floor, pass_stats

REF = {  # scenario: (dir, csv, grouped frames files, grouped label tag)
    "9": ("scenario9", "scenario9.csv", "outputs/crossval/rescored_v2g_a_frames.npz", "v2g"),
    "31": ("scenario31", "scenario31_dev.csv", "outputs/crossval_s31/rescored_v2g_a_frames.npz", "v2g"),
    "32": ("scenario32", "scenario32_dev.csv", "outputs/crossval_s32/rescored_conf_a_frames.npz", "conf"),
    "33": ("scenario33", "scenario33_dev.csv", "outputs/crossval_s33/rescored_conf_a_frames.npz", "conf"),
    "34": ("scenario34", "scenario34.csv", "outputs/crossval_s34/rescored_conf_a_frames.npz", "conf"),
}


def per_row(z, label, h, ds, seeds=3):
    """{target row: (top1 hit, dB loss)} seed-averaged, over all folds present in the npz."""
    rows, hit, db = [], [], []
    f = 0
    while f"h{h}_f{f}_rows" in z:
        r = z[f"h{h}_f{f}_rows"]
        tops = [z[f"{label}_h{h}_f{f}_s{s}_top5"][:, 0].astype(int) for s in range(seeds)]
        tgt, pw = ds.beams[r], ds.powers[r]
        rows.append(r)
        hit.append(np.mean([t == tgt for t in tops], 0))
        db.append(np.mean([frame_db_loss(pw, t) for t in tops], 0))
        f += 1
    rows = np.concatenate(rows)
    assert len(np.unique(rows)) == len(rows), "target rows not unique"
    order = np.argsort(rows)
    return rows[order], np.concatenate(hit)[order], np.concatenate(db)[order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenarios", nargs="+", choices=list(REF))
    ap.add_argument("--out", default="outputs/split_control/split_inflation.json")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    out = []
    for n in args.scenarios:
        d, csv, ref_path, tag = REF[n]
        ref = np.load(ref_path)
        rnd = np.load(f"outputs/split_control/s{n}/rescored_rand_frames.npz")
        for h in (1, 5):
            ds = DeepSense6GBeamDataset(f"data/raw/deepsense6g/{d}", csv, seq_len=8, horizon=h, modalities=("beam",))
            row_pass = np.full(len(ds.beams), -1)
            row_pass[ds.target_index] = ds.group_ids
            snr = 10 * np.log10(np.maximum(ds.powers.max(1), 1e-12) / noise_floor(ds.powers))
            res = {}
            for model in ("tf_gps", "tf_beam"):
                rg, hg, dg = per_row(ref, f"{model}_{tag}", h, ds)
                rr, hr, dr = per_row(rnd, f"{model}_rand", h, ds)
                assert np.array_equal(rg, rr), f"S{n} h{h} {model}: the two schemes cover different frames"
                res[model] = {"rows": rg, "grouped": (hg, dg), "random": (hr, dr)}
            rows = res["tf_gps"]["rows"]
            groups = row_pass[rows]
            link = (ds.powers[rows].max(1) > 0) & (snr[rows] >= 3.0)
            print(f"\n== S{n} h{h}: {len(rows)} frames, {link.sum()} link, {len(np.unique(groups))} passes")
            for stratum, mask in (("all", np.ones(len(rows), bool)), ("link", link)):
                for metric, k, scale in (("top1", 0, 100), ("db", 1, 1)):
                    if stratum == "all" and metric == "db":
                        continue
                    for model in ("tf_gps", "tf_beam"):
                        g, r = res[model]["grouped"][k][mask], res[model]["random"][k][mask]
                        obs, lo, hi, p, npass = pass_stats(r - g, groups[mask], rng, n_boot=10000)
                        out.append({"scenario": n, "horizon": h, "model": model, "stratum": stratum, "metric": metric,
                                    "grouped": float(g.mean()), "random": float(r.mean()), "diff": obs, "ci": [lo, hi],
                                    "p": p, "passes": npass})
                        print(f"  {stratum:>4} {metric:>4} {model:>7}: grouped {scale * g.mean():7.3f}  random "
                              f"{scale * r.mean():7.3f}  diff {scale * obs:+7.3f} [{scale * lo:+.3f}, {scale * hi:+.3f}] p {p:.4f}")
                    # does the split change the GPS-vs-beam conclusion (P1's direction)?
                    for scheme in ("grouped", "random"):
                        a, b = res["tf_gps"][scheme][k][mask], res["tf_beam"][scheme][k][mask]
                        obs, lo, hi, p, _ = pass_stats(a - b, groups[mask], rng, n_boot=10000)
                        out.append({"scenario": n, "horizon": h, "model": "tf_gps-tf_beam", "scheme": scheme,
                                    "stratum": stratum, "metric": metric, "diff": obs, "ci": [lo, hi], "p": p})
                        print(f"  {stratum:>4} {metric:>4} gps-beam {scheme:>7}: {scale * obs:+7.3f} "
                              f"[{scale * lo:+.3f}, {scale * hi:+.3f}] p {p:.4f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
