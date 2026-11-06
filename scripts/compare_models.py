"""Paired model comparison with drive-pass-level uncertainty (protocol v2 reporting).

"Better in k/5 folds" cannot carry significance (the smallest two-sided sign-test p with 5
folds is 0.0625), and the seed spread inside a fold is about the size of the effects we
report (docs/AUDIT_20261106.md finding 7). This script works on the per-frame predictions
that scripts/rescore_checkpoints.py saves (`<out>_frames.npz`) and reports, for each pair
A - B, per stratum (all frames, link-present frames):

* the mean difference (seeds averaged per frame first),
* a 95% bootstrap CI that resamples whole drive passes (frames inside a pass are
  correlated, passes are the independent unit),
* a sign-flip permutation p-value over passes (paired, exact under H0: no difference),
* the plain fold count, for continuity with the older tables.

Metrics: top-1 accuracy and the dB loss of the top-1 beam (unmeasured beams floored at
the frame's minimum measured power, as rescore_checkpoints.frame_metrics does).

    python scripts/compare_models.py --model tf_gps_v2=outputs/crossval_s31/rescored_v2_a_frames.npz \\
        --model tf_all_camprob_v2=outputs/crossval_s31/rescored_v2_b_frames.npz \\
        --pair tf_all_camprob_v2:tf_gps_v2
"""

import argparse
import json
from pathlib import Path

import numpy as np

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset
from beammgmt.data.splitting import kfold_indices
from rescore_checkpoints import noise_floor


def frame_db_loss(powers: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """dB loss of the predicted beam vs the best, unmeasured (0) beams floored at the frame's min measured power."""
    measured = np.where(powers > 0, powers, np.inf).min(axis=1, keepdims=True)
    p = np.where(powers > 0, powers, measured)
    return 10.0 * np.log10(p.max(axis=1) / p[np.arange(len(pred)), pred])


def pass_stats(diff: np.ndarray, groups: np.ndarray, rng, n_boot: int = 5000):
    """Mean of per-frame differences, pass-bootstrap 95% CI, pass sign-flip p."""
    passes = np.unique(groups)
    sums = np.array([diff[groups == p].sum() for p in passes])
    counts = np.array([(groups == p).sum() for p in passes])
    obs = sums.sum() / counts.sum()
    idx = rng.integers(0, len(passes), (n_boot, len(passes)))
    boot = sums[idx].sum(1) / np.maximum(counts[idx].sum(1), 1)
    signs = rng.choice([-1.0, 1.0], (n_boot, len(passes)))
    perm = (signs * sums).sum(1) / counts.sum()
    p = (np.abs(perm) >= abs(obs) - 1e-12).mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(obs), float(lo), float(hi), float(p), int(len(passes))


def per_frame_scores(scenario_dir, csv_name, h, npz: dict, seeds=3, folds=5, seq_len=8, link_db=3.0, dataset=None):
    """Per-frame top-1 hit and dB loss per model (seeds averaged), over all validation folds in fold order.

    Returns (cache {label: {"top1", "db"}}, pass ids, link mask, fold id), one entry per scored frame."""
    ds = dataset or DeepSense6GBeamDataset(scenario_dir, csv_name, seq_len=seq_len, horizon=h, modalities=("beam",))
    floor = noise_floor(ds.powers)
    snr = 10.0 * np.log10(np.maximum(ds.powers.max(axis=1), 1e-12) / floor)
    fold_idx = kfold_indices(ds, folds, seed=0)
    rows_all = np.concatenate([ds.target_index[va] for _, va in fold_idx])
    groups = np.concatenate([ds.group_ids[va] for _, va in fold_idx])
    fold_id = np.concatenate([np.full(len(va), f) for f, (_, va) in enumerate(fold_idx)])
    powers, target = ds.powers[rows_all], ds.beams[rows_all]
    link = (powers.max(axis=1) > 0) & (snr[rows_all] >= link_db)

    def one(label):
        z = npz[label]
        top1, db = [], []
        for f in range(folds):
            assert np.array_equal(z[f"h{h}_f{f}_rows"], ds.target_index[fold_idx[f][1]]), f"{label}: fold {f} rows differ"
            want = seeds[label] if isinstance(seeds, dict) else seeds
            preds = [z[f"{label}_h{h}_f{f}_s{s}_top5"][:, 0] for s in range(want) if f"{label}_h{h}_f{f}_s{s}_top5" in z]
            assert len(preds) == want, f"{label} h{h} fold {f}: {len(preds)} of {want} seeds"
            sel = fold_id == f
            top1.append(np.mean([p == target[sel] for p in preds], axis=0))
            db.append(np.mean([frame_db_loss(powers[sel], p) for p in preds], axis=0))
        return {"top1": np.concatenate(top1), "db": np.concatenate(db)}

    return {label: one(label) for label in npz}, groups, link, fold_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario-dir", default="data/raw/deepsense6g/scenario31")
    ap.add_argument("--csv-name", default="scenario31_dev.csv")
    ap.add_argument("--model", action="append", required=True, help="label=frames.npz (label as in the npz keys)")
    ap.add_argument("--pair", action="append", required=True, help="A:B, reports A - B")
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 5])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seq-len", type=int, default=8)
    ap.add_argument("--link-db", type=float, default=3.0)
    ap.add_argument("--out", default=None, help="optional JSON with every row")
    args = ap.parse_args()
    files = dict(m.split("=", 1) for m in args.model)
    npz = {label: np.load(path) for label, path in files.items()}
    rng = np.random.default_rng(0)
    rows = []

    for h in args.horizons:
        cache, groups, link, fold_id = per_frame_scores(args.scenario_dir, args.csv_name, h, npz, args.seeds, args.folds,
                                                        args.seq_len, args.link_db)
        print(f"\n== h{h}: A - B, pass-level 95% bootstrap CI and sign-flip p ({len(np.unique(groups))} passes) ==")
        for pair in args.pair:
            a, b = pair.split(":")
            for stratum, mask in (("all", np.ones(len(link), bool)), ("link", link)):
                for metric, scale, better in (("top1", 100.0, 1), ("db", 1.0, -1)):
                    d = cache[a][metric][mask] - cache[b][metric][mask]
                    obs, lo, hi, p, n_pass = pass_stats(d, groups[mask], rng)
                    fold_d = [d[fold_id[mask] == f].mean() for f in range(args.folds) if (fold_id[mask] == f).any()]
                    wins = int(sum(better * x > 0 for x in fold_d))
                    unit = "pts" if metric == "top1" else "dB "
                    print(f"  {a} - {b} {stratum:4} {metric:4}: {scale * obs:+7.3f} {unit} CI [{scale * lo:+.3f}, {scale * hi:+.3f}]"
                          f"  p={p:.4f}  A better in {wins}/{len(fold_d)} folds"
                          f"  (A {scale * cache[a][metric][mask].mean():.3f}, B {scale * cache[b][metric][mask].mean():.3f})")
                    rows.append({"horizon": h, "a": a, "b": b, "stratum": stratum, "metric": metric, "diff": obs,
                                 "ci": [lo, hi], "p": p, "fold_wins": wins, "passes": n_pass,
                                 "a_mean": float(cache[a][metric][mask].mean()), "b_mean": float(cache[b][metric][mask].mean())})
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
