"""Cross-fitted camera *probabilities* as the camera input (the fix for the failure below).

The 512-d OOF embeddings failed the leakage probe: training rows came from 4 inner
backbones and validation rows from a fifth, and those embedding spaces are not aligned.
A backbone's 64-way beam log-probabilities mean the same thing whichever backbone
produced them, so they can be cross-fitted (classic stacking).

Per outer fold k this writes a (n_frames, 1, 64) float16 "feature" file that
scripts/crossval.py loads through the normal image path (crossval sizes the camera
encoder from the file's shape). The file name keeps the `_resnet18_w16` stem only
because `image_feature_path` builds names that way.

Two variants, differing only on outer-validation rows (training rows are identical:
each frame's log-probs from the one inner backbone that never saw its pass):
* `_camprob_oof_fold<k>`   validation = log of the mean probability of the 4 inner backbones
* `_camprobm_oof_fold<k>`  validation pass p = the log-probs of inner backbone (rank of p) mod 4,
  so validation rows come from the same single-backbone mixture as training rows

Run after scripts/finetune_image_backbone_oof.py; needs outputs/crossval/oof_ckpt/*.
CPU only, about a minute.
"""

import argparse
from pathlib import Path

import numpy as np

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset, image_feature_path
from beammgmt.data.splitting import kfold_indices, subsample_train_passes
from finetune_image_backbone_oof import inner_pass_groups

LOGP_FLOOR = np.log(1e-4)  # keeps float16 finite and stops near-zero classes dominating LayerNorm


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def to_feature(logp: np.ndarray) -> np.ndarray:
    return np.maximum(logp, LOGP_FLOOR)[:, None, :].astype(np.float16)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario-dir", default="data/raw/deepsense6g/scenario9")
    parser.add_argument("--csv-name", default="scenario9.csv")
    parser.add_argument("--cache-dir", default="data/processed/deepsense6g")
    parser.add_argument("--ckpt-dir", default="outputs/crossval/oof_ckpt")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--width-bins", type=int, default=16, help="only for the file-name stem")
    parser.add_argument("--train-passes", type=int, default=None, help="must match finetune_image_backbone_oof.py")
    parser.add_argument("--feature-tag", default="", help="must match finetune_image_backbone_oof.py, e.g. _n12")
    args = parser.parse_args()

    dataset = DeepSense6GBeamDataset(args.scenario_dir, args.csv_name, cache_dir=args.cache_dir)
    folds = kfold_indices(dataset, args.folds, seed=0)
    ckpt = Path(args.ckpt_dir)
    n = len(dataset.beams)

    for fold, (_, val_windows) in enumerate(folds):
        val_passes = np.unique(dataset.group_ids[val_windows])
        is_val = np.isin(dataset.seq_index, val_passes)
        val_idx = np.where(is_val)[0]
        train_passes = np.unique(dataset.seq_index[~is_val])
        if args.train_passes:
            train_passes = subsample_train_passes(dataset.seq_index, val_passes, args.train_passes, fold)
        groups = inner_pass_groups(train_passes, args.inner_folds, fold)

        train_logp = np.full((n, dataset.num_beams), np.nan, dtype=np.float32)
        for j, held in enumerate(groups):
            held_idx = np.where(np.isin(dataset.seq_index, held))[0]
            train_logp[held_idx] = log_softmax(np.load(ckpt / f"fold{fold}_inner{j}_logits.npy").astype(np.float64))
        val_lp = [log_softmax(np.load(ckpt / f"fold{fold}_inner{j}_vallogits.npy").astype(np.float64)) for j in range(len(groups))]
        assert all(v.shape[0] == len(val_idx) for v in val_lp)

        mean_variant = train_logp.copy()
        mean_variant[val_idx] = np.log(np.mean([np.exp(v) for v in val_lp], axis=0))

        matched = train_logp.copy()
        rank = {p: r for r, p in enumerate(val_passes)}
        pick = np.array([rank[p] % len(groups) for p in dataset.seq_index[val_idx]])
        matched[val_idx] = np.stack(val_lp)[pick, np.arange(len(val_idx))]

        used = is_val | np.isin(dataset.seq_index, train_passes)  # with --train-passes some passes are unused
        for suffix, arr in ((f"_camprob{args.feature_tag}_oof", mean_variant), (f"_camprobm{args.feature_tag}_oof", matched)):
            assert np.isfinite(arr[used]).all(), f"fold {fold} {suffix}: frames without log-probs"
            arr = np.where(used[:, None], arr, np.log(1.0 / dataset.num_beams))  # never read: no window spans unused passes
            out = image_feature_path(Path(args.scenario_dir), args.cache_dir, args.width_bins, f"{suffix}_fold{fold}")
            np.save(out, to_feature(arr))
            top1 = (arr[val_idx].argmax(1) == dataset.beams[val_idx]).mean()
            print(f"fold {fold} {suffix}: {out.name} {arr.shape} | camera-only val top1 {top1:.4f}", flush=True)


if __name__ == "__main__":
    main()
