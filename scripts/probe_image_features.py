"""Linear-probe check of the camera-feature shift hypothesis (handoff 2026-09-30 B, section 9).

Hypothesis: the per-fold fine-tuned backbone overfits its training frames, so features
of TRAINING frames are more separable than features of held-out frames. Sequence models
trained on top then learn to trust a signal that is weaker at validation time (the
classic stacking problem), which would explain why fine-tuned features made the
sequence models worse.

Test: split each fold's TRAINING passes in half (by pass). Fit a linear classifier
(current beam from one frame's 16x512 strip features) on half A, then score it on
  - half B: frames the backbone was fine-tuned on, but the probe never saw;
  - the held-out passes: frames neither saw.
For frozen features both sets are equally "unseen", so B and held-out should score
alike. If the hypothesis holds, fine-tuned features score clearly higher on B than on
held-out: the backbone made its own training frames easier than new ones.

(A probe fitted on all training frames and scored on those same frames is useless
here: 8192 dimensions memorise ~4,700 frames, 100% train accuracy for both feature
types.)

    python scripts/probe_image_features.py --folds 0 1 2 3 4
    python scripts/probe_image_features.py --variants _ft_fold _oof_fold   # after the OOF run

For the cross-fitted (`_oof_fold`) features, half B's features also come from
backbones that never saw those frames, so the gap should be ~0 like frozen.
"""

import argparse

import numpy as np
import torch
from torch import nn

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset, image_feature_path
from beammgmt.data.splitting import kfold_indices
from beammgmt.utils.seed import set_seed


def probe(features: np.ndarray, beams: np.ndarray, train_frames: np.ndarray, eval_sets: list, device: str):
    x = torch.from_numpy(features.reshape(len(features), -1).astype(np.float32)).to(device)
    mean, std = x[train_frames].mean(0), x[train_frames].std(0) + 1e-6
    x = (x - mean) / std
    y = torch.from_numpy(beams).to(device)
    set_seed(0)
    model = nn.Linear(x.shape[1], 64).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    tr = torch.from_numpy(train_frames).to(device)
    for _ in range(300):  # full-batch
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(x[tr]), y[tr])
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = lambda idx: (model(x[idx]).argmax(1) == y[idx]).float().mean().item()  # noqa: E731
        return [acc(torch.from_numpy(frames).to(device)) for frames in eval_sets]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["_ft_fold"],
        help="per-fold feature suffixes to probe besides frozen, e.g. _ft_fold _oof_fold (cross-fitted)",
    )
    parser.add_argument("--scenario-dir", default="data/raw/deepsense6g/scenario9")
    parser.add_argument("--csv-name", default="scenario9.csv")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = DeepSense6GBeamDataset(args.scenario_dir, args.csv_name, seq_len=8, horizon=1)
    folds = kfold_indices(ds, 5, seed=0)
    scenario_dir, cache_dir, bins = args.scenario_dir, "data/processed/deepsense6g", 16
    frozen_path = image_feature_path(scenario_dir, cache_dir, bins)
    # the frozen-ImageNet baseline exists only for S9/S31; S32-S34 go straight to the cross-fitted features
    frozen = np.load(frozen_path) if frozen_path.exists() else None
    if frozen is None:
        print(f"{frozen_path.name} not found: frozen baseline skipped", flush=True)

    print(f"{'fold':>4} {'features':>10} {'B (bb-seen)':>12} {'held-out':>10} {'B - held':>9}")
    names = {"_ft_fold": "finetuned", "_oof_fold": "oof"}
    gaps = {**({"frozen": []} if frozen is not None else {}), **{names.get(v, v): [] for v in args.variants}}
    rng = np.random.default_rng(0)
    for fold in args.folds:
        train_idx, _ = folds[fold]
        train_passes = rng.permutation(np.unique(ds.group_ids[train_idx]))
        half_a, half_b = train_passes[: len(train_passes) // 2], train_passes[len(train_passes) // 2 :]
        frames_a = np.flatnonzero(np.isin(ds.seq_index, half_a))
        frames_b = np.flatnonzero(np.isin(ds.seq_index, half_b))
        held_out = np.flatnonzero(~np.isin(ds.seq_index, train_passes))
        variants = ([("frozen", frozen)] if frozen is not None else []) + [
            (names.get(v, v), np.load(image_feature_path(scenario_dir, cache_dir, bins, f"{v}{fold}")))
            for v in args.variants
        ]
        for label, feats in variants:
            acc_b, acc_held = probe(feats, ds.beams, frames_a, [frames_b, held_out], device)
            gaps[label].append(acc_b - acc_held)
            print(f"{fold:>4} {label:>10} {acc_b:>12.4f} {acc_held:>10.4f} {acc_b - acc_held:>+9.4f}", flush=True)
    for label, g in gaps.items():
        print(f"mean B - held-out, {label}: {np.mean(g):+.4f} (folds: {len(g)})")

if __name__ == "__main__":
    main()
