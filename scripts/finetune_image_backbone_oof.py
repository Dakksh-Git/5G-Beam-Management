"""Out-of-fold (cross-fitted) camera features: no frame's feature comes from a backbone that saw it.

Why: a backbone fine-tuned on fold k's training passes memorises those frames. A
linear probe showed it (scripts/probe_image_features.py): fine-tuned features of
frames the backbone trained on are ~26 points easier than held-out ones, 5/5 folds,
while frozen features show no gap. A sequence model trained on those features learns
to trust a signal that is weaker at test time, which is why fine-tuned features
*hurt* the sequence models. This is the classic stacking problem, and the standard
fix is cross-fitting (Wolpert 1992, "Stacked generalization"; the same idea as
cross-fitting in double/debiased ML, Chernozhukov et al. 2018).

Per outer fold k (the partition scripts/crossval.py uses: kfold_indices(seed=0)):

* the outer training passes are split by pass into `--inner-folds` groups;
* for each group j a backbone is fine-tuned on the other groups only, and gives the
  features (and single-frame beam logits) of group j's frames;
* outer validation frames get features from the outer-fold backbone
  (`_ft_fold<k>`, trained on all outer training passes, never on validation), and
  logits from the mean probability of the inner backbones (none saw them).

So training and validation features are both "unseen-frame" features, which is the
distribution the sequence model meets at test time.

Outputs, per outer fold k, in `--cache-dir`:
  <scenario>_resnet18_w16_oof_fold<k>.npy        (N, 16, 512) float16 strip features
  <scenario>_camlogits_oof_fold<k>.npy           (N, 64) float32 log-probabilities
plus one JSON line per inner run in outputs/crossval/finetune_oof.jsonl, and the inner
checkpoints in outputs/crossval/oof_ckpt/. Resumable: finished inner runs are skipped.

    python scripts/finetune_image_backbone_oof.py
    python scripts/crossval.py --image-suffix-per-fold _oof_fold --label-suffix _oof \\
        --configs lstm_image tf_image tf_beam_image lstm_all tf_all
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset, image_feature_path
from beammgmt.data.image_features import extract_strip_features
from beammgmt.data.splitting import kfold_indices, subsample_train_passes
from beammgmt.eval.metrics import topk_accuracy
from finetune_image_backbone import fine_tune, predict_logits


def inner_pass_groups(train_passes: np.ndarray, n_inner: int, outer_fold: int) -> list[np.ndarray]:
    """Split one outer fold's training passes into `n_inner` disjoint groups (deterministic)."""
    passes = np.sort(np.unique(train_passes))
    rng = np.random.default_rng(1000 + outer_fold)
    rng.shuffle(passes)
    return [np.sort(g) for g in np.array_split(passes, n_inner)]


def logits_path(cache_dir: str, scenario_dir: str, suffix: str) -> Path:
    return Path(cache_dir) / f"{Path(scenario_dir).name}_camlogits{suffix}.npy"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario-dir", default="data/raw/deepsense6g/scenario9")
    parser.add_argument("--csv-name", default="scenario9.csv")
    parser.add_argument("--cache-dir", default="data/processed/deepsense6g")
    parser.add_argument("--width-bins", type=int, default=16)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--only-folds", type=int, nargs="*", default=None, help="outer folds to run (default all)")
    # Same recipe as scripts/finetune_image_backbone.py, so the only change is who saw which frame.
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ckpt-dir", default="outputs/crossval/oof_ckpt")
    parser.add_argument("--log", default="outputs/crossval/finetune_oof.jsonl")
    parser.add_argument("--logits-only", action="store_true",
                        help="skip the outer _ft backbone and the 512-d feature file; keep the inner logits that "
                             "scripts/make_camprob_features.py needs (the 512-d OOF features failed the probe)")
    parser.add_argument("--train-passes", type=int, default=None,
                        help="small-data experiment: fine-tune on N training passes per outer fold (subsample_train_passes)")
    parser.add_argument("--feature-tag", default="", help="inserted into output names, e.g. _n12 (keeps full-data files intact)")
    args = parser.parse_args()
    if args.train_passes and not args.feature_tag:
        parser.error("--train-passes needs --feature-tag, so the full-data files are not overwritten")

    device = args.device
    scenario_dir = Path(args.scenario_dir)
    dataset = DeepSense6GBeamDataset(args.scenario_dir, args.csv_name, cache_dir=args.cache_dir)
    folds = kfold_indices(dataset, args.folds, seed=0)
    paths = np.array(dataset.image_paths, dtype=object)
    n = len(paths)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)

    for fold, (_, val_windows) in enumerate(folds):
        if args.only_folds is not None and fold not in args.only_folds:
            continue
        feat_out = image_feature_path(scenario_dir, args.cache_dir, args.width_bins, f"{args.feature_tag}_oof_fold{fold}")
        logit_out = logits_path(args.cache_dir, args.scenario_dir, f"{args.feature_tag}_oof_fold{fold}")
        if feat_out.exists() and logit_out.exists():
            print(f"fold {fold}: {feat_out.name} exists, skipping", flush=True)
            continue

        outer_ft = image_feature_path(scenario_dir, args.cache_dir, args.width_bins, f"_ft_fold{fold}")
        if not args.logits_only and not outer_ft.exists():
            raise FileNotFoundError(f"{outer_ft} missing -- run scripts/finetune_image_backbone.py first")

        val_passes = np.unique(dataset.group_ids[val_windows])
        is_val = np.isin(dataset.seq_index, val_passes)
        train_passes = np.unique(dataset.seq_index[~is_val])
        if args.train_passes:  # small-data experiment: the backbone sees only the subsampled passes
            train_passes = subsample_train_passes(dataset.seq_index, val_passes, args.train_passes, fold)
        groups = inner_pass_groups(train_passes, args.inner_folds, fold)
        assert not set(np.concatenate(groups)) & set(val_passes)

        val_idx = np.where(is_val)[0]
        val_logprob_sum = None

        for j, held in enumerate(groups):
            part_feat = ckpt_dir / f"fold{fold}_inner{j}_feat.npy"
            part_logit = ckpt_dir / f"fold{fold}_inner{j}_logits.npy"
            part_val = ckpt_dir / f"fold{fold}_inner{j}_vallogits.npy"
            held_idx = np.where(np.isin(dataset.seq_index, held))[0]
            if not (part_feat.exists() and part_logit.exists() and part_val.exists()):
                fit_idx = np.where(~is_val & ~np.isin(dataset.seq_index, held) & np.isin(dataset.seq_index, train_passes))[0]
                assert len(np.intersect1d(fit_idx, held_idx)) == 0 and len(np.intersect1d(fit_idx, val_idx)) == 0
                model = fine_tune(
                    dataset, paths, fit_idx, args, device, log_prefix=f"fold {fold} inner {j}", seed=fold * 10 + j
                )
                held_logits = predict_logits(model, paths[held_idx], device, args.num_workers)
                val_logits = predict_logits(model, paths[val_idx], device, args.num_workers)
                acc = topk_accuracy(held_logits, torch.from_numpy(dataset.beams[held_idx]).to(device), ks=(1, 3))
                acc_val = topk_accuracy(val_logits, torch.from_numpy(dataset.beams[val_idx]).to(device), ks=(1, 3))
                feats = extract_strip_features(model.backbone.float(), paths[held_idx], device, 32, args.num_workers)
                torch.save(model.state_dict(), ckpt_dir / f"fold{fold}_inner{j}.pt")
                np.save(part_feat, feats)
                np.save(part_logit, held_logits.cpu().numpy())
                np.save(part_val, val_logits.cpu().numpy())
                record = {
                    "fold": fold,
                    "inner": j,
                    "held_passes": held.tolist(),
                    "n_fit_frames": int(len(fit_idx)),
                    "n_held_frames": int(len(held_idx)),
                    "held_top1": acc[1],
                    "held_top3": acc[3],
                    "outer_val_top1": acc_val[1],
                    "outer_val_top3": acc_val[3],
                }
                print(f"fold {fold} inner {j} | held top1 {acc[1]:.4f} | outer-val top1 {acc_val[1]:.4f}", flush=True)
                with open(args.log, "a") as f:
                    f.write(json.dumps(record) + "\n")
                del model
                torch.cuda.empty_cache()

            val_lp = torch.log_softmax(torch.from_numpy(np.load(part_val)), dim=1)
            val_logprob_sum = val_lp.exp() if val_logprob_sum is None else val_logprob_sum + val_lp.exp()

        # Assemble the fold's arrays.
        if args.logits_only:
            print(f"fold {fold}: inner runs done (logits only)", flush=True)
            continue
        features = np.load(outer_ft)  # outer backbone; only its validation rows are kept
        if features.shape[0] != n:
            raise ValueError(f"{outer_ft} has {features.shape[0]} rows, dataset has {n}")
        features = features.copy()
        logprobs = np.full((n, dataset.num_beams), np.nan, dtype=np.float32)
        filled = np.zeros(n, dtype=bool)
        filled[val_idx] = True
        for j, held in enumerate(groups):
            held_idx = np.where(np.isin(dataset.seq_index, held))[0]
            features[held_idx] = np.load(ckpt_dir / f"fold{fold}_inner{j}_feat.npy").astype(features.dtype)
            logprobs[held_idx] = torch.log_softmax(
                torch.from_numpy(np.load(ckpt_dir / f"fold{fold}_inner{j}_logits.npy")), dim=1
            ).numpy()
            assert not filled[held_idx].any(), "a frame was assigned twice"
            filled[held_idx] = True
        assert filled.all(), f"{(~filled).sum()} frames got no out-of-fold feature"
        logprobs[val_idx] = torch.log(val_logprob_sum / len(groups)).numpy()

        np.save(feat_out, features.astype(np.float16))
        np.save(logit_out, logprobs)
        print(f"fold {fold}: saved {feat_out.name} {features.shape} and {logit_out.name}", flush=True)


if __name__ == "__main__":
    main()
