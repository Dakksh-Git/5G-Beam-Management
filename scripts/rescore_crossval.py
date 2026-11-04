"""Re-score every saved cross-validation run with the current metric set, no retraining.

Reads outputs/crossval/results.jsonl (the original runs), reloads each run's
`*_last.pt` checkpoint, predicts its validation fold again and writes a complete record
(all metrics in `beammgmt.eval.protocol.METRICS`) to results_v2.jsonl. Also adds the
constant-velocity ("linear") baseline per horizon and fold.

Reproduction check: each re-scored top-1 must match the stored one. A difference of a
sample or two can come from non-deterministic GPU kernels flipping a near-tie; anything
larger means the checkpoint, fold or features no longer match the original run, and
the script stops.

    python scripts/rescore_crossval.py
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset, WindowBatches
from beammgmt.data.splitting import kfold_indices
from beammgmt.eval.metrics import linear_extrapolation_logits, persistence_logits
from beammgmt.eval.protocol import CONFIGS, build_model, fit_linear_baseline, score
from beammgmt.train.trainer import Trainer

FT_SUFFIX = "_ft"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="outputs/crossval/results.jsonl")
    parser.add_argument("--out", default="outputs/crossval/results_v2.jsonl")
    parser.add_argument("--checkpoints", default="outputs/crossval/checkpoints")
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-mismatch", type=int, default=2, help="samples of top-1 drift tolerated per run")
    args = parser.parse_args()

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; move it away first (this script writes it from scratch)")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    source = [json.loads(line) for line in Path(args.source).open()]
    by_horizon_fold = defaultdict(list)
    for record in source:
        by_horizon_fold[(record["horizon"], record["fold"])].append(record)

    worst = 0
    with out.open("w") as f:
        for horizon in sorted({h for h, _ in by_horizon_fold}):
            dataset = DeepSense6GBeamDataset(seq_len=args.seq_len, horizon=horizon, modalities=("beam", "gps", "image"))
            folds = kfold_indices(dataset, args.folds, seed=0)
            for fold, (train_idx, val_idx) in enumerate(folds):
                records = by_horizon_fold.get((horizon, fold), [])
                powers = torch.from_numpy(dataset.powers[dataset.target_index[val_idx]]).to(device)

                # Frozen-feature runs first, then fine-tuned (needs this fold's features).
                for finetuned in (False, True):
                    dataset.load_image_features(f"_ft_fold{fold}" if finetuned else "")
                    val_loader = WindowBatches(dataset, val_idx, args.batch_size, shuffle=False, device=device)
                    for old in records:
                        label = old["config"]
                        if label in ("persistence", "linear") or label.endswith(FT_SUFFIX) != finetuned:
                            continue
                        name = label[: -len(FT_SUFFIX)] if finetuned else label
                        kind, modalities = CONFIGS[name]
                        model = build_model(kind, modalities, dataset.num_beams, args.seq_len)
                        ckpt = Path(args.checkpoints) / f"{label}_h{horizon}_f{fold}_s{old['seed']}_last.pt"
                        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
                        trainer = Trainer(model, None, val_loader, device=device, log_dir="outputs/crossval/rescore_logs",
                                          checkpoint_dir="outputs/crossval/rescore_tmp", verbose=False)
                        logits, targets = trainer.predict(val_loader)
                        new = {k: old[k] for k in ("config", "horizon", "fold", "seed", "n_val", "n_params") if k in old}
                        new.update(score(logits, targets, powers))
                        drift = round(abs(new["top1"] - old["top1"]) * old["n_val"])
                        worst = max(worst, drift)
                        if drift > args.max_mismatch:
                            raise SystemExit(f"{ckpt.name}: top-1 {new['top1']:.4f} vs stored {old['top1']:.4f} ({drift} samples)")
                        f.write(json.dumps(new) + "\n")
                        trainer.writer.close()

                hist = val_loader.history
                record = {"config": "persistence", "horizon": horizon, "fold": fold, "seed": 0, "n_val": len(val_idx)}
                record.update(score(persistence_logits(hist, dataset.num_beams), val_loader.targets, powers))
                f.write(json.dumps(record) + "\n")

                train_hist = torch.from_numpy(dataset.sequences[train_idx, :-1]).to(device)
                train_tgt = torch.from_numpy(dataset.sequences[train_idx, -1]).to(device)
                k = fit_linear_baseline(train_hist, train_tgt, dataset.num_beams, horizon)
                record = {"config": "linear", "horizon": horizon, "fold": fold, "seed": 0, "n_val": len(val_idx), "fit_steps": k}
                record.update(score(linear_extrapolation_logits(hist, dataset.num_beams, horizon, k), val_loader.targets, powers))
                f.write(json.dumps(record) + "\n")
                print(f"h{horizon} fold {fold}: {len(records)} source records re-scored, linear fit_steps={k}", flush=True)

    print(f"done; worst top-1 drift {worst} sample(s)")


if __name__ == "__main__":
    main()
