"""Fine-tune the camera backbone per cross-validation fold, then cache its features.

The frozen ImageNet features were never trained to locate a vehicle. Here the
ResNet-18 is fine-tuned, separately for each fold, on the single-frame task "which
beam is best right now, given this frame" using only that fold's training passes, and
its strip features are then cached for every frame. The fold's held-out passes are
never seen by its backbone, so sequence models trained on these features in
scripts/crossval.py (same folds: kfold_indices(..., seed=0)) stay leakage-free.

Output per fold k: `<cache_dir>/<scenario>_resnet18_w<bins>_ft_fold<k>.npy`, plus one
JSON line of single-frame val metrics in outputs/crossval/finetune.jsonl.

    python scripts/finetune_image_backbone.py
    python scripts/crossval.py --image-suffix-per-fold _ft_fold --label-suffix _ft \\
        --configs lstm_image tf_image tf_beam_image lstm_all tf_all
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset, image_feature_path
from beammgmt.data.image_features import FEATURE_DIM, FrameDataset, StripBackbone, extract_strip_features
from beammgmt.data.splitting import kfold_indices
from beammgmt.eval.metrics import distance_based_accuracy, power_ratio, topk_accuracy
from beammgmt.utils.seed import set_seed


class FrameBeamClassifier(nn.Module):
    """Strip backbone + a small head that keeps the strips' left-to-right order."""

    def __init__(self, num_beams: int, width_bins: int, strip_dim: int = 32, dropout: float = 0.2):
        super().__init__()
        self.backbone = StripBackbone(width_bins)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(FEATURE_DIM, strip_dim),
            nn.GELU(),
            nn.Flatten(1),
            nn.Linear(width_bins * strip_dim, num_beams),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(frames))


def fine_tune(dataset, paths, train_idx, args, device, log_prefix: str = "", seed: int = 0) -> FrameBeamClassifier:
    """Fine-tune backbone + head on the single-frame task, using only frames `train_idx`."""
    set_seed(seed)
    model = FrameBeamClassifier(dataset.num_beams, args.width_bins).to(device).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": args.backbone_lr},
            {"params": model.head.parameters(), "lr": args.head_lr},
        ],
        weight_decay=args.weight_decay,
    )
    train_loader = DataLoader(
        FrameDataset(paths[train_idx], dataset.beams[train_idx], augment=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
        persistent_workers=True,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(train_loader))
    scaler = torch.amp.GradScaler()
    criterion = nn.CrossEntropyLoss()

    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for frames, labels in train_loader:
            frames = frames.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = criterion(model(frames), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item()
        print(f"{log_prefix} epoch {epoch} | train_loss {total / len(train_loader):.4f} | {time.time() - start:.0f}s", flush=True)
    del optimizer, train_loader
    return model


@torch.no_grad()
def predict_logits(model: FrameBeamClassifier, frame_paths, device, num_workers: int) -> torch.Tensor:
    """Single-frame beam logits (float32, on `device`) for the given frames."""
    model.eval()
    loader = DataLoader(FrameDataset(frame_paths), batch_size=32, num_workers=num_workers)
    return torch.cat([model(frames.to(device).to(memory_format=torch.channels_last)).float() for frames in loader])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario-dir", default="data/raw/deepsense6g/scenario9")
    parser.add_argument("--csv-name", default="scenario9.csv")
    parser.add_argument("--cache-dir", default="data/processed/deepsense6g")
    parser.add_argument("--width-bins", type=int, default=16)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--log", default="outputs/crossval/finetune.jsonl")
    args = parser.parse_args()

    device = "cuda"
    dataset = DeepSense6GBeamDataset(args.scenario_dir, args.csv_name, cache_dir=args.cache_dir)
    folds = kfold_indices(dataset, args.folds, seed=0)  # the partition scripts/crossval.py uses
    paths = np.array(dataset.image_paths, dtype=object)
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)

    for fold, (_, val_windows) in enumerate(folds):
        out_path = image_feature_path(Path(args.scenario_dir), args.cache_dir, args.width_bins, f"_ft_fold{fold}")
        if out_path.exists():
            print(f"fold {fold}: {out_path} exists, skipping")
            continue

        val_passes = np.unique(dataset.group_ids[val_windows])
        is_val = np.isin(dataset.seq_index, val_passes)  # per camera frame
        train_idx, val_idx = np.where(~is_val)[0], np.where(is_val)[0]

        model = fine_tune(dataset, paths, train_idx, args, device, log_prefix=f"fold {fold}")

        logits = predict_logits(model, paths[val_idx], device, args.num_workers)
        targets = torch.from_numpy(dataset.beams[val_idx]).to(device)
        acc = topk_accuracy(logits, targets, ks=(1, 3, 5))
        record = {
            "fold": fold,
            "n_train_frames": len(train_idx),
            "n_val_frames": len(val_idx),
            "top1": acc[1],
            "top3": acc[3],
            "top5": acc[5],
            "dba": distance_based_accuracy(logits, targets),
            "power_ratio": power_ratio(logits, torch.from_numpy(dataset.powers[val_idx]).to(device)),
        }
        print(f"fold {fold} single-frame val | " + " | ".join(f"{k} {v:.4f}" for k, v in record.items() if k[0] in "tdp"), flush=True)
        with open(args.log, "a") as f:
            f.write(json.dumps(record) + "\n")

        features = extract_strip_features(model.backbone.float(), paths, device, 32, args.num_workers)
        np.save(out_path, features)
        print(f"fold {fold}: saved {features.shape} -> {out_path}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
