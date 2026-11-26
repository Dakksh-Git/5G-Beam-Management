"""Cross-fitted LiDAR beam *probabilities* as an input (the camera fix, applied to LiDAR).

Earlier result: raw polar-BEV LiDAR maps (64 x 128 values per frame) learned inside the
sequence model hurt or tie in every pairing on S31. The frozen camera features failed
the same way, and the fix that worked there (scripts/make_camprob_features.py) was
stacking: a single-frame classifier turns the high-dimensional input into 64 beam
log-probabilities, cross-fitted so that no frame's log-probs come from a model that
was trained on it.

Per outer fold k (the partition scripts/crossval.py uses: kfold_indices(seed=0)):
* the outer training passes are split by pass into `--inner-folds` groups
  (finetune_image_backbone_oof.inner_pass_groups, the same groups the camera used);
* for each group j a small CNN is trained on the other groups' frames and predicts
  group j's frames;
* outer validation frames get log(mean probability) of the inner CNNs (none saw them).

Outputs per outer fold k, in `--cache-dir`, under the image-feature naming stem so the
normal image path (crossval --image-suffix-per-fold, probe_image_features --variants)
reads them unchanged:
  <scenario>_resnet18_w16_lidprob_oof_fold<k>.npy      (N, 1, 64)  LiDAR log-probs
  <scenario>_resnet18_w16_camlidprob_oof_fold<k>.npy   (N, 2, 64)  token 0 = camera
      (`_camprob_oof_fold<k>`), token 1 = LiDAR; the image encoder gives each token
      its own learned embedding, both share the projection (both are beam log-probs)

    python scripts/make_lidarprob_features.py --scenario-dir data/raw/deepsense6g/scenario31 --csv-name scenario31_dev.csv

Inner logits and a JSON line per inner run go to `--ckpt-dir` / `--log`; finished
inner runs are skipped (resumable).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset, image_feature_path
from beammgmt.data.splitting import kfold_indices
from beammgmt.utils.seed import set_seed
from finetune_image_backbone_oof import inner_pass_groups
from make_camprob_features import log_softmax, to_feature


class LidarBeamCNN(nn.Module):
    """(B, range, azimuth) residual map -> 64 beam logits. Pools range, keeps azimuth columns."""

    def __init__(self, num_beams: int, azimuth_bins: int = 128, width: int = 32, dropout: float = 0.3, in_channels: int = 1):
        super().__init__()

        def block(cin, cout, pool):
            layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.GELU()]
            return nn.Sequential(*layers, nn.MaxPool2d(2)) if pool else nn.Sequential(*layers)

        self.features = nn.Sequential(
            block(in_channels, width // 2, True), block(width // 2, width, True), block(width, 2 * width, True),
            block(2 * width, 2 * width, False),
        )
        columns = azimuth_bins // 8
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(2 * width * columns, num_beams))

    def forward(self, x):
        h = self.features(x if x.dim() == 4 else x.unsqueeze(1))  # (B, C, range/8, azimuth/8)
        return self.head(h.amax(dim=2))  # max over range: "is something at this azimuth"


def train_cnn(maps, beams, fit_idx, args, device, seed):
    set_seed(seed)
    model = LidarBeamCNN(args.num_beams, maps.shape[-1], args.width, args.dropout, maps.shape[1] if maps.dim() == 4 else 1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * int(np.ceil(len(fit_idx) / args.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    x_all, y_all = maps, beams
    gen = torch.Generator(device="cpu").manual_seed(seed)
    model.train()
    for _ in range(args.epochs):
        order = torch.from_numpy(fit_idx)[torch.randperm(len(fit_idx), generator=gen)]
        for b in order.split(args.batch_size):
            b = b.to(device)
            loss = loss_fn(model(x_all[b]), y_all[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    return model


@torch.no_grad()
def predict(model, maps, idx, device, batch=512):
    out = [model(maps[torch.from_numpy(c).to(device)]).float().cpu() for c in np.array_split(idx, max(1, len(idx) // batch))]
    return torch.cat(out).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario-dir", default="data/raw/deepsense6g/scenario31")
    parser.add_argument("--csv-name", default="scenario31_dev.csv")
    parser.add_argument("--cache-dir", default="data/processed/deepsense6g")
    parser.add_argument("--ckpt-dir", default="outputs/crossval_s31/lidprob_ckpt")
    parser.add_argument("--log", default="outputs/crossval_s31/lidprob_oof.jsonl")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--label-smoothing", type=float, default=0.1, help="keeps the log-probs calibrated, not one-hot")
    parser.add_argument("--camera-suffix", default="_camprob_oof_fold", help="camera log-probs joined as token 0")
    parser.add_argument("--width-bins", type=int, default=16, help="only for the file-name stem")
    parser.add_argument("--maps", default=None, help="alternative LiDAR maps .npy, (n, R, A) or (n, C, R, A); each channel standardised")
    parser.add_argument("--out-tag", default="lid", help="writes _<tag>prob_oof_fold<k> and _cam<tag>prob_oof_fold<k>")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = DeepSense6GBeamDataset(args.scenario_dir, args.csv_name, cache_dir=args.cache_dir, modalities=("beam", "lidar"))
    args.num_beams = ds.num_beams
    folds = kfold_indices(ds, args.folds, seed=0)
    if args.maps:
        raw = np.load(args.maps).astype(np.float32)
        axes = (0, 2, 3) if raw.ndim == 4 else (0, 1, 2)
        raw = (raw - raw.mean(axis=axes, keepdims=True)) / raw.std(axis=axes, keepdims=True)
        assert len(raw) == len(ds.beams), (raw.shape, len(ds.beams))
        maps = torch.from_numpy(raw).to(device)
    else:
        maps = torch.from_numpy(ds.lidar_features.astype(np.float32)).to(device)  # (n, range, azimuth), standardised
    beams = torch.from_numpy(ds.beams).to(device)
    n = len(ds.beams)
    ckpt = Path(args.ckpt_dir)
    ckpt.mkdir(parents=True, exist_ok=True)
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    scenario_dir = Path(args.scenario_dir)

    for fold, (_, val_windows) in enumerate(folds):
        val_passes = np.unique(ds.group_ids[val_windows])
        is_val = np.isin(ds.seq_index, val_passes)
        val_idx = np.flatnonzero(is_val)
        train_passes = np.unique(ds.seq_index[~is_val])
        groups = inner_pass_groups(train_passes, args.inner_folds, fold)
        assert not set(np.concatenate(groups)) & set(val_passes)

        logp = np.full((n, ds.num_beams), np.nan)
        val_prob = np.zeros((len(val_idx), ds.num_beams))
        for j, held in enumerate(groups):
            part_held, part_val = ckpt / f"fold{fold}_inner{j}_logits.npy", ckpt / f"fold{fold}_inner{j}_vallogits.npy"
            held_idx = np.flatnonzero(np.isin(ds.seq_index, held))
            if not (part_held.exists() and part_val.exists()):
                fit_idx = np.flatnonzero(~is_val & ~np.isin(ds.seq_index, held))
                assert not np.intersect1d(fit_idx, held_idx).size and not np.intersect1d(fit_idx, val_idx).size
                start = time.time()
                model = train_cnn(maps, beams, fit_idx, args, device, seed=fold * 10 + j)
                held_logits, val_logits = predict(model, maps, held_idx, device), predict(model, maps, val_idx, device)
                np.save(part_held, held_logits)
                np.save(part_val, val_logits)
                record = {
                    "fold": fold, "inner": j, "held_passes": held.tolist(), "n_fit_frames": int(len(fit_idx)),
                    "held_top1": float((held_logits.argmax(1) == ds.beams[held_idx]).mean()),
                    "outer_val_top1": float((val_logits.argmax(1) == ds.beams[val_idx]).mean()),
                    "seconds": round(time.time() - start, 1),
                }
                print(f"fold {fold} inner {j} | held top1 {record['held_top1']:.4f} | outer-val top1 "
                      f"{record['outer_val_top1']:.4f} | {record['seconds']} s", flush=True)
                with open(args.log, "a") as f:
                    f.write(json.dumps(record) + "\n")
                del model
            logp[held_idx] = log_softmax(np.load(part_held).astype(np.float64))
            val_prob += np.exp(log_softmax(np.load(part_val).astype(np.float64)))
        logp[val_idx] = np.log(val_prob / len(groups))
        assert np.isfinite(logp).all(), f"fold {fold}: frames without LiDAR log-probs"

        lidar = to_feature(logp)  # (n, 1, 64) float16, floored like the camera's
        np.save(image_feature_path(scenario_dir, args.cache_dir, args.width_bins, f"_{args.out_tag}prob_oof_fold{fold}"), lidar)
        camera = np.load(image_feature_path(scenario_dir, args.cache_dir, args.width_bins, f"{args.camera_suffix}{fold}"))
        assert camera.shape == lidar.shape, (camera.shape, lidar.shape)
        np.save(image_feature_path(scenario_dir, args.cache_dir, args.width_bins, f"_cam{args.out_tag}prob_oof_fold{fold}"),
                np.concatenate([camera, lidar], axis=1))
        top1 = (logp[val_idx].argmax(1) == ds.beams[val_idx]).mean()
        print(f"fold {fold}: LiDAR-only single-frame val top1 {top1:.4f}; wrote _{args.out_tag}prob and _cam{args.out_tag}prob", flush=True)


if __name__ == "__main__":
    main()
