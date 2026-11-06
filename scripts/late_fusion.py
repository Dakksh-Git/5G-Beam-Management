"""Late (output-level) fusion of two trained sequence models, weight chosen leave-one-fold-out.

    log p_fused = log_softmax(logits_A) + w * log_softmax(logits_B)

A = the base model (e.g. tf_all with cross-fitted camera), B = the extra modality's model
(e.g. LiDAR only). Joint training of a fused model can under-learn the weaker modality
(Du et al., ICML 2023, arXiv 2305.01233), and a single scalar cannot overfit 7k frames.

w for fold k is the value on `--grid` that minimises the mean negative log-likelihood of
the true beam over the OTHER folds' validation windows (out-of-sample predictions of
models that never saw those windows), so fold k's own labels never choose its weight.
w = 0 is in the grid: if B adds nothing, the selection says so.

Reports, per horizon and fold (mean over seeds, seed s of A paired with seed s of B):
top-1 / dB loss on all and link-present frames for A alone and for the fused model.

    python scripts/late_fusion.py --scenario-dir data/raw/deepsense6g/scenario31 --csv-name scenario31_dev.csv \\
        --a tf_all:_camprob_oof_fold:_camprob --b tf_image:_lidprob_oof_fold:_lidprob
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset, WindowBatches
from beammgmt.data.splitting import kfold_indices
from beammgmt.eval.protocol import CONFIGS, build_model, model_extras
from rescore_checkpoints import frame_metrics, noise_floor, summarise


def parse_model(spec: str) -> tuple[str, str, str, str]:
    """'config:image_suffix_per_fold:label_suffix[:checkpoint_dir]' (empty parts allowed; no dir = --checkpoint-dir)."""
    parts = (spec.split(":", 3) + ["", "", ""])[:4]
    if parts[0] not in CONFIGS:
        raise ValueError(f"unknown config {parts[0]}")
    return parts[0], parts[1], parts[2], parts[3]


def choose_weight(logp_a: dict, logp_b: dict, targets: dict, fold: int, grid) -> float:
    """w minimising mean NLL over every fold except `fold` (dicts keyed by fold -> list over seeds)."""
    best_w, best_nll = 0.0, np.inf
    for w in grid:
        nll, n = 0.0, 0
        for f in logp_a:
            if f == fold:
                continue
            for la, lb in zip(logp_a[f], logp_b[f]):
                fused = torch.log_softmax(la + w * lb, dim=1)
                nll -= fused[torch.arange(len(targets[f])), targets[f]].sum().item()
                n += len(targets[f])
        if nll / n < best_nll:
            best_w, best_nll = float(w), nll / n
    return best_w


@torch.no_grad()
def predict(ds, val_idx, config, image_suffix, label, ckpt_dir, horizon, fold, seed, args, device):
    kind, mods = CONFIGS[config]
    path = Path(ckpt_dir or args.checkpoint_dir) / f"{config}{label}_h{horizon}_f{fold}_s{seed}_last.pt"
    if not path.exists():
        return None
    if image_suffix:
        ds.load_image_features(f"{image_suffix}{fold}")
    extra = model_extras(kind, mods, ds, args.recipe)
    model = build_model(kind, mods, ds.num_beams, args.seq_len, **extra).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    loader = WindowBatches(ds, val_idx, args.batch_size, shuffle=False, device=device)
    return torch.log_softmax(torch.cat([model(batch) for batch, _ in loader]).float(), dim=1).cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario-dir", default="data/raw/deepsense6g/scenario31")
    parser.add_argument("--csv-name", default="scenario31_dev.csv")
    parser.add_argument("--checkpoint-dir", default="outputs/crossval_s31/checkpoints")
    parser.add_argument("--a", required=True, help="base model config:image_suffix_per_fold:label_suffix[:checkpoint_dir]")
    parser.add_argument("--b", required=True, help="added model, same format")
    parser.add_argument("--horizons", nargs="+", type=int, default=[1, 5])
    parser.add_argument("--grid", nargs="+", type=float, default=[0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--link-db", type=float, default=3.0)
    parser.add_argument("--recipe", choices=("v1", "v2"), default="v1", help="both models must use it")
    parser.add_argument("--out", default="outputs/crossval_s31/late_fusion.jsonl")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    a, b = parse_model(args.a), parse_model(args.b)
    needed = {"beam"} | set(CONFIGS[a[0]][1]) | set(CONFIGS[b[0]][1])
    modalities = tuple(m for m in ("beam", "gps", "image", "radar", "lidar") if m in needed)
    name = f"{a[0]}{a[2]}+{b[0]}{b[2]}"
    out = Path(args.out)

    for horizon in args.horizons:
        ds = DeepSense6GBeamDataset(args.scenario_dir, args.csv_name, seq_len=args.seq_len, horizon=horizon,
                                    modalities=modalities, gps_mode="geo" if args.recipe == "v2" else "std", image_suffix=f"{a[1] or b[1]}0" if (a[1] or b[1]) else "")
        floor = noise_floor(ds.powers)
        snr_all = 10.0 * np.log10(np.maximum(ds.powers.max(axis=1), 1e-12) / floor)
        folds = kfold_indices(ds, args.folds, seed=0)
        logp_a, logp_b, targets, powers, link = defaultdict(list), defaultdict(list), {}, {}, {}
        for fold, (_, val_idx) in enumerate(folds):
            rows = ds.target_index[val_idx]
            targets[fold] = torch.from_numpy(ds.beams[rows])
            powers[fold] = ds.powers[rows]
            link[fold] = (powers[fold].max(axis=1) > 0) & (snr_all[rows] >= args.link_db)
            for seed in range(args.seeds):
                la = predict(ds, val_idx, *a, horizon, fold, seed, args, device)
                lb = predict(ds, val_idx, *b, horizon, fold, seed, args, device)
                if la is None or lb is None:
                    raise SystemExit(f"missing checkpoint for h{horizon} f{fold} s{seed}")
                logp_a[fold].append(la)
                logp_b[fold].append(lb)
            print(f"h{horizon} fold {fold}: predicted {args.seeds} seeds x 2 models", flush=True)

        for fold in range(args.folds):
            w = choose_weight(logp_a, logp_b, targets, fold, args.grid)
            measured = powers[fold].max(axis=1) > 0
            for seed, (la, lb) in enumerate(zip(logp_a[fold], logp_b[fold])):
                rec = {"pair": name, "horizon": horizon, "fold": fold, "seed": seed, "w": w}
                for tag, logits in (("base", la), ("fused", la + w * lb)):
                    m = frame_metrics(logits, targets[fold].numpy(), powers[fold])
                    rec[tag] = {"all": summarise(m, measured), "link": summarise(m, measured & link[fold])}
                with out.open("a") as fh:
                    fh.write(json.dumps(rec) + "\n")
            print(f"h{horizon} fold {fold}: w = {w}", flush=True)

    rows = [json.loads(line) for line in out.open() if json.loads(line)["pair"] == name]
    print(f"\n== {name}: fused minus base, mean over seeds, per fold ==")
    for horizon in args.horizons:
        for stratum in ("all", "link"):
            d_top1, d_db, ws = [], [], []
            for fold in range(args.folds):
                rs = [r for r in rows if r["horizon"] == horizon and r["fold"] == fold]
                d_top1.append(np.mean([r["fused"][stratum]["top1"] - r["base"][stratum]["top1"] for r in rs]))
                d_db.append(np.mean([r["fused"][stratum]["loss_db_mean"] - r["base"][stratum]["loss_db_mean"] for r in rs]))
                ws.append(rs[0]["w"])
            print(f"h{horizon} {stratum:4}: top1 {100 * np.mean(d_top1):+.2f} pts ({sum(x > 0 for x in d_top1)}/5 better), "
                  f"dB {np.mean(d_db):+.4f} ({sum(x < 0 for x in d_db)}/5 lower); w per fold {ws}")


if __name__ == "__main__":
    main()
