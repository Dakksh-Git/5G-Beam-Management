"""Sweep-overhead vs dB-loss curves from the saved cross-validation checkpoints.

For each configuration and horizon, reloads every fold x seed `*_last.pt`, predicts
its validation fold and evaluates the fixed-K and confidence-adaptive measurement
policies of `beammgmt.eval.overhead`. Curves are averaged over runs (each run weighs
equally) and written to outputs/crossval/overhead.json; a table is printed.

    python scripts/overhead_curve.py
    python scripts/overhead_curve.py --configs tf_all lstm_all --horizons 5
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset, WindowBatches
from beammgmt.data.splitting import kfold_indices
from beammgmt.eval.metrics import linear_extrapolation_logits, persistence_logits
from beammgmt.eval.overhead import overhead_curve
from beammgmt.eval.protocol import CONFIGS, build_model, fit_linear_baseline


def average(curves: list[dict]) -> dict:
    out = {}
    for policy in ("fixed", "adaptive"):
        rows = []
        for i, row in enumerate(curves[0][policy]):
            rows.append({key: float(np.mean([c[policy][i][key] for c in curves])) for key in row})
        out[policy] = rows
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", default=["lstm_beam", "tf_beam", "tf_image", "lstm_all", "tf_all"])
    parser.add_argument("--horizons", nargs="+", type=int, default=[1, 5])
    parser.add_argument("--checkpoints", default="outputs/crossval/checkpoints")
    parser.add_argument("--out", default="outputs/crossval/overhead.json")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--seq-len", type=int, default=8)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    needed = {"beam"} | {m for name in args.configs for m in CONFIGS[name][1]}
    modalities = tuple(m for m in ("beam", "gps", "image", "radar", "lidar") if m in needed)
    results = {}
    for horizon in args.horizons:
        dataset = DeepSense6GBeamDataset(seq_len=args.seq_len, horizon=horizon, modalities=modalities)
        curves = defaultdict(list)
        for fold, (train_idx, val_idx) in enumerate(kfold_indices(dataset, args.folds, seed=0)):
            loader = WindowBatches(dataset, val_idx, 256, shuffle=False, device=device)
            powers = torch.from_numpy(dataset.powers[dataset.target_index[val_idx]]).to(device)

            curves["persistence"].append(overhead_curve(persistence_logits(loader.history, dataset.num_beams), powers))
            k = fit_linear_baseline(torch.from_numpy(dataset.sequences[train_idx, :-1]).to(device),
                                    torch.from_numpy(dataset.sequences[train_idx, -1]).to(device), dataset.num_beams, horizon)
            curves["linear"].append(overhead_curve(linear_extrapolation_logits(loader.history, dataset.num_beams, horizon, k), powers))

            for name in args.configs:
                kind, config_modalities = CONFIGS[name]
                for seed in range(args.seeds):
                    ckpt = Path(args.checkpoints) / f"{name}_h{horizon}_f{fold}_s{seed}_last.pt"
                    if not ckpt.exists():
                        continue
                    model = build_model(kind, config_modalities, dataset.num_beams, args.seq_len).to(device)
                    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
                    model.eval()
                    with torch.no_grad():
                        logits = torch.cat([model(inputs) for inputs, _ in loader])
                    curves[name].append(overhead_curve(logits, powers))

        results[horizon] = {name: {"runs": len(c), **average(c)} for name, c in curves.items()}
        print(f"\n== {horizon} step(s) ahead: served dB loss / share within 1 dB, by beams measured ==")
        ks = [row["k"] for row in results[horizon]["persistence"]["fixed"]]
        print(f"{'config':>12} {'runs':>4} " + " ".join(f"{'K=' + str(k):>12}" for k in ks))
        for name, res in results[horizon].items():
            cells = " ".join(f"{r['loss_db']:>5.2f}/{r['within_margin']:.3f}" for r in res["fixed"])
            print(f"{name:>12} {res['runs']:>4} {cells}")
        print(f"\n  confidence-adaptive (measure top beams until predicted probability >= p):")
        for name, res in results[horizon].items():
            if name in ("persistence", "linear"):
                continue  # their "probabilities" are a distance ranking, not calibrated
            cells = " ".join(f"p{r['coverage']:.2f}: K={r['mean_k']:.2f} {r['loss_db']:.2f}dB" for r in res["adaptive"])
            print(f"{name:>12} {cells}")

    Path(args.out).write_text(json.dumps(results, indent=1))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
