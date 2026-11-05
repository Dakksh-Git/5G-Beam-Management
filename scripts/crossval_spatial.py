"""BM-Case1 (spatial) cross-validation on DeepSense6G Scenario 9: measure Set B, predict the best of 64.

Same outer folds as scripts/crossval.py (kfold_indices(seed=0) over passes), so the
numbers sit next to the temporal results. Per fold, Set B size and history length:

* `best_b`    non-AI: serve the strongest measured Set B beam;
* `parabolic` non-AI: parabolic dB interpolation around it (sub-grid peak);
* `mlp`       SpatialMLP on Set B relative-dB profiles (3 seeds), last epoch, no
              validation-based selection (the project's protocol).

`--history L` feeds the last L snapshots of Set B (L=1 is pure BM-Case1; L>1 adds
temporal context, still predicting the current best beam with `--horizon 0`).

Metrics per record: top1/top3, rsrp_diff_db, within_1db (top-1 alone), and served
loss when Set B plus `extra` best-scored beams outside Set B are measured.

Runs on the CPU by default (tiny models; leaves the GPU to the long jobs).

    python scripts/crossval_spatial.py
    python scripts/crossval_spatial.py --summarize
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset, _build_windows, power_soft_targets
from beammgmt.data.splitting import kfold_indices
from beammgmt.eval.metrics import rsrp_difference_db, topk_accuracy
from beammgmt.eval.spatial import (
    SpatialMLP,
    best_in_set_b_logits,
    parabolic_set_b_logits,
    served_loss_with_set_b,
    set_b_features,
    uniform_set_b,
)
from beammgmt.utils.seed import set_seed
from rescore_checkpoints import noise_floor  # scripts/ is on sys.path when run as a script

EXTRAS = (0, 1, 2, 4, 8)


def evaluate(logits: torch.Tensor, beams: torch.Tensor, powers: torch.Tensor, set_b: np.ndarray) -> dict:
    acc = topk_accuracy(logits, beams, ks=(1, 3))
    diff = rsrp_difference_db(logits, powers)
    out = {"top1": acc[1], "top3": acc[3], "rsrp_diff_db": diff.mean().item(), "within_1db": (diff <= 1.0).float().mean().item()}
    for k in EXTRAS:
        loss = served_loss_with_set_b(logits, powers, set_b, k)
        out[f"served_db_x{k}"] = loss.mean().item()
        out[f"served_1db_x{k}"] = (loss <= 1.0).float().mean().item()
    return out


def floor_unmeasured(powers: np.ndarray) -> np.ndarray:
    """Scoring copy of the power vectors: an unmeasured (NaN -> 0) beam counts as the frame's
    weakest measured beam, so a pick on it is not an infinite dB loss (Scenario 31 has such
    beams; Scenario 9 has none, so its numbers are unchanged). A frame with no measured beam
    becomes flat (zero loss for any pick); there are 79 such rows in Scenario 31."""
    measured_min = np.where(powers > 0, powers, np.inf).min(axis=-1, keepdims=True)
    measured_min = np.where(np.isfinite(measured_min), measured_min, 1.0)
    return np.where(powers > 0, powers, measured_min).astype(np.float32)


def evaluate_strata(logits, beams, powers, set_b, link) -> dict:
    """Metrics on every validation frame, plus `link_*` on link-present frames only."""
    out = evaluate(logits, beams, powers, set_b)
    if link is not None and link.any():
        out.update({f"link_{k}": v for k, v in evaluate(logits[link], beams[link], powers[link], set_b).items()})
        out["link_n"] = int(link.sum().item())
    return out


def train_mlp(x_tr, y_tr, num_beams, args, seed, device):
    set_seed(seed)
    model = SpatialMLP(x_tr[0].numel(), num_beams).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = int(np.ceil(len(x_tr) / args.batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_epoch)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(args.epochs):
        model.train()
        order = torch.randperm(len(x_tr), generator=gen)
        for s in range(0, len(order), args.batch_size):
            idx = order[s : s + args.batch_size]
            logits = model(x_tr[idx])
            target = y_tr[idx]
            if target.dim() == 2:  # soft targets
                loss = -(target * torch.log_softmax(logits, dim=1)).sum(1).mean()
            else:
                loss = nn.functional.cross_entropy(logits, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    return model


def summarize(path: Path):
    rows = [json.loads(line) for line in open(path)]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["history"], r["horizon"], r["set_b"], r["model"])].append(r)
    cols = ["top1", "top3", "rsrp_diff_db", "within_1db", "served_db_x0", "served_db_x2", "served_1db_x2", "served_db_x4"]
    print(f"{'L':>2} {'h':>2} {'|B|':>4} {'model':>12} {'n':>3} " + " ".join(f"{c:>13}" for c in cols))
    for key in sorted(groups):
        rs = groups[key]
        print(f"{key[0]:>2} {key[1]:>2} {key[2]:>4} {key[3]:>12} {len(rs):>3} " + " ".join(f"{np.mean([r[c] for r in rs]):>13.4f}" for c in cols))
    if all("link_top1" in r for r in rows):
        lcols = ["link_n", "link_top1", "link_rsrp_diff_db", "link_within_1db", "link_served_db_x2"]
        print("\nLink-present frames only:")
        print(f"{'L':>2} {'h':>2} {'|B|':>4} {'model':>12} " + " ".join(f"{c:>18}" for c in lcols))
        for key in sorted(groups):
            rs = groups[key]
            print(f"{key[0]:>2} {key[1]:>2} {key[2]:>4} {key[3]:>12} " + " ".join(f"{np.mean([r[c] for r in rs]):>18.4f}" for c in lcols))
    # Fold-wise MLP vs parabolic (fold means over seeds)
    print("\nMLP minus parabolic, per fold (top-1 points / dB):")
    for (L, h, b, m) in sorted(groups):
        if not m.startswith("mlp"):
            continue
        base = {r["fold"]: r for r in groups.get((L, h, b, "parabolic"), [])}
        per_fold = defaultdict(list)
        for r in groups[(L, h, b, m)]:
            per_fold[r["fold"]].append(r)
        d_top1 = [np.mean([r["top1"] for r in v]) - base[f]["top1"] for f, v in sorted(per_fold.items()) if f in base]
        d_db = [np.mean([r["rsrp_diff_db"] for r in v]) - base[f]["rsrp_diff_db"] for f, v in sorted(per_fold.items()) if f in base]
        if d_top1:
            better = sum(d < 0 for d in d_db)
            print(f"  L={L} h={h} |B|={b:>2} {m}: top1 {100 * np.mean(d_top1):+.1f} pts, dB {np.mean(d_db):+.3f} (lower dB in {better}/{len(d_db)} folds)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--history", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--horizon", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--soft-tau-db", type=float, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--results", default="outputs/crossval/spatial_results.jsonl")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--scenario-dir", default="data/raw/deepsense6g/scenario9")
    parser.add_argument("--csv-name", default="scenario9.csv")
    parser.add_argument("--link-db", type=float, default=3.0, help="link-present: target peak >= noise floor + this")
    args = parser.parse_args()

    results = Path(args.results)
    if args.summarize:
        summarize(results)
        return
    torch.set_num_threads(args.threads)
    results.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if results.exists():
        for line in open(results):
            r = json.loads(line)
            done.add((r["fold"], r["history"], r["horizon"], r["set_b"], r["model"], r.get("seed")))

    device = args.device
    ds = DeepSense6GBeamDataset(args.scenario_dir, args.csv_name)  # default windows: crossval.py's partition
    folds = kfold_indices(ds, args.folds, seed=0)
    powers_all, beams_all, seq = ds.powers, ds.beams, ds.seq_index
    scoring_powers = floor_unmeasured(powers_all)
    snr_db = 10.0 * np.log10(np.maximum(powers_all.max(axis=1), 1e-12) / noise_floor(powers_all))
    mlp_name = "mlp" if args.soft_tau_db is None else f"mlp_soft{args.soft_tau_db:g}db"

    for fold, (_, val_windows) in enumerate(folds):
        val_passes = np.unique(ds.group_ids[val_windows])
        for L in args.history:
            starts = _build_windows(seq, L - 1 + args.horizon)
            hist = starts[:, None] + np.arange(L)
            target = starts + L - 1 + args.horizon
            is_val = np.isin(seq[target], val_passes)
            tr, va = np.where(~is_val)[0], np.where(is_val)[0]
            p_va = torch.from_numpy(scoring_powers[target[va]]).to(device)
            link_va = torch.from_numpy(snr_db[target[va]] >= args.link_db).to(device)
            y_va = torch.from_numpy(beams_all[target[va]]).to(device)
            p_last_va = torch.from_numpy(powers_all[hist[va, -1]]).to(device)

            for size in args.sizes:
                set_b = uniform_set_b(ds.num_beams, size)
                base = {"fold": fold, "history": L, "horizon": args.horizon, "set_b": size, "n_val": int(len(va))}

                for name, fn in (("best_b", best_in_set_b_logits), ("parabolic", parabolic_set_b_logits)):
                    if (fold, L, args.horizon, size, name, None) in done:
                        continue
                    rec = {**base, "model": name, "seed": None, **evaluate_strata(fn(p_last_va, set_b), y_va, p_va, set_b, link_va)}
                    with open(results, "a") as f:
                        f.write(json.dumps(rec) + "\n")

                feats = set_b_features(powers_all[hist], set_b)  # (n, L, |B|+1)
                mu, sd = feats[tr, :, -1].mean(), feats[tr, :, -1].std() + 1e-6  # peak level: train stats only
                feats[..., -1] = (feats[..., -1] - mu) / sd
                x_tr = torch.from_numpy(feats[tr]).to(device)
                x_va = torch.from_numpy(feats[va]).to(device)
                if args.soft_tau_db is None:
                    y_tr = torch.from_numpy(beams_all[target[tr]]).to(device)
                else:
                    y_tr = power_soft_targets(torch.from_numpy(powers_all[target[tr]]).to(device), args.soft_tau_db)

                for seed in args.seeds:
                    if (fold, L, args.horizon, size, mlp_name, seed) in done:
                        continue
                    t0 = time.time()
                    model = train_mlp(x_tr, y_tr, ds.num_beams, args, seed, device)
                    with torch.no_grad():
                        logits = model(x_va)
                    rec = {**base, "model": mlp_name, "seed": seed, **evaluate_strata(logits, y_va, p_va, set_b, link_va)}
                    with open(results, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(
                        f"fold {fold} L={L} |B|={size:>2} {mlp_name} seed {seed} | top1 {rec['top1']:.4f} | "
                        f"dB {rec['rsrp_diff_db']:.3f} | <=1dB {rec['within_1db']:.4f} | {time.time() - t0:.0f}s",
                        flush=True,
                    )
    summarize(results)


if __name__ == "__main__":
    main()
