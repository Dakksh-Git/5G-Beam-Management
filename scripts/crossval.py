"""Grouped k-fold x multi-seed comparison of input modalities and sequence models on
DeepSense6G Scenario 9.

Every configuration is trained on the same folds (whole vehicle passes held out) with
the same seeds, so configurations can be compared pairwise run by run. Reports
last-epoch metrics (no best-epoch picking on the val fold). One JSON line per finished
run is appended to the results file, and finished runs are skipped on restart.

    python scripts/crossval.py                       # run everything still missing
    python scripts/crossval.py --summarize           # print the tables only
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset, WindowBatches
from beammgmt.data.splitting import kfold_indices
from beammgmt.eval.metrics import distance_based_accuracy, persistence_logits, power_ratio, topk_accuracy
from beammgmt.models.lstm import MultimodalBeamLSTM
from beammgmt.models.multimodal import MultimodalBeamTransformer
from beammgmt.train.trainer import Trainer
from beammgmt.utils.seed import set_seed

# name -> (sequence model, input modalities)
CONFIGS = {
    "lstm_beam": ("lstm", ("beam",)),
    "tf_beam": ("transformer", ("beam",)),
    "tf_gps": ("transformer", ("gps",)),
    "lstm_image": ("lstm", ("image",)),
    "tf_image": ("transformer", ("image",)),
    "tf_beam_image": ("transformer", ("beam", "image")),
    "lstm_all": ("lstm", ("beam", "gps", "image")),
    "tf_all": ("transformer", ("beam", "gps", "image")),
}
METRICS = ("top1", "top3", "top5", "dba", "power_ratio")


def build_model(kind: str, modalities: tuple[str, ...], num_beams: int, seq_len: int):
    if kind == "lstm":
        return MultimodalBeamLSTM(num_beams=num_beams, modalities=modalities)
    return MultimodalBeamTransformer(num_beams=num_beams, modalities=modalities, max_seq_len=seq_len)


def score(logits: torch.Tensor, targets: torch.Tensor, powers: torch.Tensor) -> dict:
    acc = topk_accuracy(logits, targets, ks=(1, 3, 5))
    return {
        "top1": acc[1],
        "top3": acc[3],
        "top5": acc[5],
        "dba": distance_based_accuracy(logits, targets),
        "power_ratio": power_ratio(logits, powers),
    }


def run(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results_path = Path(args.results)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if results_path.exists():
        done = {(r["config"], r["horizon"], r["fold"], r["seed"]) for r in map(json.loads, results_path.open())}

    for horizon in args.horizons:
        dataset = DeepSense6GBeamDataset(
            seq_len=args.seq_len, horizon=horizon, modalities=("beam", "gps", "image"), image_suffix=args.image_suffix
        )
        folds = kfold_indices(dataset, args.folds, seed=0)  # one fixed partition of the passes

        for fold, (train_idx, val_idx) in enumerate(folds):
            if args.image_suffix_per_fold:
                dataset.load_image_features(f"{args.image_suffix_per_fold}{fold}")
            val_loader = WindowBatches(dataset, val_idx, args.batch_size, shuffle=False, device=device)
            powers = torch.from_numpy(dataset.powers[dataset.target_index[val_idx]]).to(device)

            if ("persistence", horizon, fold, 0) not in done:
                logits = persistence_logits(val_loader.history, dataset.num_beams)
                record = {"config": "persistence", "horizon": horizon, "fold": fold, "seed": 0, "n_val": len(val_idx)}
                record.update(score(logits, val_loader.targets, powers))
                with results_path.open("a") as f:
                    f.write(json.dumps(record) + "\n")

            for name in args.configs:
                kind, modalities = CONFIGS[name]
                label = name + args.label_suffix
                for seed in range(args.seeds):
                    if (label, horizon, fold, seed) in done:
                        continue
                    set_seed(seed)
                    model = build_model(kind, modalities, dataset.num_beams, args.seq_len)
                    train_loader = WindowBatches(dataset, train_idx, args.batch_size, shuffle=True, device=device, seed=seed)
                    trainer = Trainer(
                        model=model,
                        train_loader=train_loader,
                        val_loader=val_loader,
                        device=device,
                        lr=args.lr,
                        weight_decay=args.weight_decay,
                        log_dir="outputs/crossval/logs",
                        checkpoint_dir="outputs/crossval/checkpoints",
                        run_name=f"{label}_h{horizon}_f{fold}_s{seed}",
                        verbose=False,
                    )
                    trainer.fit(args.epochs)
                    logits, targets = trainer.predict(val_loader)

                    record = {
                        "config": label,
                        "horizon": horizon,
                        "fold": fold,
                        "seed": seed,
                        "n_val": len(val_idx),
                        "n_params": sum(p.numel() for p in model.parameters()),
                    }
                    record.update(score(logits, targets, powers))
                    with results_path.open("a") as f:
                        f.write(json.dumps(record) + "\n")
                    print(
                        f"h{horizon} fold {fold} seed {seed} {label:>16} | top1 {record['top1']:.4f} "
                        f"| top3 {record['top3']:.4f} | dba {record['dba']:.4f} | pwr {record['power_ratio']:.4f}",
                        flush=True,
                    )


def summarize(args):
    records = [json.loads(line) for line in Path(args.results).open()]
    for horizon in sorted({r["horizon"] for r in records}):
        rows = [r for r in records if r["horizon"] == horizon]
        names = list(dict.fromkeys(r["config"] for r in rows))
        print(f"\n== {horizon} step(s) ahead: mean +/- std over fold x seed runs ==")
        print(f"{'config':>22} {'runs':>4} {'params':>8} " + " ".join(f"{m:>15}" for m in METRICS))
        for name in names:
            mine = [r for r in rows if r["config"] == name]
            cells = " ".join(
                f"{np.mean([r[m] for r in mine]):>7.4f}+/-{np.std([r[m] for r in mine]):.4f}" for m in METRICS
            )
            print(f"{name:>22} {len(mine):>4} {mine[0].get('n_params', 0):>8} {cells}")

        for a, b in args.pairs:
            by_run = lambda n: {(r["fold"], r["seed"]): r for r in rows if r["config"] == n}  # noqa: E731
            runs_a, runs_b = by_run(a), by_run(b)
            shared = sorted(set(runs_a) & set(runs_b))
            if not shared:
                continue
            print(f"  {a} minus {b}, paired over {len(shared)} runs:")
            for m in ("top1", "top3", "dba", "power_ratio"):
                diff = np.array([runs_a[k][m] - runs_b[k][m] for k in shared])
                # seeds within a fold share a val set, so average seeds first and
                # take the spread across folds: n_folds independent-ish differences
                per_fold = np.array([diff[[k[0] == f for k in shared]].mean() for f in sorted({k[0] for k in shared})])
                sem = per_fold.std(ddof=1) / np.sqrt(len(per_fold)) if len(per_fold) > 1 else float("nan")
                wins = int((per_fold > 0).sum())
                print(f"    {m:>12}: {diff.mean():+.4f}  (fold-level s.e. {sem:.4f}, ahead in {wins}/{len(per_fold)} folds)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="outputs/crossval/results.jsonl")
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--horizons", nargs="+", type=int, default=[1, 5])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-suffix", default="", help="read <scenario>_resnet18_w16<suffix>.npy for every fold")
    parser.add_argument("--image-suffix-per-fold", default="", help="read ...<suffix><fold>.npy, one file per fold")
    parser.add_argument("--label-suffix", default="", help="appended to config names in the results file")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument(
        "--pairs",
        nargs="*",
        default=["tf_image:lstm_image", "tf_all:lstm_all", "tf_beam:lstm_beam", "tf_image:tf_beam", "tf_all:tf_image"],
    )
    args = parser.parse_args()
    args.pairs = [tuple(p.split(":")) for p in args.pairs]

    if not args.summarize:
        run(args)
    summarize(args)


if __name__ == "__main__":
    main()
