"""Grouped k-fold x multi-seed comparison of input modalities and sequence models on
DeepSense6G Scenario 9.

Every configuration is trained on the same folds (whole vehicle passes held out) with
the same seeds, so configurations can be compared pairwise run by run. Reports
last-epoch metrics (no best-epoch picking on the val fold). One JSON line per finished
run is appended to the results file, and finished runs are skipped on restart.

Two non-learned baselines are scored on every fold: persistence ("repeat the last
beam") and constant-velocity extrapolation of the beam history ("linear", its fit
length chosen on the training windows of that fold).

    python scripts/crossval.py                       # run everything still missing
    python scripts/crossval.py --configs tf_radar lstm_radar
    python scripts/crossval.py --summarize           # print the tables only
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset, WindowBatches
from beammgmt.data.splitting import (inner_pass_split, kfold_indices, random_inner_split, random_kfold_indices,
                                     subsample_train_passes)
from beammgmt.eval.metrics import linear_extrapolation_logits, persistence_logits
from beammgmt.eval.protocol import (CONFIGS, METRICS, build_model, fit_linear_baseline, initial_image_suffix,
                                    model_extras, score)
from beammgmt.train.trainer import Trainer
from beammgmt.utils.seed import set_seed

LOWER_IS_BETTER = {"rsrp_diff_db"}


def write_record(path: Path, record: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def train_kw(args):
    """Training-target options for the loaders that fit weights."""
    return {"soft_tau_db": args.soft_tau_db, "soft_mix": args.soft_mix, "label_smoothing": args.label_smoothing}


def select_kw(args):
    """Selection loaders: legacy pure-soft runs (--soft-tau-db alone) select on soft targets, as before.
    The soft-mix and label-smoothing arms select on hard CE, so only the training target differs between arms."""
    return {"soft_tau_db": args.soft_tau_db} if args.soft_mix is None and args.label_smoothing is None else {}


def run(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results_path = Path(args.results)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if results_path.exists():
        done = {(r["config"], r["horizon"], r["fold"], r["seed"]) for r in map(json.loads, results_path.open())}

    # beam history is always loaded: the baselines need it
    needed = {"beam"} | {m for name in args.configs for m in CONFIGS[name][1]}
    modalities = tuple(m for m in ("beam", "gps", "image", "radar", "lidar") if m in needed)

    for horizon in args.horizons:
        dataset = DeepSense6GBeamDataset(
            scenario_dir=args.scenario_dir,
            csv_name=args.csv_name,
            seq_len=args.seq_len,
            horizon=horizon,
            modalities=modalities,
            image_suffix=initial_image_suffix(args),
            gps_mode="geo" if args.recipe == "v2" else "std",
        )
        if args.split == "random":  # leaky control only: windows of one pass land on both sides
            folds = random_kfold_indices(len(dataset.group_ids), args.folds, seed=0)
        else:
            folds = kfold_indices(dataset, args.folds, seed=0)  # one fixed partition of the passes
        if args.train_passes:  # small-data experiment: shrink each fold's training passes, keep its val fold
            folds = [(tr[np.isin(dataset.group_ids[tr], subsample_train_passes(
                dataset.seq_index, np.unique(dataset.group_ids[va]), args.train_passes, f))], va)
                for f, (tr, va) in enumerate(folds)]
        budget_choice = {}  # (label, horizon, fold) -> (epochs, {budget: selection loss})
        if results_path.exists():  # resumed runs reuse the budget already chosen for that fold
            for r in map(json.loads, results_path.open()):
                if r.get("horizon") == horizon and "budget" in r:
                    budget_choice[(r["config"], horizon, r["fold"])] = (r["budget"], r["budget_select_loss"])

        for fold, (train_idx, val_idx) in enumerate(folds):
            if args.image_suffix_per_fold and "image" in modalities:
                dataset.load_image_features(f"{args.image_suffix_per_fold}{fold}")
            val_loader = WindowBatches(dataset, val_idx, args.batch_size, shuffle=False, device=device)
            powers = torch.from_numpy(dataset.powers[dataset.target_index[val_idx]]).to(device)

            if ("persistence", horizon, fold, 0) not in done:
                logits = persistence_logits(val_loader.history, dataset.num_beams)
                record = {"config": "persistence", "horizon": horizon, "fold": fold, "seed": 0, "n_val": len(val_idx)}
                record.update(score(logits, val_loader.targets, powers))
                write_record(results_path, record)

            if ("linear", horizon, fold, 0) not in done:
                train_hist = torch.from_numpy(dataset.sequences[train_idx, :-1]).to(device)
                train_tgt = torch.from_numpy(dataset.sequences[train_idx, -1]).to(device)
                k = fit_linear_baseline(train_hist, train_tgt, dataset.num_beams, horizon)
                logits = linear_extrapolation_logits(val_loader.history, dataset.num_beams, horizon, k)
                record = {"config": "linear", "horizon": horizon, "fold": fold, "seed": 0, "n_val": len(val_idx)}
                record["fit_steps"] = k
                record.update(score(logits, val_loader.targets, powers))
                write_record(results_path, record)

            for name in args.configs:
                kind, config_modalities = CONFIGS[name]
                label = name + args.label_suffix
                for seed in range(args.seeds):
                    if (label, horizon, fold, seed) in done:
                        continue
                    set_seed(seed)
                    extra = model_extras(kind, config_modalities, dataset, (args.arch or args.recipe), args.strip_dim)
                    fit_idx, select_idx = train_idx, None
                    if args.recipe == "v2":
                        # inner pass split, fixed per fold (not per seed), so every config selects on the same passes
                        if args.split == "random":
                            fit_idx, select_idx = random_inner_split(train_idx, args.select_frac, seed=1000 + fold)
                        else:
                            fit_idx, select_idx = inner_pass_split(train_idx, dataset.group_ids, args.select_frac, seed=1000 + fold)
                    model = build_model(kind, config_modalities, dataset.num_beams, args.seq_len, **extra)
                    train_loader = WindowBatches(
                        dataset, fit_idx, args.batch_size, shuffle=True, device=device, seed=seed, **train_kw(args)
                    )
                    trainer = Trainer(
                        model=model,
                        train_loader=train_loader,
                        val_loader=val_loader,
                        device=device,
                        lr=args.lr,
                        weight_decay=args.weight_decay,
                        log_dir=args.log_dir,
                        checkpoint_dir=args.checkpoint_dir,
                        run_name=f"{label}_h{horizon}_f{fold}_s{seed}",
                        verbose=False,
                        grad_clip=1.0 if args.recipe == "v2" else None,
                    )
                    fit_info = {}
                    if args.recipe == "v2" and args.budget_grid:
                        # nested epoch-budget selection: cosine budgets tried on the inner split (seed 0 only,
                        # once per config/horizon/fold), the lowest selection loss wins, then every seed is
                        # refit on ALL training passes with that budget. The outer fold chooses nothing.
                        key = (label, horizon, fold)
                        if key not in budget_choice:
                            select_loader = WindowBatches(dataset, select_idx, args.batch_size, shuffle=False, device=device,
                                                          **select_kw(args))
                            losses = {}
                            for budget in args.budget_grid:
                                set_seed(0)
                                probe = build_model(kind, config_modalities, dataset.num_beams, args.seq_len, **extra)
                                probe_trainer = Trainer(
                                    model=probe, val_loader=select_loader, device=device, lr=args.lr, weight_decay=args.weight_decay,
                                    train_loader=WindowBatches(dataset, fit_idx, args.batch_size, shuffle=True, device=device, seed=0,
                                                               **train_kw(args)),
                                    log_dir=args.log_dir, checkpoint_dir=args.checkpoint_dir,
                                    run_name=f"{label}_h{horizon}_f{fold}_budget{budget}", verbose=False, grad_clip=1.0,
                                )
                                probe_trainer.fit(budget)
                                losses[budget] = probe_trainer.selection_loss(select_loader)
                            budget_choice[key] = (min(losses, key=losses.get), losses)
                        budget, losses = budget_choice[key]
                        set_seed(seed)
                        model = build_model(kind, config_modalities, dataset.num_beams, args.seq_len, **extra)
                        trainer = Trainer(
                            model=model, val_loader=val_loader, device=device, lr=args.lr, weight_decay=args.weight_decay,
                            train_loader=WindowBatches(dataset, train_idx, args.batch_size, shuffle=True, device=device, seed=seed,
                                                       **train_kw(args)),
                            log_dir=args.log_dir, checkpoint_dir=args.checkpoint_dir,
                            run_name=f"{label}_h{horizon}_f{fold}_s{seed}", verbose=False, grad_clip=1.0,
                        )
                        trainer.fit(budget)
                        fit_info = {"budget": budget, "budget_select_loss": {str(k): v for k, v in losses.items()},
                                    "n_fit": len(fit_idx), "n_select": len(select_idx), "n_train": len(train_idx)}
                    elif args.recipe == "v2":
                        select_loader = WindowBatches(dataset, select_idx, args.batch_size, shuffle=False, device=device,
                                                      **select_kw(args))
                        fit_info = trainer.fit_early_stopping(select_loader, max_epochs=args.max_epochs)
                        fit_info["n_fit"], fit_info["n_select"] = len(fit_idx), len(select_idx)
                    else:
                        trainer.fit(args.epochs)
                    logits, targets = trainer.predict(val_loader)

                    record = {
                        "config": label,
                        "horizon": horizon,
                        "fold": fold,
                        "seed": seed,
                        "n_val": len(val_idx),
                        "n_params": sum(p.numel() for p in model.parameters()),
                        "recipe": args.recipe,
                        **({"split": args.split} if args.split != "pass" else {}),
                        **({"train_passes": int(len(np.unique(dataset.group_ids[train_idx])))} if args.train_passes else {}),
                        **fit_info,
                    }
                    record.update(score(logits, targets, powers))
                    write_record(results_path, record)
                    print(
                        f"h{horizon} fold {fold} seed {seed} {label:>16} | top1 {record['top1']:.4f} "
                        f"| top3 {record['top3']:.4f} | pwr {record['power_ratio']:.4f} "
                        f"| dB {record['rsrp_diff_db']:.3f} | <=1dB {record['within_1db']:.4f}",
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
                f"{np.mean([r[m] for r in mine]):>7.4f}+/-{np.std([r[m] for r in mine]):.4f}"
                if all(m in r for r in mine)
                else f"{'-':>15}"
                for m in METRICS
            )
            print(f"{name:>22} {len(mine):>4} {mine[0].get('n_params', 0):>8} {cells}")

        for a, b in args.pairs:
            by_run = lambda n: {(r["fold"], r["seed"]): r for r in rows if r["config"] == n}  # noqa: E731
            runs_a, runs_b = by_run(a), by_run(b)
            if not runs_a or not runs_b:
                continue
            # A deterministic baseline has one record per fold (seed 0): pair it with every seed.
            if all(k[1] == 0 for k in runs_b) and len({k[1] for k in runs_a}) > 1:
                runs_b = {k: runs_b[(k[0], 0)] for k in runs_a if (k[0], 0) in runs_b}
            shared = sorted(set(runs_a) & set(runs_b))
            if not shared:
                continue
            print(f"  {a} minus {b}, paired over {len(shared)} runs:")
            for m in ("top1", "top3", "dba", "power_ratio", "rsrp_diff_db", "within_1db"):
                if not all(m in runs_a[k] and m in runs_b[k] for k in shared):
                    continue
                diff = np.array([runs_a[k][m] - runs_b[k][m] for k in shared])
                # seeds within a fold share a val set, so average seeds first and
                # take the spread across folds: n_folds independent-ish differences
                per_fold = np.array([diff[[k[0] == f for k in shared]].mean() for f in sorted({k[0] for k in shared})])
                sem = per_fold.std(ddof=1) / np.sqrt(len(per_fold)) if len(per_fold) > 1 else float("nan")
                wins = int((per_fold < 0).sum() if m in LOWER_IS_BETTER else (per_fold > 0).sum())
                print(f"    {m:>12}: {diff.mean():+.4f}  (fold-level s.e. {sem:.4f}, better in {wins}/{len(per_fold)} folds)")


def main():
    parser = argparse.ArgumentParser()
    # results_v2.jsonl: every run re-scored with the 3GPP dB metrics by
    # scripts/rescore_crossval.py, plus everything trained since. results.jsonl is the
    # original file (2026-09-30), kept unchanged.
    parser.add_argument("--scenario-dir", default="data/raw/deepsense6g/scenario9")
    parser.add_argument("--csv-name", default="scenario9.csv")
    parser.add_argument("--results", default="outputs/crossval/results_v2.jsonl")
    parser.add_argument(
        "--checkpoint-dir",
        default="outputs/crossval/checkpoints",
        help="runs are named <config>_h<h>_f<fold>_s<seed>: use a separate dir per scenario/experiment",
    )
    parser.add_argument("--log-dir", default="outputs/crossval/logs")
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--horizons", nargs="+", type=int, default=[1, 5])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--recipe", choices=("v1", "v2"), default="v1",
                        help="v2: causal geometry GPS features, pre-LN + token LayerNorm, warmup, grad clip, early stopping "
                             "on an inner pass split of the training passes (docs/AUDIT_20261106.md)")
    parser.add_argument("--max-epochs", type=int, default=150, help="v2: early-stopping cap")
    parser.add_argument("--select-frac", type=float, default=0.15, help="v2: share of training passes held back for selection")
    parser.add_argument("--arch", choices=("v1", "v2"), default=None, help="model architecture switches; default = --recipe (ablations)")
    parser.add_argument("--budget-grid", type=int, nargs="*", default=None,
                        help="v2: nested cosine epoch-budget selection on the inner split, then refit on all training passes")
    parser.add_argument("--strip-dim", type=int, default=64, help="v2 LSTM: per-strip width (v1 used 16)")
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-suffix", default="", help="read <scenario>_resnet18_w16<suffix>.npy for every fold")
    parser.add_argument("--image-suffix-per-fold", default="", help="read ...<suffix><fold>.npy, one file per fold")
    parser.add_argument("--label-suffix", default="", help="appended to config names in the results file")
    parser.add_argument(
        "--soft-tau-db", type=float, default=None, help="train on power-derived soft targets (see power_soft_targets)"
    )
    parser.add_argument(
        "--soft-mix", type=float, default=None,
        help="with --soft-tau-db: train on (1-lam) one-hot + lam soft (arXiv 2607.00936 form, CE not focal); select on hard CE"
    )
    parser.add_argument(
        "--label-smoothing", type=float, default=None,
        help="train on (1-eps) one-hot + eps/num_beams (control for --soft-mix); select on hard CE"
    )
    parser.add_argument("--split", choices=("pass", "random"), default="pass",
                        help="random: leaky window-level folds, only for the random-split control experiment")
    parser.add_argument("--train-passes", type=int, default=None,
                        help="small-data experiment: keep N training passes per fold (subsample_train_passes)")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument(
        "--pairs",
        nargs="*",
        default=[
            "tf_image:lstm_image",
            "tf_all:lstm_all",
            "tf_beam:lstm_beam",
            "tf_image:tf_beam",
            "tf_all:tf_image",
            "tf_beam:linear",
            "tf_radar:lstm_radar",
            "tf_radar:tf_image",
            "tf_beam_radar:tf_beam",
            "tf_image_radar:tf_image",
            "tf_all_radar:tf_all",
            "lstm_all_radar:lstm_all",
        ],
    )
    args = parser.parse_args()
    args.pairs = [tuple(p.split(":")) for p in args.pairs]

    if not args.summarize:
        run(args)
    summarize(args)


if __name__ == "__main__":
    main()
