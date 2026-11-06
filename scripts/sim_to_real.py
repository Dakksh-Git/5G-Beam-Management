"""Sim-to-real: pretrain on the DeepVerse DT31 digital twin, test / fine-tune on real Scenario 31.

DT31 frame k is the ray-traced twin of S31 frame k (src/beammgmt/data/deepverse.py), so
the windows and the 5-fold pass partition are identical. Beam-only models (tf_beam,
lstm_beam), the same hyper-parameters as scripts/crossval.py. Arms, per config/horizon/seed:

  <cfg>_dt31all       trained once on EVERY DT31 window, scored zero-shot on each S31 fold.
                      Legitimate when a twin of the deployment exists before measurements,
                      but the twin contains the validation passes' geometry.
  <cfg>_dt31all_ft    the above, fine-tuned on the S31 fold's training windows.
  <cfg>_dt31strict    trained on the DT31 windows of the fold's TRAINING passes only.
  <cfg>_dt31strict_ft the above, fine-tuned on the same S31 training windows.

From-scratch S31 numbers are in outputs/crossval_s31/rescored.jsonl (tf_beam, lstm_beam, tf_gps).

The default DT31_powers.npy has its codebook chosen on ALL S31 passes, validation passes
included (docs/AUDIT_20261106.md finding 3), so every arm above trains on twin labels tuned
with validation labels. `--per-fold-codebook` uses instead, for fold k, the labels of
DT31_powers_fold{k}[_frac{f}].npy (scripts/build_dt31_perfold.py: codebook chosen on fold
k's training passes only, or on the kept fraction of them). Labels then depend on the fold
(and fraction), so dt31all is pretrained once per fold, the twin checkpoints are no longer
shared across fractions, and arms / checkpoints carry `_pf`:
<cfg>_dt31all_pf<frac>, <cfg>_dt31all_pf_ft<frac>, <cfg>_dt31strict_pf<frac>, <cfg>_dt31strict_pf_ft<frac>.

Low-data regime (`--train-frac f < 1`): each fold keeps a random f of its real TRAINING
passes (fixed per fold); the fine-tune arms and a from-scratch arm `<cfg>_scratch` use only
those, labels get `_frac<f>`. The twin pretraining is unchanged (a twin needs no
measurements), so the pretrained checkpoints are shared across fractions.
Records follow scripts/cross_scenario.py (strata all/link, floored dB loss). Resumable.

    python scripts/sim_to_real.py
    python scripts/sim_to_real.py --summarize
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset, WindowBatches
from beammgmt.data.deepverse import DeepVerseBeamDataset, per_fold_powers_path
from beammgmt.data.splitting import kfold_indices
from beammgmt.eval.protocol import CONFIGS, build_model
from beammgmt.train.trainer import Trainer
from beammgmt.utils.seed import set_seed
from cross_scenario import EvalSet, make_record, record_key
from rescore_checkpoints import frame_metrics, noise_floor

BEAM_CONFIGS = ("tf_beam", "lstm_beam", "tf_gps")


def pass_subset(train_windows: np.ndarray, group_ids: np.ndarray, frac: float, fold: int) -> np.ndarray:
    """Windows of a random `frac` of the passes in `train_windows` (at least one pass), fixed per fold."""
    passes = np.unique(group_ids[train_windows])
    keep = np.random.default_rng(500 + fold).permutation(passes)[: max(1, int(round(frac * len(passes))))]
    return train_windows[np.isin(group_ids[train_windows], keep)]


def arm_labels(name: str, tag: str, per_fold_codebook: bool) -> list[str]:
    """[dt31all, dt31all_ft, dt31strict, dt31strict_ft] labels; `_pf` (and the fraction) when the
    twin's codebook was chosen per fold, so they never collide with the global-codebook arms."""
    if not per_fold_codebook:
        return [f"{name}_dt31all", f"{name}_dt31all_ft{tag}", f"{name}_dt31strict", f"{name}_dt31strict_ft{tag}"]
    return [f"{name}_dt31all_pf{tag}", f"{name}_dt31all_pf_ft{tag}", f"{name}_dt31strict_pf{tag}", f"{name}_dt31strict_pf_ft{tag}"]


def per_fold_twins(args, kw: dict, folds, real_train, group_ids: np.ndarray) -> dict:
    """fold -> DeepVerseBeamDataset with that fold's (and fraction's) codebook, after checking that
    the file was chosen on exactly this run's training passes (or the kept ones)."""
    meta = json.loads((Path(args.dt31_dir) / "DT31_powers_perfold.json").read_text())
    twins = {}
    for fold, (tr, va) in enumerate(folds):
        e = [x for x in meta["entries"] if x["fold"] == fold and np.isclose(x["frac"], args.train_frac)]
        if len(e) != 1:
            raise ValueError(f"no per-fold codebook for fold {fold} frac {args.train_frac:g}: run scripts/build_dt31_perfold.py")
        e = e[0]
        if (e["train_passes"] != np.unique(group_ids[tr]).tolist() or e["val_passes"] != np.unique(group_ids[va]).tolist()
                or e["kept_passes"] != np.unique(group_ids[real_train[fold]]).tolist()):
            raise ValueError(f"fold {fold}: the per-fold codebook was chosen on other passes than this run uses")
        path = per_fold_powers_path(fold, args.train_frac, args.dt31_dir)
        twins[fold] = DeepVerseBeamDataset(powers_path=str(path), **kw)
        print(f"fold {fold}: twin labels from {path.name} ({e['choice']})", flush=True)
    return twins


def run(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.results)
    out.parent.mkdir(parents=True, exist_ok=True)
    ckpt = Path(args.checkpoint_dir)
    done = {record_key(r) for r in map(json.loads, out.open())} if out.exists() else set()

    for horizon in args.horizons:
        mods_needed = {"beam"} | {m for c in args.configs for m in CONFIGS[c][1]}
        kw = dict(seq_len=args.seq_len, horizon=horizon, modalities=tuple(m for m in ("beam", "gps") if m in mods_needed))
        ds31 = DeepSense6GBeamDataset(scenario_dir=args.s31_dir, csv_name=args.s31_csv, **kw)
        dt = DeepVerseBeamDataset(**kw)
        assert np.array_equal(dt.group_ids, ds31.group_ids), "DT31 and S31 windows differ"
        nb = ds31.num_beams
        floor = noise_floor(ds31.powers)
        snr_all = 10.0 * np.log10(np.maximum(ds31.powers.max(axis=1), 1e-12) / floor)
        folds = kfold_indices(ds31, args.folds, seed=0)
        assert all(np.array_equal(a[1], b[1]) for a, b in zip(folds, kfold_indices(dt, args.folds, seed=0)))
        same_dir = np.ones(len(ds31), dtype=bool)
        evals = {f: EvalSet(ds31, va, snr_all, same_dir, args.link_db, args.batch_size, device) for f, (_, va) in enumerate(folds)}

        def score(label, fold, seed, model, **extra):
            ev = evals[fold]
            model.eval()
            with torch.no_grad():  # through the loader, so every modality (beam, gps) reaches the model
                logits = torch.cat([model(inputs) for inputs, _ in ev.loader])
            m = frame_metrics(logits, ev.targets, ev.powers)
            rec = make_record(label, horizon, fold, seed, floor, ev.strata, m, n_val=len(ev.idx), **extra)
            with out.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            done.add(record_key(rec))
            print(f"h{horizon} f{fold} s{seed} {label:>22} | all top1 {rec['all']['top1']:.4f} dB {rec['all']['loss_db_mean']:.3f}"
                  f" | link top1 {rec['link'].get('top1', float('nan')):.4f} dB {rec['link'].get('loss_db_mean', float('nan')):.3f}",
                  flush=True)

        def train(model, ds, idx, run_name, seed, val_loader):
            set_seed(seed)
            Trainer(model=model, train_loader=WindowBatches(ds, idx, args.batch_size, shuffle=True, device=device, seed=seed),
                    val_loader=val_loader, device=device, lr=args.lr, weight_decay=args.weight_decay, log_dir=args.log_dir,
                    checkpoint_dir=ckpt, run_name=run_name, verbose=False).fit(args.epochs)

        def pretrained(kind, mods, twin, ds_idx, run_name, seed, val_loader):
            set_seed(seed)
            model = build_model(kind, mods, nb, args.seq_len).to(device)
            path = ckpt / f"{run_name}_last.pt"
            if path.exists():
                model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            else:
                train(model, twin, ds_idx, run_name, seed, val_loader)
            return model

        tag = f"_frac{args.train_frac:g}" if args.train_frac < 1 else ""
        real_train = [pass_subset(tr, ds31.group_ids, args.train_frac, f) if tag else tr for f, (tr, _) in enumerate(folds)]
        twins = per_fold_twins(args, kw, folds, real_train, ds31.group_ids) if args.per_fold_codebook else {}
        for name in args.configs:
            kind, mods = CONFIGS[name]
            for seed in range(args.seeds):
                arms = arm_labels(name, tag, args.per_fold_codebook)
                if tag:  # from scratch on the same reduced real data
                    scratch = f"{name}_scratch{tag}"
                    for fold in range(args.folds):
                        if (scratch, horizon, str(fold), seed) not in done:
                            set_seed(seed)
                            model = build_model(kind, mods, nb, args.seq_len).to(device)
                            train(model, ds31, real_train[fold], f"{scratch}_h{horizon}_f{fold}_s{seed}", seed, evals[fold].loader)
                            score(scratch, fold, seed, model, n_train=len(real_train[fold]))
                if args.scratch_only:  # control runs (e.g. --epochs 60): no twin arms
                    continue
                if all((a, horizon, str(f), seed) in done for a in arms for f in range(args.folds)):
                    continue
                # twin of the whole deployment: one model, or one per fold when the labels depend on the fold
                if not twins:
                    model = pretrained(kind, mods, dt, np.arange(len(dt)), f"{name}_dt31all_h{horizon}_s{seed}", seed, evals[0].loader)
                    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                for fold, (tr, _) in enumerate(folds):
                    if twins and not all((a, horizon, str(fold), seed) in done for a in arms[:2]):
                        model = pretrained(kind, mods, twins[fold], np.arange(len(dt)), f"{arms[0]}_h{horizon}_f{fold}_s{seed}",
                                           seed, evals[fold].loader)
                        state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    if (arms[0], horizon, str(fold), seed) not in done:
                        model.load_state_dict(state)
                        score(arms[0], fold, seed, model, n_train=len(dt))
                    if (arms[1], horizon, str(fold), seed) not in done:
                        model.load_state_dict(state)
                        train(model, ds31, real_train[fold], f"{arms[1]}_h{horizon}_f{fold}_s{seed}", seed, evals[fold].loader)
                        score(arms[1], fold, seed, model, n_train=len(real_train[fold]))
                # strict: twin of the training passes only
                for fold, (tr, _) in enumerate(folds):
                    if all((a, horizon, str(fold), seed) in done for a in arms[2:]):
                        continue
                    model = pretrained(kind, mods, twins.get(fold, dt), tr, f"{arms[2]}_h{horizon}_f{fold}_s{seed}", seed,
                                       evals[fold].loader)
                    if (arms[2], horizon, str(fold), seed) not in done:
                        score(arms[2], fold, seed, model, n_train=len(tr))
                    if (arms[3], horizon, str(fold), seed) not in done:
                        train(model, ds31, real_train[fold], f"{arms[3]}_h{horizon}_f{fold}_s{seed}", seed, evals[fold].loader)
                        score(arms[3], fold, seed, model, n_train=len(real_train[fold]))


def summarize(args):
    rows = [json.loads(line) for line in Path(args.results).open()]
    ref = [json.loads(line) for line in Path(args.indomain).open()]

    def per_fold(recs, label, horizon, stratum, key):
        out = {}
        for f in range(args.folds):
            v = [r[stratum][key] for r in recs if r["config"] == label and r["horizon"] == horizon and str(r["fold"]) == str(f)
                 and r[stratum].get("n", 0)]
            if v:
                out[f] = float(np.mean(v))
        return out

    for horizon in args.horizons:
        print(f"\n== h{horizon}: mean over folds (top-1 / dB loss); paired vs S31 from scratch ==")
        tag = f"_frac{args.train_frac:g}" if args.train_frac < 1 else ""
        for name in args.configs:
            for stratum in ("all", "link"):
                src, ref_label = (rows, f"{name}_scratch{tag}") if tag else (ref, name)
                base_t, base_d = per_fold(src, ref_label, horizon, stratum, "top1"), per_fold(src, ref_label, horizon, stratum, "loss_db_mean")
                if not base_t:
                    continue
                print(f"  {name} {stratum}: scratch{tag} {np.mean(list(base_t.values())):.4f} / {np.mean(list(base_d.values())):.3f}")
                for label in arm_labels(name, tag, args.per_fold_codebook):
                    arm = label[len(name):]
                    t, d = per_fold(rows, label, horizon, stratum, "top1"), per_fold(rows, label, horizon, stratum, "loss_db_mean")
                    common = sorted(set(t) & set(base_t))
                    if not common:
                        continue
                    dt = [t[f] - base_t[f] for f in common]
                    dd = [d[f] - base_d[f] for f in common]
                    print(f"    {arm:>25}: {np.mean(list(t.values())):.4f} / {np.mean(list(d.values())):.3f}  "
                          f"vs scratch {100 * np.mean(dt):+.1f} pts ({sum(x > 0 for x in dt)}/{len(dt)}), "
                          f"dB {np.mean(dd):+.3f} ({sum(x < 0 for x in dd)}/{len(dd)} lower)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--s31-dir", default="data/raw/deepsense6g/scenario31")
    p.add_argument("--s31-csv", default="scenario31_dev.csv")
    p.add_argument("--results", default="outputs/crossval_s31/sim_to_real.jsonl")
    p.add_argument("--indomain", default="outputs/crossval_s31/rescored.jsonl")
    p.add_argument("--checkpoint-dir", default="outputs/crossval_s31/checkpoints_s2r")
    p.add_argument("--log-dir", default="outputs/crossval_s31/logs_s2r")
    p.add_argument("--configs", nargs="+", default=list(BEAM_CONFIGS), choices=list(BEAM_CONFIGS))
    p.add_argument("--horizons", nargs="+", type=int, default=[1, 5])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seq-len", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--link-db", type=float, default=3.0)
    p.add_argument("--train-frac", type=float, default=1.0, help="fraction of each fold's real training passes")
    p.add_argument("--scratch-only", action="store_true", help="with --train-frac < 1: only the from-scratch arm")
    p.add_argument("--per-fold-codebook", action="store_true",
                   help="twin labels from the codebook chosen on each fold's training passes (scripts/build_dt31_perfold.py)")
    p.add_argument("--dt31-dir", default="data/processed/deepverse", help="where DT31_powers_fold*.npy live")
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    summarize(args) if args.summarize else run(args)


if __name__ == "__main__":
    main()
