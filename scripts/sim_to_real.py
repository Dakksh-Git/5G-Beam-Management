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
A `persistence` record (repeat the last beam) is written per fold and shown next to every arm.

Protocol v2 (`--recipe v2`, docs/AUDIT_20261106.md step starvation): every training call
(twin pretraining, fine-tune, from scratch) uses grad clip 1.0, warmup and early stopping
(max `--max-epochs`) on an inner split of its own training set by pass: real data
inner_pass_split(real_train[fold], 0.15, seed 1000 + fold) (the kept passes when
`--train-frac` < 1), twin data the same split of the twin windows (seed 2000 + fold).
Fine-tunes start from the pretrained weights at `--ft-lr` (3e-4) with their own warmup;
pretraining and scratch at `--lr` (1e-3). Models via model_extras(recipe="v2"), GPS
gps_mode="geo" on both S31 and DT31. A v2 from-scratch arm runs at every fraction. Labels end
in `_v2`; records carry best_epoch, epochs_run, steps (and pretrain_* for twin arms).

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
from beammgmt.data.splitting import inner_pass_split, kfold_indices
from beammgmt.eval.metrics import persistence_logits
from beammgmt.eval.protocol import CONFIGS, build_model, model_extras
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
    v2 = args.recipe == "v2"
    sfx = "_v2" if v2 else ""
    gps_mode = "geo" if v2 else "std"
    out = Path(args.results)
    out.parent.mkdir(parents=True, exist_ok=True)
    ckpt = Path(args.checkpoint_dir)
    done = {record_key(r) for r in map(json.loads, out.open())} if out.exists() else set()

    for horizon in args.horizons:
        mods_needed = {"beam"} | {m for c in args.configs for m in CONFIGS[c][1]}
        kw = dict(seq_len=args.seq_len, horizon=horizon, modalities=tuple(m for m in ("beam", "gps") if m in mods_needed))
        ds31 = DeepSense6GBeamDataset(scenario_dir=args.s31_dir, csv_name=args.s31_csv, gps_mode=gps_mode, **kw)
        kw_dt = dict(kw, gps_mode=gps_mode, s31_csv=str(Path(args.s31_dir) / args.s31_csv))
        dt = DeepVerseBeamDataset(**kw_dt)
        assert np.array_equal(dt.group_ids, ds31.group_ids), "DT31 and S31 windows differ"
        if "gps" in kw["modalities"]:
            assert dt.gps_features.shape[1] == ds31.gps_features.shape[1], "DT31 and S31 GPS features differ in width"
        nb = ds31.num_beams
        floor = noise_floor(ds31.powers)
        snr_all = 10.0 * np.log10(np.maximum(ds31.powers.max(axis=1), 1e-12) / floor)
        folds = kfold_indices(ds31, args.folds, seed=0)
        assert all(np.array_equal(a[1], b[1]) for a, b in zip(folds, kfold_indices(dt, args.folds, seed=0)))
        same_dir = np.ones(len(ds31), dtype=bool)
        evals = {f: EvalSet(ds31, va, snr_all, same_dir, args.link_db, args.batch_size, device) for f, (_, va) in enumerate(folds)}

        def record(label, fold, seed, logits, **extra):
            ev = evals[fold]
            m = frame_metrics(logits, ev.targets, ev.powers)
            rec = make_record(label, horizon, fold, seed, floor, ev.strata, m, n_val=len(ev.idx), **extra)
            with out.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            done.add(record_key(rec))
            print(f"h{horizon} f{fold} s{seed} {label:>30} | all top1 {rec['all']['top1']:.4f} dB {rec['all']['loss_db_mean']:.3f}"
                  f" | link top1 {rec['link'].get('top1', float('nan')):.4f} dB {rec['link'].get('loss_db_mean', float('nan')):.3f}",
                  flush=True)

        def score(label, fold, seed, model, **extra):
            model.eval()
            with torch.no_grad():  # through the loader, so every modality (beam, gps) reaches the model
                logits = torch.cat([model(inputs) for inputs, _ in evals[fold].loader])
            record(label, fold, seed, logits, recipe=args.recipe, **extra)

        # "repeat the last beam" next to every arm (same windows, same strata)
        for fold in range(args.folds):
            if ("persistence", horizon, str(fold), 0) not in done:
                record("persistence", fold, 0, persistence_logits(evals[fold].history, nb).cpu())

        def train(model, ds, idx, run_name, seed, val_loader, lr, select_seed):
            """v1: fixed epochs. v2: grad clip 1.0, warmup + early stopping on an inner split of `idx` by pass
            (the outer validation fold chooses nothing); returns the fit info, also saved next to the checkpoint."""
            set_seed(seed)
            if not v2:
                Trainer(model=model, train_loader=WindowBatches(ds, idx, args.batch_size, shuffle=True, device=device, seed=seed),
                        val_loader=val_loader, device=device, lr=lr, weight_decay=args.weight_decay, log_dir=args.log_dir,
                        checkpoint_dir=ckpt, run_name=run_name, verbose=False).fit(args.epochs)
                return {}
            if len(np.unique(ds.group_ids[idx])) < 2:
                raise ValueError(f"{run_name}: an inner pass split needs at least two passes")
            fit_idx, sel_idx = inner_pass_split(idx, ds.group_ids, args.select_frac, seed=select_seed)
            trainer = Trainer(model=model, train_loader=WindowBatches(ds, fit_idx, args.batch_size, shuffle=True, device=device, seed=seed),
                              val_loader=val_loader, device=device, lr=lr, weight_decay=args.weight_decay, log_dir=args.log_dir,
                              checkpoint_dir=ckpt, run_name=run_name, verbose=False, grad_clip=1.0)
            info = trainer.fit_early_stopping(WindowBatches(ds, sel_idx, args.batch_size, shuffle=False, device=device),
                                              max_epochs=args.max_epochs)
            info = {k: info[k] for k in ("best_epoch", "epochs_run", "steps", "select_loss")}
            info.update(n_fit=len(fit_idx), n_select=len(sel_idx), lr=lr)
            (ckpt / f"{run_name}_fit.json").write_text(json.dumps(info))
            return info

        def new_model(kind, mods, seed):
            set_seed(seed)
            return build_model(kind, mods, nb, args.seq_len, **model_extras(kind, mods, ds31, args.recipe)).to(device)

        def pretrained(kind, mods, twin, ds_idx, run_name, seed, val_loader, select_seed):
            """Twin pretraining (resumable): model and its fit info, prefixed `pretrain_`."""
            model = new_model(kind, mods, seed)
            path = ckpt / f"{run_name}_last.pt"
            if path.exists():
                model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
                fit = ckpt / f"{run_name}_fit.json"
                info = json.loads(fit.read_text()) if fit.exists() else {}
            else:
                info = train(model, twin, ds_idx, run_name, seed, val_loader, args.lr, select_seed)
            return model, {f"pretrain_{k}": v for k, v in info.items()}

        tag = f"_frac{args.train_frac:g}" if args.train_frac < 1 else ""
        real_train = [pass_subset(tr, ds31.group_ids, args.train_frac, f) if tag else tr for f, (tr, _) in enumerate(folds)]
        twins = per_fold_twins(args, kw_dt, folds, real_train, ds31.group_ids) if args.per_fold_codebook else {}
        ft_lr = args.ft_lr if v2 else args.lr
        for name in args.configs:
            kind, mods = CONFIGS[name]
            for seed in range(args.seeds):
                arms = [a + sfx for a in arm_labels(name, tag, args.per_fold_codebook)]
                if tag or v2:  # from scratch on the same real data (v1 at full data: rescored.jsonl)
                    scratch = f"{name}_scratch{tag}{sfx}"
                    for fold in range(args.folds):
                        if (scratch, horizon, str(fold), seed) not in done:
                            model = new_model(kind, mods, seed)
                            info = train(model, ds31, real_train[fold], f"{scratch}_h{horizon}_f{fold}_s{seed}", seed,
                                         evals[fold].loader, args.lr, 1000 + fold)
                            score(scratch, fold, seed, model, n_train=len(real_train[fold]), **info)
                if args.scratch_only:  # control runs (e.g. --epochs 60): no twin arms
                    continue
                if all((a, horizon, str(f), seed) in done for a in arms for f in range(args.folds)):
                    continue
                # twin of the whole deployment: one model, or one per fold when the labels depend on the fold
                if not twins:
                    model, pre = pretrained(kind, mods, dt, np.arange(len(dt)), f"{name}_dt31all{sfx}_h{horizon}_s{seed}", seed,
                                            evals[0].loader, 2000)
                    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                for fold, (tr, _) in enumerate(folds):
                    if twins and not all((a, horizon, str(fold), seed) in done for a in arms[:2]):
                        model, pre = pretrained(kind, mods, twins[fold], np.arange(len(dt)), f"{arms[0]}_h{horizon}_f{fold}_s{seed}",
                                                seed, evals[fold].loader, 2000 + fold)
                        state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    if (arms[0], horizon, str(fold), seed) not in done:
                        model.load_state_dict(state)
                        score(arms[0], fold, seed, model, n_train=len(dt), **pre, **unprefixed(pre))
                    if (arms[1], horizon, str(fold), seed) not in done:
                        model.load_state_dict(state)
                        info = train(model, ds31, real_train[fold], f"{arms[1]}_h{horizon}_f{fold}_s{seed}", seed,
                                     evals[fold].loader, ft_lr, 1000 + fold)
                        score(arms[1], fold, seed, model, n_train=len(real_train[fold]), **pre, **info)
                # strict: twin of the training passes only
                for fold, (tr, _) in enumerate(folds):
                    if all((a, horizon, str(fold), seed) in done for a in arms[2:]):
                        continue
                    model, pre = pretrained(kind, mods, twins.get(fold, dt), tr, f"{arms[2]}_h{horizon}_f{fold}_s{seed}", seed,
                                            evals[fold].loader, 2000 + fold)
                    if (arms[2], horizon, str(fold), seed) not in done:
                        score(arms[2], fold, seed, model, n_train=len(tr), **pre, **unprefixed(pre))
                    if (arms[3], horizon, str(fold), seed) not in done:
                        info = train(model, ds31, real_train[fold], f"{arms[3]}_h{horizon}_f{fold}_s{seed}", seed,
                                     evals[fold].loader, ft_lr, 1000 + fold)
                        score(arms[3], fold, seed, model, n_train=len(real_train[fold]), **pre, **info)


def unprefixed(pre: dict) -> dict:
    """A zero-shot arm's own training is its pretraining: best_epoch / epochs_run / steps without the prefix."""
    return {k[len("pretrain_"):]: v for k, v in pre.items() if k.startswith("pretrain_")}


def summarize(args):
    rows = [json.loads(line) for line in Path(args.results).open()]
    ref = [json.loads(line) for line in Path(args.indomain).open()] if Path(args.indomain).exists() else []
    v2 = args.recipe == "v2"
    sfx = "_v2" if v2 else ""
    persist_rows = [r for r in rows if r["config"] == "persistence"]
    if not persist_rows and Path(args.persistence_from).exists():  # results written before persistence rows existed
        persist_rows = [r for r in map(json.loads, Path(args.persistence_from).open()) if r["config"] == "persistence"]

    def per_fold(recs, label, horizon, stratum, key):
        out = {}
        for f in range(args.folds):
            v = [r[stratum][key] for r in recs if r["config"] == label and r["horizon"] == horizon and str(r["fold"]) == str(f)
                 and r[stratum].get("n", 0)]
            if v:
                out[f] = float(np.mean(v))
        return out

    def mean_of(recs, label, key):
        v = [r[key] for r in recs if r["config"] == label and key in r]
        return f"{np.mean(v):.0f}" if v else "-"

    for horizon in args.horizons:
        tag = f"_frac{args.train_frac:g}" if args.train_frac < 1 else ""
        print(f"\n== h{horizon}{tag} recipe {args.recipe}: mean over folds (top-1 / dB loss); paired vs S31 from scratch;"
              f" persistence = repeat the last beam ==")
        for name in args.configs:
            for stratum in ("all", "link"):
                src, ref_label = (rows, f"{name}_scratch{tag}{sfx}") if (tag or v2) else (ref, name)
                base_t, base_d = per_fold(src, ref_label, horizon, stratum, "top1"), per_fold(src, ref_label, horizon, stratum, "loss_db_mean")
                pt, pd_ = per_fold(persist_rows, "persistence", horizon, stratum, "top1"), per_fold(persist_rows, "persistence", horizon, stratum, "loss_db_mean")
                persist = f"{np.mean(list(pt.values())):.4f} / {np.mean(list(pd_.values())):.3f}" if pt else "n/a"
                if not base_t:
                    continue
                print(f"  {name} {stratum}: persistence {persist} | scratch{tag}{sfx} {np.mean(list(base_t.values())):.4f} / "
                      f"{np.mean(list(base_d.values())):.3f} (best epoch {mean_of(src, ref_label, 'best_epoch')}, "
                      f"steps {mean_of(src, ref_label, 'steps')})")
                for label in [a + sfx for a in arm_labels(name, tag, args.per_fold_codebook)]:
                    arm = label[len(name):]
                    t, d = per_fold(rows, label, horizon, stratum, "top1"), per_fold(rows, label, horizon, stratum, "loss_db_mean")
                    common = sorted(set(t) & set(base_t))
                    if not common:
                        continue
                    dt = [t[f] - base_t[f] for f in common]
                    dd = [d[f] - base_d[f] for f in common]
                    vs_p = [t[f] - pt[f] for f in common if f in pt]
                    print(f"    {arm:>28}: {np.mean(list(t.values())):.4f} / {np.mean(list(d.values())):.3f}  "
                          f"vs scratch {100 * np.mean(dt):+.1f} pts ({sum(x > 0 for x in dt)}/{len(dt)}), "
                          f"dB {np.mean(dd):+.3f} ({sum(x < 0 for x in dd)}/{len(dd)} lower)"
                          + (f", vs persistence {100 * np.mean(vs_p):+.1f} pts ({sum(x > 0 for x in vs_p)}/{len(vs_p)})" if vs_p else "")
                          + (f", best epoch {mean_of(rows, label, 'best_epoch')}, steps {mean_of(rows, label, 'steps')}" if v2 else ""))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--s31-dir", default="data/raw/deepsense6g/scenario31")
    p.add_argument("--s31-csv", default="scenario31_dev.csv")
    p.add_argument("--results", default="outputs/crossval_s31/sim_to_real.jsonl")
    p.add_argument("--indomain", default="outputs/crossval_s31/rescored.jsonl")
    p.add_argument("--persistence-from", default="outputs/crossval_s31/cross_scenario.jsonl",
                   help="--summarize: persistence rows when the results file has none")
    p.add_argument("--checkpoint-dir", default="outputs/crossval_s31/checkpoints_s2r")
    p.add_argument("--log-dir", default="outputs/crossval_s31/logs_s2r")
    p.add_argument("--configs", nargs="+", default=list(BEAM_CONFIGS), choices=list(BEAM_CONFIGS))
    p.add_argument("--horizons", nargs="+", type=int, default=[1, 5])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--epochs", type=int, default=30, help="v1: fixed epoch count")
    p.add_argument("--seq-len", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3, help="twin pretraining and from-scratch (v1: fine-tunes too)")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--link-db", type=float, default=3.0)
    p.add_argument("--train-frac", type=float, default=1.0, help="fraction of each fold's real training passes")
    p.add_argument("--scratch-only", action="store_true", help="only the from-scratch arm")
    p.add_argument("--per-fold-codebook", action="store_true",
                   help="twin labels from the codebook chosen on each fold's training passes (scripts/build_dt31_perfold.py)")
    p.add_argument("--dt31-dir", default="data/processed/deepverse", help="where DT31_powers_fold*.npy live")
    p.add_argument("--recipe", choices=("v1", "v2"), default="v1",
                   help="v2 (scripts/crossval.py): geo GPS, pre-LN + token norm, grad clip 1.0, warmup + early stopping "
                        "on an inner pass split; labels get _v2")
    p.add_argument("--max-epochs", type=int, default=150, help="v2: early-stopping cap")
    p.add_argument("--select-frac", type=float, default=0.15, help="v2: share of training passes held back for selection")
    p.add_argument("--ft-lr", type=float, default=3e-4, help="v2: fine-tune learning rate (from the pretrained weights)")
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    summarize(args) if args.summarize else run(args)


if __name__ == "__main__":
    main()
