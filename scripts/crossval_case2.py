"""BM-Case2 (temporal beam prediction from Set B L1-RSRP history) cross-validation on DeepSense6G.

Fixes the circular input of the earlier temporal models (docs/AUDIT_20261106.md finding 8):
they read the TRUE best beam of the last 8 frames, which needs a 64-beam sweep every frame.
Here a transformer (beammgmt.models.case2) reads only the measured powers of a fixed Set B
(K beams) at each of the last `seq_len` steps, optionally with causal GPS geometry and
camera log-probs, and predicts the best of 64 at t + horizon.

Protocol = scripts/crossval.py --recipe v2: 5 folds by pass (kfold_indices seed 0) x seeds
0..2, early stopping on an inner 15% pass split (seed 1000 + fold), grad clip 1.0, warmup,
pre-LN + token LayerNorm, causal geometry GPS (gps_mode="geo"), per-fold camera log-probs.
The RSRP noise floor used to scale the inputs is computed on the fold's training passes.

Scored per run on the validation fold (metrics of scripts/rescore_checkpoints.py; strata
"all" = every frame with a measurement, "link" = SNR >= --link-db over the scenario floor):
* the model's top-1 alone: top1/top3/within_1db/loss_db_*;
* closed loop (beammgmt.eval.case2): measure Set B + the top-M predicted beams outside Set B
  each step, serve the strongest: dB loss, within-1 dB, beams measured per step (K + M).
Baselines per fold: setb_hold (last-step strongest Set B beam), setb_now (two-stage:
fresh Set B sweep then refine around its peak), refine_last/refine_now (+/- r window),
oracle_persist (true best beam persistence: needs 64 beams/step, reference only).

Resumable: one JSON line per (config, horizon, fold, seed); finished ones are skipped.
With --frames-dir, every run also writes its per-frame closed-loop losses (with the frame's
drive pass and link flag) for pass-level CIs in scripts/compare_case2.py; finished model runs
whose frames file is missing are re-scored from their saved checkpoint instead of retrained.

    python scripts/crossval_case2.py --sizes 8 16 --inputs rsrp rsrp_gps rsrp_gps_cam
    python scripts/crossval_case2.py --summarize
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from beammgmt.data.case2 import RSRP_CLIP_DB, RSRP_SCALE_DB, SET_B_PATTERNS, Case2Batches, case2_set_b, rsrp_features
from beammgmt.data.deepsense6g import DeepSense6GBeamDataset
from beammgmt.data.splitting import inner_pass_split, kfold_indices
from beammgmt.eval.case2 import (closed_loop, closed_loop_summary, floor_unmeasured, quantise_inputs, quantise_reports,
                                 refine_summary, refine_window,
                                 setb_argmax_logits)
from beammgmt.eval.metrics import persistence_logits
from beammgmt.eval.protocol import initial_image_suffix
from beammgmt.models.case2 import Case2BeamTransformer
from beammgmt.train.trainer import Trainer
from beammgmt.utils.seed import set_seed
from rescore_checkpoints import frame_metrics, noise_floor, summarise  # scripts/ is on sys.path when run as a script

INPUT_SETS = {"rsrp": ("rsrp",), "rsrp_gps": ("rsrp", "gps"), "rsrp_gps_cam": ("rsrp", "gps", "image")}
MODEL_MS = (1, 2, 4)
BASELINE_MS = (0, 1, 2, 4)


def write_record(path: Path, record: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def model_metrics(logits: torch.Tensor, targets: np.ndarray, raw: np.ndarray, strata_np: dict) -> dict:
    m = frame_metrics(logits, targets, raw)
    return {f"top1_{s}": summarise(m, mask) for s, mask in strata_np.items()}


def write_frames(frames_dir, name, horizon, fold, seed, groups, link, logits=None, ms=(), powers=None, set_b=None,
                 refine=None, select=None):
    """Per-frame closed-loop dB loss (loss_m{M}, or loss_refine) + pass id + link flag for one run."""
    if frames_dir is None:
        return
    out = {"groups": groups, "link": link}
    for m in ms:
        if m > 0 and logits is None:
            continue
        out[f"loss_m{m}"] = closed_loop(logits, powers, set_b, m, select)[0].cpu().numpy()
    if refine is not None:
        out["loss_refine"] = refine_window(refine[0], powers, set_b, refine[1], select)[0].cpu().numpy()
    if logits is not None:
        out["top1"] = logits.argmax(1).cpu().numpy()
    np.savez_compressed(frames_path(frames_dir, name, horizon, fold, seed), **out)


def frames_path(frames_dir, name, horizon, fold, seed) -> Path:
    return Path(frames_dir) / f"{name}_h{horizon}_f{fold}_s{seed}.npz"


def has_frames(frames_dir, name, horizon, fold, seed) -> bool:
    return frames_dir is None or frames_path(frames_dir, name, horizon, fold, seed).exists()


def set_b_label(k: int, pattern: str) -> str:
    return f"k{k}" if pattern == "uniform" else f"k{k}{pattern}"


def run(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    results = Path(args.results)
    results.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if results.exists():
        done = {(r["config"], r["horizon"], r["fold"], r["seed"]) for r in map(json.loads, results.open())}
    fdir = args.frames_dir
    if fdir is not None:
        Path(fdir).mkdir(parents=True, exist_ok=True)
    needed = {m for name in args.inputs for m in INPUT_SETS[name]} - {"rsrp"}
    modalities = ("beam",) + tuple(m for m in ("gps", "image") if m in needed)  # "beam": targets + oracle only

    for horizon in args.horizons:
        ds = DeepSense6GBeamDataset(
            scenario_dir=args.scenario_dir, csv_name=args.csv_name, seq_len=args.seq_len, horizon=horizon,
            modalities=modalities, image_suffix=initial_image_suffix(args), gps_mode="geo",
        )
        floor_all = noise_floor(ds.powers)  # strata only, as rescore_checkpoints.py
        snr_all = 10.0 * np.log10(np.maximum(ds.powers.max(axis=1), 1e-12) / floor_all)
        scoring = floor_unmeasured(ds.powers)
        folds = kfold_indices(ds, args.folds, seed=0)
        for fold, (train_idx, val_idx) in enumerate(folds):
            if args.only_folds is not None and fold not in args.only_folds:
                continue
            if "image" in needed and args.image_suffix_per_fold:
                ds.load_image_features(f"{args.image_suffix_per_fold}{fold}")
            train_passes = np.unique(ds.group_ids[train_idx])
            floor_train = noise_floor(ds.powers[np.isin(ds.seq_index, train_passes)])
            rows = ds.target_index[val_idx]
            last_rows = ds.window_starts[val_idx] + ds.seq_len - 1
            if not (last_rows < rows).all():
                raise AssertionError("a history step is not before its target")
            raw, targets = ds.powers[rows], ds.beams[rows]
            measured = raw.max(axis=1) > 0
            strata_np = {"all": measured, "link": measured & (snr_all[rows] >= args.link_db)}
            strata = {k: torch.from_numpy(v).to(device) for k, v in strata_np.items()}
            groups_val, link_val = ds.group_ids[val_idx], strata_np["link"]
            p_score = torch.from_numpy(scoring[rows]).to(device)
            # what the network sees: exact by default (TR 38.843 assumption), quantised reports with --rsrp-quant
            seen = quantise_reports(ds.powers, 1.0) if args.rsrp_quant else ds.powers
            p_sel = torch.from_numpy(floor_unmeasured(seen[rows])).to(device) if args.rsrp_quant else None
            p_last = torch.from_numpy(seen[last_rows]).to(device)
            p_now = torch.from_numpy(seen[rows]).to(device)
            base = {"horizon": horizon, "fold": fold, "seed": 0, "n_val": int(len(val_idx)), "pattern": args.pattern,
                    **({"rsrp_quant": args.rsrp_quant} if args.rsrp_quant else {})}

            for k in args.sizes:
                set_b = case2_set_b(ds.num_beams, k, args.pattern, args.pattern_seed)
                tag = set_b_label(k, args.pattern)
                radius = args.refine_radius if args.refine_radius is not None else max(1, ds.num_beams // k // 2)
                kb = {**base, "K": k, "set_b": set_b.tolist()}

                hold = setb_argmax_logits(p_last, set_b)
                now = setb_argmax_logits(p_now, set_b)
                oracle = persistence_logits(torch.from_numpy(ds.sequences[val_idx, :-1]).to(device), ds.num_beams)
                baselines = {
                    f"setb_hold_{tag}": (hold, k, "last-step strongest Set B beam held; top-M = its neighbours"),
                    f"setb_now_{tag}": (now, k, "two-stage: fresh Set B sweep, then M neighbours of its peak (2 rounds)"),
                    f"oracle_persist_{tag}": (oracle, ds.num_beams, "ORACLE reference: true best beam persistence, "
                                                                    "needs a 64-beam sweep per step"),
                }
                for name, (logits, input_beams, note) in baselines.items():
                    if not has_frames(fdir, name, horizon, fold, 0):
                        write_frames(fdir, name, horizon, fold, 0, groups_val, link_val, logits, BASELINE_MS, p_score, set_b,
                                     select=p_sel)
                    if (name, horizon, fold, 0) in done:
                        continue
                    rec = {"config": name, **kb, "kind": "baseline", "note": note, "input_beams_per_step": input_beams}
                    rec.update(model_metrics(logits, targets, raw, strata_np))
                    rec.update(closed_loop_summary(logits, p_score, set_b, strata, BASELINE_MS, select=p_sel))
                    write_record(results, rec)
                for name, logits, note in ((f"refine_last_{tag}", hold, "Set B + window +/- r around last-step Set B peak"),
                                           (f"refine_now_{tag}", now, "two-stage: Set B now + window +/- r around its peak")):
                    if not has_frames(fdir, name, horizon, fold, 0):
                        write_frames(fdir, name, horizon, fold, 0, groups_val, link_val, powers=p_score, set_b=set_b,
                                     refine=(logits.argmax(1), radius), select=p_sel)
                    if (name, horizon, fold, 0) in done:
                        continue
                    rec = {"config": name, **kb, "kind": "baseline", "note": note, "radius": radius,
                           "input_beams_per_step": k, "refine": refine_summary(logits.argmax(1), p_score, set_b, radius, strata, select=p_sel)}
                    write_record(results, rec)

                rsrp = rsrp_features(quantise_inputs(ds.powers, set_b, args.rsrp_quant) if args.rsrp_quant else ds.powers,
                                     set_b, floor_train)
                for in_name in args.inputs:
                    mods = INPUT_SETS[in_name]
                    label = f"c2_{in_name}_{tag}{args.label_suffix}"
                    for seed in range(args.seeds):
                        finished = (label, horizon, fold, seed) in done
                        if finished and has_frames(fdir, label, horizon, fold, seed):
                            continue
                        set_seed(seed)
                        fit_idx, select_idx = inner_pass_split(train_idx, ds.group_ids, args.select_frac, seed=1000 + fold)
                        extra = {}
                        if "gps" in mods:
                            extra["gps_dim"] = ds.gps_features.shape[1]
                        if "image" in mods:
                            extra.update(image_width_bins=ds.image_features.shape[1],
                                         image_feature_dim=ds.image_features.shape[2])
                        model = Case2BeamTransformer(ds.num_beams, mods, rsrp_dim=k, max_seq_len=args.seq_len,
                                                     norm_first=True, token_norm=True, **extra)
                        mk = lambda idx, shuffle: Case2Batches(ds, idx, args.batch_size, shuffle, device, rsrp, mods,  # noqa: E731
                                                               seed=seed)
                        val_loader = mk(val_idx, False)
                        if finished:  # re-score the saved run (last.pt = restored best weights) for its frames file
                            ckpt = Path(args.checkpoint_dir) / f"{label}_h{horizon}_f{fold}_s{seed}_last.pt"
                            if not ckpt.exists():
                                print(f"no checkpoint for {ckpt.name}: frames skipped", flush=True)
                                continue
                            model.load_state_dict(torch.load(ckpt, map_location=device))
                            model.to(device).eval()
                            with torch.no_grad():
                                logits = torch.cat([model(_to_dev(h, device)) for h, _ in val_loader])
                            write_frames(fdir, label, horizon, fold, seed, groups_val, link_val, logits, MODEL_MS,
                                         p_score, set_b, select=p_sel)
                            continue
                        trainer = Trainer(model, mk(fit_idx, True), val_loader, device=device, lr=args.lr,
                                          weight_decay=args.weight_decay, log_dir=args.log_dir,
                                          checkpoint_dir=args.checkpoint_dir, run_name=f"{label}_h{horizon}_f{fold}_s{seed}",
                                          verbose=False, grad_clip=1.0)
                        t0 = time.time()
                        fit_info = trainer.fit_early_stopping(mk(select_idx, False), max_epochs=args.max_epochs)
                        logits, tgt = trainer.predict(val_loader)
                        if not np.array_equal(tgt.cpu().numpy(), targets):
                            raise SystemExit("loader targets differ from dataset.beams[target_index]")
                        rec = {"config": label, **kb, "seed": seed, "kind": "model", "inputs": list(mods),
                               "input_beams_per_step": k, "n_params": sum(p.numel() for p in model.parameters()),
                               "recipe": "v2", "floor_train": floor_train, "rsrp_clip_db": list(RSRP_CLIP_DB),
                               "rsrp_scale_db": RSRP_SCALE_DB, **fit_info, "n_fit": len(fit_idx), "n_select": len(select_idx),
                               "seconds": round(time.time() - t0, 1)}
                        rec.update(model_metrics(logits, targets, raw, strata_np))
                        rec.update(closed_loop_summary(logits, p_score, set_b, strata, MODEL_MS, select=p_sel))
                        write_record(results, rec)
                        write_frames(fdir, label, horizon, fold, seed, groups_val, link_val, logits, MODEL_MS, p_score, set_b,
                                     select=p_sel)
                        lk = rec["top1_link"]
                        print(f"h{horizon} f{fold} s{seed} {label:>24} | ep {fit_info['best_epoch']}/{fit_info['epochs_run']} "
                              f"| top1 all {rec['top1_all']['top1']:.4f} link {lk.get('top1', float('nan')):.4f} "
                              f"| link dB {lk.get('loss_db_mean', float('nan')):.3f} "
                              f"| CL m2 link dB {rec['cl_m2']['link'].get('loss_db', float('nan')):.3f}", flush=True)


def _to_dev(history, device):
    return {k: v.to(device) for k, v in history.items()} if isinstance(history, dict) else history.to(device)


def _mean(vals):
    return float(np.mean(vals)) if vals else float("nan")


def summarize(args):
    rows = [json.loads(line) for line in Path(args.results).open()]
    out = {}
    for horizon in sorted({r["horizon"] for r in rows}):
        hr = [r for r in rows if r["horizon"] == horizon]
        names = list(dict.fromkeys(r["config"] for r in hr))
        print(f"\n== h{horizon}: model top-1 alone (no measurement at the target), mean over runs ==")
        print(f"{'config':>28} {'runs':>4} {'stratum':>7} {'top1':>7} {'top3':>7} {'<=1dB':>7} {'dB mean':>8}")
        for name in names:
            mine = [r for r in hr if r["config"] == name and "top1_all" in r]
            for s in ("all", "link"):
                vals = [r[f"top1_{s}"] for r in mine if r[f"top1_{s}"].get("n")]
                if vals:
                    print(f"{name:>28} {len(vals):>4} {s:>7} {_mean([v['top1'] for v in vals]):7.4f} "
                          f"{_mean([v['top3'] for v in vals]):7.4f} {_mean([v['within_1db'] for v in vals]):7.4f} "
                          f"{_mean([v['loss_db_mean'] for v in vals]):8.3f}")

        print(f"\n== h{horizon}: closed loop, measure Set B + top-M each step, serve the strongest measured ==")
        print("   dB loss / within-1 dB / beams per step (share of 64). M=0 = Set B sweep only.")
        print(f"{'config':>28} {'stratum':>7} " + " ".join(f"{'M=' + str(m):>24}" for m in BASELINE_MS) + f" {'input/step':>10}")
        hout = {}
        for name in names:
            mine = [r for r in hr if r["config"] == name]
            entry = {"runs": len(mine), "input_beams_per_step": mine[0].get("input_beams_per_step"), "note": mine[0].get("note", "")}
            for s in ("all", "link"):
                cells = []
                for m in BASELINE_MS:
                    vals = [r[f"cl_m{m}"][s] for r in mine if f"cl_m{m}" in r and r[f"cl_m{m}"][s].get("n")]
                    if not vals:
                        cells.append(f"{'-':>24}")
                        continue
                    agg = {key: _mean([v[key] for v in vals]) for key in ("loss_db", "within_1db", "beams_per_step", "overhead")}
                    entry.setdefault(s, {})[f"m{m}"] = agg
                    cells.append(f"{agg['loss_db']:7.3f}/{agg['within_1db']:.3f}/{agg['beams_per_step']:4.1f}({agg['overhead']:.0%})")
                if "refine" in mine[0]:
                    vals = [r["refine"][s] for r in mine if r["refine"][s].get("n")]
                    agg = {key: _mean([v[key] for v in vals]) for key in ("loss_db", "within_1db", "beams_per_step", "overhead")}
                    entry.setdefault(s, {})["refine"] = agg
                    cells = [f"r={mine[0]['radius']}: {agg['loss_db']:.3f}/{agg['within_1db']:.3f}/{agg['beams_per_step']:.1f}"
                             f"({agg['overhead']:.0%})"]
                if any(c.strip() != "-" for c in cells):
                    print(f"{name:>28} {s:>7} " + " ".join(cells) + f" {entry['input_beams_per_step']!s:>10}")
            hout[name] = entry
        out[horizon] = hout

        if args.compare:
            print(f"\n== h{horizon}: earlier TRUE-history models (overhead_*.json, fixed top-K, no Set B) for reference ==")
            print("   Their inputs are the true past best beams = a 64-beam sweep every step, so the real")
            print("   per-step cost is 64 beams (100%), not K; the K column is only the extra serving sweep.")
            for path in args.compare:
                p = Path(path)
                if not p.exists():
                    continue
                old = json.loads(p.read_text()).get(str(horizon), {})
                for name, res in old.items():
                    cells = {int(r["k"]): r for r in res["fixed"]}
                    print(f"{p.name + ':' + name:>44} " + " ".join(
                        f"K={kk}: {cells[kk]['loss_db']:.3f}/{cells[kk]['within_margin']:.3f}" for kk in (1, 2, 4) if kk in cells))
    if args.closed_loop_out:
        Path(args.closed_loop_out).write_text(json.dumps(out, indent=1))
        print(f"\nwrote {args.closed_loop_out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario-dir", default="data/raw/deepsense6g/scenario31")
    parser.add_argument("--csv-name", default="scenario31_dev.csv")
    parser.add_argument("--results", default="outputs/crossval_s31/case2_results.jsonl")
    parser.add_argument("--checkpoint-dir", default="outputs/crossval_s31/checkpoints_case2")
    parser.add_argument("--log-dir", default="outputs/crossval_s31/logs_case2")
    parser.add_argument("--sizes", type=int, nargs="+", default=[8, 16], help="Set B sizes K")
    parser.add_argument("--pattern", choices=SET_B_PATTERNS, default="uniform")
    parser.add_argument("--pattern-seed", type=int, default=0, help="random pattern only")
    parser.add_argument("--inputs", nargs="+", default=list(INPUT_SETS), choices=list(INPUT_SETS))
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 5])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--only-folds", type=int, nargs="+", default=None, help="smoke tests: run only these folds")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--max-epochs", type=int, default=150)
    parser.add_argument("--select-frac", type=float, default=0.15)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-suffix", default="")
    parser.add_argument("--image-suffix-per-fold", default="_camprob_oof_fold")
    parser.add_argument("--label-suffix", default="")
    parser.add_argument("--refine-radius", type=int, default=None, help="default: half the Set B spacing")
    parser.add_argument("--link-db", type=float, default=3.0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--rsrp-quant", choices=("abs1", "diff2"), default=None,
                        help="exploratory: quantised L1-RSRP reports for inputs and every serving decision (loss on true power)")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--frames-dir", default=None, help="write per-frame closed-loop losses per run (pass-level CIs)")
    parser.add_argument("--closed-loop-out", default=None, help="write the averaged closed-loop table as JSON")
    parser.add_argument("--compare", nargs="*", default=["outputs/crossval_s31/overhead_base.json",
                                                          "outputs/crossval_s31/overhead_camprob.json"])
    args = parser.parse_args()
    if not args.summarize:
        run(args)
    summarize(args)


if __name__ == "__main__":
    main()
