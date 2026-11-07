"""Rescore saved cross-validation checkpoints per frame: robust dB loss + SNR strata.

Why: Scenario 31 power vectors have NaN beams (set to 0 by the loader), so a top-1 pick on
one of them gives 10*log10(max/0) = inf, and results.jsonl (means only) cannot be repaired.
S31 is also low-SNR (handoff section 10): "within 1 dB" is nearly automatic when the whole
vector sits on the noise floor, so metrics must also be reported on link-present frames.

For every (config, horizon, fold, seed) checkpoint `<label>_h<h>_f<fold>_s<seed>_last.pt`
(the weights `crossval.py` scored), this rebuilds the same dataset, fold partition and
validation windows, predicts, and:
* checks top-1 against the original results file (must match to 1e-6, else it stops);
* per frame: correct, top-3, within 1 dB, and the dB loss with the predicted beam's power
  floored at that frame's smallest *measured* (non-zero) beam power, so a pick on an
  unmeasured beam counts as the worst measured beam rather than infinity;
* frame SNR = peak power over the scenario noise floor (median over frames of the
  per-frame 10th-percentile power), in dB; strata: all, link-present (>= --link-db),
  and bins.
Writes a JSONL of per-run, per-stratum metrics and an .npz of per-frame top-5 beams and
probabilities (validation-fold predictions only, reusable by the demo dashboard).

    python scripts/rescore_checkpoints.py --scenario-dir data/raw/deepsense6g/scenario31 \\
        --csv-name scenario31_dev.csv --results outputs/crossval_s31/results.jsonl \\
        --checkpoint-dir outputs/crossval_s31/checkpoints --out outputs/crossval_s31/rescored
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset, WindowBatches
from beammgmt.data.splitting import kfold_indices, random_kfold_indices
from beammgmt.eval.protocol import CONFIGS, build_model, initial_image_suffix, model_extras

SNR_BINS = [(-np.inf, 3.0), (3.0, 6.0), (6.0, 10.0), (10.0, np.inf)]


def noise_floor(powers: np.ndarray) -> float:
    """Scenario noise floor: median over frames of each frame's 10th-percentile measured power."""
    p10 = [np.percentile(row[row > 0], 10) for row in powers if (row > 0).any()]
    return float(np.median(p10))


def frame_metrics(logits: torch.Tensor, targets: np.ndarray, powers: np.ndarray) -> dict:
    """Per-frame arrays: correct, top3, within_1db, loss_db (floored), plus top-5 beams/probs."""
    probs = torch.softmax(logits.float(), dim=1)
    top5p, top5 = probs.topk(5, dim=1)
    top5 = top5.cpu().numpy()
    pick = top5[:, 0]
    best = powers.max(axis=1)
    measured_min = np.where(powers > 0, powers, np.inf).min(axis=1)
    picked = np.maximum(powers[np.arange(len(pick)), pick], measured_min)
    loss = 10.0 * np.log10(best / picked)
    return {
        "correct": pick == targets,
        "top3": (top5[:, :3] == targets[:, None]).any(axis=1),
        "within_1db": loss <= 1.0,
        "loss_db": loss,
        "top5": top5.astype(np.int8),
        "top5_prob": top5p.cpu().numpy().astype(np.float16),
    }


def summarise(m: dict, mask: np.ndarray) -> dict:
    if not mask.any():
        return {"n": 0}
    return {
        "n": int(mask.sum()),
        "top1": float(m["correct"][mask].mean()),
        "top3": float(m["top3"][mask].mean()),
        "within_1db": float(m["within_1db"][mask].mean()),
        "loss_db_mean": float(m["loss_db"][mask].mean()),
        "loss_db_median": float(np.median(m["loss_db"][mask])),
        "loss_db_p90": float(np.percentile(m["loss_db"][mask], 90)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario-dir", required=True)
    parser.add_argument("--csv-name", required=True)
    parser.add_argument("--results", required=True, help="the crossval results file the checkpoints belong to")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--out", required=True, help="output stem: <out>.jsonl and <out>_frames.npz")
    parser.add_argument("--configs", nargs="*", default=None, help="default: every config in the results file")
    parser.add_argument("--image-suffix", default="")
    parser.add_argument("--image-suffix-per-fold", default="")
    parser.add_argument("--label-suffix", default="")
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128, help="crossval.py's; a different size can flip near-ties")
    parser.add_argument("--link-db", type=float, default=3.0)
    parser.add_argument("--recipe", choices=("v1", "v2"), default="v1", help="must match the crossval.py run")
    parser.add_argument("--arch", choices=("v1", "v2"), default=None, help="model architecture switches; default = --recipe (ablations)")
    parser.add_argument("--strip-dim", type=int, default=64, help="v2 LSTM, must match crossval.py")
    parser.add_argument("--split", choices=("pass", "random"), default="pass", help="must match the crossval.py run")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    records = [json.loads(line) for line in open(args.results)]
    reported = {(r["config"], r["horizon"], r["fold"], r["seed"]): r for r in records}
    labels = sorted({r["config"] for r in records if r["config"] not in ("persistence", "linear")})
    names = args.configs or [lab[: len(lab) - len(args.label_suffix)] if args.label_suffix else lab for lab in labels]
    names = [n for n in names if n in CONFIGS]
    horizons = sorted({r["horizon"] for r in records})
    needed = {"beam"} | {m for n in names for m in CONFIGS[n][1]}
    modalities = tuple(m for m in ("beam", "gps", "image", "radar", "lidar") if m in needed)
    ckpt = Path(args.checkpoint_dir)
    out_jsonl = Path(f"{args.out}.jsonl")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("")
    frames = {}

    for horizon in horizons:
        ds = DeepSense6GBeamDataset(
            scenario_dir=args.scenario_dir, csv_name=args.csv_name, seq_len=args.seq_len, horizon=horizon,
            modalities=modalities, image_suffix=initial_image_suffix(args), gps_mode="geo" if args.recipe == "v2" else "std",
        )
        floor = noise_floor(ds.powers)
        snr_all = 10.0 * np.log10(np.maximum(ds.powers.max(axis=1), 1e-12) / floor)
        print(f"h{horizon}: noise floor {floor:.4g}; link-present (>= {args.link_db} dB) "
              f"{(snr_all >= args.link_db).mean():.1%} of frames", flush=True)
        folds = (random_kfold_indices(len(ds.group_ids), args.folds, seed=0) if args.split == "random"
                 else kfold_indices(ds, args.folds, seed=0))  # val folds only; --train-passes does not change them
        for fold, (_, val_idx) in enumerate(folds):
            if args.image_suffix_per_fold and "image" in modalities:
                ds.load_image_features(f"{args.image_suffix_per_fold}{fold}")
            loader = WindowBatches(ds, val_idx, args.batch_size, shuffle=False, device=device)
            tgt_rows = ds.target_index[val_idx]
            powers = ds.powers[tgt_rows]
            targets = ds.beams[tgt_rows]
            snr = snr_all[tgt_rows]
            measured = powers.max(axis=1) > 0
            strata = {"all": measured, "link": measured & (snr >= args.link_db)}
            strata.update({f"snr_{lo:g}_{hi:g}": measured & (snr >= lo) & (snr < hi) for lo, hi in SNR_BINS})
            frames[f"h{horizon}_f{fold}_rows"] = tgt_rows.astype(np.int32)
            for name in names:
                kind, cfg_mods = CONFIGS[name]
                label = name + args.label_suffix
                for seed in range(3):
                    key = (label, horizon, fold, seed)
                    path = ckpt / f"{label}_h{horizon}_f{fold}_s{seed}_last.pt"
                    if key not in reported or not path.exists():
                        continue
                    extra = model_extras(kind, cfg_mods, ds, (args.arch or args.recipe), args.strip_dim)
                    model = build_model(kind, cfg_mods, ds.num_beams, args.seq_len, **extra).to(device)
                    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
                    model.eval()
                    with torch.no_grad():
                        out = [(model(batch), tgt) for batch, tgt in loader]
                    logits = torch.cat([o for o, _ in out])
                    if not np.array_equal(torch.cat([t for _, t in out]).cpu().numpy(), targets):
                        raise SystemExit("loader targets differ from dataset.beams[target_index]")
                    m = frame_metrics(logits, targets, powers)
                    orig = reported[key]["top1"]
                    flipped = abs(m["correct"].mean() - orig) * len(targets)
                    if flipped > 1.5:  # one frame may flip on a numerical near-tie; more means wrong data or weights
                        raise SystemExit(f"{path.name}: top1 {m['correct'].mean():.6f} != reported {orig:.6f}; wrong data or weights")
                    rec = {"config": label, "horizon": horizon, "fold": fold, "seed": seed, "floor": floor,
                           "top1_frames_off_vs_reported": int(round(flipped))}
                    rec.update({s: summarise(m, mask) for s, mask in strata.items()})
                    with out_jsonl.open("a") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    frames[f"{label}_h{horizon}_f{fold}_s{seed}_top5"] = m["top5"]
                    frames[f"{label}_h{horizon}_f{fold}_s{seed}_top5p"] = m["top5_prob"]
                    print(f"h{horizon} f{fold} s{seed} {label:>16} | all dB {rec['all']['loss_db_mean']:.3f} "
                          f"(med {rec['all']['loss_db_median']:.3f}) | link n={rec['link']['n']} "
                          f"top1 {rec['link'].get('top1', float('nan')):.4f} <=1dB {rec['link'].get('within_1db', float('nan')):.4f}",
                          flush=True)
    np.savez_compressed(f"{args.out}_frames.npz", **frames)

    # Table: mean over fold x seed runs, per horizon, config and stratum.
    rows = [json.loads(line) for line in out_jsonl.open()]
    agg = defaultdict(list)
    for r in rows:
        for s in ("all", "link"):
            if r[s]["n"]:
                agg[(r["horizon"], r["config"], s)].append(r[s])
    for horizon in horizons:
        print(f"\n== h{horizon}: mean over runs (all = every measured frame; link = SNR >= {args.link_db} dB) ==")
        print(f"{'config':>22} {'stratum':>7} {'n':>5} {'top1':>7} {'top3':>7} {'<=1dB':>7} {'dB mean':>8} {'dB med':>7} {'dB p90':>7}")
        for (h, label, s), vals in sorted(agg.items()):
            if h != horizon:
                continue
            mean = {k: np.mean([v[k] for v in vals]) for k in vals[0]}
            print(f"{label:>22} {s:>7} {mean['n']:5.0f} {mean['top1']:7.4f} {mean['top3']:7.4f} {mean['within_1db']:7.4f} "
                  f"{mean['loss_db_mean']:8.3f} {mean['loss_db_median']:7.3f} {mean['loss_db_p90']:7.3f}")


if __name__ == "__main__":
    main()
