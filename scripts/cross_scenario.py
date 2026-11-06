"""Unseen-scenario test: train on DeepSense6G Scenario 9, test on Scenario 31.

Only the beam history transfers between the two sites. Absolute GPS does not (other
place), and GPS made relative to the BS (east/north metres, what the loader's `gps`
modality gives) does not either: the road runs past the BS at a different compass
bearing (S9 user bearing centre 87.5 deg, S31 135.5 deg), the users are at a different
range (median 11 m vs 31 m), and the loader standardises positions per scenario.
Putting positions into the array's own frame would need each array's boresight, which
the data only give through the beam labels. So every model here is beam-only.

Codebook orientation (checked from GPS, no model involved): in both scenarios the beam
index increases with the user's compass bearing from the BS, i.e. clockwise seen from
above (Spearman 0.984 on S9, 0.996 on S31 link-present frames; 0.79 and 0.70 beams per
degree). So the 64-beam codebooks have the same orientation and S31 is used unflipped.
The flipped evaluation (S31 history mirrored b -> 63-b, logits mirrored back) is still
scored, as a check, under the label suffix `_flip`.

One more asymmetry, also from GPS alone: every one of S9's 136 passes runs the same way
(beam index rising), while S31's 52 passes are half one way, half the other. A beam
history model trained on S9 has never seen a falling beam. Two things follow:
* every record carries the strata `dir_same` / `dir_rev`: S31 passes that travel the
  same way round the BS as S9's traffic, or the other way (the sign of each pass's
  bearing change, from GPS, not from beams);
* `--reverse-aug` adds models trained on S9 plus every S9 pass played backwards
  (label suffix `_rev`): a car driving the other way crosses the same bearings in
  reverse order, so this is the physical symmetry, not a guess from S31 results.

Arms (one record per label/horizon/fold/seed; `fold` is 0..4 = the S31 validation
windows of crossval's `kfold_indices(ds, 5, seed=0)`, or "all" = every S31 window):
* `<cfg>_xs[_rev]`        trained on all S9 windows, last epoch, scored on S31;
* `<cfg>_xs[_rev]_flip`   the same weights on mirrored S31 (orientation check);
* `<cfg>_xsft[_rev]`      S9 weights fine-tuned on the S31 fold's training windows for the
                          same epochs/lr as crossval (folds 0..4 only); compare with the
                          from-scratch `<cfg>` records in outputs/crossval_s31/rescored.jsonl;
* `persistence`, `linear_s9fit` (fit length chosen on S9 windows: the zero-shot
  baseline), `linear` (fit length chosen on the S31 fold's training windows, as in
  crossval; folds only).
Metrics per stratum as scripts/rescore_checkpoints.py (dB loss with the pick floored at
the frame's smallest measured power; link = SNR >= --link-db over the S31 noise floor).
Hyper-parameters are crossval.py's. Finished keys are skipped on restart; an S9 model
whose checkpoint exists is loaded, not retrained.

    python scripts/cross_scenario.py                     # everything still missing
    python scripts/cross_scenario.py --summarize
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset, WindowBatches, _relative_position_m
from beammgmt.data.splitting import kfold_indices
from beammgmt.eval.metrics import linear_extrapolation_logits, persistence_logits
from beammgmt.eval.protocol import CONFIGS, build_model, fit_linear_baseline
from beammgmt.train.trainer import Trainer
from beammgmt.utils.seed import set_seed
from rescore_checkpoints import SNR_BINS, frame_metrics, noise_floor, summarise

BEAM_CONFIGS = ("tf_beam", "lstm_beam")
STRATA_MAIN = ("all", "link")


# ---------------------------------------------------------------- pure helpers
def flip_beams(beams, num_beams: int):
    """Mirror beam indices b -> num_beams-1-b (numpy array or torch tensor)."""
    return (num_beams - 1) - beams


def flip_logits(logits: torch.Tensor) -> torch.Tensor:
    """Logits over mirrored beams -> logits over the original beams."""
    return logits.flip(dims=(1,))


def bearing_deg(ue_positions: np.ndarray, bs_position: np.ndarray) -> np.ndarray:
    """Compass bearing (deg, clockwise from north) of each UE position seen from the BS."""
    east, north = _relative_position_m(ue_positions, bs_position).T
    return np.degrees(np.arctan2(east, north))


def pass_directions(bearing: np.ndarray, seq_index: np.ndarray) -> dict[int, int]:
    """Per pass: +1 if the bearing grows over the pass (clockwise round the BS), -1 if it shrinks, 0 if flat.

    Bearings are unwrapped around their circular mean first, so a pass crossing the
    arctan2 wrap (179 -> -179 deg, due south) is not read as a 358 deg swing.
    """
    centre = np.angle(np.exp(1j * np.radians(bearing)).mean())
    rel = (bearing - np.degrees(centre) + 180.0) % 360.0 - 180.0
    out = {}
    for s in np.unique(seq_index):
        r = rel[seq_index == s]
        out[int(s)] = int(np.sign(r[-1] - r[0]))
    return out


def reversed_pass_sequences(beams: np.ndarray, seq_index: np.ndarray, seq_len: int, horizon: int) -> np.ndarray:
    """(n_windows, seq_len+1) windows cut from every pass played backwards (history steps, then target).

    Passes are the contiguous runs of `seq_index`, as in the loader's `_build_windows`.
    """
    span = seq_len + horizon - 1
    offsets = np.append(np.arange(seq_len), span)
    boundaries = np.flatnonzero(np.diff(seq_index)) + 1
    out = []
    for run in np.split(np.arange(len(seq_index)), boundaries):
        b = beams[run][::-1]
        n = len(b) - span
        if n > 0:
            out.append(b[np.arange(n)[:, None] + offsets])
    return np.concatenate(out) if out else np.zeros((0, seq_len + 1), dtype=beams.dtype)


def make_record(label: str, horizon: int, fold, seed: int, floor: float, strata: dict, metrics: dict, **extra) -> dict:
    """One results line: identity, noise floor, then summarise() per stratum (rescore_checkpoints' layout)."""
    rec = {"config": label, "horizon": horizon, "fold": fold, "seed": seed, "floor": floor}
    rec.update(extra)
    rec.update({name: summarise(metrics, mask) for name, mask in strata.items()})
    return rec


def record_key(rec: dict) -> tuple:
    return (rec["config"], rec["horizon"], str(rec["fold"]), rec["seed"])


# ---------------------------------------------------------------- data
class EvalSet:
    """S31 windows of one evaluation split: loader, targets, powers and strata masks."""

    def __init__(self, ds, idx, snr_all, same_dir_window, link_db, batch_size, device):
        self.idx = idx
        self.loader = WindowBatches(ds, idx, batch_size, shuffle=False, device=device)
        rows = ds.target_index[idx]
        self.targets = ds.beams[rows]
        self.powers = ds.powers[rows]
        snr = snr_all[rows]
        measured = self.powers.max(axis=1) > 0
        same = same_dir_window[idx]
        self.strata = {"all": measured, "link": measured & (snr >= link_db)}
        self.strata.update({f"snr_{lo:g}_{hi:g}": measured & (snr >= lo) & (snr < hi) for lo, hi in SNR_BINS})
        self.strata.update({"dir_same": measured & same, "dir_rev": measured & ~same,
                            "link_dir_same": measured & (snr >= link_db) & same,
                            "link_dir_rev": measured & (snr >= link_db) & ~same})
        self.history = self.loader.history


@torch.no_grad()
def predict(model, history: torch.Tensor, batch_size: int) -> torch.Tensor:
    model.eval()
    return torch.cat([model(history[i : i + batch_size]) for i in range(0, len(history), batch_size)])


def train_loader_s9(ds9, rev_sequences, batch_size, device, seed):
    """Loader over every S9 window, plus the reversed-pass windows if given."""
    if rev_sequences is None:
        return WindowBatches(ds9, np.arange(len(ds9)), batch_size, shuffle=True, device=device, seed=seed)
    seqs = np.concatenate([ds9.sequences, rev_sequences])
    view = SimpleNamespace(sequences=seqs, window_starts=np.zeros(len(seqs), dtype=np.int64),
                           seq_len=ds9.seq_len, modalities=("beam",))
    return WindowBatches(view, np.arange(len(seqs)), batch_size, shuffle=True, device=device, seed=seed)


# ---------------------------------------------------------------- run
def run(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.results)
    out.parent.mkdir(parents=True, exist_ok=True)
    ckpt = Path(args.checkpoint_dir)
    done = {record_key(r) for r in map(json.loads, out.open())} if out.exists() else set()

    def write(rec):
        with out.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        done.add(record_key(rec))
        if rec["fold"] in ("all", 0) or args.verbose:
            link, a = rec["link"], rec["all"]
            print(f"h{rec['horizon']} f{rec['fold']} s{rec['seed']} {rec['config']:>22} | all top1 {a['top1']:.4f} "
                  f"dB {a['loss_db_mean']:.3f} | link n={link['n']} top1 {link.get('top1', float('nan')):.4f} "
                  f"dB {link.get('loss_db_mean', float('nan')):.3f} | rev-dir link top1 "
                  f"{rec['link_dir_rev'].get('top1', float('nan')):.4f}", flush=True)

    variants = [("", False)] + ([("_rev", True)] if args.reverse_aug else [])
    for horizon in args.horizons:
        kw = dict(seq_len=args.seq_len, horizon=horizon, modalities=("beam",))
        ds9 = DeepSense6GBeamDataset(scenario_dir=args.train_dir, csv_name=args.train_csv, **kw)
        ds31 = DeepSense6GBeamDataset(scenario_dir=args.test_dir, csv_name=args.test_csv, **kw)
        nb = ds31.num_beams

        # direction of travel, from GPS only
        dir9 = pass_directions(bearing_deg(ds9.ue_positions, ds9.bs_position), ds9.seq_index)
        s9_dir = int(np.sign(sum(dir9.values())))
        dir31 = pass_directions(bearing_deg(ds31.ue_positions, ds31.bs_position), ds31.seq_index)
        same_dir_window = np.array([dir31[int(g)] == s9_dir for g in ds31.group_ids])

        floor = noise_floor(ds31.powers)
        snr_all = 10.0 * np.log10(np.maximum(ds31.powers.max(axis=1), 1e-12) / floor)
        folds = kfold_indices(ds31, args.folds, seed=0)
        splits = [("all", None, np.arange(len(ds31)))] + [(f, tr, va) for f, (tr, va) in enumerate(folds)]
        if args.max_folds is not None:
            splits = splits[: 1 + args.max_folds]
        evals = {f: EvalSet(ds31, va, snr_all, same_dir_window, args.link_db, args.batch_size, device) for f, _, va in splits}
        print(f"h{horizon}: S9 {len(ds9)} windows ({sum(v > 0 for v in dir9.values())}/{len(dir9)} passes clockwise); "
              f"S31 {len(ds31)} windows, floor {floor:.4g}, link {(snr_all >= args.link_db).mean():.1%} of frames, "
              f"{np.mean([dir31[k] == s9_dir for k in dir31]):.0%} of passes in S9's direction", flush=True)

        def score_logits(label, fold, seed, logits, **extra):
            ev = evals[fold]
            m = frame_metrics(logits, ev.targets, ev.powers)
            write(make_record(label, horizon, fold, seed, floor, ev.strata, m, n_val=len(ev.idx), **extra))

        # baselines
        s9_hist = torch.from_numpy(ds9.sequences[:, :-1]).to(device)
        s9_tgt = torch.from_numpy(ds9.sequences[:, -1]).to(device)
        k9 = fit_linear_baseline(s9_hist, s9_tgt, nb, horizon)
        for fold, tr, _ in splits:
            ev = evals[fold]
            if ("persistence", horizon, str(fold), 0) not in done:
                score_logits("persistence", fold, 0, persistence_logits(ev.history, nb))
            if ("linear_s9fit", horizon, str(fold), 0) not in done:
                score_logits("linear_s9fit", fold, 0, linear_extrapolation_logits(ev.history, nb, horizon, k9), fit_steps=k9)
            if tr is not None and ("linear", horizon, str(fold), 0) not in done:
                h = torch.from_numpy(ds31.sequences[tr, :-1]).to(device)
                t = torch.from_numpy(ds31.sequences[tr, -1]).to(device)
                k = fit_linear_baseline(h, t, nb, horizon)
                score_logits("linear", fold, 0, linear_extrapolation_logits(ev.history, nb, horizon, k), fit_steps=k)

        rev_seqs = reversed_pass_sequences(ds9.beams, ds9.seq_index, args.seq_len, horizon)
        s9_val = WindowBatches(ds9, np.arange(len(ds9)), args.batch_size, shuffle=False, device=device)  # logging only
        for name in args.configs:
            kind, mods = CONFIGS[name]
            for suffix, use_rev in variants:
                xs, xsflip, xsft = f"{name}_xs{suffix}", f"{name}_xs{suffix}_flip", f"{name}_xsft{suffix}"
                for seed in range(args.seeds):
                    zs_keys = [(lab, horizon, str(f), seed) for lab in (xs, xsflip) for f, _, _ in splits]
                    ft_keys = [(xsft, horizon, str(f), seed) for f, tr, _ in splits if tr is not None]
                    if all(k in done for k in zs_keys + ft_keys):
                        continue
                    run9 = f"{xs}_h{horizon}_s{seed}"
                    path9 = ckpt / f"{run9}_last.pt"
                    set_seed(seed)
                    model = build_model(kind, mods, nb, args.seq_len).to(device)
                    n_train = len(ds9) + (len(rev_seqs) if use_rev else 0)
                    if path9.exists():
                        model.load_state_dict(torch.load(path9, map_location=device, weights_only=True))
                    else:
                        loader = train_loader_s9(ds9, rev_seqs if use_rev else None, args.batch_size, device, seed)
                        Trainer(model=model, train_loader=loader, val_loader=s9_val, device=device, lr=args.lr,
                                weight_decay=args.weight_decay, log_dir=args.log_dir, checkpoint_dir=ckpt,
                                run_name=run9, verbose=False).fit(args.epochs)
                    s9_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    for fold, _, _ in splits:
                        ev = evals[fold]
                        if (xs, horizon, str(fold), seed) not in done:
                            score_logits(xs, fold, seed, predict(model, ev.history, args.batch_size), n_train=n_train)
                        if (xsflip, horizon, str(fold), seed) not in done:
                            logits = flip_logits(predict(model, flip_beams(ev.history, nb), args.batch_size))
                            score_logits(xsflip, fold, seed, logits, n_train=n_train)

                    for fold, tr, va in splits:
                        if tr is None or (xsft, horizon, str(fold), seed) in done:
                            continue
                        set_seed(seed)
                        model.load_state_dict(s9_state)
                        run_ft = f"{xsft}_h{horizon}_f{fold}_s{seed}"
                        trainer = Trainer(
                            model=model,
                            train_loader=WindowBatches(ds31, tr, args.batch_size, shuffle=True, device=device, seed=seed),
                            val_loader=evals[fold].loader, device=device, lr=args.lr, weight_decay=args.weight_decay,
                            log_dir=args.log_dir, checkpoint_dir=ckpt, run_name=run_ft, verbose=False,
                        )
                        trainer.fit(args.ft_epochs if args.ft_epochs is not None else args.epochs)
                        score_logits(xsft, fold, seed, predict(model, evals[fold].history, args.batch_size),
                                     n_train=len(tr), pretrained=str(path9.name))


# ---------------------------------------------------------------- summary
def summarize(args):
    rows = [json.loads(line) for line in Path(args.results).open()] if Path(args.results).exists() else []
    indomain = [json.loads(line) for line in Path(args.indomain).open()] if Path(args.indomain).exists() else []
    indomain = [r for r in indomain if r["config"] in args.configs]
    keys = ("top1", "top3", "within_1db", "loss_db_mean")
    for horizon in sorted({r["horizon"] for r in rows}):
        for split in ("folds", "all"):
            sel = [r for r in rows if r["horizon"] == horizon and ((r["fold"] == "all") == (split == "all"))]
            if split == "folds":
                sel += [r for r in indomain if r["horizon"] == horizon]
            if not sel:
                continue
            print(f"\n== h{horizon}, S31 {'validation folds 0-4 (mean over fold x seed)' if split == 'folds' else 'all windows (mean over seeds)'} ==")
            print(f"{'config':>24} {'stratum':>13} {'runs':>4} {'n':>5} " + " ".join(f"{k:>12}" for k in keys))
            for label in dict.fromkeys(r["config"] for r in sel):
                mine = [r for r in sel if r["config"] == label]
                for s in STRATA_MAIN + ("link_dir_same", "link_dir_rev"):
                    vals = [r[s] for r in mine if s in r and r[s].get("n")]
                    if not vals:
                        continue
                    cells = " ".join(f"{np.mean([v[k] for v in vals]):>12.4f}" for k in keys)
                    print(f"{label:>24} {s:>13} {len(vals):>4} {np.mean([v['n'] for v in vals]):5.0f} {cells}")
        # paired by fold against the from-scratch in-domain runs
        for name in args.configs:
            base = defaultdict(list)
            for r in indomain:
                if r["config"] == name and r["horizon"] == horizon:
                    base[r["fold"]].append(r)
            for label in (f"{name}_xs", f"{name}_xs_rev", f"{name}_xsft", f"{name}_xsft_rev"):
                arm = defaultdict(list)
                for r in rows:
                    if r["config"] == label and r["horizon"] == horizon and r["fold"] != "all":
                        arm[r["fold"]].append(r)
                shared = sorted(set(arm) & set(base))
                if not shared:
                    continue
                for s in STRATA_MAIN:
                    parts = []
                    for k in ("top1", "loss_db_mean"):
                        d = np.array([np.mean([r[s][k] for r in arm[f]]) - np.mean([r[s][k] for r in base[f]]) for f in shared])
                        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
                        parts.append(f"{k} {d.mean():+.4f} (s.e. {se:.4f})")
                    print(f"  h{horizon} {label} minus in-domain {name}, {s}, {len(shared)} folds: " + "; ".join(parts))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-dir", default="data/raw/deepsense6g/scenario9")
    p.add_argument("--train-csv", default="scenario9.csv")
    p.add_argument("--test-dir", default="data/raw/deepsense6g/scenario31")
    p.add_argument("--test-csv", default="scenario31_dev.csv")
    p.add_argument("--results", default="outputs/crossval_s31/cross_scenario.jsonl")
    p.add_argument("--indomain", default="outputs/crossval_s31/rescored.jsonl", help="from-scratch S31 per-frame rescoring")
    p.add_argument("--checkpoint-dir", default="outputs/crossval_s31/checkpoints_xs")
    p.add_argument("--log-dir", default="outputs/crossval_s31/logs_xs")
    p.add_argument("--configs", nargs="+", default=list(BEAM_CONFIGS), choices=list(BEAM_CONFIGS))
    p.add_argument("--horizons", nargs="+", type=int, default=[1, 5])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--max-folds", type=int, default=None, help="smoke tests: score/fine-tune only the first N folds")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--ft-epochs", type=int, default=None, help="default: --epochs (same as from-scratch S31)")
    p.add_argument("--seq-len", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--link-db", type=float, default=3.0)
    p.add_argument("--reverse-aug", action="store_true", help="also train on S9 + S9 passes played backwards (_rev)")
    p.add_argument("--verbose", action="store_true", help="print every record, not only folds 'all' and 0")
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    if not args.summarize:
        run(args)
    summarize(args)


if __name__ == "__main__":
    main()
