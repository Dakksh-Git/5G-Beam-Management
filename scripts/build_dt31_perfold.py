"""Per-fold DT31 codebooks: choose the twin's codebook on each fold's TRAINING passes only.

scripts/build_dt31_powers.py picks the codebook (variant x mirror x shift) on the S31 link
frames of ALL passes, validation passes included, and bakes it into DT31_powers.npy
(docs/AUDIT_20261106.md finding 3). This script repeats the same choice per outer fold of
scripts/sim_to_real.py (kfold_indices(ds31, 5, seed=0), groups = passes), using only that
fold's training passes, and for the low-data arms only the passes pass_subset keeps
(rng 500 + fold). It reuses the parsed-path cache of build_dt31_powers.py (no re-parsing).

    python scripts/build_dt31_perfold.py                      # fracs 1, 0.5, 0.25, 0.1

Outputs (next to DT31_powers.npy, which is not touched):
  data/processed/deepverse/DT31_powers_fold{k}.npy           codebook chosen on fold k's training passes
  data/processed/deepverse/DT31_powers_fold{k}_frac{f}.npy   ... on the kept fraction f of them
  data/processed/deepverse/DT31_powers_perfold.json          choices, pass sets, held-out agreement
Held-out agreement is scored on the file actually written (physical shift, as in
build_dt31_powers.py), on the link frames of the fold's validation passes, next to the
global (leaky) DT31_powers.npy on the same frames.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from beammgmt.data.deepsense6g import DeepSense6GBeamDataset  # noqa: E402
from beammgmt.data.deepverse import (  # noqa: E402
    choose_orientation, link_mask, per_fold_powers_path, reorient_beams, selection_mask,
)
from beammgmt.data.splitting import kfold_indices  # noqa: E402
from build_dt31_powers import (  # noqa: E402
    agreement, codebook_variants, compute_powers, load_trajectory, parse_scenes, read_yaw_from_config,
)

CHOICE_KEYS = ("combine", "angle_min", "angle_max", "spacing_mode", "front_only")


def pass_subset_passes(train_passes: np.ndarray, frac: float, fold: int) -> np.ndarray:
    """The passes scripts/sim_to_real.py pass_subset keeps (same rng, same sorted pass order)."""
    passes = np.unique(train_passes)
    return np.sort(np.random.default_rng(500 + fold).permutation(passes)[: max(1, int(round(frac * len(passes))))])


def fold_pass_sets(s31_dir: str, csv: str, n_folds: int, seq_len: int, horizons) -> list[tuple[np.ndarray, np.ndarray]]:
    """(train passes, val passes) per fold, checked identical for every horizon used by sim_to_real."""
    sets = None
    for h in horizons:
        ds = DeepSense6GBeamDataset(scenario_dir=s31_dir, csv_name=csv, seq_len=seq_len, horizon=h, modalities=("beam",))
        cur = [(np.unique(ds.group_ids[tr]), np.unique(ds.group_ids[va])) for tr, va in kfold_indices(ds, n_folds, seed=0)]
        if sets is not None and not all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) for a, b in zip(sets, cur)):
            raise ValueError(f"fold pass partition differs at horizon {h}; per-fold files would need a horizon tag")
        sets = cur
    return sets


def pass_direction(seq: np.ndarray, xy: np.ndarray) -> dict:
    """+1 / -1 per pass: sign of the pass's end-minus-start displacement along the road axis."""
    centred = xy - xy.mean(0)
    axis = np.linalg.svd(centred, full_matrices=False)[2][0]
    out = {}
    for p in np.unique(seq):
        idx = np.flatnonzero(seq == p)
        out[int(p)] = int(np.sign((xy[idx[-1]] - xy[idx[0]]) @ axis) or 1)
    return out


def signed_error(pred, s31_best, mask) -> dict:
    e = (pred[mask] - s31_best[mask]).astype(float)
    return {"n": int(mask.sum()), "mean_signed": float(e.mean()) if len(e) else None,
            "median_signed": float(np.median(e)) if len(e) else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario-dir", default="data/raw/deepverse/scenarios/DT31")
    ap.add_argument("--config", default="data/raw/deepverse/config/config.m")
    ap.add_argument("--s31-dir", default="data/raw/deepsense6g/scenario31")
    ap.add_argument("--s31-csv", default="scenario31_dev.csv")
    ap.add_argument("--s31-cache", default="data/processed/deepsense6g")
    ap.add_argument("--out-dir", default="data/processed/deepverse")
    ap.add_argument("--max-paths", type=int, default=25)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seq-len", type=int, default=8)
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 5])
    ap.add_argument("--fracs", nargs="+", type=float, default=[1.0, 0.5, 0.25, 0.1])
    ap.add_argument("--link-db", type=float, default=3.0)
    ap.add_argument("--validation-json", default="outputs/dt31/validation.json", help="global winner, for the check")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    cache = out_dir / f"DT31_paths_top{args.max_paths}.npz"
    if not cache.exists():
        raise FileNotFoundError(f"{cache} missing: run scripts/build_dt31_powers.py first (it parses the scenes)")
    paths = parse_scenes(Path(args.scenario_dir), args.max_paths, cache)
    global_meta = json.loads((out_dir / "DT31_powers.json").read_text())
    gcb = global_meta["codebook"]
    yaw = read_yaw_from_config(Path(args.config)) if Path(args.config).exists() else gcb["broadside_azimuth_deg"]
    base_cfg = {k: gcb[k] for k in ("num_antennas", "num_beams", "element_spacing", "n_subcarriers", "total_subcarriers",
                                    "bandwidth_hz", "max_paths")}
    base_cfg.update(yaw_deg=yaw, combine="coherent", angle_min=-45.0, angle_max=45.0, spacing_mode="angle", front_only=False)
    num_beams = base_cfg["num_beams"]

    s31 = DeepSense6GBeamDataset(scenario_dir=args.s31_dir, csv_name=args.s31_csv, seq_len=1, horizon=1, cache_dir=args.s31_cache)
    s31_powers = s31.powers.astype(np.float64)
    s31_best, seq = s31_powers.argmax(axis=1), s31.seq_index
    link = link_mask(s31_powers, args.link_db)
    if len(s31_best) != len(paths["power_dbm"]):
        raise ValueError("S31 frames and DT31 scenes differ in number")

    variants = codebook_variants(base_cfg)
    beams = {}
    for i, cfg in enumerate(variants):
        p = compute_powers(paths, cfg)
        beams[i] = p.argmax(axis=1)
        cfg["_valid"] = p.max(axis=1) > 0  # scenes with at least one path left (as in validate())
        print(f"  variant {i:2d} {cfg['combine']:>10} +/-{cfg['angle_max']:.0f} {cfg['spacing_mode']:>5} front={cfg['front_only']!s:5}", flush=True)

    def choose(allowed_passes):
        # as validate(): each variant is scored on link frames where it has a path, then the lowest MAE wins
        best = None
        for i, b in beams.items():
            m = selection_mask(seq, allowed_passes, link) & variants[i]["_valid"]
            vi, mirror, k, mae = choose_orientation({i: b}, s31_best, m, num_beams)
            if best is None or mae < best[3]:
                best = (vi, mirror, k, mae)
        return best

    written = {}

    def bake(i, mirror, k):
        key = (i, mirror, k)
        if key not in written:
            cfg = {kk: vv for kk, vv in variants[i].items() if kk != "_valid"}
            if mirror:
                cfg["angle_min"], cfg["angle_max"] = cfg["angle_max"], cfg["angle_min"]
            cfg["shift_beams"] = int(k)
            written[key] = (compute_powers(paths, cfg).astype(np.float32), cfg)
        return written[key]

    def describe(i, mirror, k, mae):
        v = variants[i]
        return {"variant": int(i), **{kk: v[kk] for kk in CHOICE_KEYS}, "mirror": bool(mirror), "shift": int(k),
                "selection_link_mae": mae}

    # global choice (all passes, as build_dt31_powers.py did) and the file it baked
    g = choose(np.unique(seq))
    g_file = np.load(out_dir / "DT31_powers.npy")
    g_best = g_file.argmax(axis=1)
    g_desc = describe(*g)
    vjson = Path(args.validation_json)
    w = json.loads(vjson.read_text())["winner"] if vjson.exists() else None
    same_as_file = w is not None and (w["variant"], w["mirror"], w["shift"]) == (g_desc["variant"], g_desc["mirror"], g_desc["shift"])
    rebuilt = bake(*g[:3])[0].argmax(axis=1)
    print(f"global choice {g_desc}; matches DT31_powers.json: {same_as_file}; "
          f"rebuilt argmax == DT31_powers.npy argmax on {np.mean(rebuilt == g_best):.4f} of frames", flush=True)

    # direction of travel per pass (twin trajectory), for the reverse-direction bias
    traj = load_trajectory(Path(args.scenario_dir)) if Path(args.scenario_dir, "param", "trajectory.mat").exists() else None
    xy = traj[["x", "y"]].to_numpy() if traj is not None else np.asarray(paths["ue_xyz"])[:, :2]
    direction = pass_direction(seq, xy)
    dir_frame = np.array([direction[int(p)] for p in seq])

    fold_sets = fold_pass_sets(args.s31_dir, args.s31_csv, args.folds, args.seq_len, args.horizons)
    entries = []
    oof_pf = np.full(len(seq), -1)  # out-of-fold best beam from the frac-1 per-fold files
    for fold, (train_p, val_p) in enumerate(fold_sets):
        val_mask = np.isin(seq, val_p) & link
        g_held = agreement(g_best, s31_best, val_mask)
        for frac in args.fracs:
            kept = train_p if frac >= 1 else pass_subset_passes(train_p, frac, fold)
            sel = selection_mask(seq, kept, link)
            assert not np.isin(seq[sel], val_p).any(), "a validation pass entered the selection"
            i, mirror, k, mae = choose(kept)
            powers, cfg = bake(i, mirror, k)
            path = per_fold_powers_path(fold, frac, out_dir)
            np.save(path, powers)
            best = powers.argmax(axis=1)
            if frac >= 1:
                oof_pf[np.isin(seq, val_p)] = best[np.isin(seq, val_p)]
            e = {"fold": fold, "frac": frac, "file": path.name, "choice": describe(i, mirror, k, mae),
                 "same_as_global": (int(i), bool(mirror), int(k)) == (int(g[0]), bool(g[1]), int(g[2])),
                 "train_passes": train_p.tolist(), "kept_passes": kept.tolist(), "val_passes": val_p.tolist(),
                 "selection_link_frames": int(sel.sum()),
                 "in_sample_link": agreement(best, s31_best, sel),
                 "held_out_link_perfold": agreement(best, s31_best, val_mask),
                 "held_out_link_global": g_held,
                 "codebook": {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in cfg.items()}}
            entries.append(e)
            print(f"fold {fold} frac {frac:g}: kept {len(kept)}/{len(train_p)} passes ({sel.sum()} link frames) -> "
                  f"v{i} {variants[i]['combine']} +/-{abs(variants[i]['angle_max']):.0f} {variants[i]['spacing_mode']} "
                  f"front={variants[i]['front_only']} mirror={mirror} shift={k:+d} | held-out link exact "
                  f"{e['held_out_link_perfold']['within_0']:.3f} / +-2 {e['held_out_link_perfold']['within_2']:.3f} "
                  f"(global {g_held['within_0']:.3f} / {g_held['within_2']:.3f}, n={g_held['n']})", flush=True)

    summary = {}
    for frac in args.fracs:
        es = [e for e in entries if e["frac"] == frac]
        n = np.array([e["held_out_link_global"]["n"] for e in es], float)
        pooled = lambda key, tol: float(sum(e[key][f"within_{tol}"] * e[key]["n"] for e in es) / n.sum())
        summary[f"frac{frac:g}"] = {
            "folds_differing_from_global": int(sum(not e["same_as_global"] for e in es)), "folds": len(es),
            "held_out_link_pooled_perfold": {"within_0": pooled("held_out_link_perfold", 0), "within_2": pooled("held_out_link_perfold", 2)},
            "held_out_link_pooled_global": {"within_0": pooled("held_out_link_global", 0), "within_2": pooled("held_out_link_global", 2)},
            "in_sample_link_mean": {"within_0": float(np.mean([e["in_sample_link"]["within_0"] for e in es])),
                                    "within_2": float(np.mean([e["in_sample_link"]["within_2"] for e in es]))},
        }
    oof = oof_pf >= 0
    bias = {}
    for d in (1, -1):
        m = link & oof & (dir_frame == d)
        bias[f"direction_{d:+d}"] = {"passes": int(sum(v == d for v in direction.values())),
                                     "global_file": signed_error(g_best, s31_best, m),
                                     "perfold_oof_frac1": signed_error(oof_pf, s31_best, m)}
        for mir in (False, True):  # best shift per direction for the global variant, as-built beams
            bi = beams[g[0]]
            maes = {k: float(np.abs(reorient_beams(bi[m], num_beams, mir, k) - s31_best[m]).mean()) for k in range(-8, 9)}
            if mir == g[1]:
                bias[f"direction_{d:+d}"]["best_shift_global_variant"] = min(maes, key=maes.get)
    report = {"description": __doc__.split("\n\n")[0], "n_variants": len(variants), "orientations_per_variant": 2 * 17,
              "global_choice": g_desc, "global_choice_matches_DT31_powers_json": bool(same_as_file),
              "global_rebuild_argmax_agreement": float(np.mean(rebuilt == g_best)),
              "link_frames": int(link.sum()), "summary": summary, "direction_bias_link_signed_error_twin_minus_s31": bias,
              "entries": entries}
    (out_dir / "DT31_powers_perfold.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: report[k] for k in ("global_choice", "global_choice_matches_DT31_powers_json", "summary",
                                             "direction_bias_link_signed_error_twin_minus_s31")}, indent=1, default=str))


if __name__ == "__main__":
    main()
