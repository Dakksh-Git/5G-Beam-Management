"""Build 64-beam received-power vectors from DeepVerse DT31 ray-traced channels,
align them to the real DeepSense6G Scenario 31 samples, and validate the codebook
orientation against the measured S31 powers.

    python scripts/build_dt31_powers.py                 # parse (cached), build, align, validate, plot
    python scripts/build_dt31_powers.py --no-validate   # build + align only

Outputs (see src/beammgmt/data/deepverse.py for the scene format and conventions):
  data/processed/deepverse/DT31_paths_top<K>.npz  parsed strongest-K paths per scene (cache)
  data/processed/deepverse/DT31_powers.npy        (n_scenes, 64) float32, mW, built orientation
  data/processed/deepverse/DT31_powers.json       parameters + per-scene metadata
  data/processed/deepverse/DT31_to_S31_index.npy  (n_scenes,) S31 `index` of each scene
  outputs/dt31/validation.json                    agreement numbers and the orientation sweep
  outputs/dt31/beam_agreement.png

Codebook orientation: the sweep tries the beam order as built and mirrored (63-b) with
shifts of -8..+8 beams, for several codebook variants (span, angle vs sine spacing,
coherent / incoherent / LoS-only combining, front-only paths). Choosing among ~1,000
variants on the same frames that report agreement is optimistic, so the winner is also
checked split-half: chosen on even passes, scored on odd passes, and vice versa.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from beammgmt.data.deepsense6g import DeepSense6GBeamDataset, _relative_position_m  # noqa: E402
from beammgmt.data.deepverse import (  # noqa: E402
    PATH_ROWS, beam_angles_deg, beam_codebook, beam_powers, link_mask, load_scene, local_azimuth_deg,
    noise_floor, reorient_beams,
)

TOL = (0, 1, 2, 4)


# --------------------------------------------------------------------------- parsing
def parse_scenes(scenario_dir: Path, max_paths: int, cache: Path) -> dict:
    """All scenes' strongest max_paths paths, padded to (n, K) with power -inf."""
    if cache.exists():
        z = dict(np.load(cache))
        if int(z["max_paths"]) == max_paths:
            return z
    wireless = scenario_dir / "wireless"
    ids = sorted(int(d.name.split("_")[1]) for d in wireless.glob("scene_*"))
    if ids != list(range(len(ids))):
        raise ValueError("DT31 scene folders are not contiguous 0..n-1")
    n = len(ids)
    arrays = {k: np.full((n, max_paths), np.nan) for k in PATH_ROWS}
    arrays["power_dbm"][:] = -np.inf
    meta = {k: np.zeros((n, 3)) for k in ("ue_xyz", "bs_xyz")}
    los = np.zeros(n, bool); n_paths = np.zeros(n, np.int64); dist = np.zeros(n); pl = np.zeros(n)
    t0 = time.time()
    for k in ids:
        s = load_scene(wireless / f"scene_{k}", max_paths)
        m = len(s["power_dbm"])
        for name in PATH_ROWS:
            arrays[name][k, :m] = s[name]
        meta["ue_xyz"][k], meta["bs_xyz"][k] = s["ue_xyz"], s["bs_xyz"]
        los[k], n_paths[k], dist[k], pl[k] = s["los"], s["n_paths_total"], s["distance_m"], s["pathloss_db"]
        if k % 1000 == 0:
            print(f"  parsed scene {k}/{n} ({time.time() - t0:.0f}s)", flush=True)
    out = dict(arrays, **meta, los_scene=los, n_paths_total=n_paths, distance_m=dist, pathloss_db=pl,
               max_paths=np.array(max_paths))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


def load_trajectory(scenario_dir: Path) -> pd.DataFrame:
    t = sio.loadmat(scenario_dir / "param" / "trajectory.mat", squeeze_me=True)["scene"]
    rows = []
    for s in t:
        o = s["objects"].item()
        rows.append({"time_s": float(s["time"]), "x": float(o["x"]), "y": float(o["y"]),
                     "speed_mps": float(o["speed"]), "heading_deg": float(o["angle"])})
    return pd.DataFrame(rows)


def read_yaw_from_config(config_path: Path) -> float:
    """dv.comm.bs_antenna.rotation = [g, b, a] -> a, parsed as text (no eval)."""
    for line in config_path.read_text().splitlines():
        if line.strip().startswith("dv.comm.bs_antenna.rotation"):
            vals = line.split("[")[1].split("]")[0].split(",")
            g, b, a = (float(v) for v in vals)
            if g != 0 or b != 0:
                raise ValueError("only a pure yaw rotation is supported")
            return a
    raise ValueError(f"no bs_antenna.rotation in {config_path}")


# --------------------------------------------------------------------------- alignment
def align(traj: pd.DataFrame, s31_csv: Path, s31_rel_m: np.ndarray, bs_xy: np.ndarray) -> tuple[np.ndarray, dict]:
    """DT31 scene k <-> k-th S31 row sorted by `index`; returns S31 index per scene + checks."""
    df = pd.read_csv(s31_csv).sort_values("index", kind="stable").reset_index(drop=True)
    if len(df) != len(traj):
        raise ValueError(f"DT31 has {len(traj)} scenes, S31 has {len(df)} samples")
    gaps = np.flatnonzero(np.diff(traj["time_s"]) > 1.0) + 1
    bnd = np.flatnonzero(np.diff(df["seq_index"])) + 1
    hms = df["time_stamp"].str.split("[:-]", expand=True).astype(float)
    sec = hms[0] * 3600 + hms[1] * 60 + hms[2] + hms[3] * 1e-6
    same = np.diff(df["seq_index"]) == 0
    dt_err = np.abs(np.diff(sec)[same] - np.diff(traj["time_s"])[same])
    d_dt = np.hypot(traj["x"] - bs_xy[0], traj["y"] - bs_xy[1]).to_numpy()
    d_s31 = np.hypot(*s31_rel_m.T)
    lag_corr = {}
    for lag in (-2, -1, 0, 1, 2):
        a, b = (d_s31[lag:], d_dt[: len(d_dt) - lag]) if lag >= 0 else (d_s31[:lag], d_dt[-lag:])
        lag_corr[lag] = float(np.corrcoef(a, b)[0, 1])
    P = traj[["x", "y"]].to_numpy(); P = P - P.mean(0); Q = s31_rel_m - s31_rel_m.mean(0)
    U, _, Vt = np.linalg.svd(P.T @ Q); R = (U @ Vt).T
    resid = np.hypot(*(Q - P @ R.T).T)
    checks = {
        "rule": "DT31 scene k = k-th S31 row after sorting scenario31_dev.csv by `index`",
        "n_scenes": len(traj), "n_s31": len(df),
        "dt31_time_gaps_gt_1s": len(gaps), "s31_pass_boundaries": len(bnd),
        "boundaries_identical": bool(np.array_equal(gaps, bnd)),
        "within_pass_dt_max_abs_err_s": float(dt_err.max()),
        "distance_corr_by_lag": lag_corr,
        "rigid_fit_rotation_deg": float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))),
        "rigid_fit_residual_m_median": float(np.median(resid)), "rigid_fit_residual_m_p95": float(np.percentile(resid, 95)),
    }
    if not (checks["boundaries_identical"] and max(lag_corr, key=lag_corr.get) == 0 and checks["rigid_fit_residual_m_p95"] < 0.5):
        raise ValueError(f"alignment checks failed: {checks}")
    return df["index"].to_numpy(np.int64), checks


# --------------------------------------------------------------------------- powers
def compute_powers(paths: dict, cfg: dict, chunk: int = 1000) -> np.ndarray:
    cb = beam_codebook(cfg["num_antennas"], cfg["num_beams"], cfg["angle_min"], cfg["angle_max"],
                       cfg["spacing_mode"], cfg["element_spacing"], cfg.get("shift_beams", 0))
    freqs = np.arange(cfg["n_subcarriers"]) * cfg["bandwidth_hz"] / cfg["total_subcarriers"]
    n = len(paths["power_dbm"])
    out = np.zeros((n, cfg["num_beams"]))
    for s in range(0, n, chunk):
        sl = {k: paths[k][s : s + chunk] for k in PATH_ROWS}
        out[s : s + chunk] = beam_powers(sl, cb, cfg["yaw_deg"], cfg["combine"], cfg["element_spacing"], freqs, cfg["front_only"])
    return out


# --------------------------------------------------------------------------- validation
def agreement(dt_best: np.ndarray, s31_best: np.ndarray, mask: np.ndarray) -> dict:
    err = np.abs(dt_best[mask] - s31_best[mask])
    out = {f"within_{k}": float((err <= k).mean()) for k in TOL}
    out["mean_abs_err"] = float(err.mean()); out["n"] = int(mask.sum())
    return out


def per_pass_spearman(dt_best, s31_best, seq, mask, min_frames=8) -> dict:
    rhos = []
    for p in np.unique(seq):
        m = (seq == p) & mask
        if m.sum() >= min_frames and np.ptp(dt_best[m]) > 0 and np.ptp(s31_best[m]) > 0:
            rhos.append(spearmanr(dt_best[m], s31_best[m])[0])
    rhos = np.array(rhos)
    return {"n_passes": len(rhos), "median": float(np.median(rhos)) if len(rhos) else None,
            "mean": float(rhos.mean()) if len(rhos) else None,
            "frac_gt_0.5": float((rhos > 0.5).mean()) if len(rhos) else None}


def sweep_orientations(dt_best, s31_best, mask, num_beams, shifts):
    """Mean |error| on masked frames for every (mirror, shift)."""
    res = {}
    for mirror in (False, True):
        for k in shifts:
            b = reorient_beams(dt_best, num_beams, mirror, k)
            res[(mirror, k)] = float(np.abs(b[mask] - s31_best[mask]).mean())
    return res


def codebook_variants(base_cfg: dict) -> list[dict]:
    """The 24 codebook variants the orientation sweep tries (combining x span x spacing x front-only)."""
    variants = []
    for combine in ("coherent", "incoherent", "los"):
        for span in (45.0, 60.0):
            for mode in ("angle", "sine"):
                for front in (False, True):
                    variants.append(dict(base_cfg, combine=combine, angle_min=-span, angle_max=span, spacing_mode=mode, front_only=front))
    return variants


def validate(paths, base_cfg, s31, seq, out_dir: Path, shifts=range(-8, 9)) -> dict:
    num_beams = base_cfg["num_beams"]
    s31_best = s31.argmax(axis=1)
    link = link_mask(s31, 3.0)
    every = np.ones(len(s31), bool)
    passes = np.unique(seq)
    even = np.isin(seq, passes[::2]); odd = ~even

    variants = codebook_variants(base_cfg)
    rows, cache = [], {}
    for i, cfg in enumerate(variants):
        powers = compute_powers(paths, cfg)
        best = powers.argmax(axis=1)
        valid = powers.max(axis=1) > 0
        cache[i] = best
        sw = sweep_orientations(best, s31_best, link & valid, num_beams, shifts)
        (mirror, k), mae = min(sw.items(), key=lambda kv: kv[1])
        rows.append({"variant": i, "combine": cfg["combine"], "span": cfg["angle_max"], "spacing_mode": cfg["spacing_mode"],
                     "front_only": cfg["front_only"], "best_mirror": mirror, "best_shift": k, "link_mae": mae,
                     "link_within_2": agreement(reorient_beams(best, num_beams, mirror, k), s31_best, link & valid)["within_2"]})
        print(f"  variant {i:2d} {cfg['combine']:>10} +/-{cfg['angle_max']:.0f} {cfg['spacing_mode']:>5} front={cfg['front_only']!s:5} "
              f"-> mirror={mirror!s:5} shift={k:+d} link MAE {mae:.2f} beams, within2 {rows[-1]['link_within_2']:.3f}", flush=True)

    # split-half: choose (variant, mirror, shift) on one half of the passes, score on the other
    def choose(mask_sel):
        best_key, best_mae = None, np.inf
        for i, b in cache.items():
            for (mirror, k), mae in sweep_orientations(b, s31_best, link & mask_sel, num_beams, shifts).items():
                if mae < best_mae:
                    best_key, best_mae = (i, mirror, k), mae
        return best_key
    split = {}
    for name, sel, held in (("choose_even_score_odd", even, odd), ("choose_odd_score_even", odd, even)):
        i, mirror, k = choose(sel)
        b = reorient_beams(cache[i], num_beams, mirror, k)
        split[name] = {"variant": i, "mirror": mirror, "shift": k,
                       "held_out_link": agreement(b, s31_best, link & held), "held_out_all": agreement(b, s31_best, held)}

    win = min(rows, key=lambda r: r["link_mae"])
    wcfg = variants[win["variant"]]
    wbest = reorient_beams(cache[win["variant"]], num_beams, win["best_mirror"], win["best_shift"])
    # the orientation sweep for the winning variant, in full
    sweep = sweep_orientations(cache[win["variant"]], s31_best, link, num_beams, shifts)
    sweep_all = sweep_orientations(cache[win["variant"]], s31_best, every, num_beams, shifts)

    # context baselines: always the S31 modal beam; S31's own previous frame (persistence)
    mode_beam = np.bincount(s31_best[link], minlength=num_beams).argmax()
    prev = np.r_[s31_best[0], s31_best[:-1]]; same_pass = np.r_[False, seq[1:] == seq[:-1]]
    report = {
        "noise_floor": noise_floor(s31), "link_frames": int(link.sum()), "frames": len(s31),
        "winner": {"variant": win["variant"], "combine": wcfg["combine"], "angle_min": wcfg["angle_min"], "angle_max": wcfg["angle_max"],
                   "spacing_mode": wcfg["spacing_mode"], "front_only": wcfg["front_only"],
                   "mirror": win["best_mirror"], "shift": win["best_shift"]},
        "agreement_all": agreement(wbest, s31_best, every),
        "agreement_link": agreement(wbest, s31_best, link),
        "spearman_per_pass_all": per_pass_spearman(wbest, s31_best, seq, every),
        "spearman_per_pass_link": per_pass_spearman(wbest, s31_best, seq, link),
        "split_half": split,
        "baseline_constant_mode_beam": {"all": agreement(np.full_like(s31_best, mode_beam), s31_best, every),
                                        "link": agreement(np.full_like(s31_best, mode_beam), s31_best, link)},
        "baseline_s31_persistence_link": agreement(prev, s31_best, link & same_pass),
        "orientation_sweep_winner_link_mae": {f"{'mirror' if m else 'asbuilt'}_{k:+d}": v for (m, k), v in sweep.items()},
        "orientation_sweep_winner_all_mae": {f"{'mirror' if m else 'asbuilt'}_{k:+d}": v for (m, k), v in sweep_all.items()},
        "variants": rows,
    }
    return report, wcfg, wbest, s31_best, link


def plot(wbest, s31_best, link, seq, out_path: Path, report: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(14, 8.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(gs[:, 0])
    h = np.zeros((64, 64))
    np.add.at(h, (s31_best[link], wbest[link]), 1)
    ax.imshow(np.log1p(h), origin="lower", cmap="Blues", extent=(-0.5, 63.5, -0.5, 63.5))
    ax.plot([0, 63], [0, 63], color="#c0392b", lw=0.8, ls="--")
    a = report["agreement_link"]
    ax.set_title(f"Best beam, S31 link frames (n={a['n']})\nexact {a['within_0']:.0%}, ±2 {a['within_2']:.0%}, ±4 {a['within_4']:.0%}", fontsize=10)
    ax.set_xlabel("DT31 best beam (ray-traced)"); ax.set_ylabel("S31 best beam (measured)")

    ax = fig.add_subplot(gs[0, 1:])
    names = list(report["orientation_sweep_winner_link_mae"])
    for tag, color in (("asbuilt", "#2c7fb8"), ("mirror", "#d95f0e")):
        ks = [int(n.split("_")[1]) for n in names if n.startswith(tag)]
        vs = [report["orientation_sweep_winner_link_mae"][n] for n in names if n.startswith(tag)]
        ax.plot(ks, vs, marker="o", ms=3, color=color, label="beam order as built" if tag == "asbuilt" else "mirrored (63 - b)")
    ax.set_xlabel("shift k (beams)"); ax.set_ylabel("mean |beam error|, link frames"); ax.legend(frameon=False, fontsize=9)
    ax.set_title("Codebook orientation sweep (winning variant)", fontsize=10)

    # example passes: the three longest with the most link frames
    passes = np.unique(seq)
    score = [((seq == p) & link).sum() for p in passes]
    picks = passes[np.argsort(score)[::-1][:2]]
    for j, p in enumerate(picks):
        ax = fig.add_subplot(gs[1, 1 + j])
        idx = np.flatnonzero(seq == p); t = np.arange(len(idx))
        ax.plot(t, wbest[idx], color="#2c7fb8", lw=1.5, label="DT31")
        ax.scatter(t[link[idx]], s31_best[idx][link[idx]], s=10, color="#d95f0e", label="S31 (link)", zorder=3)
        ax.scatter(t[~link[idx]], s31_best[idx][~link[idx]], s=6, color="#bbbbbb", label="S31 (no link)", zorder=2)
        ax.set_ylim(-1, 64); ax.set_xlabel("frame in pass (~10 Hz)"); ax.set_ylabel("best beam")
        ax.set_title(f"Pass {p}", fontsize=10)
        if j == 0:
            ax.legend(frameon=False, fontsize=8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario-dir", default="data/raw/deepverse/scenarios/DT31")
    ap.add_argument("--config", default="data/raw/deepverse/config/config.m")
    ap.add_argument("--s31-dir", default="data/raw/deepsense6g/scenario31")
    ap.add_argument("--s31-csv", default="scenario31_dev.csv")
    ap.add_argument("--s31-cache", default="data/processed/deepsense6g")
    ap.add_argument("--out-dir", default="data/processed/deepverse")
    ap.add_argument("--fig-dir", default="outputs/dt31")
    ap.add_argument("--max-paths", type=int, default=25, help="strongest paths kept (config.m num_paths = 25)")
    ap.add_argument("--num-antennas", type=int, default=16)
    ap.add_argument("--num-beams", type=int, default=64)
    ap.add_argument("--angle-min", type=float, default=None, help="steering angle of beam 0 (deg from broadside)")
    ap.add_argument("--angle-max", type=float, default=None, help="steering angle of beam 63")
    ap.add_argument("--spacing-mode", choices=("angle", "sine"), default=None)
    ap.add_argument("--element-spacing", type=float, default=0.5, help="wavelengths")
    ap.add_argument("--yaw-deg", type=float, default=None, help="array broadside azimuth; default from config.m")
    ap.add_argument("--yaw-offset-deg", type=float, default=0.0, help="added to yaw (orientation calibration)")
    ap.add_argument("--combine", choices=("coherent", "incoherent", "los"), default=None)
    ap.add_argument("--front-only", choices=("auto", "yes", "no"), default="auto")
    ap.add_argument("--shift-beams", type=int, default=None, help="grid shift in beams; default from validation")
    ap.add_argument("--n-subcarriers", type=int, default=8, help="config.m selected_subcarriers = 0:7")
    ap.add_argument("--total-subcarriers", type=int, default=512)
    ap.add_argument("--bandwidth-hz", type=float, default=0.05e9)
    ap.add_argument("--orientation", choices=("auto", "asbuilt"), default="auto",
                    help="auto: bake the validated (variant, mirror, shift) into DT31_powers.npy")
    ap.add_argument("--no-validate", action="store_true")
    args = ap.parse_args()

    scen = Path(args.scenario_dir); out_dir = Path(args.out_dir); fig_dir = Path(args.fig_dir)
    yaw = (read_yaw_from_config(Path(args.config)) if args.yaw_deg is None else args.yaw_deg) + args.yaw_offset_deg
    print(f"BS yaw {yaw} deg; parsing scenes (top {args.max_paths} paths)...", flush=True)
    paths = parse_scenes(scen, args.max_paths, out_dir / f"DT31_paths_top{args.max_paths}.npz")
    traj = load_trajectory(scen)

    s31_ds = DeepSense6GBeamDataset(scenario_dir=args.s31_dir, csv_name=args.s31_csv, seq_len=1, horizon=1, cache_dir=args.s31_cache)
    s31_rel = _relative_position_m(s31_ds.ue_positions, s31_ds.bs_position)
    bs_xy = paths["bs_xyz"][0, :2]
    s31_index, align_checks = align(traj, Path(args.s31_dir) / args.s31_csv, s31_rel, bs_xy)
    print("alignment:", json.dumps(align_checks), flush=True)

    base_cfg = {"num_antennas": args.num_antennas, "num_beams": args.num_beams, "element_spacing": args.element_spacing,
                "yaw_deg": yaw, "n_subcarriers": args.n_subcarriers, "total_subcarriers": args.total_subcarriers,
                "bandwidth_hz": args.bandwidth_hz, "max_paths": args.max_paths,
                "combine": "coherent", "angle_min": -45.0, "angle_max": 45.0, "spacing_mode": "angle", "front_only": False}

    mirror, shift, report = False, 0, None
    if not args.no_validate:
        print("validating against S31 measured powers...", flush=True)
        report, wcfg, *_ = validate(paths, base_cfg, s31_ds.powers.astype(np.float64), s31_ds.seq_index, fig_dir)
        if args.orientation == "auto":
            base_cfg.update({k: wcfg[k] for k in ("combine", "angle_min", "angle_max", "spacing_mode", "front_only")})
            mirror, shift = report["winner"]["mirror"], report["winner"]["shift"]
    # explicit CLI choices override
    for key, val in (("combine", args.combine), ("angle_min", args.angle_min), ("angle_max", args.angle_max), ("spacing_mode", args.spacing_mode)):
        if val is not None:
            base_cfg[key] = val
    if args.front_only != "auto":
        base_cfg["front_only"] = args.front_only == "yes"

    # Bake the orientation physically: a mirror reverses the steering order, a shift of k
    # beams moves the grid by k steps (beam b steers where beam b-k did), extrapolated past
    # the ends rather than clipped (see beam_angles_deg).
    cfg = dict(base_cfg)
    if mirror:
        cfg["angle_min"], cfg["angle_max"] = cfg["angle_max"], cfg["angle_min"]
    cfg["shift_beams"] = int(args.shift_beams if args.shift_beams is not None else shift)
    raw_angles = beam_angles_deg(cfg["num_beams"], cfg["angle_min"], cfg["angle_max"], cfg["spacing_mode"], cfg["shift_beams"])
    powers = compute_powers(paths, cfg).astype(np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "DT31_powers.npy", powers)
    np.save(out_dir / "DT31_to_S31_index.npy", s31_index)
    is_los = paths["los"] == 1  # LoS path among the kept strongest paths
    los_col = is_los.argmax(axis=1)
    los_phi = paths["dod_phi"][np.arange(len(los_col)), los_col]
    los_local = np.where(is_los.any(axis=1), local_azimuth_deg(los_phi, yaw), np.nan)
    scenes = []
    for k in range(len(powers)):
        scenes.append({
            "scene": k, "s31_index": int(s31_index[k]), "s31_seq_index": int(s31_ds.seq_index[k]),
            "time_s": float(traj["time_s"][k]), "ue_xyz": [round(float(v), 4) for v in paths["ue_xyz"][k]],
            "speed_mps": float(traj["speed_mps"][k]), "heading_deg": float(traj["heading_deg"][k]),
            "distance_m": round(float(paths["distance_m"][k]), 4), "pathloss_db": round(float(paths["pathloss_db"][k]), 3),
            "los": bool(paths["los_scene"][k]), "n_paths_total": int(paths["n_paths_total"][k]),
            "los_azimuth_local_deg": None if not np.isfinite(los_local[k]) else round(float(los_local[k]), 3),
            "best_beam": int(powers[k].argmax()),
        })
    meta = {
        "description": "DT31 64-beam received power (mW, |w^H h|^2 with unit-norm w) per scene, aligned to S31",
        "source": str(scen), "units": "mW (DT31 path powers are dBm)", "shape": list(powers.shape),
        "codebook": {**cfg, "beam_angles_deg": [round(float(a), 4) for a in raw_angles],
                     "array_axis": "local y (DeepVerse (16,1) shape); u = sin(theta) sin(phi - yaw)",
                     "broadside_azimuth_deg": yaw, "orientation_from_validation": {"mirror": mirror, "shift": shift}},
        "assumptions": [
            "64 steering vectors of a 16-element half-wavelength ULA; span/spacing/order chosen by the S31 sweep (validation.json)",
            "BS yaw from config.m bs_antenna.rotation; elevation ignored except through sin(theta)",
            "coherent combining uses phases + ToA over config.m's 8 subcarriers of 512 across 50 MHz; Doppler ignored",
            "powers are noiseless; S31's measured powers sit on a noise floor DT31 does not model",
        ],
        "alignment": align_checks, "bs_xyz": [float(v) for v in paths["bs_xyz"][0]], "scenes": scenes,
    }
    (out_dir / "DT31_powers.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out_dir / 'DT31_powers.npy'} {powers.shape}, LoS scenes {int(paths['los_scene'].sum())}/{len(powers)}")

    if report is not None:
        # re-score the file actually written (must match the sweep's winner)
        b = powers.argmax(axis=1); s31_best = s31_ds.beams
        link = link_mask(s31_ds.powers.astype(np.float64), 3.0)
        report["written_file_agreement_link"] = agreement(b, s31_best, link)
        report["written_file_agreement_all"] = agreement(b, s31_best, np.ones(len(b), bool))
        fig_dir.mkdir(parents=True, exist_ok=True)
        (fig_dir / "validation.json").write_text(json.dumps(report, indent=1, default=str))
        plot(b, s31_best, link, s31_ds.seq_index, fig_dir / "beam_agreement.png", report)
        print(json.dumps({k: report[k] for k in ("winner", "agreement_all", "agreement_link", "spearman_per_pass_all",
                                                 "spearman_per_pass_link", "split_half", "baseline_constant_mode_beam",
                                                 "baseline_s31_persistence_link", "written_file_agreement_link")}, indent=1, default=str))


if __name__ == "__main__":
    main()
