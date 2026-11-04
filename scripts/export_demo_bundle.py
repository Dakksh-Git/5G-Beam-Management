"""Export a playback bundle for the demo dashboard (see docs/DEMO_DASHBOARD_PLAN.md).

    python scripts/export_demo_bundle.py                         # both scenarios, default passes
    python scripts/export_demo_bundle.py --scenarios scenario9 --passes 3 17 40
    python -m http.server 8000 -d demo                           # then open http://localhost:8000

Writes demo/data/index.json plus, per scenario, demo/data/<scenario>/manifest.json and per pass
demo/data/<scenario>/pass_<seq>/:
    frames.json   per-frame metadata: CSV index, time, best beam, 64 beam powers, UE lat/lon and
                  metres east/north of the BS, LiDAR point counts
    img/<k>.jpg   camera frame, downscaled
    ra.bin        uint8 (n, range_bins, 64)        range-angle map, dB quantised to the scenario window
    rd.bin        uint8 (n, range_bins, chirps)    range-Doppler map, same quantisation
    lidar.bin     int16 points, concatenated over frames (counts in frames.json):
                  Scenario 9: (x, y) cm from the 2D scan; Scenario 31: (x, y, z, intensity) cm / raw

Raw-data panels only. Prediction layers are added later from the final cross-validation models, each
frame predicted by the fold that held its pass out (never a training-set prediction).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from PIL import Image

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset
from beammgmt.data.radar import log_compress, range_angle_map, range_velocity_map

SCENARIOS = {
    "scenario9": {
        "csv": "scenario9.csv",
        "label": "Scenario 9",
        "lidar": "2d",
        "range_m_per_bin": 0.249,  # empirical (radar peak range vs GPS distance); c/2B gives 0.2 m
        "range_note": "0.249 m per bin (calibrated against GPS)",
        "doppler_mps_per_bin": 2 * 15.56 / 128,  # +/- 56 km/h over 128 chirps (Demirhan & Alkhateeb)
        "display_max_range_m": 30.0,  # users are 9-15 m away; 30 m keeps passing traffic in view
        "default_passes": 6,
    },
    "scenario31": {
        "csv": "scenario31_dev.csv",
        "label": "Scenario 31",
        "lidar": "3d",
        "range_m_per_bin": 0.51,  # empirical; 0.453 m in theory from DT31's radar config
        "range_note": "about 0.51 m per bin (calibrated against GPS; 0.453 m in theory)",
        "doppler_mps_per_bin": None,  # chirp period not published; axis shown in bins
        "display_max_range_m": 90.0,  # users reach 85 m (99th percentile 76 m)
        "default_passes": 4,
    },
}
IMAGE_SIZE = (640, 360)
LIDAR3D_MAX_POINTS = 8000
LIDAR3D_MAX_RANGE_M = 80.0


def load_radar_cube(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False)
    return sio.loadmat(path)["data"]


def lidar_2d(path: Path) -> np.ndarray:
    """Scenario 9 scan: rows of (range m, angle rad), 0 range = no return -> (k, 2) int16 x/y in cm."""
    scan = sio.loadmat(path)["data"]
    scan = scan[scan[:, 0] > 0]
    xy = np.stack([scan[:, 0] * np.cos(scan[:, 1]), scan[:, 0] * np.sin(scan[:, 1])], axis=1)
    return np.round(xy * 100).astype(np.int16)


def lidar_3d(path: Path, rng: np.random.Generator) -> np.ndarray:
    """Scenario 31 ASCII .ply (x, y, z, intensity; z up) -> (k, 4) int16, subsampled and range-cropped."""
    with open(path, "rb") as f:
        header_lines = 0
        for line in f:
            header_lines += 1
            if line.strip() == b"end_header":
                break
    pts = pd.read_csv(path, sep=" ", skiprows=header_lines, header=None, usecols=[0, 1, 2, 3]).to_numpy()
    pts = pts[np.hypot(pts[:, 0], pts[:, 1]) < LIDAR3D_MAX_RANGE_M]
    if len(pts) > LIDAR3D_MAX_POINTS:
        pts = pts[np.sort(rng.choice(len(pts), LIDAR3D_MAX_POINTS, replace=False))]
    out = np.empty((len(pts), 4), dtype=np.int16)
    out[:, :3] = np.round(pts[:, :3] * 100)
    out[:, 3] = np.clip(pts[:, 3], 0, 255)
    return out


def pick_passes(seq_ids: np.ndarray, count: int) -> list[int]:
    """Evenly spaced passes through the sorted pass ids (deterministic)."""
    unique = np.unique(seq_ids)
    picks = np.linspace(0, len(unique) - 1, min(count, len(unique))).round().astype(int)
    return [int(unique[i]) for i in picks]


def quantise(db: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip(np.round((db - lo) / (hi - lo) * 255), 0, 255).astype(np.uint8)


def export_scenario(name: str, args) -> dict:
    meta = SCENARIOS[name]
    scenario_dir = Path(args.raw_root) / name
    out_dir = Path(args.out) / name
    dataset = DeepSense6GBeamDataset(
        scenario_dir=str(scenario_dir), csv_name=meta["csv"], seq_len=1, horizon=1, cache_dir=args.cache_dir
    )
    df = pd.read_csv(scenario_dir / meta["csv"]).sort_values("index", kind="stable").reset_index(drop=True)
    time_col = next(c for c in df.columns if c.startswith("time_stamp"))
    passes = args.passes or pick_passes(dataset.seq_index, meta["default_passes"])
    bs = dataset.bs_position
    earth = 6_371_000.0

    ra_db, rd_db, pass_rows = {}, {}, {}
    start = time.time()
    for seq in passes:
        rows = np.flatnonzero(dataset.seq_index == seq)
        if len(rows) == 0:
            raise SystemExit(f"{name}: pass {seq} does not exist")
        pass_rows[seq] = rows
        ra, rd = [], []
        for r in rows:
            cube = load_radar_cube(scenario_dir / df.loc[r, "unit1_radar"])
            ra.append(log_compress(range_angle_map(cube)).astype(np.float16))
            rd.append(log_compress(range_velocity_map(cube)).astype(np.float16))
        ra_db[seq], rd_db[seq] = np.stack(ra), np.stack(rd)
        print(f"{name} pass {seq}: {len(rows)} frames of radar, {time.time() - start:.0f} s", flush=True)

    # one display window per scenario and map type, so passes are comparable: noise floor (median) to near-peak
    def window(maps):
        flat = np.concatenate([m.astype(np.float32).ravel() for m in maps.values()])
        return float(np.percentile(flat, 50)), float(np.percentile(flat, 99.95))

    ra_lo, ra_hi = window(ra_db)
    rd_lo, rd_hi = window(rd_db)

    pass_entries = []
    rng = np.random.default_rng(0)
    for seq in passes:
        rows = pass_rows[seq]
        pdir = out_dir / f"pass_{seq}"
        (pdir / "img").mkdir(parents=True, exist_ok=True)
        quantise(ra_db[seq].astype(np.float32), ra_lo, ra_hi).tofile(pdir / "ra.bin")
        quantise(rd_db[seq].astype(np.float32), rd_lo, rd_hi).tofile(pdir / "rd.bin")

        frames, lidar_parts = [], []
        relabelled = set(dataset.relabelled.tolist())
        for k, r in enumerate(rows):
            Image.open(dataset.image_paths[r]).convert("RGB").resize(IMAGE_SIZE, Image.LANCZOS).save(
                pdir / "img" / f"{k}.jpg", quality=82
            )
            if meta["lidar"] == "2d":
                pts = lidar_2d(scenario_dir / df.loc[r, "unit1_lidar"])
                scr = lidar_2d(scenario_dir / df.loc[r, "unit1_lidar_SCR"])
                lidar_parts += [pts, scr]
                counts = [len(pts), len(scr)]
            else:
                pts = lidar_3d(scenario_dir / df.loc[r, "unit1_lidar"], rng)
                lidar_parts.append(pts)
                counts = [len(pts)]
            lat, lon = (float(v) for v in dataset.ue_positions[r])
            north = np.radians(lat - bs[0]) * earth
            east = np.radians(lon - bs[1]) * earth * np.cos(np.radians(bs[0]))
            power = dataset.powers[r]
            frames.append(
                {
                    "index": int(df.loc[r, "index"]),
                    "time": str(df.loc[r, time_col]).strip("[]'"),
                    "beam": int(dataset.beams[r]),
                    "power": [float(f"{p:.4g}") for p in power],
                    "relabelled": bool(r in relabelled),
                    "lat": round(lat, 8),
                    "lon": round(lon, 8),
                    "east": round(float(east), 2),
                    "north": round(float(north), 2),
                    "lidar_counts": counts,
                }
            )
        np.concatenate([p.ravel() for p in lidar_parts]).astype(np.int16).tofile(pdir / "lidar.bin")
        (pdir / "frames.json").write_text(json.dumps({"seq": seq, "frames": frames}))
        pass_entries.append({"seq": seq, "frames": len(rows), "dir": f"pass_{seq}"})
        print(f"{name} pass {seq}: wrote {len(rows)} frames, {time.time() - start:.0f} s", flush=True)

    first = next(iter(ra_db.values()))
    manifest = {
        "scenario": name,
        "label": meta["label"],
        "bs": {"lat": float(bs[0]), "lon": float(bs[1])},
        "num_beams": int(dataset.powers.shape[1]),
        "frame_interval_s": 0.1,
        "image_size": list(IMAGE_SIZE),
        "lidar": meta["lidar"],
        "radar": {
            "range_bins": int(first.shape[1]),
            "angle_bins": int(first.shape[2]),
            "doppler_bins": int(next(iter(rd_db.values())).shape[2]),
            "range_m_per_bin": meta["range_m_per_bin"],
            "range_note": meta["range_note"],
            "display_max_range_m": meta["display_max_range_m"],
            "doppler_mps_per_bin": meta["doppler_mps_per_bin"],
            "ra_db_window": [ra_lo, ra_hi],
            "rd_db_window": [rd_lo, rd_hi],
            "angle_axis": "64-point FFT over 4 Rx at half-wavelength spacing: bin k -> sin(theta) = (k - 32) / 32",
            "clutter_removal": {"range_angle": True, "range_doppler": False},
        },
        "passes": pass_entries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return {"scenario": name, "label": meta["label"], "manifest": f"{name}/manifest.json"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    parser.add_argument("--passes", nargs="+", type=int, help="pass ids (seq_index); only with one scenario")
    parser.add_argument("--raw-root", default="data/raw/deepsense6g")
    parser.add_argument("--cache-dir", default="data/processed/deepsense6g")
    parser.add_argument("--out", default="demo/data")
    args = parser.parse_args()
    if args.passes and len(args.scenarios) != 1:
        parser.error("--passes needs exactly one scenario")

    entries = [export_scenario(name, args) for name in args.scenarios]
    index_path = Path(args.out) / "index.json"
    existing = json.loads(index_path.read_text())["scenarios"] if index_path.exists() else []
    merged = {e["scenario"]: e for e in existing} | {e["scenario"]: e for e in entries}
    order = [s for s in SCENARIOS if s in merged]
    index_path.write_text(json.dumps({"scenarios": [merged[s] for s in order]}, indent=1))
    print(f"wrote {index_path}")


if __name__ == "__main__":
    main()
