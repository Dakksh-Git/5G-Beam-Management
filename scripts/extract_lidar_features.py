"""Precompute polar bird's-eye-view LiDAR maps for every DeepSense6G sample, in CSV row order.

    python scripts/extract_lidar_features.py --scenario-dir data/raw/deepsense6g/scenario31 --csv-name scenario31_dev.csv

Each `.ply` scan (x, y horizontal, z up, metres, ~16.5k points) becomes a (range_bins,
angle_bins) map over the FULL circle around the base station: the count of
above-ground points in each 1 m x 2.8 deg cell (ground and overhead points dropped by
`--z-min/--z-max`). The map stored is the signed log residual against the static scene,

    log1p(count) - log1p(median count of that cell over all frames),

so a vehicle shows as a positive blob and the shadow it casts on the background as a
negative one, while buildings, poles and parked objects cancel. The median uses every
frame's points and no labels, the same as the GPS scaling; a deployed base station would
hold an empty-scene map recorded the same way.

No sector is cropped: the antenna's field of view is not given in the dataset and
choosing one from the beam labels would leak label information into the input. The
only layout choice is where the circle is cut open into a strip (`--seam-deg`):
`auto` puts the cut at the azimuth whose residual varies least over time (label-free),
so moving traffic is not split across the two edges.

Writes <cache_dir>/<scenario>_lidar_pa<angle_bins>_r<range_bins>.npy, float16, plus a
.json beside it with the parameters and the seam. The dataset standardises it.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from beammgmt.data.deepsense6g import lidar_feature_path


def read_ply_xyz(path: Path) -> np.ndarray:
    """ASCII .ply with an 8-line header (x, y, z, intensity) -> (n, 3) float32."""
    with open(path, "rb") as fh:
        header = 0
        for line in fh:
            header += 1
            if line.startswith(b"end_header"):
                break
    return pd.read_csv(path, sep=" ", skiprows=header, header=None, usecols=[0, 1, 2], dtype=np.float32).to_numpy()


def polar_counts(xyz: np.ndarray, range_bins: int, range_m: float, angle_bins: int, z_min: float, z_max: float) -> np.ndarray:
    """Point counts per (range, azimuth) cell, azimuth -180..180 deg from +x towards +y."""
    keep = (xyz[:, 2] > z_min) & (xyz[:, 2] < z_max)
    x, y = xyz[keep, 0], xyz[keep, 1]
    r = np.hypot(x, y)
    ri = (r / range_m * range_bins).astype(np.int64)
    ai = ((np.degrees(np.arctan2(y, x)) + 180.0) / 360.0 * angle_bins).astype(np.int64) % angle_bins
    inside = ri < range_bins
    counts = np.zeros((range_bins, angle_bins), dtype=np.float32)
    np.add.at(counts, (ri[inside], ai[inside]), 1.0)
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario-dir", default="data/raw/deepsense6g/scenario31")
    parser.add_argument("--csv-name", default="scenario31_dev.csv")
    parser.add_argument("--cache-dir", default="data/processed/deepsense6g")
    parser.add_argument("--range-bins", type=int, default=64)
    parser.add_argument("--range-m", type=float, default=64.0)
    parser.add_argument("--angle-bins", type=int, default=128)
    parser.add_argument("--z-min", type=float, default=-1.0, help="drop ground returns (sensor ~1.4 m up)")
    parser.add_argument("--z-max", type=float, default=3.0, help="drop canopy/overhead returns")
    parser.add_argument("--seam-deg", default="auto", help="azimuth where the circle is cut, or 'auto'")
    args = parser.parse_args()

    scenario_dir = Path(args.scenario_dir)
    df = pd.read_csv(scenario_dir / args.csv_name).sort_values("index", kind="stable").reset_index(drop=True)
    counts = np.empty((len(df), args.range_bins, args.angle_bins), dtype=np.float32)
    start = time.time()
    for i, rel in enumerate(df["unit1_lidar"]):
        counts[i] = polar_counts(read_ply_xyz(scenario_dir / rel), args.range_bins, args.range_m, args.angle_bins,
                                 args.z_min, args.z_max)
        if (i + 1) % 1000 == 0:
            print(f"{i + 1}/{len(df)} scans, {time.time() - start:.0f} s", flush=True)

    logc = np.log1p(counts)
    residual = logc - np.median(logc, axis=0, keepdims=True)

    bin_deg = 360.0 / args.angle_bins
    if args.seam_deg == "auto":
        activity = residual.std(axis=0).sum(axis=0)  # (angle_bins,) temporal variation per azimuth
        smooth = np.convolve(np.concatenate([activity[-4:], activity, activity[:4]]), np.ones(9) / 9, "valid")
        seam_bin = int(smooth.argmin())
    else:
        seam_bin = int(round((float(args.seam_deg) + 180.0) / bin_deg)) % args.angle_bins
    residual = np.roll(residual, -seam_bin, axis=2)  # column 0 now starts at the seam
    seam_deg = seam_bin * bin_deg - 180.0

    path = lidar_feature_path(scenario_dir, args.cache_dir, args.angle_bins, args.range_bins)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, residual.astype(np.float16))
    meta = {k: v for k, v in vars(args).items()}
    meta.update({"seam_deg_used": seam_deg, "angle_increases": "anticlockwise from the seam (towards +y)",
                 "frames": len(df), "mean_points_kept": float(counts.sum(axis=(1, 2)).mean())})
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {path} {residual.shape}; seam at {seam_deg:.1f} deg; {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
