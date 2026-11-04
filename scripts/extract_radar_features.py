"""Precompute range-angle radar maps for every DeepSense6G sample, in CSV row order.

    python scripts/extract_radar_features.py                 # Scenario 9 defaults
    python scripts/extract_radar_features.py --range-bins 128
    python scripts/extract_radar_features.py --scenario-dir data/raw/deepsense6g/scenario31 --csv-name scenario31_dev.csv

Writes <cache_dir>/<scenario>_radar_ra<angle_fft>_r<range_bins>.npy, shape
(n_samples, range_bins, angle_fft) float16, log-compressed but NOT standardised
(standardisation statistics are computed by the dataset). Reads each 1 MB raw cube once
(~6 GB for Scenario 9); a few minutes on an SSD.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

from beammgmt.data.radar import log_compress, range_angle_map


def load_radar_cube(path: Path) -> np.ndarray:
    """Raw cube (rx, samples_per_chirp, chirps): `.mat` (Scenario 9, key "data") or `.npy` (Scenario 31)."""
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False)
    return sio.loadmat(path)["data"]


def radar_feature_path(scenario_dir, cache_dir: str, angle_fft: int, range_bins: int) -> Path:
    return Path(cache_dir) / f"{Path(scenario_dir).name}_radar_ra{angle_fft}_r{range_bins}.npy"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario-dir", default="data/raw/deepsense6g/scenario9")
    parser.add_argument("--csv-name", default="scenario9.csv")
    parser.add_argument("--cache-dir", default="data/processed/deepsense6g")
    parser.add_argument("--angle-fft", type=int, default=64)
    parser.add_argument("--range-bins", type=int, default=128, help="keep the nearest N of 256 range bins")
    args = parser.parse_args()

    scenario_dir = Path(args.scenario_dir)
    df = pd.read_csv(scenario_dir / args.csv_name).sort_values("index", kind="stable").reset_index(drop=True)
    out = np.empty((len(df), args.range_bins, args.angle_fft), dtype=np.float16)
    start = time.time()
    for i, rel in enumerate(df["unit1_radar"]):
        cube = load_radar_cube(scenario_dir / rel)
        out[i] = log_compress(range_angle_map(cube, args.angle_fft)[: args.range_bins])
        if (i + 1) % 1000 == 0:
            print(f"{i + 1}/{len(df)} frames, {time.time() - start:.0f} s", flush=True)

    path = radar_feature_path(scenario_dir, args.cache_dir, args.angle_fft, args.range_bins)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    print(f"wrote {path} {out.shape} in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
