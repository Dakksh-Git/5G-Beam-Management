"""Cache frozen-ResNet image features for a DeepSense6G scenario.

Runs every camera frame through an ImageNet-pretrained ResNet-18 (no fine-tuning) and
keeps one 512-d feature per left-to-right strip of the frame — see
src/beammgmt/data/image_features.py.

Output: (n_samples, width_bins, 512) float16, row-aligned with the scenario CSV, at
`<cache_dir>/<scenario>_resnet18_w<width_bins>.npy` — what DeepSense6GBeamDataset
loads when the `image` modality is requested.

    python scripts/extract_image_features.py
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset, image_feature_path
from beammgmt.data.image_features import StripBackbone, extract_strip_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario-dir", default="data/raw/deepsense6g/scenario9")
    parser.add_argument("--csv-name", default="scenario9.csv")
    parser.add_argument("--cache-dir", default="data/processed/deepsense6g")
    parser.add_argument("--width-bins", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    dataset = DeepSense6GBeamDataset(args.scenario_dir, args.csv_name, cache_dir=args.cache_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    features = extract_strip_features(
        StripBackbone(args.width_bins), dataset.image_paths, device, args.batch_size, args.num_workers
    )
    out_path = image_feature_path(Path(args.scenario_dir), args.cache_dir, args.width_bins)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, features)
    print(f"saved {features.shape} {features.dtype} -> {out_path}")


if __name__ == "__main__":
    main()
