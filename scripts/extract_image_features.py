"""Cache frozen-ResNet image features for a DeepSense6G scenario.

Runs every camera frame through an ImageNet-pretrained ResNet-18 (no fine-tuning),
takes the last conv feature map and pools it over height and into `width_bins`
columns. Height carries nothing about which beam serves the vehicle; the horizontal
position in the frame does, so the width axis is kept and handed to the model as a
short token sequence per frame.

Output: (n_samples, width_bins, 512) float16, row-aligned with the scenario CSV, at
`<cache_dir>/<scenario>_resnet18_w<width_bins>.npy` — what DeepSense6GBeamDataset
loads when the `image` modality is requested.

    python scripts/extract_image_features.py
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import v2
from tqdm import tqdm

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset, image_feature_path


class _Frames(Dataset):
    def __init__(self, paths, transform):
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        return self.transform(Image.open(self.paths[idx]).convert("RGB"))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario-dir", default="data/raw/deepsense6g/scenario9")
    parser.add_argument("--csv-name", default="scenario9.csv")
    parser.add_argument("--cache-dir", default="data/processed/deepsense6g")
    parser.add_argument("--width-bins", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    dataset = DeepSense6GBeamDataset(args.scenario_dir, args.csv_name, cache_dir=args.cache_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    weights = ResNet18_Weights.IMAGENET1K_V1
    backbone = resnet18(weights=weights)
    backbone = torch.nn.Sequential(*list(backbone.children())[:-2]).to(device).eval()  # drop avgpool + fc

    # Native 960x540 frames, ImageNet normalisation only: no resize/crop, so the
    # feature map's width axis maps linearly onto the camera's horizontal field of view.
    normalize = v2.Normalize(weights.transforms().mean, weights.transforms().std)
    transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True), normalize])
    loader = DataLoader(_Frames(dataset.image_paths, transform), batch_size=args.batch_size, num_workers=0)

    features = []
    for frames in tqdm(loader, desc="resnet18 features"):
        fmap = backbone(frames.to(device))  # (B, 512, H/32, W/32)
        pooled = torch.nn.functional.adaptive_avg_pool2d(fmap, (1, args.width_bins))  # (B, 512, 1, bins)
        features.append(pooled.squeeze(2).transpose(1, 2).half().cpu().numpy())  # (B, bins, 512)

    features = np.concatenate(features)
    out_path = image_feature_path(Path(args.scenario_dir), args.cache_dir, args.width_bins)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, features)
    print(f"saved {features.shape} {features.dtype} -> {out_path}")


if __name__ == "__main__":
    main()
