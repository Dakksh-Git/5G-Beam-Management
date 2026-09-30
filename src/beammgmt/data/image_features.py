"""ResNet-18 camera backbone shared by the feature-extraction and fine-tuning scripts.

A frame goes through the ResNet-18 conv stack at its native 960x540 (no resize/crop,
so the feature map's width axis maps linearly onto the camera's horizontal field of
view), then is pooled over height and into `width_bins` left-to-right strips. Height
carries nothing about which beam serves the vehicle; horizontal position does.
"""

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import v2

FEATURE_DIM = 512
_WEIGHTS = ResNet18_Weights.IMAGENET1K_V1


def frame_transform(augment: bool = False) -> v2.Compose:
    """PIL frame -> normalised float tensor. No flips: mirroring a frame changes its beam."""
    steps = [v2.ToImage()]
    if augment:
        steps.append(v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2))
    normalize = v2.Normalize(_WEIGHTS.transforms().mean, _WEIGHTS.transforms().std)
    return v2.Compose([*steps, v2.ToDtype(torch.float32, scale=True), normalize])


class FrameDataset(Dataset):
    """Camera frames by path, optionally with a label per frame."""

    def __init__(self, paths, labels=None, augment: bool = False):
        self.paths = list(paths)
        self.labels = labels
        self.transform = frame_transform(augment)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        frame = self.transform(Image.open(self.paths[idx]).convert("RGB"))
        if self.labels is None:
            return frame
        return frame, int(self.labels[idx])


class StripBackbone(nn.Module):
    """ImageNet ResNet-18 conv stack -> (B, width_bins, 512) strip features."""

    def __init__(self, width_bins: int = 16):
        super().__init__()
        self.conv = nn.Sequential(*list(resnet18(weights=_WEIGHTS).children())[:-2])  # drop avgpool + fc
        self.width_bins = width_bins

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        fmap = self.conv(frames)  # (B, 512, H/32, W/32)
        pooled = nn.functional.adaptive_avg_pool2d(fmap, (1, self.width_bins))  # (B, 512, 1, bins)
        return pooled.squeeze(2).transpose(1, 2)  # (B, bins, 512)


@torch.no_grad()
def extract_strip_features(
    backbone: StripBackbone, paths, device: str, batch_size: int = 32, num_workers: int = 0
) -> np.ndarray:
    """(n_frames, width_bins, 512) float16 strip features for every frame, in `paths` order."""
    backbone = backbone.to(device).eval()
    loader = DataLoader(FrameDataset(paths), batch_size=batch_size, num_workers=num_workers)
    features = []
    for frames in loader:
        features.append(backbone(frames.to(device)).half().cpu().numpy())
    return np.concatenate(features)
