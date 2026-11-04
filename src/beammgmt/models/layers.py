import math

import torch
from torch import nn


class RadarEncoder(nn.Module):
    """Range-angle radar map -> one token per angle column: (..., R, A) -> (..., angle_bins, out_dim).

    Two conv + average-pool stages (each halves range and angle) learn local
    blob/edge features of the reflections; the result is then cut into `angle_bins`
    left-to-right columns and each column's whole range profile is projected to a
    token. Same idea as the camera's vertical strips: the column a reflection sits in
    is what says which beam serves the vehicle, and its range is kept inside the token.
    Input is the log-magnitude map, standardised by the dataset.
    """

    def __init__(self, out_dim: int, range_bins: int = 128, angle_fft: int = 64, angle_bins: int = 16, channels: int = 16):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, channels, 3, padding=1),
            nn.GELU(),
            nn.AvgPool2d(2),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GELU(),
            nn.AvgPool2d(2),
        )
        pooled_range, pooled_angle = range_bins // 4, angle_fft // 4
        if pooled_angle % angle_bins:
            raise ValueError(f"angle_fft/4 = {pooled_angle} is not a multiple of angle_bins = {angle_bins}")
        self.angle_bins = angle_bins
        self.column_width = pooled_angle // angle_bins
        self.project = nn.Linear(channels * pooled_range * self.column_width, out_dim)

    def forward(self, maps: torch.Tensor) -> torch.Tensor:
        lead = maps.shape[:-2]
        x = self.conv(maps.reshape(-1, 1, *maps.shape[-2:]))  # (N, C, R/4, A/4)
        n, c, r, _ = x.shape
        x = x.view(n, c, r, self.angle_bins, self.column_width).permute(0, 3, 1, 2, 4)  # (N, bins, C, R/4, w)
        return self.project(x.flatten(2)).view(*lead, self.angle_bins, -1)


class SinusoidalPositionalEncoding(nn.Module):
    """Standard fixed sinusoidal positional encoding (Vaswani et al., 2017)."""

    def __init__(self, embed_dim: int, max_len: int = 512):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2) * (-math.log(10000.0) / embed_dim))
        pe = torch.zeros(max_len, embed_dim)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, seq_len, embed_dim)"""
        return x + self.pe[:, : x.size(1)]
