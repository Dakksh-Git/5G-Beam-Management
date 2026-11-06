"""BM-Case2 transformer: MultimodalBeamTransformer with a Set B L1-RSRP token per history step.

The "rsrp" token replaces the true-beam token of the earlier temporal models: each
history step's K measured Set B powers (beammgmt.data.case2.rsrp_features) go through a
small MLP + LayerNorm (the GPS encoder's pattern), get the step's sinusoidal time
encoding and a learned modality embedding, and join the GPS / camera tokens in the same
self-attention stack. The "beam" modality is refused: it is the input BM-Case2 removes.
"""

from __future__ import annotations

import torch
from torch import nn

from beammgmt.models.multimodal import MultimodalBeamTransformer

CASE2_MODALITIES = ("rsrp", "gps", "image")


class Case2BeamTransformer(MultimodalBeamTransformer):
    """Transformer over Set B RSRP history, optionally fused with GPS and camera tokens.

    Takes MultimodalBeamTransformer's arguments (`norm_first`, `token_norm`, `gps_dim`,
    `image_*`, ...), plus `rsrp_dim` = K. `modalities` is a subset of CASE2_MODALITIES
    containing "rsrp".
    """

    def __init__(self, num_beams: int, modalities: tuple[str, ...] = ("rsrp",), rsrp_dim: int = 8,
                 embed_dim: int = 64, **kwargs):
        unknown = set(modalities) - set(CASE2_MODALITIES)
        if unknown or "rsrp" not in modalities:
            raise ValueError(f"modalities must contain 'rsrp' and be a subset of {CASE2_MODALITIES}, got {tuple(modalities)}")
        others = tuple(m for m in modalities if m != "rsrp")
        # the parent needs a non-empty modality set; with rsrp alone a GPS placeholder is built and removed
        super().__init__(num_beams, modalities=others or ("gps",), embed_dim=embed_dim, **kwargs)
        if not others:
            del self.gps_encoder
            del self.modality_embedding["gps"]
        self.modalities = tuple(m for m in CASE2_MODALITIES if m in modalities)
        self.rsrp_encoder = nn.Sequential(
            nn.Linear(rsrp_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim)
        )
        self.modality_embedding["rsrp"] = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.modality_embedding["rsrp"], std=0.02)

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """inputs: rsrp (B, T, K); gps (B, T, gps_dim); image (B, T, W, F) -> logits (B, num_beams).

        Any "beam" key is ignored (never read)."""
        tokens = [self.pos_encoding(self.rsrp_encoder(inputs["rsrp"])) + self.modality_embedding["rsrp"]]
        if "gps" in self.modalities:
            tokens.append(self.pos_encoding(self.gps_encoder(inputs["gps"])) + self.modality_embedding["gps"])
        if "image" in self.modalities:
            x = self.image_encoder(inputs["image"]) + self.strip_embedding  # (B, T, W, D)
            x = x + self.pos_encoding.pe[:, : x.size(1)].unsqueeze(2)
            tokens.append(x.flatten(1, 2) + self.modality_embedding["image"])
        cls = self.cls_token.expand(tokens[0].size(0), -1, -1)
        encoded = self.encoder(torch.cat([cls, *tokens], dim=1))
        return self.head(encoded[:, 0])
