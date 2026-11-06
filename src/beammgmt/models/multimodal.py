import torch
from torch import nn

from beammgmt.models.layers import RadarEncoder, SinusoidalPositionalEncoding

MODALITIES = ("beam", "gps", "image", "radar", "lidar")


class MultimodalBeamTransformer(nn.Module):
    """Transformer-encoder beam predictor over any subset of beam history, GPS and camera.

    Follows the fusion pattern of the multimodal beam-prediction literature (Tian et
    al. 2023, arXiv:2309.11811; docs/RESEARCH.md section 4): every modality is turned
    into tokens of a shared width by its own small encoder, all tokens go through one
    self-attention stack so each can attend across both time and modality, and a
    learned [CLS] token is pooled into the classification head.

    Tokens per history step: one for the beam index (learned embedding), one for the
    UE position (MLP), and `image_width_bins` for the camera frame — the cached
    frozen-ResNet feature of each vertical strip of the image, left to right
    (scripts/extract_image_features.py). Every token gets the sinusoidal encoding of
    its time step plus a learned modality embedding; image tokens also get a learned
    embedding of their strip, which is what lets the model read off where in the
    frame the vehicle is.

    `modalities` picks which inputs the model sees, so the same class gives the
    single-modality ablations and the fused model.
    """

    def __init__(
        self,
        num_beams: int,
        modalities: tuple[str, ...] = MODALITIES,
        embed_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 3,
        ff_dim: int = 256,
        dropout: float = 0.1,
        max_seq_len: int = 64,
        gps_dim: int = 2,
        image_feature_dim: int = 512,
        image_width_bins: int = 16,
        radar_range_bins: int = 128,
        radar_angle_fft: int = 64,
        radar_angle_bins: int = 16,
        lidar_range_bins: int = 64,
        lidar_angle_bins_in: int = 128,
        lidar_angle_tokens: int = 32,
        norm_first: bool = False,
        token_norm: bool = False,
    ):
        """`norm_first` (v2): pre-LN encoder layers plus a final LayerNorm. `token_norm` (v2): LayerNorm on
        the GPS token so it starts at the scale of the other tokens (docs/AUDIT_20261106.md).
        """
        super().__init__()
        unknown = set(modalities) - set(MODALITIES)
        if unknown or not modalities:
            raise ValueError(f"modalities must be a non-empty subset of {MODALITIES}, got {tuple(modalities)}")
        self.modalities = tuple(m for m in MODALITIES if m in modalities)

        if "beam" in self.modalities:
            self.beam_embedding = nn.Embedding(num_beams, embed_dim)
        if "gps" in self.modalities:
            gps_layers = [nn.Linear(gps_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim)]
            self.gps_encoder = nn.Sequential(*gps_layers, *([nn.LayerNorm(embed_dim)] if token_norm else []))
        if "image" in self.modalities:
            self.image_encoder = nn.Sequential(
                nn.LayerNorm(image_feature_dim), nn.Dropout(dropout), nn.Linear(image_feature_dim, embed_dim)
            )
            self.strip_embedding = nn.Parameter(torch.zeros(1, 1, image_width_bins, embed_dim))
            nn.init.trunc_normal_(self.strip_embedding, std=0.02)
        if "radar" in self.modalities:
            self.radar_encoder = RadarEncoder(embed_dim, radar_range_bins, radar_angle_fft, radar_angle_bins)
            self.radar_column_embedding = nn.Parameter(torch.zeros(1, 1, radar_angle_bins, embed_dim))
            nn.init.trunc_normal_(self.radar_column_embedding, std=0.02)
        if "lidar" in self.modalities:
            # same conv-and-columns encoder as radar: one token per azimuth sector of the BEV map
            self.lidar_encoder = RadarEncoder(embed_dim, lidar_range_bins, lidar_angle_bins_in, lidar_angle_tokens)
            self.lidar_column_embedding = nn.Parameter(torch.zeros(1, 1, lidar_angle_tokens, embed_dim))
            nn.init.trunc_normal_(self.lidar_column_embedding, std=0.02)

        self.modality_embedding = nn.ParameterDict(
            {m: nn.Parameter(torch.zeros(1, 1, embed_dim)) for m in self.modalities}
        )
        for param in self.modality_embedding.values():
            nn.init.trunc_normal_(param, std=0.02)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.pos_encoding = SinusoidalPositionalEncoding(embed_dim, max_len=max_seq_len)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=norm_first,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, norm=nn.LayerNorm(embed_dim) if norm_first else None,
            enable_nested_tensor=False,
        )
        self.head = nn.Linear(embed_dim, num_beams)

    def forward(self, inputs: dict[str, torch.Tensor] | torch.Tensor) -> torch.Tensor:
        """inputs: dict with a key per modality, each (B, seq_len, ...) -> logits (B, num_beams).

        beam (B, seq_len) int64; gps (B, seq_len, gps_dim); image (B, seq_len,
        width_bins, image_feature_dim); radar (B, seq_len, range_bins, angle_fft)
        standardised log-magnitude range-angle maps; lidar (B, seq_len, range_bins,
        angle_bins) standardised polar BEV residual maps. A bare beam-history tensor is accepted for a
        beam-only model. Keys for modalities the model wasn't built with are ignored.
        """
        if not isinstance(inputs, dict):
            inputs = {"beam": inputs}

        tokens = []
        if "beam" in self.modalities:
            x = self.pos_encoding(self.beam_embedding(inputs["beam"]))  # (B, T, D)
            tokens.append(x + self.modality_embedding["beam"])
        if "gps" in self.modalities:
            x = self.pos_encoding(self.gps_encoder(inputs["gps"]))  # (B, T, D)
            tokens.append(x + self.modality_embedding["gps"])
        if "image" in self.modalities:
            x = self.image_encoder(inputs["image"]) + self.strip_embedding  # (B, T, W, D)
            seq_len = x.size(1)
            x = x + self.pos_encoding.pe[:, :seq_len].unsqueeze(2)  # same time encoding for a frame's strips
            tokens.append(x.flatten(1, 2) + self.modality_embedding["image"])  # (B, T*W, D)
        if "radar" in self.modalities:
            x = self.radar_encoder(inputs["radar"]) + self.radar_column_embedding  # (B, T, A, D)
            x = x + self.pos_encoding.pe[:, : x.size(1)].unsqueeze(2)
            tokens.append(x.flatten(1, 2) + self.modality_embedding["radar"])  # (B, T*A, D)
        if "lidar" in self.modalities:
            x = self.lidar_encoder(inputs["lidar"]) + self.lidar_column_embedding  # (B, T, S, D)
            x = x + self.pos_encoding.pe[:, : x.size(1)].unsqueeze(2)
            tokens.append(x.flatten(1, 2) + self.modality_embedding["lidar"])  # (B, T*S, D)

        batch_size = tokens[0].size(0)
        cls = self.cls_token.expand(batch_size, -1, -1)
        encoded = self.encoder(torch.cat([cls, *tokens], dim=1))
        return self.head(encoded[:, 0])
