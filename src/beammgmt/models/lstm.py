import torch
from torch import nn

from beammgmt.models.layers import RadarEncoder


class BeamLSTM(nn.Module):
    """Baseline: predicts the next beam index from a history of past beam indices.

    This is the standard non-transformer baseline in the beam-prediction literature
    (e.g. arXiv:9417509, sub-6GHz LSTM beam tracking) — every transformer paper in this
    space reports an LSTM comparison, so this model exists to be beaten, not shipped.
    """

    def __init__(
        self,
        num_beams: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embedding = nn.Embedding(num_beams, embed_dim)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_dim, num_beams)

    def forward(self, beam_history):
        """beam_history: (B, seq_len) int64 beam indices -> logits (B, num_beams)."""
        x = self.embedding(beam_history)
        _, (h_n, _) = self.lstm(x)
        last_hidden = h_n[-1]  # (B, hidden_dim), final layer's hidden state
        return self.head(last_hidden)


class MultimodalBeamLSTM(nn.Module):
    """Recurrent counterpart of MultimodalBeamTransformer: same inputs, LSTM over time.

    Exists so the transformer is compared against a recurrent model on the sensing
    inputs, not only on beam history. Each history step becomes one vector -- the
    concatenation of an embedding per modality -- and a stacked LSTM runs over the
    steps. A camera frame's strips are each projected down, concatenated left to
    right (so horizontal position is kept) and mixed by a linear layer.
    """

    def __init__(
        self,
        num_beams: int,
        modalities: tuple[str, ...] = ("beam", "gps", "image"),
        embed_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        gps_dim: int = 2,
        image_feature_dim: int = 512,
        image_width_bins: int = 16,
        strip_dim: int = 16,
        radar_range_bins: int = 128,
        radar_angle_fft: int = 64,
        radar_angle_bins: int = 16,
        lidar_range_bins: int = 64,
        lidar_angle_bins_in: int = 128,
        lidar_angle_tokens: int = 32,
        token_norm: bool = False,
    ):
        """`token_norm` (v2): LayerNorm closing every per-step modality encoder (the camera path
        otherwise sits on a loss plateau for 7-20 epochs, docs/AUDIT_20261106.md).
        """
        super().__init__()
        self.modalities = tuple(modalities)
        norm = (lambda: [nn.LayerNorm(embed_dim)]) if token_norm else (lambda: [])
        if "beam" in self.modalities:
            self.beam_embedding = nn.Embedding(num_beams, embed_dim)
        if "gps" in self.modalities:
            self.gps_encoder = nn.Sequential(nn.Linear(gps_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim), *norm())
        if "image" in self.modalities:
            self.strip_encoder = nn.Sequential(
                nn.LayerNorm(image_feature_dim), nn.Dropout(dropout), nn.Linear(image_feature_dim, strip_dim)
            )
            self.frame_encoder = nn.Sequential(nn.GELU(), nn.Linear(image_width_bins * strip_dim, embed_dim), *norm())
        if "radar" in self.modalities:
            # same conv encoder as the transformer's, its angle columns concatenated like the camera strips
            self.radar_encoder = RadarEncoder(strip_dim, radar_range_bins, radar_angle_fft, radar_angle_bins)
            self.radar_frame_encoder = nn.Sequential(nn.GELU(), nn.Linear(radar_angle_bins * strip_dim, embed_dim), *norm())
        if "lidar" in self.modalities:
            self.lidar_encoder = RadarEncoder(strip_dim, lidar_range_bins, lidar_angle_bins_in, lidar_angle_tokens)
            self.lidar_frame_encoder = nn.Sequential(nn.GELU(), nn.Linear(lidar_angle_tokens * strip_dim, embed_dim), *norm())

        self.lstm = nn.LSTM(
            input_size=embed_dim * len(self.modalities),
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_dim, num_beams)

    def forward(self, inputs):
        """inputs: dict of per-modality (B, seq_len, ...) tensors, or a bare beam history."""
        if not isinstance(inputs, dict):
            inputs = {"beam": inputs}

        parts = []
        if "beam" in self.modalities:
            parts.append(self.beam_embedding(inputs["beam"]))
        if "gps" in self.modalities:
            parts.append(self.gps_encoder(inputs["gps"]))
        if "image" in self.modalities:
            strips = self.strip_encoder(inputs["image"])  # (B, T, W, strip_dim)
            parts.append(self.frame_encoder(strips.flatten(2)))
        if "radar" in self.modalities:
            parts.append(self.radar_frame_encoder(self.radar_encoder(inputs["radar"]).flatten(2)))
        if "lidar" in self.modalities:
            parts.append(self.lidar_frame_encoder(self.lidar_encoder(inputs["lidar"]).flatten(2)))

        _, (h_n, _) = self.lstm(torch.cat(parts, dim=-1))
        return self.head(h_n[-1])
