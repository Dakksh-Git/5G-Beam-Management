import torch
from torch import nn

from beammgmt.models.layers import SinusoidalPositionalEncoding


class BeamTransformer(nn.Module):
    """Transformer-encoder beam predictor: history of past beam indices -> next beam index.

    Design follows the common pattern in the literature (Tian et al. 2023, arXiv:2309.11811;
    Ma et al. 2025, arXiv:2509.11725): beam indices treated as discrete tokens with a
    learnable embedding, sinusoidal positional encoding over the time axis, standard
    multi-head self-attention encoder stack, then a pooled classification head.

    A learned [CLS]-style query token is used for pooling instead of mean/last-token
    pooling, since it lets the model learn what to attend to for prediction rather than
    hard-coding "the last position matters most."
    """

    def __init__(
        self,
        num_beams: int,
        embed_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 3,
        ff_dim: int = 256,
        dropout: float = 0.1,
        max_seq_len: int = 64,
    ):
        super().__init__()
        self.embedding = nn.Embedding(num_beams, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        self.pos_encoding = SinusoidalPositionalEncoding(embed_dim, max_len=max_seq_len + 1)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Linear(embed_dim, num_beams)

    def forward(self, beam_history: torch.Tensor) -> torch.Tensor:
        """beam_history: (B, seq_len) int64 beam indices -> logits (B, num_beams)."""
        batch_size = beam_history.size(0)
        x = self.embedding(beam_history)  # (B, seq_len, embed_dim)

        cls = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls, x], dim=1)  # (B, seq_len+1, embed_dim)
        x = self.pos_encoding(x)

        encoded = self.encoder(x)
        cls_out = encoded[:, 0]  # pooled representation
        return self.head(cls_out)
