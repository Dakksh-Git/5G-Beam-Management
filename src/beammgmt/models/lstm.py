from torch import nn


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
