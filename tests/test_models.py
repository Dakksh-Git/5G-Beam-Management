import torch

from beammgmt.models.lstm import BeamLSTM
from beammgmt.models.transformer import BeamTransformer


def test_lstm_output_shape():
    model = BeamLSTM(num_beams=32, embed_dim=16, hidden_dim=32, num_layers=2)
    history = torch.randint(0, 32, (5, 8))
    logits = model(history)
    assert logits.shape == (5, 32)


def test_transformer_output_shape():
    model = BeamTransformer(num_beams=32, embed_dim=16, num_heads=2, num_layers=2, ff_dim=64, max_seq_len=8)
    history = torch.randint(0, 32, (5, 8))
    logits = model(history)
    assert logits.shape == (5, 32)


def test_transformer_handles_variable_batch_size():
    model = BeamTransformer(num_beams=10, embed_dim=8, num_heads=2, num_layers=1, ff_dim=16, max_seq_len=6)
    for batch_size in (1, 3, 7):
        history = torch.randint(0, 10, (batch_size, 6))
        logits = model(history)
        assert logits.shape == (batch_size, 10)
