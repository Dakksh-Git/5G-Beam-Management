import pytest
import torch

from beammgmt.models.lstm import BeamLSTM
from beammgmt.models.multimodal import MultimodalBeamTransformer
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


def _multimodal_inputs(batch_size=3, seq_len=6, num_beams=10, width_bins=4, feature_dim=12):
    return {
        "beam": torch.randint(0, num_beams, (batch_size, seq_len)),
        "gps": torch.randn(batch_size, seq_len, 2),
        "image": torch.randn(batch_size, seq_len, width_bins, feature_dim),
    }


def _small_multimodal(modalities):
    return MultimodalBeamTransformer(
        num_beams=10,
        modalities=modalities,
        embed_dim=8,
        num_heads=2,
        num_layers=1,
        ff_dim=16,
        max_seq_len=6,
        image_feature_dim=12,
        image_width_bins=4,
    )


@pytest.mark.parametrize(
    "modalities", [("beam",), ("gps",), ("image",), ("beam", "image"), ("beam", "gps", "image")]
)
def test_multimodal_output_shape_for_every_modality_subset(modalities):
    assert _small_multimodal(modalities)(_multimodal_inputs()).shape == (3, 10)


def test_multimodal_ignores_modalities_it_was_not_built_with():
    model = _small_multimodal(("gps",)).eval()
    inputs = _multimodal_inputs()
    changed = {**inputs, "beam": (inputs["beam"] + 1) % 10, "image": inputs["image"] + 5.0}
    torch.testing.assert_close(model(inputs), model(changed))


def test_multimodal_beam_only_accepts_bare_tensor():
    assert _small_multimodal(("beam",))(torch.randint(0, 10, (4, 6))).shape == (4, 10)


def test_multimodal_rejects_unknown_modality():
    with pytest.raises(ValueError):
        MultimodalBeamTransformer(num_beams=10, modalities=("beam", "sonar"))
