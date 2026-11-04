import numpy as np
import torch

from beammgmt.eval.spatial import (
    SpatialMLP,
    best_in_set_b_logits,
    parabolic_set_b_logits,
    served_loss_with_set_b,
    set_b_features,
    uniform_set_b,
)


def _parabola_powers(peak: float, num_beams: int = 64, curvature: float = 0.05) -> torch.Tensor:
    """Linear powers whose dB profile is an exact parabola with its vertex at `peak`."""
    beams = torch.arange(num_beams).float()
    db = -curvature * (beams - peak) ** 2
    return (10 ** (db / 10)).unsqueeze(0)


def test_uniform_set_b_is_centred_and_even():
    assert uniform_set_b(64, 8).tolist() == [4, 12, 20, 28, 36, 44, 52, 60]
    assert uniform_set_b(64, 16).tolist()[:3] == [2, 6, 10]


def test_set_b_features_shape_and_range():
    powers = np.random.default_rng(0).uniform(0.01, 1.0, size=(5, 3, 64))
    feats = set_b_features(powers, uniform_set_b(64, 8))
    assert feats.shape == (5, 3, 9)
    rel = feats[..., :-1]
    assert rel.max() == 0.0 and rel.min() >= -1.0
    assert np.allclose(rel.max(axis=-1), 0.0)  # the strongest Set B beam is the reference


def test_best_in_set_b_picks_strongest_measured_beam():
    powers = _parabola_powers(30.0)
    set_b = uniform_set_b(64, 8)
    assert best_in_set_b_logits(powers, set_b).argmax(1).item() == 28  # nearest Set B beam to 30


def test_parabolic_recovers_off_grid_peak():
    set_b = uniform_set_b(64, 8)
    for peak in (17.0, 30.0, 41.0):
        assert parabolic_set_b_logits(_parabola_powers(peak), set_b).argmax(1).item() == int(peak)


def test_parabolic_falls_back_at_set_b_edge():
    set_b = uniform_set_b(64, 8)
    assert parabolic_set_b_logits(_parabola_powers(0.0), set_b).argmax(1).item() == 4


def test_served_loss_with_set_b_bounds():
    powers = _parabola_powers(30.0)
    set_b = uniform_set_b(64, 8)
    logits = parabolic_set_b_logits(powers, set_b)
    only_b = served_loss_with_set_b(logits, powers, set_b, 0)
    expected = 10 * torch.log10(powers.max() / powers[0, set_b].max())
    assert torch.allclose(only_b, expected.unsqueeze(0))
    assert served_loss_with_set_b(logits, powers, set_b, 1).item() == 0.0  # vertex measured exactly
    assert served_loss_with_set_b(torch.zeros_like(powers), powers, set_b, 64 - 8).item() == 0.0


def test_spatial_mlp_output_shape():
    model = SpatialMLP(in_dim=4 * 9, num_beams=64)
    assert model(torch.randn(7, 4, 9)).shape == (7, 64)
