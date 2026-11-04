import pytest
import torch

from beammgmt.eval.overhead import adaptive_sweep_size, overhead_curve, served_loss_db


def test_served_loss_takes_the_best_measured_beam():
    powers = torch.tensor([[1.0, 0.5, 0.25, 0.1]])
    logits = torch.tensor([[0.0, 3.0, 2.0, 1.0]])  # ranks beams 1, 2, 3, 0
    assert served_loss_db(logits, powers, 1).item() == pytest.approx(3.0103, abs=1e-3)
    assert served_loss_db(logits, powers, 3).item() == pytest.approx(3.0103, abs=1e-3)  # still not beam 0
    assert served_loss_db(logits, powers, 4).item() == pytest.approx(0.0)  # full sweep finds the best


def test_served_loss_accepts_per_sample_k():
    powers = torch.tensor([[1.0, 0.5], [1.0, 0.5]])
    logits = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    loss = served_loss_db(logits, powers, torch.tensor([1, 2]))
    assert loss.tolist() == pytest.approx([3.0103, 0.0], abs=1e-3)


def test_adaptive_sweep_size_grows_with_uncertainty():
    confident = torch.tensor([[10.0, 0.0, 0.0, 0.0]])
    unsure = torch.zeros(1, 4)  # uniform: 0.25 each
    assert adaptive_sweep_size(confident, 0.9).item() == 1
    assert adaptive_sweep_size(unsure, 0.9).item() == 4
    assert adaptive_sweep_size(unsure, 0.5).item() == 2


def test_overhead_curve_full_sweep_is_lossless():
    torch.manual_seed(0)
    logits, powers = torch.randn(50, 8), torch.rand(50, 8) + 0.01
    curve = overhead_curve(logits, powers, ks=(1, 8), coverages=(0.999999,))
    assert curve["fixed"][-1]["loss_db"] == pytest.approx(0.0)
    assert curve["fixed"][0]["loss_db"] >= curve["fixed"][-1]["loss_db"]
    assert curve["adaptive"][0]["mean_k"] == pytest.approx(8.0)
