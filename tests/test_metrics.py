import pytest
import torch

from beammgmt.eval.metrics import (
    distance_based_accuracy,
    linear_extrapolation_logits,
    persistence_logits,
    rsrp_difference_db,
    topk_accuracy,
    within_db_rate,
)


def test_linear_extrapolation_follows_a_steady_sweep():
    history = torch.tensor([[10, 12, 14, 16], [5, 5, 5, 5], [60, 61, 62, 63]])
    logits = linear_extrapolation_logits(history, num_beams=64, horizon=3, fit_steps=4)
    assert logits.argmax(dim=1).tolist() == [22, 5, 63]  # 16 + 3*2; constant; clamped at the edge


def test_linear_extrapolation_with_one_step_is_persistence():
    history = torch.tensor([[3, 4, 7], [0, 9, 1]])
    a = linear_extrapolation_logits(history, num_beams=16, horizon=5, fit_steps=1)
    b = persistence_logits(history, num_beams=16)
    assert torch.equal(a.topk(3, dim=1).indices, b.topk(3, dim=1).indices)


def test_rsrp_difference_and_within_db():
    powers = torch.tensor([[1.0, 0.5, 0.1], [0.2, 1.0, 0.9]])
    logits = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])  # picks beam 1 (-3.01 dB), beam 2 (-0.46 dB)
    diff = rsrp_difference_db(logits, powers)
    assert diff.tolist() == pytest.approx([3.0103, 0.4576], abs=1e-3)
    assert within_db_rate(logits, powers, margin_db=1.0) == pytest.approx(0.5)
    assert rsrp_difference_db(powers, powers).abs().max().item() == 0.0  # picking the best costs nothing


def test_topk_accuracy_perfect():
    logits = torch.eye(4)  # row i has max at index i
    targets = torch.arange(4)
    acc = topk_accuracy(logits, targets, ks=(1, 3))
    assert acc[1] == 1.0
    assert acc[3] == 1.0


def test_topk_accuracy_zero():
    logits = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    targets = torch.tensor([1, 1])  # correct class never top-1
    acc = topk_accuracy(logits, targets, ks=(1,))
    assert acc[1] == 0.0


def test_dba_exact_match_is_one():
    logits = torch.eye(8) * 10
    targets = torch.arange(8)
    assert distance_based_accuracy(logits, targets) == 1.0


def test_dba_decays_with_distance():
    num_beams = 16
    logits = torch.zeros(1, num_beams)
    logits[0, 0] = 10.0  # top-1 is beam 0
    logits[0, 1] = 5.0  # top-2 is beam 1
    logits[0, 2] = 2.0  # top-3 is beam 2

    dba_near = distance_based_accuracy(logits, torch.tensor([3]))
    dba_far = distance_based_accuracy(logits, torch.tensor([9]))

    assert dba_near > dba_far
    assert dba_far == 0.0  # every top-3 prediction is >= Delta=5 beams off


def test_dba_matches_itu_formula_by_hand():
    # predictions ranked [0, 1, 2], truth 3, Delta 5:
    # Y_1 = 1 - 3/5, Y_2 = 1 - 2/5, Y_3 = 1 - 1/5  ->  mean = 0.6
    logits = torch.zeros(1, 16)
    logits[0, 0], logits[0, 1], logits[0, 2] = 10.0, 5.0, 2.0
    assert distance_based_accuracy(logits, torch.tensor([3])) == pytest.approx(0.6)


def test_dba_top1_miss_recovered_by_top2():
    # top-1 is 10 beams off (no credit), top-2 is exact: Y_1 = 0, Y_2 = Y_3 = 1
    logits = torch.zeros(1, 32)
    logits[0, 20], logits[0, 10], logits[0, 25] = 10.0, 5.0, 2.0
    assert distance_based_accuracy(logits, torch.tensor([10])) == pytest.approx(2 / 3)


def test_persistence_logits_rank_last_beam_then_neighbours():
    history = torch.tensor([[3, 4, 7], [0, 0, 0]])
    logits = persistence_logits(history, num_beams=16)
    top3 = logits.topk(3, dim=1).indices
    assert top3[0].tolist() == [7, 6, 8]
    assert top3[1].tolist() == [0, 1, 2]
