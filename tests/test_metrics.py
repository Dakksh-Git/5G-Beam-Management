import torch

from beammgmt.eval.metrics import distance_based_accuracy, topk_accuracy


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
    logits[0, 0] = 10.0  # predicts beam 0
    target_near = torch.tensor([1])
    target_far = torch.tensor([8])  # max distance for 16 beams

    dba_near = distance_based_accuracy(logits, target_near)
    dba_far = distance_based_accuracy(logits, target_far)

    assert dba_near > dba_far
    assert dba_far == 0.0
