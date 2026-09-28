"""Evaluation metrics standard in the beam-prediction literature.

References:
- Top-k accuracy: used across nearly all beam-prediction papers (DeepMIMO baselines,
  DeepSense6G challenge).
- Distance-Based Accuracy (DBA): introduced by the ITU AI/ML in 5G Challenge 2022
  "Multi-Modal Beam Prediction" task (arXiv:2209.07519). The implementation below
  follows the commonly-cited linear-decay definition (full credit for an exact match,
  credit decaying linearly with beam-index distance, zero credit beyond max_distance).
  Verify the exact formula against the challenge paper before citing DBA numbers in
  the final report — different follow-up papers use slightly different variants.
"""

import torch


def topk_accuracy(logits: torch.Tensor, targets: torch.Tensor, ks=(1, 3, 5)) -> dict[int, float]:
    """logits: (B, num_beams). targets: (B,) ground-truth beam indices."""
    max_k = max(ks)
    _, pred = logits.topk(max_k, dim=1, largest=True, sorted=True)
    correct = pred.eq(targets.view(-1, 1).expand_as(pred))

    results = {}
    for k in ks:
        results[k] = correct[:, :k].any(dim=1).float().mean().item()
    return results


def distance_based_accuracy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    max_distance: int | None = None,
) -> float:
    """DBA score using the top-1 prediction and linear credit decay by beam-index distance.

    max_distance defaults to num_beams // 2 (the furthest a beam index can be from
    another on a linear codebook axis).
    """
    num_beams = logits.shape[1]
    if max_distance is None:
        max_distance = num_beams // 2

    pred = logits.argmax(dim=1)
    distance = (pred - targets).abs().float()
    credit = 1.0 - torch.clamp(distance, max=max_distance) / max_distance
    return credit.mean().item()
