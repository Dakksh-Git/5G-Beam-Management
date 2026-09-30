"""Evaluation metrics standard in the beam-prediction literature.

References:
- Top-k accuracy: used across nearly all beam-prediction papers (DeepMIMO baselines,
  DeepSense6G challenge).
- Distance-Based Accuracy (DBA): introduced by the ITU AI/ML in 5G Challenge 2022
  "Multi-Modal Beam Prediction" task (arXiv:2209.07519). Implemented as that paper
  defines it (checked against the paper text 2026-09-30):

      DBA = 1/K * sum_{k=1..K} Y_k
      Y_k = 1 - 1/N * sum_n min_{1<=k'<=k} min(|yhat_{n,k'} - y_n| / Delta, 1)

  with K = 3 and Delta = 5: the score averages over the top-1, top-2 and top-3
  prediction sets, and a prediction earns no credit once it is 5 or more beams off.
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
    top_k: int = 3,
    delta: float = 5.0,
) -> float:
    """ITU-challenge DBA score (arXiv:2209.07519); defaults are the challenge's K=3, Delta=5."""
    _, pred = logits.topk(top_k, dim=1, largest=True, sorted=True)  # (B, top_k)
    penalty = torch.clamp((pred - targets.view(-1, 1)).abs().float() / delta, max=1.0)
    best_so_far = penalty.cummin(dim=1).values  # column k-1: best of the top-k predictions
    y_k = 1.0 - best_so_far.mean(dim=0)  # (top_k,)
    return y_k.mean().item()


def persistence_logits(history: torch.Tensor, num_beams: int) -> torch.Tensor:
    """Logits of the "beam stays where it was" baseline: (B, seq_len) -> (B, num_beams).

    Ranks beams by distance from the last observed one, so top-1 is the last beam and
    top-3 adds its neighbours. Any learned predictor has to beat this to have learned
    anything beyond "repeat the last beam".
    """
    beams = torch.arange(num_beams, device=history.device)
    distance = (beams.view(1, -1) - history[:, -1:]).abs().float()
    # tiny bias breaks the tie between the two equidistant neighbours deterministically
    return -(distance + beams.view(1, -1) * 1e-4)


def power_ratio(logits: torch.Tensor, powers: torch.Tensor) -> float:
    """Mean received power of the top-1 predicted beam as a fraction of the best beam's.

    logits: (B, num_beams). powers: (B, num_beams) measured received power per beam at
    the target instant. 1.0 means every prediction is as good as the true best beam.
    Unlike top-1 accuracy this does not punish picking a neighbouring beam whose
    measured power is nearly identical -- which is most of what a top-1 "miss" is on
    real measurements -- so it is the closer proxy for link quality.
    """
    predicted = powers.gather(1, logits.argmax(dim=1, keepdim=True)).squeeze(1)
    return (predicted / powers.max(dim=1).values).mean().item()
