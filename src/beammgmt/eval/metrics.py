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


def linear_extrapolation_logits(history: torch.Tensor, num_beams: int, horizon: int, fit_steps: int) -> torch.Tensor:
    """Logits of a constant-velocity baseline: (B, seq_len) -> (B, num_beams).

    Fits a least-squares line through the last `fit_steps` observed beam indices,
    extends it `horizon` steps past the last one, and ranks beams by distance from
    that (real-valued, clamped to the codebook) point. `fit_steps=1` is persistence.

    Persistence is the right floor when the beam rarely changes (DeepMIMO), but on
    DeepSense6G the vehicle crosses ~1.4 beams per step, so persistence collapses at
    5 steps ahead (1.9% top-1) and no longer says whether a model has learned more
    than "the beam keeps sweeping at the speed it has been sweeping". This baseline
    does; it uses nothing but the beam history.
    """
    recent = history[:, -fit_steps:].float()  # (B, k)
    if fit_steps == 1:
        point = recent[:, -1]
    else:
        t = torch.arange(fit_steps, device=history.device, dtype=torch.float32)
        t = t - t.mean()
        slope = (recent * t).sum(dim=1) / (t * t).sum()
        point = recent.mean(dim=1) + slope * (t[-1] + horizon)
    point = point.clamp(0, num_beams - 1)
    beams = torch.arange(num_beams, device=history.device, dtype=torch.float32)
    return -((beams.view(1, -1) - point.view(-1, 1)).abs() + beams.view(1, -1) * 1e-4)


def rsrp_difference_db(logits: torch.Tensor, powers: torch.Tensor) -> torch.Tensor:
    """Per-sample loss in dB of the top-1 predicted beam vs the best beam: (B,), >= 0.

    The 3GPP TR 38.843 KPI "average L1-RSRP difference of the Top-1 predicted beam"
    (the genie-aided best beam's L1-RSRP minus the predicted beam's), computed from the
    measured per-beam received powers (linear scale) at the target instant. These
    are measured values, so they include the receiver noise floor, as a UE's L1-RSRP
    report would.
    """
    predicted = powers.gather(1, logits.argmax(dim=1, keepdim=True)).squeeze(1)
    return 10.0 * torch.log10(powers.max(dim=1).values / predicted)


def within_db_rate(logits: torch.Tensor, powers: torch.Tensor, margin_db: float = 1.0) -> float:
    """3GPP "Top-1 beam prediction accuracy with 1 dB margin": the share of samples whose
    top-1 predicted beam's L1-RSRP is within `margin_db` of the best beam's.

    Read it next to the codebook's own spread: on DeepSense6G Scenario 9 (16-element
    array, 64 over-sampled beams) the median sample has 4 beams within 1 dB of the
    best, so this metric is far more forgiving there than with a non-oversampled
    codebook.
    """
    return (rsrp_difference_db(logits, powers) <= margin_db).float().mean().item()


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
