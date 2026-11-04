"""Beam-sweep overhead vs link-quality trade-off (3GPP TR 38.843 framing).

A predictor does not have to be right on its first guess to be useful: the base
station can measure only the K beams the model ranks highest (instead of sweeping the
whole N-beam codebook) and serve whichever of those K measures best. The cost is the
measurement overhead K/N; the loss is how far the served beam's L1-RSRP falls short of
the best beam's. 3GPP's BM-Case2 evaluations quote the same trade-off as "RS overhead
reduction" at a given top-1/top-K accuracy or dB loss.

Two policies:
- fixed K: always measure the top K;
- confidence-adaptive: measure the fewest top-ranked beams whose predicted
  probabilities sum to at least p, so confident predictions cost one or two
  measurements and uncertain ones fall back to a wider sweep.

Both assume measurements are exact (the 3GPP BM-Case2 evaluation assumption: no
measurement error, no quantisation).
"""

import torch


def served_loss_db(logits: torch.Tensor, powers: torch.Tensor, k: torch.Tensor | int) -> torch.Tensor:
    """Per-sample dB loss of the best beam among the top-k predicted: (B,).

    `k` is an int (same for every sample) or a (B,) tensor of per-sample sweep sizes.
    """
    num_beams = logits.size(1)
    ranked = logits.argsort(dim=1, descending=True)  # (B, N)
    ranked_powers = powers.gather(1, ranked)
    k = torch.as_tensor(k, device=logits.device).expand(logits.size(0)).clamp(1, num_beams)
    measured = torch.arange(num_beams, device=logits.device).view(1, -1) < k.view(-1, 1)
    served = ranked_powers.masked_fill(~measured, float("-inf")).max(dim=1).values
    return 10.0 * torch.log10(powers.max(dim=1).values / served)


def adaptive_sweep_size(logits: torch.Tensor, coverage: float) -> torch.Tensor:
    """Per-sample number of top-ranked beams whose softmax probabilities reach `coverage`: (B,)."""
    probs = logits.softmax(dim=1).sort(dim=1, descending=True).values
    reached = probs.cumsum(dim=1) >= coverage - 1e-6
    return reached.float().argmax(dim=1) + 1  # first index where the running sum reaches coverage


def overhead_curve(logits: torch.Tensor, powers: torch.Tensor, ks=(1, 2, 3, 4, 5, 6, 8, 10, 12, 16),
                   coverages=(0.5, 0.7, 0.8, 0.9, 0.95, 0.99), margin_db: float = 1.0) -> dict:
    """Summary of both policies: mean beams measured, mean served dB loss, share within margin."""
    num_beams = logits.size(1)
    fixed = []
    for k in ks:
        loss = served_loss_db(logits, powers, k)
        fixed.append({"k": k, "overhead": k / num_beams, "loss_db": loss.mean().item(),
                      "within_margin": (loss <= margin_db).float().mean().item()})
    adaptive = []
    for p in coverages:
        k = adaptive_sweep_size(logits, p)
        loss = served_loss_db(logits, powers, k)
        adaptive.append({"coverage": p, "mean_k": k.float().mean().item(), "overhead": k.float().mean().item() / num_beams,
                         "loss_db": loss.mean().item(), "within_margin": (loss <= margin_db).float().mean().item()})
    return {"fixed": fixed, "adaptive": adaptive}
