"""3GPP BM-Case1 (spatial-domain beam prediction) on measured power vectors.

TR 38.843 (Rel-18 AI/ML for the NR air interface) defines BM-Case1 as: measure a
small beam set "Set B", predict the best beam of the full set "Set A". One of the
studied configurations is Set B a subset of Set A, which is what Scenario 9 allows
(every sample has all 64 beams measured, so any Set B can be simulated exactly and
the Set A ground truth is free). The KPIs are the same as for BM-Case2: top-K
accuracy, average L1-RSRP difference of the top-1 beam (dB), top-1 within 1 dB; plus
the beam-measurement overhead (|Set B| + extra beams swept).

Inputs are relative dB profiles: each snapshot's Set B powers in dB minus that
snapshot's strongest Set B power (clipped), plus the strongest Set B level itself.
Only the shape of the profile tells where the peak is; the level says how far the
profile is above the noise floor.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

REL_DB_FLOOR = -30.0


def uniform_set_b(num_beams: int, size: int) -> np.ndarray:
    """`size` evenly spaced beam indices, centred in their bins (64, 8 -> 4, 12, ..., 60)."""
    if num_beams % size:
        raise ValueError(f"Set B size {size} must divide {num_beams}")
    step = num_beams // size
    return np.arange(size) * step + step // 2


def set_b_features(powers: np.ndarray, set_b: np.ndarray) -> np.ndarray:
    """(..., num_beams) linear powers -> (..., |B| + 1) float32 features of the Set B part."""
    p = np.maximum(powers[..., set_b], 1e-12)
    db = 10.0 * np.log10(p)
    peak = db.max(axis=-1, keepdims=True)
    rel = np.clip(db - peak, REL_DB_FLOOR, 0.0) / -REL_DB_FLOOR  # in [-1, 0]
    return np.concatenate([rel, peak], axis=-1).astype(np.float32)


def best_in_set_b_logits(powers: torch.Tensor, set_b: np.ndarray) -> torch.Tensor:
    """Non-AI baseline: serve the strongest measured Set B beam.

    Scores rank the other beams by distance to it, so top-K means "that beam and its
    nearest neighbours" (a local refinement sweep).
    """
    sb = torch.as_tensor(set_b, device=powers.device)
    best = sb[powers[:, sb].argmax(dim=1)]
    beams = torch.arange(powers.shape[1], device=powers.device)
    return -(beams[None, :] - best[:, None]).abs().float()


def parabolic_set_b_logits(powers: torch.Tensor, set_b: np.ndarray) -> torch.Tensor:
    """Non-AI baseline: fit a parabola in dB through the strongest Set B beam and its two
    Set B neighbours and take the vertex (standard sub-grid peak interpolation).

    Falls back to the strongest Set B beam at the edges of Set B or when the three
    points are not concave. Scores rank beams by distance to the interpolated peak.
    """
    sb = torch.as_tensor(set_b, device=powers.device)
    db = 10.0 * torch.log10(powers[:, sb].clamp_min(1e-12))
    i = db.argmax(dim=1)
    n_b = len(set_b)
    step = float(set_b[1] - set_b[0]) if n_b > 1 else 0.0
    left = (i - 1).clamp(0, n_b - 1)
    right = (i + 1).clamp(0, n_b - 1)
    y0 = db.gather(1, i[:, None]).squeeze(1)
    ym = db.gather(1, left[:, None]).squeeze(1)
    yp = db.gather(1, right[:, None]).squeeze(1)
    denom = ym - 2 * y0 + yp
    interior = (i > 0) & (i < n_b - 1) & (denom < 0)
    delta = torch.where(interior, 0.5 * (ym - yp) / torch.where(interior, denom, torch.ones_like(denom)), 0.0)
    peak = sb[i].float() + delta.clamp(-1, 1) * step
    peak = peak.clamp(0, powers.shape[1] - 1)
    beams = torch.arange(powers.shape[1], device=powers.device).float()
    return -(beams[None, :] - peak[:, None]).abs()


def served_loss_with_set_b(
    logits: torch.Tensor, powers: torch.Tensor, set_b: np.ndarray, extra: int
) -> torch.Tensor:
    """Per-sample dB loss when Set B plus the `extra` best-scored beams outside Set B are
    measured and the strongest measured beam is served. (B,), >= 0.

    Beams already in Set B are excluded from the extra sweep (measuring them again
    gives nothing), so the overhead is exactly |Set B| + extra beams.
    """
    measured = torch.zeros_like(powers, dtype=torch.bool)
    measured[:, torch.as_tensor(set_b, device=powers.device)] = True
    if extra > 0:
        scores = logits.masked_fill(measured, float("-inf"))
        measured.scatter_(1, scores.topk(extra, dim=1).indices, True)
    served = powers.masked_fill(~measured, 0.0).max(dim=1).values
    return 10.0 * torch.log10(powers.max(dim=1).values / served)


class SpatialMLP(nn.Module):
    """MLP over one or more snapshots of Set B features -> logits over all Set A beams.

    The MLP is the model family most 3GPP companies evaluated for BM-Case1 in the
    Rel-18 study (TR 38.843 section 6.3); hidden sizes follow that common choice.
    """

    def __init__(self, in_dim: int, num_beams: int, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_beams),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.flatten(1))
