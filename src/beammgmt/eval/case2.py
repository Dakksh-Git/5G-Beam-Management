"""BM-Case2 baselines and closed-loop measurement accounting.

Closed loop (one step, steady state): at every instant the system measures Set B (K beams,
needed anyway as the next prediction's input) plus the top-M beams of the prediction made
h steps earlier that are not already in Set B, and serves the strongest measured beam.
Beams measured per step = K + M exactly; a full sweep is 64. Measurements are exact (the
TR 38.843 evaluation assumption). Scoring powers use the S31 rule of
scripts/rescore_checkpoints.py: an unmeasured beam (power 0) counts as the frame's weakest
measured beam, so losses stay finite.

Baselines on the same Set B inputs:
* `setb_hold`   the strongest Set B beam of the LAST history step, held for h steps;
                ranked by distance, so its top-M are that beam's nearest neighbours;
* `setb_now`    the strongest Set B beam measured AT the target instant, ranked the same
                way: with M > 0 this is two-stage hierarchical search (Set B sweep, then a
                refinement sweep around its peak), so it costs a second measurement round
                in the same step; M = 0 is serving the best of a fresh Set B sweep;
* `refine_window` the classic local refinement: every beam within +/- r of a centre beam
                (r = half the Set B spacing by default), with the exact per-frame count;
* oracle persistence of the true best beam: needs a 64-beam sweep every step.
"""

from __future__ import annotations

import numpy as np
import torch

from beammgmt.eval.spatial import best_in_set_b_logits

CLOSED_LOOP_M = (0, 1, 2, 4)


def floor_unmeasured(powers: np.ndarray) -> np.ndarray:
    """Scoring copy: a power-0 beam counts as the frame's weakest measured beam (all-zero rows -> flat 1)."""
    measured_min = np.where(powers > 0, powers, np.inf).min(axis=-1, keepdims=True)
    measured_min = np.where(np.isfinite(measured_min), measured_min, 1.0)
    return np.where(powers > 0, powers, measured_min).astype(np.float32)


def setb_argmax_logits(powers: torch.Tensor, set_b: np.ndarray) -> torch.Tensor:
    """Strongest measured Set B beam of `powers` (B, N), others ranked by distance to it (ties: lower index)."""
    logits = best_in_set_b_logits(powers, set_b)
    beams = torch.arange(powers.shape[1], device=powers.device)
    return logits - beams.view(1, -1).float() * 1e-4


def closed_loop(logits: torch.Tensor | None, powers: torch.Tensor, set_b: np.ndarray, m: int,
                select: torch.Tensor | None = None):
    """Measure Set B plus the top-`m` scored beams outside Set B; serve the strongest measured.

    Returns (loss_db (B,), measured (B,) beam counts, served beam (B,)). `powers` are scoring
    powers (no zeros). With m = 0, `logits` may be None. `select` (default `powers`) is what the
    network compares when it picks the strongest measured beam, e.g. quantised reports; the loss
    is always scored on `powers`.
    """
    n, num_beams = powers.shape
    measured = torch.zeros((n, num_beams), dtype=torch.bool, device=powers.device)
    measured[:, torch.as_tensor(set_b, device=powers.device)] = True
    if m > 0:
        scores = logits.masked_fill(measured, float("-inf"))
        measured.scatter_(1, scores.topk(m, dim=1).indices, True)
    served = _pick(powers, select, measured, None if logits is None else logits.argsort(1).argsort(1).float())
    loss = 10.0 * torch.log10(powers.max(dim=1).values / powers.gather(1, served[:, None]).squeeze(1))
    return loss, measured.sum(dim=1), served


def refine_window(centre: torch.Tensor, powers: torch.Tensor, set_b: np.ndarray, radius: int,
                  select: torch.Tensor | None = None):
    """Measure Set B plus every beam within +/- `radius` of `centre` (B,); serve the strongest.

    Returns (loss_db, measured count, served beam); the count drops at the codebook edges and
    never double-counts a Set B beam."""
    n, num_beams = powers.shape
    beams = torch.arange(num_beams, device=powers.device)
    measured = (beams.view(1, -1) - centre.view(-1, 1)).abs() <= radius
    measured[:, torch.as_tensor(set_b, device=powers.device)] = True
    served = _pick(powers, select, measured, -(beams.view(1, -1) - centre.view(-1, 1)).abs().float())
    loss = 10.0 * torch.log10(powers.max(dim=1).values / powers.gather(1, served[:, None]).squeeze(1))
    return loss, measured.sum(dim=1), served


def _pick(powers, select, measured, preference):
    """Strongest measured beam. With quantised reports (`select`), exact ties go to the beam the
    scheme itself prefers (`preference`, higher = preferred: the model's ranking, or closeness to
    the refinement centre); a relative nudge of at most 1e-4 (0.0004 dB) cannot reorder distinct
    1 dB report levels."""
    if select is None:
        return powers.masked_fill(~measured, float("-inf")).argmax(dim=1)
    if preference is not None:
        lo, hi = preference.min(dim=1, keepdim=True).values, preference.max(dim=1, keepdim=True).values
        select = select * (1.0 + 1e-4 * (preference - lo) / (hi - lo).clamp_min(1e-12))
    return select.masked_fill(~measured, float("-inf")).argmax(dim=1)


def quantise_reports(powers: np.ndarray, step_db: float = 1.0) -> np.ndarray:
    """Reported RSRP as the network sees it: each beam's dB value rounded to `step_db` (absolute
    L1-RSRP has a 1 dB step), back in linear units; zeros (unmeasured) stay zero. The strongest
    beam of a report is always absolute, so serving decisions compare these values under both
    absolute and differential reporting. Assumes the dataset powers are linear."""
    p = powers.astype(np.float64)
    db = np.round(10.0 * np.log10(np.maximum(p, 1e-30)) / step_db) * step_db
    return np.where(p > 0, 10.0 ** (db / 10.0), 0.0).astype(np.float32)


def quantise_inputs(powers: np.ndarray, set_b: np.ndarray, mode: str) -> np.ndarray:
    """Set B powers as reported, for the model input. `abs1`: every beam at 1 dB. `diff2`: the
    strongest Set B beam at 1 dB, the others as 2 dB-step differentials to it, floored at -30 dB
    (differential L1-RSRP). Columns outside Set B are returned unchanged (never read)."""
    if mode == "abs1":
        return quantise_reports(powers, 1.0)
    if mode != "diff2":
        raise ValueError(mode)
    out = powers.astype(np.float64).copy()
    db = 10.0 * np.log10(np.maximum(out[:, set_b], 1e-30))
    top = db.max(axis=1, keepdims=True)
    q = np.round(top) + np.clip(np.round((db - top) / 2.0) * 2.0, -30.0, 0.0)
    out[:, set_b] = np.where(powers[:, set_b] > 0, 10.0 ** (q / 10.0), 0.0)
    return out.astype(np.float32)


def closed_loop_summary(logits, powers, set_b, strata: dict[str, torch.Tensor], ms=CLOSED_LOOP_M, select=None) -> dict:
    """{f"cl_m{m}": {stratum: {...}}}: mean dB loss, within-1 dB, mean beams/step and its share of N.

    `strata` maps a name ("all", "link") to a (B,) bool mask of the frames it scores."""
    out = {}
    for m in ms:
        if m > 0 and logits is None:
            continue
        loss, count, _ = closed_loop(logits, powers, set_b, m, select)
        out[f"cl_m{m}"] = _strata(loss, count, powers.shape[1], strata)
    return out


def refine_summary(centre, powers, set_b, radius, strata: dict[str, torch.Tensor], select=None) -> dict:
    loss, count, _ = refine_window(centre, powers, set_b, radius, select)
    return _strata(loss, count, powers.shape[1], strata)


def _strata(loss: torch.Tensor, count: torch.Tensor, num_beams: int, strata: dict[str, torch.Tensor]) -> dict:
    out = {}
    for name, mask in strata.items():
        if not bool(mask.any()):
            out[name] = {"n": 0}
            continue
        lo, c = loss[mask], count[mask].float()
        out[name] = {"n": int(mask.sum()), "loss_db": lo.mean().item(), "within_1db": (lo <= 1.0).float().mean().item(),
                     "beams_per_step": c.mean().item(), "overhead": c.mean().item() / num_beams}
    return out
