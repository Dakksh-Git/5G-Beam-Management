"""Beam-prediction metrics for the v2 evaluation harness (pure numpy).

Array contract (every function checks shapes; nothing is broadcast silently):

* ``powers``   (N, B) float, linear received power per beam at the target instant.
  NaN, zero or negative entries mean "not measured" (see *Power sanitising*).
* ``scores``   (N, B) float, higher = more likely best beam; ``ranking`` (N, K) int, beam ids,
  best first. ``rank_from_scores`` turns the first into the second (ties: lowest beam id first).
* ``pred``     (N,) int, the chosen (top-1) beam per frame.
* ``mask``     (N,) bool, e.g. the link-present mask from ``link_mask``.
* pass ids     (N,) int, handled in ``stats.py``.

Power sanitising (the v1 ``inf`` bug). v1 stored NaN power as 0 W, so an all-frame dB loss
was ``inf`` on S31-S34 (a zero-power chosen beam gives ``log10(best/0)``). The v2 rule, which
reproduces v1's ``scripts/compare_models.frame_db_loss`` exactly: every non-positive or NaN
entry is floored at that frame's minimum *measured* (positive, finite) power, i.e. an
unmeasured beam is assumed no better than the weakest measured one. A frame with no measured
beam at all has NaN loss, and the NaN-safe means skip it; it can never produce ``inf``.

dB loss of a chosen beam ``b`` in frame ``n``::

    loss_n = 10 * log10( max_j p_nj / p_nb )  >= 0
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = [
    "sanitize_powers", "valid_frames", "noise_floor", "link_mask", "rank_from_scores", "true_best",
    "frame_db_loss", "served_loss_db", "overhead_curve", "top1_accuracy", "topk_hit",
    "margin_accuracy", "avg_l1_rsrp_diff", "tolerance_accuracy", "dba", "power_ratio", "nan_mean",
]


def _check_powers(powers: npt.NDArray[Any]) -> npt.NDArray[Any]:
    p = np.asarray(powers, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError(f"powers must be (N, B), got shape {p.shape}")
    return p


def _check_vec(x: npt.NDArray[Any], n: int, name: str) -> npt.NDArray[Any]:
    x = np.asarray(x)
    if x.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},), got {x.shape}")
    return x


def _best_power(p_clean: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Per-frame max of already-sanitised powers (NaN for all-NaN frames), no warnings."""
    return np.asarray(np.max(np.where(np.isnan(p_clean), -np.inf, p_clean), axis=1))


def _db_ratio(num: npt.NDArray[Any], den: npt.NDArray[Any]) -> npt.NDArray[Any]:
    with np.errstate(invalid="ignore", divide="ignore"):
        out = 10.0 * np.log10(num / den)
    return np.where(np.isfinite(out), out, np.nan)


def valid_frames(powers: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """(N,) bool: the frame has at least one measured (finite, > 0) beam."""
    p = _check_powers(powers)
    return np.asarray(np.any(np.isfinite(p) & (p > 0), axis=1))


def sanitize_powers(powers: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Floor unmeasured beams (NaN, <= 0) at the frame's minimum measured power.

    Frames with no measured beam come back all-NaN. Output is float64 (N, B)."""
    p = _check_powers(powers)
    ok = np.isfinite(p) & (p > 0)
    floor = np.where(ok, p, np.inf).min(axis=1, keepdims=True)
    out = np.where(ok, p, floor)
    out[~ok.any(axis=1)] = np.nan
    return out


def noise_floor(powers: npt.NDArray[Any]) -> float:
    """Scenario noise floor: median over frames of each frame's 10th-percentile measured power.

    Same definition as ``scripts/rescore_checkpoints.noise_floor`` (v1), NaN-safe."""
    p = _check_powers(powers)
    p10 = []
    for row in p:
        m = row[np.isfinite(row) & (row > 0)]
        if m.size:
            p10.append(np.percentile(m, 10))
    return float(np.median(p10))


def link_mask(powers: npt.NDArray[Any], link_db: float = 3.0, floor: float | None = None) -> npt.NDArray[Any]:
    """Link-present frames: strongest beam >= ``link_db`` dB above the scenario noise floor.

    v1 definition: ``(max power > 0) & (10 log10(max(max power, 1e-12) / floor) >= link_db)``.
    NaN power is treated as 0 (as in v1's ``nan_to_num``). Pass ``floor`` to use a floor
    computed on the whole scenario while masking only a subset of frames."""
    p = np.nan_to_num(_check_powers(powers), nan=0.0)
    fl = noise_floor(p) if floor is None else floor
    best = p.max(axis=1)
    snr = 10.0 * np.log10(np.maximum(best, 1e-12) / fl)
    return np.asarray((best > 0) & (snr >= link_db))


def rank_from_scores(scores: npt.NDArray[Any], k: int | None = None) -> npt.NDArray[Any]:
    """(N, B) scores -> (N, k) beam ids, best first. Stable: ties go to the lower beam id.

    NaN scores rank last. ``k=None`` returns the full ranking; ``k > B`` is clipped to B."""
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 2:
        raise ValueError(f"scores must be (N, B), got {s.shape}")
    order = np.argsort(-np.where(np.isnan(s), -np.inf, s), axis=1, kind="stable")
    return order if k is None else order[:, : min(k, s.shape[1])]


def true_best(powers: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """(N,) genie-aided best beam (argmax of sanitised power; lowest index on ties). -1 for invalid frames."""
    p = sanitize_powers(powers)
    best = np.argmax(np.where(np.isnan(p), -np.inf, p), axis=1)
    return np.where(valid_frames(powers), best, -1)


def _check_ranking(ranking: npt.NDArray[Any], n: int, b: int) -> npt.NDArray[Any]:
    r = np.asarray(ranking)
    if r.ndim != 2 or r.shape[0] != n or r.shape[1] == 0:
        raise ValueError(f"ranking must be (N={n}, K>=1), got {r.shape}")
    if r.min() < 0 or r.max() >= b:
        raise ValueError("ranking holds beam ids outside [0, B)")
    return r


def frame_db_loss(powers: npt.NDArray[Any], pred: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Per-frame dB loss of the chosen beam vs the best: ``10 log10(max_j p_j / p_pred)`` (N,).

    Equals v1 ``compare_models.frame_db_loss``; NaN for frames with no measured beam."""
    p = sanitize_powers(powers)
    pred = _check_vec(pred, p.shape[0], "pred").astype(np.int64)
    return _db_ratio(_best_power(p), p[np.arange(len(pred)), pred])


def served_loss_db(powers: npt.NDArray[Any], ranking: npt.NDArray[Any], k: int) -> npt.NDArray[Any]:
    """Per-frame dB loss when the top-``k`` ranked beams are swept and the best of them is served.

    ``k`` larger than the ranking's width is clipped (so a full ranking with ``k >= B`` gives 0 dB).
    The columns are taken as the sweep set; their order does not matter."""
    p = sanitize_powers(powers)
    if k < 1:
        raise ValueError("k must be >= 1")
    r = _check_ranking(ranking, p.shape[0], p.shape[1])[:, :k]
    got = np.take_along_axis(p, r, axis=1)
    return _db_ratio(_best_power(p), _best_power(got))


def nan_mean(x: npt.NDArray[Any], mask: npt.NDArray[Any] | None = None) -> float:
    """Mean over the masked, non-NaN entries (NaN if none)."""
    x = np.asarray(x, dtype=np.float64)
    if mask is not None:
        x = x[_check_vec(mask, len(x), "mask").astype(bool)]
    x = x[~np.isnan(x)]
    return float(x.mean()) if x.size else float("nan")


def topk_hit(powers: npt.NDArray[Any], ranking: npt.NDArray[Any], k: int = 1) -> npt.NDArray[Any]:
    """(N,) bool: the genie best beam is among the predicted top-``k``.

    3GPP TR 38.843 clause 6.3.1 KPI "Top-K/1 beam prediction accuracy" (k=1 is Top-1).
    Invalid frames are False; filter with ``valid_frames`` or a mask."""
    best = true_best(powers)
    r = _check_ranking(ranking, len(best), np.asarray(powers).shape[1])[:, :k]
    return np.asarray((r == best[:, None]).any(axis=1) & (best >= 0))


def top1_accuracy(powers: npt.NDArray[Any], pred: npt.NDArray[Any], mask: npt.NDArray[Any] | None = None) -> float:
    """TR 38.843 clause 6.3.1 "Top-1 beam prediction accuracy": share of frames with pred == genie best."""
    pred = np.asarray(pred)
    hit = topk_hit(powers, pred.reshape(-1, 1), 1)
    ok = valid_frames(powers)
    if mask is not None:
        ok = ok & _check_vec(mask, len(hit), "mask").astype(bool)
    return float(hit[ok].mean()) if ok.any() else float("nan")


def margin_accuracy(loss_db: npt.NDArray[Any], margin_db: float = 1.0, mask: npt.NDArray[Any] | None = None) -> float:
    """TR 38.843 clause 6.3.1 "Top-1 prediction accuracy with 1 dB margin": share of frames whose chosen
    beam's L1-RSRP is within ``margin_db`` of the genie beam's (loss <= margin). NaN frames skipped."""
    loss = np.asarray(loss_db, dtype=np.float64)
    ok = ~np.isnan(loss)
    if mask is not None:
        ok = ok & _check_vec(mask, len(loss), "mask").astype(bool)
    return float((loss[ok] <= margin_db).mean()) if ok.any() else float("nan")


def tolerance_accuracy(loss_db: npt.NDArray[Any], tol_db: float, mask: npt.NDArray[Any] | None = None) -> float:
    """Share of frames within ``tol_db`` of the best beam (0.25 / 0.5 / 1 dB in the charter).

    Same computation as ``margin_accuracy`` with a free tolerance."""
    return margin_accuracy(loss_db, tol_db, mask)


def avg_l1_rsrp_diff(loss_db: npt.NDArray[Any], mask: npt.NDArray[Any] | None = None) -> float:
    """TR 38.843 clause 6.3.1 "average L1-RSRP difference of the Top-1 predicted beam", in dB.

    The mean of ``frame_db_loss`` (genie L1-RSRP minus the chosen beam's). It uses measured, not
    ideal, power, as disclosed in docs/research/standards_and_blindspots.md."""
    return nan_mean(loss_db, mask)


def overhead_curve(powers: npt.NDArray[Any], ranking: npt.NDArray[Any], ks: list[int] | tuple[int, ...] = (1, 2, 4, 8),
                   mask: npt.NDArray[Any] | None = None) -> list[dict[str, Any]]:
    """dB loss vs sweep size K.

    For each K: sweep the predictor's top-K beams, serve the best; ``mean_db_loss`` and
    ``median_db_loss`` are over masked valid frames, ``topk_hit`` is the share whose genie best
    beam is in the top-K, and ``overhead_reduction = 1 - K/B`` (TR 38.843 RS overhead reduction
    1 - N/M with N = K measured beams, M = B of the exhaustive sweep). K is clipped to B."""
    p = _check_powers(powers)
    b = p.shape[1]
    sel = np.ones(len(p), bool) if mask is None else _check_vec(mask, len(p), "mask").astype(bool)
    out = []
    for k in ks:
        kk = min(int(k), b)
        loss = served_loss_db(p, ranking, kk)
        ok = sel & ~np.isnan(loss)
        out.append({"k": kk, "overhead_reduction": 1.0 - kk / b, "mean_db_loss": nan_mean(loss, sel),
                    "median_db_loss": float(np.median(loss[ok])) if ok.any() else float("nan"),
                    "topk_hit": nan_mean(topk_hit(p, ranking, kk).astype(float), sel & valid_frames(p))})
    return out


def dba(ranking: npt.NDArray[Any], target: npt.NDArray[Any], top_k: int = 3, delta: float = 5.0) -> float:
    """Distance-Based Accuracy of the ITU AI/ML-in-5G Challenge 2022 (Charan et al., arXiv:2209.07519)::

        DBA = (1/K) * sum_{k=1..K} Y_k,
        Y_k = 1 - (1/N) * sum_n min_{k' <= k} min(|yhat_{n,k'} - y_n| / delta, 1)

    with K = 3, delta = 5 in the challenge. Identical to ``beammgmt.eval.metrics.distance_based_accuracy``."""
    r = np.asarray(ranking)
    t = _check_vec(target, len(r), "target")
    if r.ndim != 2 or r.shape[1] < top_k:
        raise ValueError(f"ranking must be (N, >= {top_k})")
    pen = np.minimum(np.abs(r[:, :top_k] - t[:, None]).astype(np.float64) / delta, 1.0)
    return float((1.0 - np.minimum.accumulate(pen, axis=1).mean(axis=0)).mean())


def power_ratio(powers: npt.NDArray[Any], pred: npt.NDArray[Any], mask: npt.NDArray[Any] | None = None) -> float:
    """Mean of ``p_pred / p_best`` over masked valid frames (1.0 = always the best beam's power)."""
    p = sanitize_powers(powers)
    pred = _check_vec(pred, len(p), "pred").astype(np.int64)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = p[np.arange(len(p)), pred] / _best_power(p)
    return nan_mean(ratio, mask)
