"""Baselines a learned model must beat at equal sweep size K (docs/V2_CHARTER.md).

Every baseline returns scores (N, B) or a ranking (N, K) of beam ids, so the metrics in
``metrics.py`` apply uniformly (``rank_from_scores`` converts scores to a ranking).

Overhead counts (beams measured per prediction, B = 64 in DeepSense6G):

=====================  ==============================================================
full sweep             B (0 % reduction, 0 dB loss by construction)
sample-and-hold        1 (reuse the last best beam; no new measurement)
hold + local sweep     K = 2n + 1 (last beam and n neighbours each side)
hierarchical           G wide beams + group_size narrow beams (default 8 + 8 = 16)
GPS k-NN / boosting    K = the K you sweep from the model's ranking
=====================  ==============================================================
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from .metrics import rank_from_scores, sanitize_powers

__all__ = ["full_sweep_ranking", "hold_ranking", "hold_local_k", "HierarchicalResult", "hierarchical_search",
           "hierarchical_cost", "GpsKnn", "gradient_boosting_scores"]


def full_sweep_ranking(powers: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Exhaustive sweep: all B beams measured, ranked by measured power (loss 0 dB at any K = B)."""
    return rank_from_scores(sanitize_powers(powers))


def hold_ranking(last_beam: npt.NDArray[Any], num_beams: int) -> npt.NDArray[Any]:
    """Sample-and-hold ranking (N, B): the last beam first, then beams by index distance from it.

    Equidistant neighbours: the lower beam id first. Sweeping the first ``2n + 1`` entries is the
    hold + local-sweep baseline; near an array edge the window slides inward to keep K beams
    (the nearest K beams, one-sided). K = 1 is plain sample-and-hold."""
    last = np.asarray(last_beam).astype(np.int64)
    if last.ndim != 1:
        raise ValueError("last_beam must be (N,)")
    if last.size and (last.min() < 0 or last.max() >= num_beams):
        raise ValueError("last_beam outside [0, num_beams)")
    beams = np.arange(num_beams)[None, :]
    return rank_from_scores(-np.abs(beams - last[:, None]).astype(np.float64))


def hold_local_k(n_neighbours: int) -> int:
    """Sweep size of the hold + local sweep with ``n`` neighbours each side: 2n + 1 (3, 5, 9 for n = 1, 2, 4)."""
    return 2 * n_neighbours + 1


@dataclass(frozen=True)
class HierarchicalResult:
    """Outcome of the wide-then-narrow search."""

    ranking: npt.NDArray[Any]  # (N, B): stage-2 beams (measured, by power), then unmeasured beams by wide-beam power
    chosen: npt.NDArray[Any]  # (N,) the served beam (best measured in stage 2)
    n_measurements: int  # groups + group_size


def hierarchical_cost(num_beams: int, groups: int) -> int:
    """Beams measured by the hierarchical search: ``groups`` wide beams + ``num_beams // groups`` narrow ones."""
    return groups + num_beams // groups


def hierarchical_search(powers: npt.NDArray[Any], groups: int = 8, wide: str = "mean") -> HierarchicalResult:
    """Two-stage wide-then-narrow search over B narrow beams.

    Design: the codebook is cut into ``groups`` contiguous groups of ``B / groups`` adjacent
    narrow beams (8 groups of 8 for B = 64). Stage 1 measures one *wide* beam per group; the
    dataset only has narrow-beam power, so the wide-beam power is emulated from its members:
    ``wide="mean"`` (mean linear power, a wide beam with the same total radiated power spread
    over the sector) or ``"max"`` (optimistic: wide beam as good as its best member). Stage 2
    measures all narrow beams of the best group and serves the best. Overhead
    = ``groups + B/groups`` = 16 measurements for the defaults, i.e. 75 % reduction. Sweep
    ``ranking[:, :B//groups]`` (K = 8) to reproduce the served beam; the ranking beyond that is
    unmeasured and ordered by wide-beam power, then beam id."""
    p = sanitize_powers(powers)
    n, b = p.shape
    if b % groups:
        raise ValueError(f"num_beams {b} not divisible by groups {groups}")
    if wide not in ("mean", "max"):
        raise ValueError("wide must be 'mean' or 'max'")
    gs = b // groups
    g = np.nan_to_num(p, nan=0.0).reshape(n, groups, gs)
    wide_p = g.mean(axis=2) if wide == "mean" else g.max(axis=2)
    best_group = np.argmax(wide_p, axis=1)
    group_of_beam = np.arange(b) // gs
    in_best = group_of_beam[None, :] == best_group[:, None]
    # tier 2 (score in [2, 3]): best group's beams by measured power; tier 1 ([0, 1]): the rest by wide-beam power
    narrow = np.nan_to_num(p, nan=0.0)
    wide_beam = np.take_along_axis(wide_p, np.broadcast_to(group_of_beam, (n, b)), axis=1)
    tiny = np.finfo(float).tiny
    score = np.where(in_best, 2.0 + narrow / np.maximum(narrow.max(axis=1, keepdims=True), tiny),
                     wide_beam / np.maximum(wide_p.max(axis=1, keepdims=True), tiny))
    ranking = rank_from_scores(score)
    return HierarchicalResult(ranking=ranking, chosen=ranking[:, 0], n_measurements=hierarchical_cost(b, groups))


class GpsKnn:
    """k-NN lookup from position features to the best beam, fit on training passes only.

    ``fit_on_passes`` keeps only rows whose pass id is in ``train_passes``; ``predict_scores`` can be
    handed the query pass ids and refuses any overlap with the training passes (leakage guard).
    Scores are inverse-distance-weighted votes of the neighbours' best beams."""

    def __init__(self, k: int = 15, num_beams: int = 64):
        self.k, self.num_beams = k, num_beams
        self._train_passes: set[int] = set()

    def fit_on_passes(
        self,
        features: npt.NDArray[Any],
        beams: npt.NDArray[Any],
        groups: npt.NDArray[Any],
        train_passes: Iterable[int],
    ) -> GpsKnn:
        from sklearn.neighbors import NearestNeighbors

        x, y, g = np.asarray(features, float), np.asarray(beams, np.int64), np.asarray(groups)
        if not (len(x) == len(y) == len(g)):
            raise ValueError("features, beams, groups must have equal length")
        keep = np.isin(g, np.asarray(list(train_passes)))
        if not keep.any():
            raise ValueError("no training rows")
        self._x, self._y = x[keep], y[keep]
        self._train_passes = set(np.unique(g[keep]).tolist())
        self._nn = NearestNeighbors(n_neighbors=min(self.k, len(self._x))).fit(self._x)
        return self

    def predict_scores(self, features: npt.NDArray[Any], groups: npt.NDArray[Any] | None = None) -> npt.NDArray[Any]:
        if groups is not None and self._train_passes & set(np.unique(groups).tolist()):
            raise ValueError("query passes overlap the training passes")
        dist, idx = self._nn.kneighbors(np.asarray(features, float))
        w = 1.0 / (dist + 1e-9)
        scores = np.zeros((len(dist), self.num_beams))
        np.add.at(scores, (np.repeat(np.arange(len(dist)), idx.shape[1]), self._y[idx].ravel()), w.ravel())
        return scores


def gradient_boosting_scores(x_train: npt.NDArray[Any], y_train: npt.NDArray[Any], x_test: npt.NDArray[Any],
                             num_beams: int = 64,
                             seed: int = 0, **kwargs: Any) -> npt.NDArray[Any]:
    """Gradient boosting on given features: sklearn ``HistGradientBoostingClassifier`` -> (N, B) probabilities.

    Beams absent from the training labels get probability 0. Deterministic given ``seed``."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    params: dict[str, Any] = {"max_iter": 100, "learning_rate": 0.05,
              "max_depth": 4, "min_samples_leaf": 40,
              "l2_regularization": 1.0, "random_state": seed,
              "early_stopping": False}  # 64-class softmax boosting underfits badly with <100 iterations
    params.update(kwargs)
    clf = HistGradientBoostingClassifier(**params).fit(np.asarray(x_train, float), np.asarray(y_train, np.int64))
    proba = clf.predict_proba(np.asarray(x_test, float))
    out = np.zeros((len(proba), num_beams))
    out[:, clf.classes_.astype(int)] = proba
    return out
