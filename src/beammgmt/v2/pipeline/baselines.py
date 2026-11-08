"""Non-learned baselines on the E1 folds (fit on training passes only) and the deterministic ones.

* ``gps_knn``: k-NN (k = 15) from the current causal position to the target-frame best beam
  (``GpsKnn.fit_on_passes``, which refuses any overlap with training passes).
* ``gbm``: ``HistGradientBoostingClassifier`` (``gradient_boosting_scores``) on GPS + last beam: current
  causal position, displacement over the window, validity flag, last observed beam.
* ``deterministic_rankings``: full sweep (rank by the target frame's measured power), hold (rank by index
  distance from the last beam; the first K entries are hold + local sweep of size K) and hierarchical 8 + 8.
"""

from __future__ import annotations

import numpy as np

from beammgmt.v2.data.windows import WindowSet
from beammgmt.v2.eval import baselines as B

from ._compat import Arr
from .features import WindowInputs
from .folds import Fold

KNN_K = 15
NUM_BEAMS = 64


def gps_features(ws: WindowSet) -> tuple[Arr, Arr]:
    """(knn features (N, 2), gbm features (N, 6)) for every window of the set."""
    tab = ws.table
    now = tab.pos_causal[ws.t_idx]
    start = tab.pos_causal[ws.win_start]
    last_beam = tab.beam[ws.t_idx].astype(np.float64)
    gbm = np.column_stack([now, now - start, tab.gps_valid[ws.t_idx].astype(np.float64), last_beam])
    return now.astype(np.float64), gbm


def run_trained_baselines(ws: WindowSet, inp: WindowInputs, folds: list[Fold]) -> dict[str, Arr]:
    """name -> (n_test, 64) scores aligned to ``concatenate([fold.test for fold in folds])``."""
    knn_x, gbm_x = gps_features(ws)
    pid = ws.pass_ids
    out: dict[str, list[Arr]] = {"gps_knn": [], "gbm": []}
    for fd in folds:
        tr, te = fd.train, fd.test
        knn = B.GpsKnn(k=KNN_K, num_beams=NUM_BEAMS)
        knn.fit_on_passes(knn_x[tr], inp.target[tr], pid[tr], np.unique(pid[tr]))
        out["gps_knn"].append(knn.predict_scores(knn_x[te], pid[te]))
        out["gbm"].append(B.gradient_boosting_scores(gbm_x[tr], inp.target[tr], gbm_x[te], num_beams=NUM_BEAMS, seed=0))
    return {k: np.concatenate(v).astype(np.float32) for k, v in out.items()}


def deterministic_rankings(inp: WindowInputs, pos: Arr) -> dict[str, Arr]:
    """name -> (n, 64) rankings for the windows `pos`: full sweep, hold (+ local), hierarchical 8 + 8."""
    powers = inp.powers[pos]
    return {
        "full_sweep": B.full_sweep_ranking(powers),
        "hold": B.hold_ranking(inp.beam_hist[pos, -1], NUM_BEAMS),
        "hier_8x8": B.hierarchical_search(powers, groups=8).ranking,
    }
