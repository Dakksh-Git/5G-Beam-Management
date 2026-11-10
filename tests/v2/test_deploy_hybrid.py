"""E8 hybrids (docs/v2/experiments/E8_hybrid.md): fusion and union of a learned scorer with the tracker."""

import numpy as np
from test_deploy_replay import CFG, extrapolating_scorer, synthetic_drive
from test_deploy_tracking import GEO

from beammgmt.v2.deploy.hybrid import Hybrid, fused_ranking, union_ranking
from beammgmt.v2.deploy.policy import PolicyConfig
from beammgmt.v2.deploy.replay import Adaptive, replay_drive
from beammgmt.v2.deploy.tracking import Tracker


def test_infinite_sigma_ranks_as_the_model():
    rng = np.random.default_rng(0)
    s = rng.normal(size=64)
    assert np.array_equal(fused_ranking(s, 20.0, float("inf")), np.argsort(-s, kind="stable"))
    assert np.array_equal(fused_ranking(s, None), np.argsort(-s, kind="stable"))


def test_constant_scores_sweep_the_tracker_neighbourhood():
    r = fused_ranking(np.zeros(64), 20.3)
    assert r[:3].tolist() == [20, 21, 19]


def test_union_includes_the_tracker_beam_without_duplicates():
    s = np.zeros(64)
    s[[40, 41, 20]] = [3.0, 2.0, 1.0]  # the model likes 40, 41, then the tracker's beam 20
    r = union_ranking(s, 20.2, 3)
    assert r[0] == 20 and len(set(r.tolist())) == 64 and r[1:3].tolist() == [40, 41]
    assert union_ranking(s, 20.2, 5)[:2].tolist() == [20, 21]


def test_hybrid_with_infinite_sigma_replays_exactly_as_the_model():
    d = synthetic_drive()
    m = replay_drive(d, Adaptive(extrapolating_scorer, PolicyConfig(k_min=3, k_max=3, min_conf=0.0), "m"), CFG)
    h = replay_drive(d, Hybrid(extrapolating_scorer, Tracker(GEO, 3, 0.3), 3, sigma=float("inf")), CFG)
    assert m.eval_served == h.eval_served and m.beams_swept == h.beams_swept


def test_hybrid_runs_closed_loop_with_a_tracker_prior():
    d = synthetic_drive()
    h = replay_drive(d, Hybrid(extrapolating_scorer, Tracker(GEO, 3, 0.3), 3), CFG)
    u = replay_drive(d, Hybrid(extrapolating_scorer, Tracker(GEO, 3, 0.3), 3, mode="union"), CFG)
    assert h.n_eval == u.n_eval == len(d) - 1 or h.n_eval == len(d)
    assert h.beams_swept == 64 + 3 * (len(d) - 1) and u.beams_swept == h.beams_swept


def test_union_hybrid_reports_the_tracker_beam_it_swept_first():
    d = synthetic_drive()
    hy = Hybrid(extrapolating_scorer, Tracker(GEO, 3, 0.3), 3, mode="union")
    seen = []

    class Tap:
        name = "tap"

        def reset(self):
            hy.reset()

        def decide(self, ctx):
            dec = hy.decide(ctx)
            seen.append((hy.last_tracker, dec.beams.tolist(), dec.fallback))
            return dec

        def feedback(self, ctx, dec, p):
            hy.feedback(ctx, dec, p)

    replay_drive(d, Tap(), CFG)  # type: ignore[arg-type]
    assert seen[0][0] is None and seen[0][2]  # first frame: full sweep, no tracker beam
    assert all(b[0] == t for t, b, f in seen if t is not None)
    assert sum(t is not None for t, _, _ in seen) >= len(d) - 2
    fused = Hybrid(extrapolating_scorer, Tracker(GEO, 3, 0.3), 3, mode="fuse")
    replay_drive(d, fused, CFG)
    assert fused.last_tracker is None  # only the union has a separate tracker beam
