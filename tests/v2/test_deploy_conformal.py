"""E11 conformal shortlist (docs/v2/experiments/E11_conformal_shortlist.md section 6)."""

from __future__ import annotations

import math

import numpy as np

from beammgmt.v2.deploy import conformal as C


def test_shortlist_covers_good_set_iff_score_below_threshold() -> None:
    rng = np.random.default_rng(0)
    for _ in range(500):
        p = rng.dirichlet(np.full(64, 0.3))
        good = rng.random(64) < 0.08
        good[rng.integers(64)] = True
        q = float(rng.random())
        s = C.nonconformity(p, good)
        covered = bool(good[C.shortlist(p, q)].any())
        if s <= q:
            assert covered
        elif covered:  # only through the top-1 fallback of an empty set
            assert not (p >= 1 - q).any()


def test_q_alpha_finite_sample_rule() -> None:
    cal = np.arange(1, 20, dtype=float) / 20  # n = 19
    assert C.q_alpha(cal, 0.1) == cal[math.ceil(20 * 0.9) - 1]
    assert C.q_alpha(cal, 0.0) == math.inf
    assert C.q_alpha(cal, 0.01) == math.inf  # rank 20 > n
    assert C.q_alpha(cal, 1.2) == -math.inf


def test_aci_update_direction_and_clip() -> None:
    assert C.aci_update(0.1, True, 0.1) < 0.1  # a miss lowers alpha (larger sets)
    assert C.aci_update(0.1, False, 0.1) > 0.1
    assert C.aci_update(-0.5, True, 0.1) == -0.5


def test_good_beams_and_mean_scorer() -> None:
    power = np.array([1.0, 0.9, 0.5, np.nan])
    assert C.good_beams(power).tolist() == [True, True, False, False]
    s1 = lambda b, g: np.array([2.0, 0.0, 0.0])  # noqa: E731
    s2 = lambda b, g: np.array([0.0, 2.0, 0.0])  # noqa: E731
    p = np.exp(C.MeanScorer([s1, s2])(np.zeros(1), np.zeros(1)))
    assert np.isclose(p.sum(), 1.0) and np.isclose(p[0], p[1])
