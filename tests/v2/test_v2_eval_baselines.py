"""Hand-computed tests for beammgmt.v2.eval.baselines."""

import numpy as np
import pytest

from beammgmt.v2.eval import baselines as Bs
from beammgmt.v2.eval import metrics as M


def test_full_sweep_zero_loss():
    p = np.array([[1.0, 5.0, 2.0], [3.0, 1.0, 9.0]])
    rk = Bs.full_sweep_ranking(p)
    np.testing.assert_array_equal(rk, [[1, 2, 0], [2, 0, 1]])
    assert M.overhead_curve(p, rk, (3,))[0]["mean_db_loss"] == 0.0


def test_hold_ranking_and_local_sweep():
    rk = Bs.hold_ranking(np.array([0, 2]), 5)
    np.testing.assert_array_equal(rk, [[0, 1, 2, 3, 4], [2, 1, 3, 0, 4]])  # equidistant: lower id first
    assert [Bs.hold_local_k(n) for n in (1, 2, 4)] == [3, 5, 9]
    # truth best at beam 3; last beam 2: K=1 misses (4 vs 8 = 3.01 dB), K=3 {2,1,3} finds it
    p = np.array([[1.0, 2.0, 4.0, 8.0, 1.0]])
    r = Bs.hold_ranking(np.array([2]), 5)
    assert M.served_loss_db(p, r, 1)[0] == pytest.approx(10 * np.log10(2))
    assert M.served_loss_db(p, r, 3)[0] == 0.0
    with pytest.raises(ValueError):
        Bs.hold_ranking(np.array([5]), 5)


def test_hierarchical_hit_and_miss():
    p = np.array([[1.0, 2.0, 8.0, 4.0], [3.0, 3.0, 5.0, 0.2]])
    res = Bs.hierarchical_search(p, groups=2)  # wide = mean: row0 g0=1.5 g1=6 ; row1 g0=3 g1=2.6
    assert res.n_measurements == 4 == Bs.hierarchical_cost(4, 2)
    np.testing.assert_array_equal(res.chosen, [2, 0])  # row1 misses the 5 (group 1 looked weaker)
    np.testing.assert_array_equal(res.ranking[0], [2, 3, 0, 1])
    assert M.served_loss_db(p, res.ranking, 2)[1] == pytest.approx(10 * np.log10(5 / 3))
    mx = Bs.hierarchical_search(p, groups=2, wide="max")  # optimistic wide beam finds the 5
    np.testing.assert_array_equal(mx.chosen, [2, 2])
    with pytest.raises(ValueError):
        Bs.hierarchical_search(p, groups=3)


def test_hierarchical_default_cost_is_16_of_64():
    assert Bs.hierarchical_cost(64, 8) == 16


def test_knn_fits_train_passes_only():
    x = np.array([[0.0], [0.1], [10.0], [10.1], [0.0]])
    y = np.array([1, 1, 5, 5, 7])
    g = np.array([0, 0, 1, 1, 2])  # pass 2 (beam 7 at x=0) must be ignored
    knn = Bs.GpsKnn(k=2, num_beams=8).fit_on_passes(x, y, g, train_passes=[0, 1])
    s = knn.predict_scores(np.array([[0.05], [10.05]]), groups=np.array([3, 3]))
    np.testing.assert_array_equal(s.argmax(axis=1), [1, 5])
    assert s[:, 7].sum() == 0.0
    with pytest.raises(ValueError):
        knn.predict_scores(np.array([[0.0]]), groups=np.array([1]))  # leakage guard


def test_gradient_boosting_scores_shape_and_unseen_beams():
    x = np.r_[np.zeros(20), np.ones(20)].reshape(-1, 1)
    y = np.r_[np.full(20, 3), np.full(20, 6)]
    q = np.array([[0.0], [1.0]])
    s = Bs.gradient_boosting_scores(x, y, q, num_beams=8, max_iter=100, learning_rate=0.3, min_samples_leaf=5)
    assert s.shape == (2, 8)
    np.testing.assert_array_equal(s.argmax(axis=1), [3, 6])
    assert s[:, [0, 1, 2, 4, 5, 7]].sum() == 0.0
    np.testing.assert_allclose(s, Bs.gradient_boosting_scores(x, y, q, num_beams=8, max_iter=100, learning_rate=0.3, min_samples_leaf=5))
