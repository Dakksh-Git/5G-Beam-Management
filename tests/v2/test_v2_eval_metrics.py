"""Golden-value tests for beammgmt.v2.eval.metrics. Expected numbers are worked out by hand.

Fixture (N=4 frames, B=5 beams)::

    row0 [1, 10, 100, 10, 1]   best 2
    row1 [4, 2, 1, 8, 16]      best 4
    row2 [0, 5, nan, 20, 10]   unmeasured -> floored at 5 -> [5,5,5,20,10], best 3
    row3 [2, 2, 2, 2, 2]       all tied, best = lowest index 0
"""

import sys
from pathlib import Path

import numpy as np
import pytest

from beammgmt.v2.eval import metrics as M

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

NAN = float("nan")
P = np.array([[1, 10, 100, 10, 1], [4, 2, 1, 8, 16], [0, 5, NAN, 20, 10], [2, 2, 2, 2, 2]], float)
PRED = np.array([1, 3, 4, 0])
RANK = np.array([[1, 3, 2], [3, 0, 4], [4, 0, 1], [0, 1, 2]])
DB2 = 10 * np.log10(2)  # 3.0103


def test_sanitize_floors_unmeasured_at_frame_minimum():
    np.testing.assert_array_equal(M.sanitize_powers(P)[2], [5, 5, 5, 20, 10])


def test_true_best_with_ties_and_floor():
    np.testing.assert_array_equal(M.true_best(P), [2, 4, 3, 0])


def test_frame_db_loss_golden():
    # row0: 100 vs 10 -> 10 dB; row1: 16 vs 8 -> 3.0103; row2: 20 vs 10 -> 3.0103; row3: 0
    np.testing.assert_allclose(M.frame_db_loss(P, PRED), [10.0, DB2, DB2, 0.0], atol=1e-9)


def test_avg_l1_rsrp_diff_golden():
    assert M.avg_l1_rsrp_diff(M.frame_db_loss(P, PRED)) == pytest.approx((10 + 2 * DB2) / 4)


def test_top1_golden_and_mask():
    assert M.top1_accuracy(P, PRED) == 0.25  # only row3 hits
    assert M.top1_accuracy(P, PRED, np.array([1, 1, 0, 0], bool)) == 0.0


def test_margin_and_tolerance_golden():
    loss = M.frame_db_loss(P, PRED)  # [10, 3.0103, 3.0103, 0]
    assert M.margin_accuracy(loss, 1.0) == 0.25
    assert M.tolerance_accuracy(loss, 0.25) == 0.25
    assert M.tolerance_accuracy(loss, 3.02) == 0.75
    assert M.tolerance_accuracy(loss, 10.0) == 1.0  # <= is inclusive
    assert M.tolerance_accuracy(loss, 3.02, np.array([1, 0, 0, 0], bool)) == 0.0


def test_power_ratio_golden():
    assert M.power_ratio(P, PRED) == pytest.approx((0.1 + 0.5 + 0.5 + 1.0) / 4)


def test_served_loss_and_overhead_curve_golden():
    np.testing.assert_allclose(M.served_loss_db(P, RANK, 1), [10, DB2, DB2, 0], atol=1e-9)
    np.testing.assert_allclose(M.served_loss_db(P, RANK, 2), [10, DB2, DB2, 0], atol=1e-9)
    np.testing.assert_allclose(M.served_loss_db(P, RANK, 3), [0, 0, DB2, 0], atol=1e-9)
    rows = M.overhead_curve(P, RANK, (1, 2, 3))
    assert [r["k"] for r in rows] == [1, 2, 3]
    np.testing.assert_allclose([r["overhead_reduction"] for r in rows], [0.8, 0.6, 0.4])
    np.testing.assert_allclose([r["mean_db_loss"] for r in rows], [(10 + 2 * DB2) / 4, (10 + 2 * DB2) / 4, DB2 / 4])
    np.testing.assert_allclose([r["topk_hit"] for r in rows], [0.25, 0.25, 0.75])


def test_topk_hit_golden():
    np.testing.assert_array_equal(M.topk_hit(P, RANK, 3), [True, True, False, True])


def test_dba_golden():
    # penalties min(|rank-target|/5,1), target [2,4,3,0]; running minimum over k gives
    # Y = [1-.15, 1-.15, 1-.05] -> DBA = 2.65/3
    assert M.dba(RANK, M.true_best(P)) == pytest.approx(2.65 / 3)


def test_dba_matches_v1_torch_implementation():
    torch = pytest.importorskip("torch")
    from beammgmt.eval.metrics import distance_based_accuracy
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(50, 64))
    t = rng.integers(0, 64, 50)
    rk = M.rank_from_scores(logits, 3)
    assert M.dba(rk, t) == pytest.approx(distance_based_accuracy(torch.tensor(logits), torch.tensor(t)))


def test_rank_from_scores_ties_lowest_id_first_and_nan_last():
    r = M.rank_from_scores(np.array([[3.0, 3.0, 1.0, NAN]]))
    np.testing.assert_array_equal(r, [[0, 1, 2, 3]])
    assert M.rank_from_scores(np.zeros((1, 3)), 10).shape == (1, 3)  # k > B clipped


def test_k_geq_b_is_exhaustive_sweep():
    full = M.rank_from_scores(M.sanitize_powers(P))
    rows = M.overhead_curve(P, full, (5, 9))
    assert [r["k"] for r in rows] == [5, 5]
    assert all(r["mean_db_loss"] == 0.0 and r["overhead_reduction"] == 0.0 and r["topk_hit"] == 1.0 for r in rows)


def test_all_invalid_frame_is_nan_never_inf():
    bad = np.vstack([P, np.zeros(5), np.full(5, NAN)])
    pred = np.append(PRED, [0, 0])
    loss = M.frame_db_loss(bad, pred)
    assert np.isnan(loss[4:]).all() and np.isfinite(loss[:4]).all()
    assert not np.isinf(loss).any()
    assert M.avg_l1_rsrp_diff(loss) == pytest.approx((10 + 2 * DB2) / 4)  # invalid frames skipped
    assert M.top1_accuracy(bad, pred) == 0.25
    np.testing.assert_array_equal(M.true_best(bad)[4:], [-1, -1])
    rk = np.tile(np.arange(5), (6, 1))
    assert np.isfinite(M.overhead_curve(bad, rk, (1,))[0]["mean_db_loss"])


def test_zero_power_chosen_beam_is_finite_not_inf():
    # v1 bug: chosen beam with 0 W -> log10(best/0) = inf. Now floored at the frame minimum (1 here).
    p = np.array([[0.0, 4.0, 1.0]])
    np.testing.assert_allclose(M.frame_db_loss(p, np.array([0])), [10 * np.log10(4)], atol=1e-9)


def test_matches_v1_frame_db_loss_and_noise_floor():
    from compare_models import frame_db_loss as v1_loss
    from rescore_checkpoints import noise_floor as v1_floor
    rng = np.random.default_rng(3)
    p = rng.uniform(0.1, 5, (40, 12))
    p[rng.random(p.shape) < 0.2] = 0.0
    p[p.max(axis=1) == 0] = 1.0
    pred = rng.integers(0, 12, 40)
    np.testing.assert_allclose(M.frame_db_loss(p, pred), v1_loss(p, pred), atol=1e-12)
    assert M.noise_floor(p) == pytest.approx(v1_floor(p))


def test_link_mask_golden():
    # floor = median of per-row 10th percentiles of measured power = 1 here
    p = np.array([[1, 1, 1, 1.0], [1, 1, 1, 1.0], [1, 1, 1, 1.0], [1, 1, 1, 1.9], [0, 0, 0, 0.0]])
    # row3: 10log10(1.9) = 2.79 dB < 3 -> no link; row4: no power -> no link
    np.testing.assert_array_equal(M.link_mask(p), [False, False, False, False, False])
    p[0, 0] = 4.0  # 6.02 dB over the floor
    np.testing.assert_array_equal(M.link_mask(p), [True, False, False, False, False])


def test_shape_errors_not_silent():
    with pytest.raises(ValueError):
        M.frame_db_loss(P, PRED[:3])
    with pytest.raises(ValueError):
        M.served_loss_db(P, RANK[:3], 1)
    with pytest.raises(ValueError):
        M.frame_db_loss(P[0], PRED)
    with pytest.raises(ValueError):
        M.served_loss_db(P, np.full((4, 2), 9), 1)  # beam id out of range
