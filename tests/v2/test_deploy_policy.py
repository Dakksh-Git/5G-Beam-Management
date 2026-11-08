"""Confidence-adaptive sweep policy: K selection, fallbacks and the invalid-input => full-sweep guarantee."""

import numpy as np
import pytest

from beammgmt.v2.deploy.policy import Decision, PolicyConfig, adaptive_k, decide, softmax, validate_inputs

CFG = PolicyConfig()
GOOD_B = [3, 4, 4]
GOOD_P = [[1.0, 2.0], [1.1, 2.1], [1.2, 2.2]]
GOOD_V = [True, True, True]


def peaked(beam: int, sharp: float = 12.0) -> np.ndarray:
    s = np.zeros(64)
    s[beam] = sharp
    return s


def is_full(d: Decision) -> bool:
    return d.fallback and d.k == 64 and sorted(d.beams.tolist()) == list(range(64))


def test_softmax_sums_to_one_and_is_stable():
    p = softmax(np.array([1000.0, 1001.0, 999.0]))
    assert p.sum() == pytest.approx(1.0) and np.isfinite(p).all() and p.argmax() == 1


def test_adaptive_k_mass_and_clipping():
    p = np.array([0.5, 0.3, 0.1, 0.05, 0.05])
    assert adaptive_k(p, 0.5, 1, 5) == 1
    assert adaptive_k(p, 0.8, 1, 5) == 2
    assert adaptive_k(p, 0.95, 1, 5) == 4
    assert adaptive_k(p, 0.99, 1, 3) == 3  # capped
    assert adaptive_k(p, 0.1, 2, 5) == 2  # floor
    assert adaptive_k(np.full(64, 1 / 64), 1.0, 1, 64) == 64


def test_confident_scores_give_small_k_ordered_best_first():
    d = decide(peaked(17), CFG)
    assert not d.fallback and d.k == 1 and d.beams.tolist() == [17] and d.confidence > 0.99


def test_diffuse_scores_fall_back_with_low_confidence():
    d = decide(np.zeros(64), CFG)
    assert is_full(d) and d.reason == "low_confidence" and d.confidence == pytest.approx(1 / 64)


def test_k_never_exceeds_k_max_and_set_is_unique():
    s = np.linspace(0, 3, 64)  # moderately peaked: min_conf passes, the mass needs many beams
    d = decide(s, PolicyConfig(min_conf=0.0, mass=0.99, k_max=10))
    assert d.k == 10 and len(set(d.beams.tolist())) == 10 and not d.fallback
    assert d.beams[0] == 63


@pytest.mark.parametrize("bad", [np.full(64, np.nan), np.r_[np.zeros(63), np.inf], np.zeros(10), np.zeros((2, 64))])
def test_unusable_scores_full_sweep(bad):
    d = decide(bad, CFG)
    assert is_full(d) and d.reason == "bad_scores"


def test_missing_scores_full_sweep():
    assert is_full(decide(None, CFG))


def test_force_reason_overrides_confidence():
    d = decide(peaked(5), CFG, force_reason="drift")
    assert is_full(d) and d.reason == "drift" and d.beams[0] == 5 and d.confidence > 0.99  # still ordered by score


def test_validate_ok():
    assert validate_inputs(GOOD_B, GOOD_P, GOOD_V, 0.05, CFG, seq_len=8) == ""


@pytest.mark.parametrize("args,reason", [
    ((None, GOOD_P, GOOD_V, 0.05), "no_history"),
    (([], [], [], 0.05), "no_history"),
    (([3, 99, 4], GOOD_P, GOOD_V, 0.05), "bad_beam"),
    (([3, -1, 4], GOOD_P, GOOD_V, 0.05), "bad_beam"),
    (([3, 4.5, 4], GOOD_P, GOOD_V, 0.05), "bad_beam"),
    (([3, True, 4], GOOD_P, GOOD_V, 0.05), "bad_beam"),
    (([3, "x", 4], GOOD_P, GOOD_V, 0.05), "bad_beam"),
    ((GOOD_B, None, GOOD_V, 0.05), "gps_shape"),
    ((GOOD_B, GOOD_P[:2], GOOD_V, 0.05), "gps_shape"),
    ((GOOD_B, GOOD_P, GOOD_V[:2], 0.05), "gps_shape"),
    ((GOOD_B, [[1, 2], [1, float("nan")], [1, 2]], GOOD_V, 0.05), "bad_gps"),
    ((GOOD_B, [[1, 2], [1, 2, 3], [1, 2]], GOOD_V, 0.05), "bad_gps"),
    ((GOOD_B, [[1, 2], "ab", [1, 2]], GOOD_V, 0.05), "bad_gps"),
    ((GOOD_B, [[1, 2], 5, [1, 2]], GOOD_V, 0.05), "bad_gps"),
    ((GOOD_B, GOOD_P, [False] * 3, 0.05), "no_gps_fix"),
    ((GOOD_B, GOOD_P, [True, True, False], 0.05), "gps_stale"),
    ((GOOD_B, GOOD_P, GOOD_V, 5.0), "gps_stale"),
    ((GOOD_B, GOOD_P, GOOD_V, None), "gps_stale"),
    ((GOOD_B, GOOD_P, GOOD_V, float("nan")), "gps_stale"),
    ((GOOD_B, GOOD_P, GOOD_V, -1.0), "gps_stale"),
])
def test_validate_reasons(args, reason):
    assert validate_inputs(*args, CFG, seq_len=8) == reason


def test_invalid_position_of_a_no_fix_frame_is_ignored():
    pos = [[1, 2], [float("nan"), float("nan")], [1, 2]]
    assert validate_inputs(GOOD_B, pos, [True, False, True], 0.05, CFG) == ""


def test_history_too_long():
    assert validate_inputs([1] * 10, [[0, 0]] * 10, [True] * 10, 0.0, CFG, seq_len=8) == "history_too_long"


def test_beam_only_model_needs_no_gps():
    cfg = PolicyConfig(requires_gps=False)
    assert validate_inputs([1, 2], None, None, None, cfg) == ""


def test_invalid_inputs_always_produce_a_full_sweep_whatever_the_scores():
    """The safety guarantee: invalid => full sweep, even when the (garbage) scores are extremely confident."""
    rng = np.random.default_rng(0)
    invalid = [
        (None, None, None, None), ([], [], [], 0.0), ([99], [[0, 0]], [True], 0.0), (GOOD_B, GOOD_P, [False] * 3, 0.0),
        (GOOD_B, GOOD_P, GOOD_V, 99.0), (GOOD_B, [[np.nan, 0]] * 3, GOOD_V, 0.0),
    ]
    for args in invalid:
        reason = validate_inputs(*args, CFG)
        assert reason
        for _ in range(20):
            scores = peaked(int(rng.integers(64)), sharp=float(rng.uniform(5, 50))) + rng.normal(0, 0.1, 64)
            d = decide(scores, CFG, invalid_reason=reason)
            assert is_full(d) and d.reason == reason
        assert is_full(decide(None, CFG, invalid_reason=reason))


def test_config_validation():
    with pytest.raises(ValueError):
        PolicyConfig(mass=0.0)
    with pytest.raises(ValueError):
        PolicyConfig(k_min=5, k_max=2)
    with pytest.raises(ValueError):
        PolicyConfig(temperature=0)
