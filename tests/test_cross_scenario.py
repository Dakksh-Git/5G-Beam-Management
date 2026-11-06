import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from cross_scenario import (  # noqa: E402
    bearing_deg,
    flip_beams,
    flip_logits,
    make_record,
    pass_directions,
    record_key,
    reversed_pass_sequences,
)
from rescore_checkpoints import frame_metrics  # noqa: E402


def test_flip_beams_is_an_involution_on_both_array_types():
    b = np.array([0, 5, 63])
    assert flip_beams(b, 64).tolist() == [63, 58, 0]
    assert flip_beams(flip_beams(b, 64), 64).tolist() == b.tolist()
    t = torch.tensor([[0, 1, 63]])
    assert flip_beams(t, 64).tolist() == [[63, 62, 0]]


def test_flip_logits_maps_a_mirrored_pick_back():
    logits = torch.zeros(1, 64)
    logits[0, 10] = 5.0  # model, seeing mirrored beams, picks mirrored beam 10
    assert flip_logits(logits).argmax(1).item() == 53  # = original beam 63 - 10


def test_bearing_is_clockwise_from_north():
    bs = np.array([33.0, -111.0])
    d = 1e-4
    ue = np.array([[33.0 + d, -111.0], [33.0, -111.0 + d], [33.0 - d, -111.0], [33.0, -111.0 - d]])
    np.testing.assert_allclose(bearing_deg(ue, bs), [0.0, 90.0, 180.0, -90.0], atol=1e-6)


def test_pass_directions_handles_the_arctan2_wrap():
    # bearings as bearing_deg returns them, in (-180, 180]: pass 1 crosses due south
    # clockwise (170 -> 179 -> -177 -> -172), pass 2 runs back anticlockwise
    bearing = np.array([170.0, 175.0, 179.0, -177.0, -172.0, -160.0, -175.0, 175.0])
    seq = np.array([1, 1, 1, 1, 1, 2, 2, 2])
    assert pass_directions(bearing, seq) == {1: 1, 2: -1}


def test_reversed_pass_sequences_never_cross_passes():
    beams = np.array([0, 1, 2, 3, 4, 10, 11, 12])
    seq = np.array([7, 7, 7, 7, 7, 9, 9, 9])
    rev = reversed_pass_sequences(beams, seq, seq_len=2, horizon=1)
    # pass 7 backwards = 4 3 2 1 0 -> windows of 3; pass 9 backwards = 12 11 10 -> one window
    assert rev.tolist() == [[4, 3, 2], [3, 2, 1], [2, 1, 0], [12, 11, 10]]
    rev5 = reversed_pass_sequences(beams, seq, seq_len=2, horizon=2)  # history 2, target 2 steps after the last
    assert rev5.tolist() == [[4, 3, 1], [3, 2, 0]]


def test_make_record_has_rescore_layout_and_key():
    # 6 beams: frame_metrics keeps the top 5
    powers = np.array([[1.0, 2.0, 4.0, 1.5, 1.2, 1.1], [3.0, 0.0, 1.0, 2.0, 1.5, 1.2]], dtype=np.float32)
    targets = powers.argmax(1)
    logits = torch.zeros(2, 6)
    logits[0, 2] = 9.0  # right
    logits[1, 1] = 9.0  # a pick on an unmeasured beam
    m = frame_metrics(logits, targets, powers)
    strata = {"all": np.array([True, True]), "link": np.array([True, False]), "empty": np.array([False, False])}
    rec = make_record("tf_beam_xs", 1, "all", 0, 0.5, strata, m, n_val=2)
    assert record_key(rec) == ("tf_beam_xs", 1, "all", 0)
    assert rec["n_val"] == 2 and rec["floor"] == 0.5
    assert rec["all"]["n"] == 2 and rec["all"]["top1"] == 0.5
    # the unmeasured pick is floored at the frame's weakest measured beam (1.0): loss 10*log10(3)
    np.testing.assert_allclose(rec["all"]["loss_db_mean"], 10 * np.log10(3) / 2, rtol=1e-5)
    assert rec["link"]["top1"] == 1.0
    assert rec["empty"] == {"n": 0}
    assert record_key(make_record("x", 5, 3, 2, 0.0, {}, m)) == ("x", 5, "3", 2)
