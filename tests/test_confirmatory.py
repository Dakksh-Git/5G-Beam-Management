"""Confirmatory analysis pieces: Holm step-down, pass statistics, BM-Case2 per-frame files."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from compare_case2 import load_arm  # noqa: E402
from compare_models import pass_stats  # noqa: E402
from confirmatory_analysis import holm  # noqa: E402
from crossval_case2 import write_frames  # noqa: E402


def test_holm_step_down():
    # sorted p 0.01, 0.02, 0.04 vs alpha/3, alpha/2, alpha/1 -> reject, reject, reject
    assert holm([0.04, 0.01, 0.02]) == [True, True, True]
    # 0.03 > 0.05/2 stops the procedure: only the smallest is rejected
    assert holm([0.01, 0.03, 0.04]) == [True, False, False]
    assert holm([0.2, 0.5]) == [False, False]


def test_pass_stats_null_and_shift():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(20), 30)
    shifted = rng.normal(-1.0, 0.1, len(groups))
    obs, lo, hi, p, n = pass_stats(shifted, groups, rng)
    assert n == 20 and lo < obs < hi < 0 and p < 0.01
    sym = np.repeat(np.where(np.arange(20) % 2 == 0, 1.0, -1.0), 30)  # passes cancel exactly
    obs, lo, hi, p, _ = pass_stats(sym, groups, rng)
    assert abs(obs) < 1e-12 and p > 0.5


def test_case2_frames_roundtrip(tmp_path):
    powers = torch.tensor([[1.0, 2.0, 8.0, 4.0], [5.0, 1.0, 1.0, 2.0], [1.0, 9.0, 1.0, 1.0]])
    set_b = np.array([0])
    logits = torch.tensor([[0.0, 0.0, 5.0, 1.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 3.0, 0.0]])
    groups, link = np.array([7, 7, 8]), np.array([True, False, True])
    for f in range(2):
        write_frames(tmp_path, "m", 1, f, 0, groups, link, logits, (0, 1), powers, set_b)
        write_frames(tmp_path, "r", 1, f, 0, groups, link, powers=powers, set_b=set_b, refine=(torch.tensor([2, 0, 0]), 1))
    loss, g, lk, n_seeds = load_arm(tmp_path, "m@m1", 1, 2)
    assert n_seeds == 1 and np.array_equal(g, np.tile(groups, 2)) and np.array_equal(lk, np.tile(link, 2))
    # frame 0: measures {0, 2} -> best 8 = max, loss 0; frame 1: {0, 1} -> beam 0 = max; frame 2: {0, 2} vs max 9
    np.testing.assert_allclose(loss[:3], [0.0, 0.0, 10 * np.log10(9.0)], atol=1e-5)
    m0, *_ = load_arm(tmp_path, "m@m0", 1, 2)
    np.testing.assert_allclose(m0[:3], [10 * np.log10(8.0), 0.0, 10 * np.log10(9.0)], atol=1e-5)
    ref, *_ = load_arm(tmp_path, "r@refine", 1, 2)  # windows {1,2,3}+{0}, {0,1}, {0,1}
    np.testing.assert_allclose(ref[:3], [0.0, 0.0, 0.0], atol=1e-5)
