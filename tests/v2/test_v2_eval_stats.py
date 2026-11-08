"""Tests for beammgmt.v2.eval.stats and report."""

import sys
from pathlib import Path

import numpy as np
import pytest

from beammgmt.v2.eval import metrics as M
from beammgmt.v2.eval import report, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))


def test_pass_stats_equals_v1_with_fixed_rng():
    from compare_models import pass_stats as v1
    rng = np.random.default_rng(5)
    diff = rng.normal(0.3, 1.0, 300)
    groups = rng.integers(0, 12, 300)
    a = stats.pass_stats(diff, groups, np.random.default_rng(0), n_boot=800)
    b = v1(diff, groups, np.random.default_rng(0), n_boot=800)
    assert a == b


def test_pass_stats_hand_mean():
    obs, lo, hi, p, n = stats.pass_stats(np.array([1.0, 1.0, 3.0]), np.array([0, 0, 1]), np.random.default_rng(0), 200)
    assert obs == pytest.approx(5 / 3) and n == 2 and lo <= obs <= hi and 0 < p <= 1


def test_paired_contrast_sign_and_nan_skipped():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(10), 5)
    a = np.full(50, 1.0)
    b = np.full(50, 2.0)
    a[3] = np.nan
    r = stats.paired_contrast(a, b, g, rng, n_boot=500)
    assert r.mean == pytest.approx(-1.0) and r.excludes_zero and r.n_passes == 10
    with pytest.raises(ValueError):
        stats.paired_contrast(a, b[:49], g, rng)


def test_holm_golden():
    adj, rej = stats.holm([0.01, 0.04, 0.03])
    np.testing.assert_allclose(adj, [0.03, 0.06, 0.06])  # sorted .01,.03,.04 x 3,2,1 -> .03,.06,.04 -> running max
    np.testing.assert_array_equal(rej, [True, False, False])
    np.testing.assert_allclose(stats.holm([0.5, 0.9])[0], [1.0, 1.0])  # 2*.5=1, .9 -> running max keeps it monotone


def test_mde_golden():
    # pass sums 4 and 12 over 2 frames each: mean 4, residuals -4/+4, se = sqrt(2*32)/4 = 2
    out = stats.mde_per_site(np.array([1.0, 3.0, 5.0, 7.0]), np.array([0, 0, 1, 1]))
    assert out["mean"] == 4.0 and out["se"] == pytest.approx(2.0)
    assert out["mde"] == pytest.approx((1.959964 + 0.841621) * 2.0, rel=1e-5)


def test_loso_aggregate_pooled_is_pass_weighted():
    per_site = {"A": (np.array([1.0, 3.0]), np.array([0, 1])), "B": (np.array([10.0]), np.array([0]))}
    out = stats.loso_aggregate(per_site, np.random.default_rng(0), n_boot=300)
    assert out["pooled"] == pytest.approx((2 * 2.0 + 1 * 10.0) / 3) and out["n_passes"] == 3
    lo, hi = out["pooled_ci"]
    assert lo <= out["pooled"] <= hi
    assert out["sites"]["B"][0] == 10.0
    assert out == stats.loso_aggregate(per_site, np.random.default_rng(0), n_boot=300)  # deterministic


def test_report_table_and_markdown():
    P = np.array([[1, 10, 100, 10, 1], [4, 2, 1, 8, 16]], float)
    rank = np.array([[1, 3, 2, 0, 4], [3, 0, 4, 1, 2]])
    df = report.kpi_table({"m": rank}, P, ks=(1, 3))
    assert list(df["k"]) == [1, 3] and df.loc[0, "top1"] == 0.0
    assert df.loc[1, "mean_db_loss"] == pytest.approx(0.0)  # k=3: row0 has beam 2, row1 has beam 4
    md = report.to_markdown(df)
    assert md.splitlines()[0].startswith("| model | top1") and len(md.splitlines()) == 4
    assert M.dba(rank, M.true_best(P)) == pytest.approx(df.loc[0, "dba"])
