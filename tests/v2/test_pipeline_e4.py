"""E4 (site adaptation) on synthetic sites (CPU): adaptation split, leakage, base reproduction, families, rule."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_pipeline_e2 import NB, synthetic_site

from beammgmt.v2.data.table import pool
from beammgmt.v2.pipeline import analysis, analysis_e2, analysis_e4, runner_e4
from beammgmt.v2.pipeline.runner_e2 import E2Config
from beammgmt.v2.pipeline.runner_e2 import run_all as run_e2
from beammgmt.v2.pipeline.runner_e2 import score_path as e2_score_path
from beammgmt.v2.pipeline.runner_e4 import E4Config, arms, run_all, score_path

HORIZONS = (0.1, 1.0)


@pytest.fixture
def tables(make_table):
    a1 = synthetic_site(make_table, 1_000_000, 40.0, 0)
    a2 = synthetic_site(make_table, 2_000_000, 200.0, 1)  # site A has two scenarios (two orientations)
    b = synthetic_site(make_table, 3_000_000, 150.0, 2)
    c = synthetic_site(make_table, 4_000_000, 255.0, 3)
    for t, sc in ((a1, "SA1"), (a2, "SA2"), (b, "SB"), (c, "SC")):
        t.scenario[:] = sc
    return {"A": pool([a1, a2]), "B": b, "C": c}


def _e2b(tables: dict[str, Any], root: Path) -> E2Config:
    cfg = E2Config(out_dir=root, sites=("A", "B", "C"), pool_sites=("A", "B", "C"), horizons=HORIZONS,
                   models=(analysis_e2.CAL,), device="cpu", n_seeds=2, budget_grid=(1, 2), baselines=False,
                   tables=tables, per_scenario_calibration=True)
    run_e2(cfg, None)
    return cfg


def test_e4_splits_never_leak_and_the_base_reproduces_e2b(tables, tmp_path: Path, monkeypatch):
    e2cfg = _e2b(tables, tmp_path / "e2b")
    trained: list[tuple[np.ndarray, np.ndarray, bool]] = []
    orig = runner_e4.train_arm

    def spy(cfg: Any, table: Any, inp: Any, train_idx: Any, test_idx: Any, base: Any) -> Any:
        trained.append((np.asarray(train_idx), np.asarray(test_idx), base is not None))
        return orig(cfg, table, inp, train_idx, test_idx, base)

    monkeypatch.setattr(runner_e4, "train_arm", spy)
    cfg = E4Config(out_dir=tmp_path / "e4", e2b_dir=e2cfg.out_dir, sites=("A", "B", "C"), pool_sites=("A", "B", "C"),
                   horizons=HORIZONS, n_seeds=2, tables=tables, ft_steps=3, scratch_steps=3)
    results = run_all(cfg, tmp_path / "draft.md")
    u = runner_e4.build_universe(cfg.e2())
    # A_n: the first n passes of EVERY scenario; A_1 is the E2b calibration pass set
    a1 = runner_e4.adaptation_passes(u.pooled, u.site_of_frame, "A", 1)
    np.testing.assert_array_equal(a1, sorted(u.features.cal_passes["A"]))
    np.testing.assert_array_equal(runner_e4.adaptation_passes(u.pooled, u.site_of_frame, "A", 2),
                                  [1_000_001, 1_000_002, 2_000_001, 2_000_002])
    for h in HORIZONS:
        hz = runner_e4.build_horizon(u, h)
        for s in "ABC":
            a4 = runner_e4.adaptation_passes(u.pooled, u.site_of_frame, s, 4)
            expect = np.flatnonzero((hz.site_of_window == s) & ~np.isin(hz.ws.pass_ids, a4))
            for a in arms(cfg.n_grid):
                z = np.load(score_path(cfg, s, a, h))
                np.testing.assert_array_equal(z["window_pos"], expect)  # one test set for every arm
                assert z["scores"].shape == (2, len(expect), NB) and np.isfinite(z["scores"]).all()
                assert not np.isin(z["pass_uid"], a4).any()
            # the refit base is the E2b model: identical scores on CPU on the shared windows
            lo = np.load(score_path(cfg, s, "loso", h))
            e2 = np.load(e2_score_path(e2cfg, s, analysis_e2.CAL, h))
            k = np.searchsorted(e2["window_pos"], lo["window_pos"])
            np.testing.assert_allclose(lo["scores"], e2["scores"][:, k], rtol=0, atol=1e-5)
            # fine-tuning moved the weights
            assert not np.allclose(np.load(score_path(cfg, s, "ft_1", h))["scores"], lo["scores"])
    # every fine-tune / scratch arm trained on its own site's A_n only and never on a test window
    assert len(trained) == 3 * 3 * 2 * len(HORIZONS)  # sites x N x (ft, scratch) x horizons
    for tr, te, _ in trained:
        assert not set(tr.tolist()) & set(te.tolist())
    fam = results["sites"]["A"]["contrasts"]
    assert sum(r["family"] == "F" for r in fam) == 3 * len(HORIZONS) * 3 == sum(r["family"] == "R" for r in fam)
    assert {r["verdict"] for r in fam if r["family"] == "F"} <= {"adapts", "hurts", "ties", "unresolved"}
    assert all(r["verdict"] == "-" for r in fam if r["family"] == "C")
    san = results["sanity"]
    assert san and all(abs(r["full_sweep_db"]) < 1e-9 and r["hold_k1_db"] == pytest.approx(r["hold_k1_db_standalone"]) for r in san)
    lv = results["sites"]["B"]["horizons"]["0.1"]["loso_vs_e2b"]
    assert lv["diff_db"] == pytest.approx(0.0, abs=1e-9)
    assert results["sites"]["A"]["adaptation_cost"]["2"]["passes"] == 4
    assert (tmp_path / "draft.md").read_text(encoding="utf-8").startswith("# E4")
    # resume: finished units are not recomputed
    before = {p: p.stat().st_mtime_ns for p in (tmp_path / "e4").glob("**/scores_*.npz")}
    run_all(cfg, None)
    assert before == {p: p.stat().st_mtime_ns for p in (tmp_path / "e4").glob("**/scores_*.npz")}


def test_e4_family_sizes_match_the_spec():
    specs = analysis_e4.contrast_specs((1, 2, 4))
    assert sum(s.family == "F" for s in specs) == 36 == sum(s.family == "R" for s in specs)
    assert {(s.a, s.b) for s in specs if s.family == "F"} == {(f"ft_{n}", "loso") for n in (1, 2, 4)}
    assert {(s.a, s.b) for s in specs if s.family == "R"} == {(f"ft_{n}", f"scratch_{n}") for n in (1, 2, 4)}
    rng = np.random.default_rng(0)
    n = 400
    names = ("loso", "ft_1", "ft_2", "ft_4", "scratch_1", "scratch_2", "scratch_4", "hold")
    rk = {m: [np.argsort(-rng.random((n, NB)), axis=1) for _ in range(1 if m == "hold" else 2)] for m in names}
    d = analysis.HorizonData(0.1, rng.random((n, NB)).astype(np.float32) + 0.05, np.repeat(np.arange(20), 20),
                             np.ones(n, bool), rk, {}, n, 0.0)
    rows = analysis_e4.run_contrasts("X", {h: d for h in analysis.HORIZONS}, {}, (1, 2, 4))
    assert [sum(r["family"] == f for r in rows) for f in "FR"] == [36, 36]
    assert all(r["family_size"] == 36 for r in rows if r["family"] in "FR")


def test_e4_reading_rule():
    def site(verdicts: dict[int, list[str]]) -> dict[str, Any]:
        return {"contrasts": [{"family": "F", "n": n, "verdict": v} for n, vs in verdicts.items() for v in vs]}

    good = {1: ["unresolved"], 2: ["adapts", "ties"], 4: ["adapts"]}
    sites = {f"s{i}": site(good) for i in range(6)}
    sites["s6"] = site({1: ["unresolved"], 2: ["unresolved"], 4: ["adapts"]})
    sites["s7"] = site({1: ["adapts"], 2: ["unresolved"], 4: ["adapts", "hurts"]})
    sm = analysis_e4.summary(sites, (1, 2, 4), 8)
    assert sm["per_n"]["1"]["meets_rule"] is False  # 1 site benefits
    assert sm["per_n"]["2"]["meets_rule"] is True and sm["recommended_n"] == 2
    assert sm["per_n"]["4"]["sites_hurt"] == ["s7"] and sm["per_n"]["4"]["meets_rule"] is False
    assert analysis_e4.summary(dict(list(sites.items())[:7]), (1, 2, 4), 8)["recommended_n"] is None  # a site missing
