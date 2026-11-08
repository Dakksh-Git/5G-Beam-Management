"""E1 pipeline on a synthetic site (CPU): features, folds, score files, resume, contrast families."""

from pathlib import Path

import numpy as np
import pytest
import torch

from beammgmt.v2.data.table import FrameTable
from beammgmt.v2.pipeline import analysis
from beammgmt.v2.pipeline.features import build_inputs, make_windows, to_window_table
from beammgmt.v2.pipeline.folds import check_no_leakage, make_folds
from beammgmt.v2.pipeline.runner import RunConfig, analyse, assemble, run_all, score_path
from beammgmt.v2.pipeline.sites import SEQ_LEN

N_PASS, N_FR, NB = 20, 30, 64


def synthetic_site(make_table, seed: int = 0) -> FrameTable:
    rng = np.random.default_rng(seed)
    passes = {1_000_001 + p: list(np.arange(N_FR) * 0.1) for p in range(N_PASS)}
    tab = make_table(passes, num_beams=NB)
    n = len(tab)
    x = np.tile(np.linspace(-30, 30, N_FR), N_PASS) + rng.normal(0, 0.5, n)
    y = np.repeat(rng.uniform(5, 40, N_PASS), N_FR)
    tab.pos_causal = np.column_stack([x, y])
    ang = np.arctan2(x, y)
    best = np.clip(((ang / 1.2 + 1) / 2 * (NB - 1)).round(), 0, NB - 1).astype(np.int64)
    p = np.exp(-0.5 * ((np.arange(NB)[None] - best[:, None]) / 3.0) ** 2) + 0.01 * rng.random((n, NB))
    tab.powers = p.astype(np.float32)
    tab.beam = p.argmax(1).astype(np.int64)
    return tab


def test_features_shapes_masks_and_targets(make_table):
    tab = synthetic_site(make_table)
    ws = make_windows(tab, 0.1)
    inp = build_inputs(ws)
    n = len(ws)
    assert inp.beam_hist.shape == (n, SEQ_LEN) and inp.steps.shape == (n, SEQ_LEN)
    assert inp.gps_side.shape == (len(tab) + 1, inp.gps_dim) and not inp.gps_side[-1].any()  # zero pad row
    pos_in_pass = ws.t_idx - (ws.t_idx // N_FR) * N_FR
    np.testing.assert_array_equal(inp.n_real, np.minimum(pos_in_pass + 1, SEQ_LEN))
    # newest step is the current frame; real steps are the contiguous preceding frames
    np.testing.assert_array_equal(inp.beam_hist[:, -1], tab.beam[ws.t_idx])
    for k in (0, 3, 20, n - 1):
        r = int(inp.n_real[k])
        np.testing.assert_array_equal(inp.steps[k, SEQ_LEN - r:], ws.t_idx[k] - np.arange(r - 1, -1, -1))
        assert (inp.steps[k, : SEQ_LEN - r] == len(tab)).all()  # padded steps read the all-zero row (valid flag 0)
        assert (inp.beam_hist[k, : SEQ_LEN - r] == inp.beam_hist[k, SEQ_LEN - r]).all()  # repeat first real beam
    np.testing.assert_array_equal(inp.target, tab.beam[ws.target_idx])
    assert (tab.pass_uid[ws.target_idx] == tab.pass_uid[ws.t_idx]).all()
    # engine table: gps-bearing model gets a dict, beam-only model the bare history
    t = to_window_table(inp, ("beam", "gps"), "cpu")
    x, y = t.gather(torch.arange(5))
    assert set(x) == {"beam", "gps"} and x["gps"].shape == (5, SEQ_LEN, inp.gps_dim) and y.shape == (5,)
    assert to_window_table(inp, ("beam",), "cpu").gather(torch.arange(5))[0].shape == (5, SEQ_LEN)


def test_folds_have_no_leakage(make_table):
    ws = make_windows(synthetic_site(make_table), 0.1)
    folds = make_folds(ws)
    assert len(folds) == 5
    check_no_leakage(ws, folds)
    pid = ws.pass_ids
    for fd in folds:
        assert not set(pid[fd.train]) & set(pid[fd.test])
        assert not set(pid[fd.fit]) & set(pid[fd.select]) and set(fd.select) <= set(fd.train)
    assert sorted(np.concatenate([f.test for f in folds]).tolist()) == list(range(len(ws)))  # each window tested once
    broken = make_folds(ws)
    broken[0].train = np.concatenate([broken[0].train, broken[0].test[:1]])
    with pytest.raises(AssertionError):
        check_no_leakage(ws, broken)


def test_pipeline_saves_every_test_frame_once_per_seed_and_resumes(make_table, tmp_path: Path):
    tab = synthetic_site(make_table)
    cfg = RunConfig(out_dir=tmp_path, sites=("S34",), horizons=(0.1,), models=("tf_gps", "tf_beam_gps"), device="cpu",
                    n_folds=2, n_seeds=2, budget_override=(1, 2), tables={"S34": tab})
    results = run_all(cfg, tmp_path / "draft.md")
    ws = make_windows(tab, 0.1)
    folds = make_folds(ws)[:2]
    expect = np.sort(np.concatenate([f.test for f in folds]))
    for m in ("tf_gps", "tf_beam_gps", "gbm", "gps_knn"):
        z = np.load(score_path(cfg, "S34", m, 0.1))
        s = 2 if m.startswith("tf") else 1
        assert z["scores"].shape == (s, len(expect), 64) and np.isfinite(z["scores"]).all()
        assert z["seed"].tolist() == list(range(s))
        np.testing.assert_array_equal(np.sort(z["window_pos"]), expect)  # every test window exactly once
        for f in (0, 1):  # a window is scored by the fold whose test set holds it
            assert set(z["window_pos"][z["fold"] == f].tolist()) == set(folds[f].test.tolist())
        np.testing.assert_array_equal(z["pass_uid"], ws.pass_ids[z["window_pos"]])
        np.testing.assert_array_equal(z["target_idx"], ws.target_idx[z["window_pos"]])
    z = np.load(score_path(cfg, "S34", "tf_gps", 0.1))
    assert z["budgets"].shape == (2,) and set(z["budgets"].tolist()) <= {1, 2} and z["select_loss"].shape == (2, 2)
    assert "0.1" in results["sites"]["S34"]["horizons"]
    models = results["sites"]["S34"]["horizons"]["0.1"]["models"]
    assert {"tf_gps", "tf_beam_gps", "gbm", "gps_knn", "full_sweep", "hold", "hier_8x8"} <= set(models)
    full = next(r for r in models["full_sweep"] if r["k"] == 1)
    assert full["mean_db_loss"] == pytest.approx(0.0, abs=1e-9)
    assert (tmp_path / "e1_results.json").exists()
    assert (tmp_path / "draft.md").read_text(encoding="utf-8").startswith("# E1")
    # resume: finished units are not recomputed
    mtimes = {p: p.stat().st_mtime_ns for p in tmp_path.glob("**/scores_*.npz")}
    run_all(cfg, None)
    assert mtimes == {p: p.stat().st_mtime_ns for p in tmp_path.glob("**/scores_*.npz")}
    d = assemble(cfg, "S34", 0.1, tab)
    assert d is not None and len(d.powers) == len(expect)
    assert analyse(cfg, {"S34": tab})["sites"]["S34"]["contrasts"]  # P and S rows exist even in a partial run


def _fake_data(rng: np.random.Generator, h: float) -> analysis.HorizonData:
    n = 400
    powers = rng.random((n, NB)).astype(np.float32) + 0.05
    groups = np.repeat(np.arange(20), 20)
    rk = {m: [np.argsort(-rng.random((n, NB)), axis=1) for _ in range(2 if m.startswith("tf") else 1)]
          for m in ("tf_gps", "tf_beam", "tf_beam_gps", "gbm", "hold")}
    return analysis.HorizonData(h, powers, groups, np.ones(n, bool), rk, {}, n, 0.0)


def test_contrast_family_sizes_match_the_spec():
    specs = analysis.contrast_specs()
    assert [sum(s.family == f for s in specs) for f in "PHS"] == [12, 4, 24]
    assert {(s.horizon, s.k) for s in specs if s.family == "P"} == {(h, k) for h in (0.1, 0.5, 1.0, 2.0) for k in (1, 2, 4)}
    assert all(s.a == "tf_beam_gps" and s.b == "gbm" for s in specs if s.family == "P")
    assert all(s.k == 1 and s.b == "hold" for s in specs if s.family == "H")
    rng = np.random.default_rng(1)
    data = {h: _fake_data(rng, h) for h in analysis.HORIZONS}
    rows = analysis.run_contrasts("S34", data)
    assert [sum(r["family"] == f for r in rows) for f in "PHS"] == [12, 4, 24]
    for r in rows:
        assert r["p_holm"] >= r["p"] - 1e-12 and r["verdict"] in {"win", "loss", "ties", "unresolved"}
        assert r["mde"] > 0 and r["n_passes"] == 20
