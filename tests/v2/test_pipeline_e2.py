"""E2 (leave one site out) on synthetic sites (CPU): site-agnostic features, calibration, folds, pipeline, families."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from beammgmt.v2.data.table import FrameTable, pool
from beammgmt.v2.pipeline import analysis, analysis_e2, runner_e2
from beammgmt.v2.pipeline.features import make_windows
from beammgmt.v2.pipeline.folds_e2 import check_loso, make_loso_folds
from beammgmt.v2.pipeline.runner import save_scores
from beammgmt.v2.pipeline.runner_e2 import E2Config, run_all, score_path
from beammgmt.v2.pipeline.siteagnostic import (
    A_CODEBOOK,
    build_site_features,
    fit_calibration,
    rotate_positions,
    traffic_reference,
)

NB, N_PASS, N_FR = 64, 8, 30
SITE_THETA = {"A": 40.0, "B": 150.0, "C": 255.0}  # true boresight bearings (deg)


def synthetic_site(make_table, base: int, theta_deg: float, seed: int) -> FrameTable:
    rng = np.random.default_rng(seed)
    tab = make_table({base + p: list(np.arange(N_FR) * 0.1) for p in range(1, N_PASS + 1)}, num_beams=NB)
    n = len(tab)
    th = np.deg2rad(theta_deg)
    beta = th + np.tile(np.linspace(-0.7, 0.7, N_FR), N_PASS) + rng.normal(0, 0.003, n)
    r = np.repeat(rng.uniform(10, 40, N_PASS), N_FR)
    tab.pos_causal = np.column_stack([r * np.sin(beta), r * np.cos(beta)])
    best = np.clip(np.round(A_CODEBOOK * np.sin(beta - th) + 31.5), 0, NB - 1)
    p = np.exp(-0.5 * ((np.arange(NB)[None] - best[:, None]) / 2.0) ** 2) + 0.01 * rng.random((n, NB))
    tab.powers = p.astype(np.float32)
    tab.beam = p.argmax(1).astype(np.int64)
    return tab


@pytest.fixture
def sites(make_table) -> dict[str, FrameTable]:
    return {s: synthetic_site(make_table, 1_000_000 * (i + 1), th, i) for i, (s, th) in enumerate(SITE_THETA.items())}


def _circ(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def test_calibration_recovers_known_theta():
    rng = np.random.default_rng(0)
    for theta_deg, b0 in ((10.0, 31.5), (200.0, 28.0), (-80.0, 33.0)):
        beta = np.deg2rad(theta_deg) + rng.uniform(-0.6, 0.6, 200)
        beam = A_CODEBOOK * np.sin(beta - np.deg2rad(theta_deg)) + b0 + rng.normal(0, 0.5, 200)
        theta, b, rmse = fit_calibration(beta, beam)
        # theta and b trade off along a narrow arc, so theta alone is good to a few degrees and the codebook-centre
        # bearing theta + asin((31.5 - b) / a) is the stable estimate (the true centre bearing is theta0 + asin((31.5 - b0) / a))
        assert _circ(np.degrees(theta), theta_deg) < 3.0 and abs(b - b0) < 3.0 and rmse < 1.0
        centre = np.degrees(theta + np.arcsin((31.5 - b) / A_CODEBOOK))
        truth = theta_deg + np.degrees(np.arcsin((31.5 - b0) / A_CODEBOOK))
        assert _circ(centre, truth) < 1.0
    with pytest.raises(ValueError):
        fit_calibration(np.zeros(2), np.zeros(2))


def test_site_features_use_each_sites_own_first_pass_and_direction(sites):
    pooled = pool(list(sites.values()))
    site_of_frame = np.repeat(list(sites), [len(t) for t in sites.values()])
    sf = build_site_features(pooled, site_of_frame)
    for s, th in SITE_THETA.items():
        assert _circ(sf.calibrations[s].boresight_deg, th) < 2.0  # recovers the true boresight
        assert sf.first_pass[s] == int(sites[s].pass_uid.min())  # first pass in time = lowest uid of THAT site
        assert _circ(sf.references_deg[s], th) < 5.0  # mean traffic direction ~ the boresight here
    # calibrated bearings are relative to the boresight: centred on 0 at every site
    rows = site_of_frame == "B"
    pos = sf.pos_calibrated[rows]
    assert abs(np.degrees(np.arctan2(pos[:, 0], pos[:, 1])).mean()) < 3.0
    # rotation keeps range and shifts bearing by exactly the reference
    p = np.array([[3.0, 4.0], [0.0, 5.0]])
    q = rotate_positions(p, np.ones(2, bool), np.deg2rad(30.0))
    np.testing.assert_allclose(np.hypot(*q.T), [5.0, 5.0])
    np.testing.assert_allclose(np.arctan2(q[:, 0], q[:, 1]), np.arctan2(p[:, 0], p[:, 1]) - np.deg2rad(30.0))
    assert traffic_reference(p, np.ones(2, bool)) == pytest.approx(np.mean(np.arctan2(p[:, 0], p[:, 1])), abs=0.2)
    # no site's features depend on the other sites: dropping site C leaves A and B identical
    pool_ab = pool([sites["A"], sites["B"]])
    sf_ab = build_site_features(pool_ab, np.repeat(["A", "B"], [len(sites["A"]), len(sites["B"])]))
    np.testing.assert_array_equal(sf_ab.pos_calibrated, sf.pos_calibrated[: len(pool_ab)])
    np.testing.assert_array_equal(sf_ab.pos_zero_shot, sf.pos_zero_shot[: len(pool_ab)])


def test_loso_folds_never_touch_the_held_out_site_and_drop_the_calibration_pass(sites):
    pooled = pool(list(sites.values()))
    site_of_frame = np.repeat(list(sites), [len(t) for t in sites.values()])
    sf = build_site_features(pooled, site_of_frame)
    ws = make_windows(pooled, 0.5)
    sw = site_of_frame[ws.t_idx]
    held = list(sites)
    folds = make_loso_folds(ws, sw, held, sf.first_pass)
    check_loso(ws, sw, folds, held, sf.first_pass)
    pid = ws.pass_ids
    for fd, s in zip(folds, held, strict=True):
        for idx in (fd.train, fd.fit, fd.select):
            assert not (sw[idx] == s).any()
        assert (sw[fd.test] == s).all() and not (pid[fd.test] == sf.first_pass[s]).any()
        assert set(np.flatnonzero((sw == s) & (pid != sf.first_pass[s])).tolist()) == set(fd.test.tolist())
        # budget selection is stratified by site: every training site contributes select passes
        assert {str(sw[i]) for i in fd.select} == set(held) - {s}
        assert not set(pid[fd.fit].tolist()) & set(pid[fd.select].tolist())
    bad = make_loso_folds(ws, sw, held, sf.first_pass)
    bad[0].select = np.concatenate([bad[0].select, bad[0].test[:1]])
    with pytest.raises(AssertionError):
        check_loso(ws, sw, bad, held, sf.first_pass)
    bad = make_loso_folds(ws, sw, held, sf.first_pass)
    bad[1].test = np.concatenate([bad[1].test, np.flatnonzero(pid == sf.first_pass[held[1]])[:1]])
    with pytest.raises(AssertionError):
        check_loso(ws, sw, bad, held, sf.first_pass)


def _fake_e1(root: Path, tab: FrameTable, site: str, h: float, rng: np.random.Generator) -> None:
    ws = make_windows(tab, h)
    pos = np.arange(len(ws))
    p = root / site / f"scores_tf_beam_gps_h{h:.1f}.npz"
    save_scores(p, rng.random((2, len(pos), NB)), pos, np.zeros(len(pos), np.int64), np.arange(2), ws)


def test_pipeline_scores_the_same_frames_for_all_predictors_and_never_trains_on_the_held_out_site(
    sites, tmp_path: Path, monkeypatch,
):
    calls: list[Any] = []
    orig = runner_e2.run_learned

    def spy(name: str, inp: Any, folds: Any, *a: Any, **k: Any) -> Any:
        calls.append((len(inp), folds))
        return orig(name, inp, folds, *a, **k)

    monkeypatch.setattr(runner_e2, "run_learned", spy)
    e1 = tmp_path / "e1"
    rng = np.random.default_rng(3)
    horizons = (0.1, 0.5, 1.0, 2.0)
    for s in ("A", "B"):  # C has no E1 file: family G must be skipped there, not fail
        for h in horizons:
            _fake_e1(e1, sites[s], s, h, rng)
    cfg = E2Config(out_dir=tmp_path / "e2", sites=("A", "B", "C"), pool_sites=("A", "B", "C"), horizons=horizons,
                   device="cpu", n_seeds=2, budget_grid=(1, 2), e1_dir=e1, tables=sites)
    results = run_all(cfg, tmp_path / "draft.md")
    u = runner_e2.build_universe(cfg)
    site_by_len = {}
    for h in horizons:
        hz = runner_e2.build_horizon(u, h)
        site_by_len[len(hz.ws)] = hz.site_of_window
        for s in "ABC":
            expect = np.flatnonzero((hz.site_of_window == s) & (hz.ws.pass_ids != u.features.first_pass[s]))
            for m in (*runner_e2.MODELS, "gbm"):
                z = np.load(score_path(cfg, s, m, h))
                np.testing.assert_array_equal(np.sort(z["window_pos"]), expect)  # same frames, each once
                assert z["scores"].shape == (2 if m != "gbm" else 1, len(expect), NB) and np.isfinite(z["scores"]).all()
                assert not (z["pass_uid"] == u.features.first_pass[s]).any()  # calibration pass never scored
                assert (z["pass_uid"] // 1_000_000 == "ABC".index(s) + 1).all()
    # the held-out site is in no training, fit or budget-selection set of the learned models
    assert calls
    for n_win, folds in calls:
        sw = site_by_len[n_win]
        for fd in folds:
            for idx in (fd.train, fd.fit, fd.select):
                assert (sw[idx] != sw[fd.test[0]]).all()
    fam = {s: {c["family"] for c in results["sites"][s]["contrasts"]} for s in "ABC"}
    assert fam["A"] == fam["B"] == {"T", "G", "S"} and fam["C"] == {"T", "S"}  # G skipped without an E1 file
    for s in "AB":
        n = {f: sum(c["family"] == f for c in results["sites"][s]["contrasts"]) for f in "TGS"}
        assert n == {"T": 12, "G": 12, "S": 36}
        assert all(c["family_size"] == analysis_e2.FAMILY_SIZES[c["family"]] for c in results["sites"][s]["contrasts"])
    san = results["sanity"]
    assert san and all(abs(r["full_sweep_db"]) < 1e-9 and r["hold_k1_db"] == pytest.approx(r["hold_k1_db_standalone"]) for r in san)
    assert set(results["calibration"]) == {"A", "B", "C"}
    assert (tmp_path / "e2" / "e2_results.json").exists() and (tmp_path / "draft.md").read_text(encoding="utf-8").startswith("# E2")
    # resume: finished units are not recomputed
    before = {p: p.stat().st_mtime_ns for p in (tmp_path / "e2").glob("**/scores_*.npz")}
    run_all(cfg, None)
    assert before == {p: p.stat().st_mtime_ns for p in (tmp_path / "e2").glob("**/scores_*.npz")}


def _fake_data(rng: np.random.Generator, h: float) -> analysis.HorizonData:
    n = 400
    powers = rng.random((n, NB)).astype(np.float32) + 0.05
    groups = np.repeat(np.arange(20), 20)
    names = ("tf_beam", analysis_e2.ZS, analysis_e2.CAL, analysis_e2.E1REF, "gbm", "hold")
    rk = {m: [np.argsort(-rng.random((n, NB)), axis=1) for _ in range(2 if m.startswith(("tf", "e1")) else 1)] for m in names}
    return analysis.HorizonData(h, powers, groups, np.ones(n, bool), rk, {}, n, 0.0)


def test_contrast_family_sizes_match_the_spec():
    specs = analysis_e2.contrast_specs()
    assert [sum(s.family == f for s in specs) for f in "TGS"] == [12, 12, 36]
    hk = {(h, k) for h in (0.1, 0.5, 1.0, 2.0) for k in (1, 3, 5)}
    assert {(s.horizon, s.k) for s in specs if s.family == "T"} == hk == {(s.horizon, s.k) for s in specs if s.family == "G"}
    assert all(s.a == analysis_e2.CAL and s.b == "hold" for s in specs if s.family == "T")
    assert all(s.a == analysis_e2.CAL and s.b == analysis_e2.E1REF for s in specs if s.family == "G")
    assert {(s.a, s.b) for s in specs if s.family == "S"} == {
        (analysis_e2.CAL, analysis_e2.ZS), ("tf_beam", "hold"), (analysis_e2.CAL, "gbm")}
    rng = np.random.default_rng(1)
    data = {h: _fake_data(rng, h) for h in analysis.HORIZONS}
    rows = analysis_e2.run_contrasts("S34", data, data)
    assert [sum(r["family"] == f for r in rows) for f in "TGS"] == [12, 12, 36]
    allowed = {"transfers", "worse", "ties", "unresolved", "better", "no measurable gap", "gap", "cal better"}
    for r in rows:
        assert r["p_holm"] >= r["p"] - 1e-12 and r["verdict"] in allowed and r["n_passes"] == 20
    assert not [r for r in analysis_e2.run_contrasts("S34", data, {}) if r["family"] == "G"]  # no E1 -> no family G


def test_e2b_calibrates_each_scenario_and_drops_each_scenarios_first_pass(make_table):
    """E2b: a site of two scenarios with different array orientations gets two calibrations, two excluded passes."""
    a1 = synthetic_site(make_table, 1_000_000, 40.0, 0)
    a2 = synthetic_site(make_table, 2_000_000, 200.0, 1)  # same site, other scenario, rotated array
    b = synthetic_site(make_table, 3_000_000, 150.0, 2)
    a1.scenario[:], a2.scenario[:], b.scenario[:] = "SA1", "SA2", "SB"
    pooled = pool([a1, a2, b])
    site_of_frame = np.repeat(["A", "A", "B"], [len(a1), len(a2), len(b)])
    sf = build_site_features(pooled, site_of_frame, pooled.scenario)
    assert set(sf.calibrations) == {"SA1", "SA2", "SB"} and sf.unit_site == {"SA1": "A", "SA2": "A", "SB": "B"}
    for unit, th in (("SA1", 40.0), ("SA2", 200.0), ("SB", 150.0)):
        assert _circ(sf.calibrations[unit].boresight_deg, th) < 2.0
    assert sf.cal_passes == {"A": (1_000_001, 2_000_001), "B": (3_000_001,)}
    ws = make_windows(pooled, 0.5)
    sw = site_of_frame[ws.t_idx]
    folds = make_loso_folds(ws, sw, ["A", "B"], sf.cal_passes)
    check_loso(ws, sw, folds, ["A", "B"], sf.cal_passes)
    assert not np.isin(ws.pass_ids[folds[0].test], [1_000_001, 2_000_001]).any()
    assert {1_000_002, 2_000_002} <= set(ws.pass_ids[folds[0].test].tolist())
    # per-site calibration (E2) of the same pool: one unit per site, an int pass as before
    sf2 = build_site_features(pooled, site_of_frame)
    assert sf2.cal_passes == {"A": 1_000_001, "B": 3_000_001} and sf2.first_pass == sf2.cal_passes
    with pytest.raises(ValueError):
        build_site_features(pooled, site_of_frame, np.full(len(pooled), "ONE"))


def test_e2b_site_list_matches_the_preregistration():
    from beammgmt.v2.pipeline.sites import E2B_FLAGGED, SITES, SITES_E2B

    assert {s: v.scenarios for s, v in SITES_E2B.items()} == {
        "tempe_s31": ("S1", "S2", "S31"), "tempe_s3_s4": ("S3", "S4"), "tempe_s5": ("S5",), "tempe_s6": ("S6",),
        "az_s7": ("S7",), "tempe_mcallister_s8s9": ("S8", "S9"), "S32+S33": ("S32", "S33"), "S34": ("S34",)}
    assert set(E2B_FLAGGED) == {"tempe_s3_s4", "az_s7"}
    assert list(SITES) == ["S9", "S31", "S32+S33", "S34"]  # E1/E2/E3 site list untouched
