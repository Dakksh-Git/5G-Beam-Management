"""E3 (model improvements): control path bit-identical, arm components, family sizes, frame matching (CPU, synthetic)."""

from pathlib import Path

import numpy as np
import pytest
import torch
from e3_probe import control_probe
from test_pipeline_e1 import NB, synthetic_site

from beammgmt.v2.models.zoo import (
    A3_DROPOUT,
    A3_WEIGHT_DECAY,
    ANGLE_FREQS,
    ARM_NAMES,
    AngleBeamEmbedding,
    build_model,
)
from beammgmt.v2.pipeline import analysis, analysis_e3
from beammgmt.v2.pipeline.features import build_inputs, make_windows, to_window_table
from beammgmt.v2.pipeline.fit import WEIGHT_DECAY, arm_weight_decay, dB_loss_table
from beammgmt.v2.pipeline.folds import make_folds
from beammgmt.v2.pipeline.runner import RunConfig, run_all
from beammgmt.v2.pipeline.runner_e3 import E3Config, arm_grid, check_frames_match
from beammgmt.v2.pipeline.runner_e3 import analyse as analyse_e3
from beammgmt.v2.pipeline.runner_e3 import run_all as run_e3
from beammgmt.v2.train.batched import BatchedTrainer

GOLDEN = Path(__file__).parent / "golden_e3_control.npz"


def test_control_path_is_bit_identical_to_pre_e3_code():
    """The golden file was written by the probe on the code before any E3 change."""
    now = control_probe()
    gold = np.load(GOLDEN)
    # Bit-identical at the CPU thread count the golden file was written with; across thread counts float32
    # reductions differ in the last bits (up to 6e-7 seen with OMP_NUM_THREADS=2), so allow 1e-5 absolute.
    # A real change to the control path (e.g. an arm hook leaking in) moves these by orders of magnitude more.
    for k in ("logits", "train_loss", "final_select_loss"):
        np.testing.assert_allclose(np.nan_to_num(now[k]), np.nan_to_num(gold[k]), rtol=0, atol=1e-5, err_msg=k)


def test_arm_none_builds_the_e1_model_and_arm_hooks_do_not_touch_it():
    a = build_model("tf_beam_gps", NB, 8, 4, seed=3)
    b = build_model("tf_beam_gps", NB, 8, 4, seed=3, arm=None)
    assert list(a.state_dict()) == list(b.state_dict())
    for k, v in a.state_dict().items():
        assert torch.equal(v, b.state_dict()[k])
    assert not isinstance(a.beam_embedding, AngleBeamEmbedding)
    assert arm_weight_decay(None) == WEIGHT_DECAY


def test_a1_encoding_shapes_and_smooth_adjacent_beams():
    emb = AngleBeamEmbedding(NB, 64)
    beams = torch.arange(NB).reshape(1, NB)
    f = emb.features(beams)
    assert f.shape == (1, NB, 2 * ANGLE_FREQS + 1)
    assert emb(beams).shape == (1, NB, 64)
    sin_cos = f[0, :, : 2 * ANGLE_FREQS]
    step = (sin_cos[1:] - sin_cos[:-1]).norm(dim=1)
    assert (step > 0).all()  # adjacent beams are distinguishable
    # ... and differ smoothly: the distance grows with the beam separation for small separations
    d = [(sin_cos[s:] - sin_cos[:-s]).norm(dim=1).mean().item() for s in (1, 2, 3, 4)]
    assert d == sorted(d)
    assert step.max() < 1.2 * step.min() * 10  # no jumps between neighbours
    # delta channel: 0 at the oldest step, u_t - u_(t-1) afterwards
    h = torch.tensor([[0, 63, 63, 32]])
    delta = emb.features(h)[0, :, -1]
    np.testing.assert_allclose(delta.numpy(), [0.0, 2.0, 0.0, -2 * 31 / 63], atol=1e-6)


@pytest.mark.parametrize("arm", ARM_NAMES)
def test_arm_models_forward_with_and_without_gps(arm):
    m = build_model("tf_beam_gps", NB, 8, 4, seed=0, arm=arm)
    x = {"beam": torch.randint(0, NB, (5, 8)), "gps": torch.randn(5, 8, 4)}
    assert m(x).shape == (5, NB)
    assert isinstance(m.beam_embedding, AngleBeamEmbedding) == (arm in ("a1", "a4"))


def test_a2_loss_equals_hand_computation_and_gradient_flows():
    logits = torch.tensor([[[2.0, 0.0, -1.0], [0.0, 1.0, 0.0]]], requires_grad=True)  # (M=1, B=2, K=3)
    tgt = torch.tensor([[0, 1]])
    loss_rows = torch.tensor([[[0.0, 3.0, 6.0], [2.0, 0.0, 4.0]]])
    w = torch.tensor([[1.0, 1.0]])
    mean, total = BatchedTrainer._expected_db_loss(logits, tgt, w, loss_rows, 0.1)
    exp = 0.0
    for b in range(2):
        p = torch.softmax(logits[0, b].detach(), 0)
        ce = -torch.log(p[tgt[0, b]])
        exp += float((p * loss_rows[0, b]).sum() + 0.1 * ce)
    assert total.item() == pytest.approx(exp, rel=1e-6) and mean.item() == pytest.approx(exp / 2, rel=1e-6)
    mean.sum().backward()
    assert logits.grad is not None and logits.grad.abs().sum() > 0
    # a masked sample contributes nothing
    _, tot_masked = BatchedTrainer._expected_db_loss(logits.detach(), tgt, torch.tensor([[1.0, 0.0]]), loss_rows, 0.1)
    p0 = torch.softmax(logits[0, 0].detach(), 0)
    assert tot_masked.item() == pytest.approx(float((p0 * loss_rows[0, 0]).sum() - 0.1 * torch.log(p0[0])), rel=1e-6)


def test_dB_loss_table_uses_the_floor_rule():
    p = np.array([[4.0, 1.0, 0.0, np.nan], [0.0, 0.0, 0.0, 0.0]], np.float32)
    t = dB_loss_table(p)
    np.testing.assert_allclose(t[0], [0.0, 10 * np.log10(4), 10 * np.log10(4), 10 * np.log10(4)], atol=1e-5)  # floor = 1.0
    assert (t[1] == 0).all() and np.isfinite(t).all()  # no measured beam: no loss defined, 0
    assert t.dtype == np.float32


def test_a2_training_loss_falls_and_selection_stays_hard_ce(make_table):
    tab = synthetic_site(make_table)
    ws = make_windows(tab, 0.1)
    inp = build_inputs(ws)
    table = to_window_table(inp, ("beam", "gps"), "cpu")
    lt = torch.from_numpy(dB_loss_table(inp.powers))
    models = [build_model("tf_beam_gps", NB, 8, inp.gps_dim, seed=s, arm="a2") for s in (0, 1)]
    eng = BatchedTrainer(models, lr=1e-3, weight_decay=1e-4, grad_clip=1.0, device="cpu")
    idx = np.arange(len(ws))
    sel = idx[::7]
    tr = np.setdiff1d(idx, sel)
    res = eng.fit(table, [tr, tr], epochs=[6, 6], batch_size=64, seeds=[0, 1], select_sets=[sel, sel], loss_table=lt)
    assert (res.train_loss[-1] < res.train_loss[0]).all()
    assert np.isfinite(res.final_select_loss).all()
    ce = eng.predict(table, [sel, sel])  # the selection metric is the hard CE of predict()
    np.testing.assert_allclose(ce.numpy(), res.final_select_loss, rtol=1e-5)


def test_a3_config_is_applied():
    for arm in ("a3", "a4"):
        m = build_model("tf_beam_gps", NB, 8, 4, seed=0, arm=arm)
        assert {x.p for x in m.modules() if isinstance(x, torch.nn.Dropout)} == {A3_DROPOUT}
        assert arm_weight_decay(arm) == A3_WEIGHT_DECAY == 1e-2
    for arm in ("a1", "a2"):
        m = build_model("tf_beam_gps", NB, 8, 4, seed=0, arm=arm)
        assert {x.p for x in m.modules() if isinstance(x, torch.nn.Dropout)} == {0.1}
        assert arm_weight_decay(arm) == WEIGHT_DECAY
    assert arm_grid("S9", "a3") == arm_grid("S31", "a4") == (5, 10, 20, 40, 80)
    assert arm_grid("S34", "a3") == arm_grid("S32+S33", "a4") == (3, 5, 10, 20, 40, 80)
    assert arm_grid("S9", "a1") == arm_grid("S31", "a2") == (10, 20, 40, 80)
    assert arm_grid("S34", "a1") == arm_grid("S32+S33", "a2") == (5, 10, 20, 40, 80)


def _fake(rng: np.random.Generator, h: float, effect: bool = False) -> analysis_e3.E3Data:
    n = 400
    powers = rng.random((n, NB)).astype(np.float32) + 0.05
    groups = np.repeat(np.arange(20), 20)
    names = ["tf_beam_gps", *analysis_e3.ARMS]
    rk = {m: [np.argsort(-rng.random((n, NB)), axis=1) for _ in range(2)] for m in names}
    if effect:  # arms rank by the true power (better than the random control)
        for m in analysis_e3.ARMS:
            rk[m] = [np.argsort(-powers, axis=1) for _ in range(2)]
    base = analysis.HorizonData(h, powers, groups, np.ones(n, bool), rk, {}, n, 0.0)
    return analysis_e3.E3Data(base, np.full(n, 8), 8)


def test_family_sizes_are_12_per_arm_and_site():
    rng = np.random.default_rng(1)
    data = {h: _fake(rng, h) for h in analysis.HORIZONS}
    rows = analysis_e3.run_arm_contrasts("S34", data)
    fams = ("A1", "A2", "A3", "A4")
    assert {f: sum(r["family"] == f for r in rows) for f in fams} == {f: 12 for f in fams}
    for arm in fams:
        fam = [r for r in rows if r["family"] == arm]
        assert {(r["horizon"], r["k"]) for r in fam} == {(h, k) for h in analysis.HORIZONS for k in (1, 2, 4)}
        assert all(r["b"] == "tf_beam_gps" and r["a"] == arm.lower() and r["family_size"] == 12 for r in fam)
        assert all(r["p_holm"] >= r["p"] - 1e-12 for r in fam)
    assert len(analysis_e3.run_context("S34", data)) == 12


def test_negligible_flag_and_adoption_rule():
    rng = np.random.default_rng(2)
    data = {h: _fake(rng, h, effect=True) for h in analysis.HORIZONS}
    rows = analysis_e3.run_arm_contrasts("S34", data)
    assert any(r["improves"] for r in rows) and not any(r["worse"] for r in rows)
    fake = {"improves": True, "worse": False, "negligible": True, "family": "A1", "horizon": 0.1, "k": 1}
    ok = {"improves": True, "worse": False, "negligible": False, "family": "A2", "horizon": 0.1, "k": 1}
    bad = {"improves": False, "worse": True, "negligible": False, "family": "A2", "horizon": 0.5, "k": 1}
    three = {s: [fake, ok] for s in ("S9", "S31", "S34")}
    ad = analysis_e3.adoption(three)
    assert ad["a1"]["adopted"] and not ad["a1"]["adopted_excluding_negligible"] and ad["a2"]["adopted_excluding_negligible"]
    assert not ad["a1"]["complete"]
    three["S9"] = [ok, bad]
    ad = analysis_e3.adoption(three)
    assert not ad["a2"]["adopted"] and ad["a2"]["significantly_worse_cells"] == [("S9", 0.5, 1)]  # never worse anywhere
    two = {s: [ok] for s in ("S9", "S31")}
    assert not analysis_e3.adoption(two)["a2"]["adopted"]  # needs >= 3 sites


def test_frame_matching_to_the_control_is_enforced():
    ctrl = {"window_pos": np.arange(10), "t_idx": np.arange(10) + 5, "target_idx": np.arange(10) + 6}
    same = {k: v.copy() for k, v in ctrl.items()}
    np.testing.assert_array_equal(check_frames_match(ctrl, same, strict=True), np.arange(10))
    bad = {k: v.copy() for k, v in ctrl.items()}
    bad["target_idx"][3] += 1
    with pytest.raises(AssertionError):
        check_frames_match(ctrl, bad, strict=True)
    partial = {k: v[:6].copy() for k, v in ctrl.items()}
    with pytest.raises(AssertionError):
        check_frames_match(ctrl, partial, strict=True)
    assert len(check_frames_match(ctrl, partial, strict=False)) == 6
    shifted = {k: v.copy() for k, v in ctrl.items()}
    shifted["t_idx"] = shifted["t_idx"] + 1
    with pytest.raises(AssertionError):
        check_frames_match(ctrl, shifted, strict=False)


def test_pipeline_end_to_end_with_e1_control(make_table, tmp_path: Path):
    tab = synthetic_site(make_table)
    e1 = RunConfig(out_dir=tmp_path / "e1", sites=("S34",), horizons=(0.1,), models=("tf_beam_gps",), device="cpu",
                   n_folds=2, n_seeds=2, budget_override=(1, 2), baselines=False, tables={"S34": tab})
    run_all(e1, None)
    cfg = E3Config(out_dir=tmp_path / "e3", e1_dir=tmp_path / "e1", sites=("S34",), horizons=(0.1,), device="cpu",
                   n_folds=2, n_seeds=2, budget_override=(1, 2), tables={"S34": tab})
    res = run_e3(cfg, tmp_path / "draft.md")
    for arm in ARM_NAMES:
        z = np.load(tmp_path / "e3" / "S34" / f"scores_{arm}_h0.1.npz")
        assert z["scores"].shape[0] == 2 and np.isfinite(z["scores"]).all()
    ws = make_windows(tab, 0.1)
    expect = np.sort(np.concatenate([f.test for f in make_folds(ws)[:2]]))
    np.testing.assert_array_equal(np.sort(np.load(tmp_path / "e3" / "S34" / "scores_a2_h0.1.npz")["window_pos"]), expect)
    site = res["sites"]["S34"]
    assert len(site["contrasts"]) == 4 * 3  # 4 arms x (1 horizon present) x 3 K
    assert "tf_beam_gps" in site["horizons"]["0.1"]["models"] and set(res["adoption"]) == {"a1", "a2", "a3", "a4"}
    assert (tmp_path / "e3" / "e3_results.json").exists()
    assert (tmp_path / "draft.md").read_text(encoding="utf-8").startswith("# E3")
    # a missing control skips the contrast step (no crash)
    cfg2 = E3Config(out_dir=tmp_path / "e3", e1_dir=tmp_path / "nowhere", sites=("S34",), horizons=(0.1,), device="cpu",
                    n_folds=2, n_seeds=2, tables={"S34": tab})
    assert analyse_e3(cfg2, {"S34": tab})["sites"]["S34"]["contrasts"] == []
