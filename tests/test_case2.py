"""BM-Case2 pieces: Set B patterns, causal RSRP inputs (no future, no true beam), closed-loop accounting."""

import numpy as np
import pytest
import torch
from test_deepsense6g import NUM_BEAMS, _write_scenario

from beammgmt.data.case2 import Case2Batches, case2_set_b, rsrp_features
from beammgmt.data.deepsense6g import DeepSense6GBeamDataset
from beammgmt.eval.case2 import closed_loop, closed_loop_summary, floor_unmeasured, refine_window, setb_argmax_logits
from beammgmt.models.case2 import Case2BeamTransformer


# ---------------------------------------------------------------- Set B patterns
def test_uniform_set_b_matches_case1_and_is_even():
    assert case2_set_b(64, 8).tolist() == [4, 12, 20, 28, 36, 44, 52, 60]
    s16 = case2_set_b(64, 16)
    assert s16.tolist()[:3] == [2, 6, 10] and len(s16) == 16 and set(np.diff(s16)) == {4}


def test_aligned_random_and_non_dividing_patterns():
    assert case2_set_b(64, 8, "aligned").tolist() == [0, 8, 16, 24, 32, 40, 48, 56]
    r1, r2 = case2_set_b(64, 16, "random", seed=3), case2_set_b(64, 16, "random", seed=3)
    assert np.array_equal(r1, r2) and len(np.unique(r1)) == 16 and np.all(np.diff(r1) > 0)
    assert not np.array_equal(r1, case2_set_b(64, 16, "random", seed=4))
    s12 = case2_set_b(64, 12)
    assert len(np.unique(s12)) == 12 and s12.min() >= 0 and s12.max() < 64
    with pytest.raises(ValueError):
        case2_set_b(64, 8, "zigzag")


def test_rsrp_features_read_only_set_b_and_clip():
    rng = np.random.default_rng(0)
    powers = rng.uniform(0.1, 1.0, size=(5, 64)).astype(np.float32)
    set_b = case2_set_b(64, 8)
    f = rsrp_features(powers, set_b, floor=0.1)
    assert f.shape == (5, 8)
    powers2 = powers.copy()
    others = np.setdiff1d(np.arange(64), set_b)
    powers2[:, others] *= 50  # beams outside Set B are not measured: must not change the input
    assert np.array_equal(rsrp_features(powers2, set_b, 0.1), f)
    powers2[:, set_b[0]] = 0.0  # unmeasured beam -> lower clip
    assert np.allclose(rsrp_features(powers2, set_b, 0.1)[:, 0], -3.0 / 5.0)


# ---------------------------------------------------------------- no future leakage
@pytest.fixture
def scenario(tmp_path):
    _write_scenario(tmp_path, [12, 9, 15, 10], np.random.default_rng(1))
    return DeepSense6GBeamDataset(scenario_dir=str(tmp_path), num_beams=NUM_BEAMS, seq_len=4, horizon=3, cache_dir=None)


def _inputs(ds, rsrp, idx):
    loader = Case2Batches(ds, idx, batch_size=5, shuffle=False, device="cpu", rsrp=rsrp)
    xs, ys = zip(*loader)
    return {k: torch.cat([x[k] for x in xs]) for k in xs[0]}, torch.cat(ys)


def test_case2_inputs_have_no_true_beam_and_no_future(scenario):
    ds = scenario
    set_b = case2_set_b(NUM_BEAMS, 4)
    idx = np.arange(len(ds))
    rsrp = rsrp_features(ds.powers, set_b, floor=0.05)
    x, y = _inputs(ds, rsrp, idx)
    assert set(x) == {"rsrp"}  # the true beam history is never served
    assert torch.equal(y, torch.from_numpy(ds.beams[ds.target_index]))
    # every history step lies strictly before the target, inside the same pass
    steps = ds.window_starts[:, None] + np.arange(ds.seq_len)
    assert (steps.max(axis=1) < ds.target_index).all()
    assert (ds.seq_index[steps] == ds.seq_index[ds.target_index][:, None]).all()
    # rewrite every sample from each window's first post-history step on: that window's input must not move
    for i in (0, 5, len(ds) - 1):
        cut = ds.window_starts[i] + ds.seq_len
        powers = ds.powers.copy()
        powers[cut:] = np.random.default_rng(i).uniform(0, 1, size=powers[cut:].shape)
        x2, _ = _inputs(ds, rsrp_features(powers, set_b, floor=0.05), np.array([i]))
        assert torch.equal(x2["rsrp"][0], x["rsrp"][i])
    with pytest.raises(ValueError):
        Case2Batches(ds, idx, 5, False, "cpu", rsrp, inputs=("rsrp", "beam"))


def test_case2_model_refuses_beam_and_runs():
    with pytest.raises(ValueError):
        Case2BeamTransformer(64, ("rsrp", "beam"))
    with pytest.raises(ValueError):
        Case2BeamTransformer(64, ("gps",))
    b, t = 3, 8
    m1 = Case2BeamTransformer(64, ("rsrp",), rsrp_dim=16, max_seq_len=t, norm_first=True, token_norm=True)
    assert not hasattr(m1, "gps_encoder") and set(m1.modality_embedding) == {"rsrp"}
    x = {"rsrp": torch.randn(b, t, 16), "beam": torch.randint(0, 64, (b, t))}
    out = m1(x)
    x["beam"] = torch.randint(0, 64, (b, t))
    m1.eval()
    assert out.shape == (b, 64) and torch.equal(m1(x), m1({"rsrp": x["rsrp"]}))  # "beam" is never read
    m3 = Case2BeamTransformer(64, ("rsrp", "gps", "image"), rsrp_dim=8, max_seq_len=t, gps_dim=17, image_width_bins=1,
                              image_feature_dim=64, norm_first=True, token_norm=True)
    y = m3({"rsrp": torch.randn(b, t, 8), "gps": torch.randn(b, t, 17), "image": torch.randn(b, t, 1, 64)})
    assert y.shape == (b, 64)


# ---------------------------------------------------------------- closed-loop accounting
def _powers(best: list[int], n=64):
    """Linear powers with a parabolic dB profile peaking at each row's `best` beam (0.1 dB per beam^2)."""
    beams = torch.arange(n).float()
    return torch.stack([10 ** (-0.01 * (beams - b) ** 2) for b in best])


def test_closed_loop_counts_k_plus_m_and_excludes_set_b():
    set_b = case2_set_b(64, 8)  # 4, 12, ..., 60
    powers = _powers([30, 12])
    logits = torch.zeros(2, 64)
    logits[:, set_b] = 10.0  # model ranks Set B beams first: they must not use up the M extra measurements
    logits[0, 30] = 5.0
    logits[1, 40] = 5.0
    for m in (0, 1, 2, 4):
        loss, count, _ = closed_loop(logits if m else None, powers, set_b, m)
        assert count.tolist() == [8 + m, 8 + m]
    loss, _, served = closed_loop(logits, powers, set_b, 1)
    assert served.tolist() == [30, 12] and torch.allclose(loss, torch.zeros(2))  # 12 is in Set B
    loss0, _, served0 = closed_loop(None, powers, set_b, 0)
    assert served0[0].item() == 28 and loss0[0].item() == pytest.approx(0.4, abs=1e-4)  # 2 beams off: 0.1 * 4 dB
    s = closed_loop_summary(logits, powers, set_b, {"all": torch.ones(2, dtype=torch.bool)}, ms=(0, 2))
    assert s["cl_m2"]["all"]["beams_per_step"] == 10 and s["cl_m2"]["all"]["overhead"] == pytest.approx(10 / 64)


def test_refine_window_count_and_edges():
    set_b = case2_set_b(64, 8)
    powers = _powers([31, 1])
    loss, count, served = refine_window(torch.tensor([28, 0]), powers, set_b, radius=4)
    assert count[0].item() == 8 + 8  # 24..32 minus the Set B beam 28
    assert count[1].item() == 8 + 4  # 0..4 clipped at the edge, beam 4 already in Set B
    assert served.tolist() == [31, 1] and torch.allclose(loss, torch.zeros(2))


def test_setb_argmax_and_floor_unmeasured():
    set_b = case2_set_b(64, 8)
    powers = _powers([30])
    assert setb_argmax_logits(powers, set_b).argmax(1).item() == 28
    raw = np.array([[0.0, 0.2, 0.5], [0.0, 0.0, 0.0]])
    np.testing.assert_allclose(floor_unmeasured(raw), [[0.2, 0.2, 0.5], [1.0, 1.0, 1.0]])
