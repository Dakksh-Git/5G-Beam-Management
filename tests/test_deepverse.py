import numpy as np
import pandas as pd
import pytest

from beammgmt.data.deepverse import (
    DeepVerseBeamDataset,
    beam_angles_deg,
    beam_codebook,
    beam_powers,
    link_mask,
    local_azimuth_deg,
    reorient_beams,
    reorient_powers,
    spatial_frequency,
)
from beammgmt.data.splitting import kfold_indices

N_ANT, N_BEAMS = 16, 64


def _paths(phi_deg, theta_deg=90.0, power_dbm=-90.0, los=1.0, phase=0.0, toa=0.0):
    as_arr = lambda v: np.atleast_1d(np.asarray(v, dtype=np.float64))
    return {"power_dbm": as_arr(power_dbm), "dod_phi": as_arr(phi_deg), "dod_theta": as_arr(theta_deg),
            "los": as_arr(los), "phase_deg": as_arr(phase), "toa_s": as_arr(toa)}


@pytest.mark.parametrize("mode", ["angle", "sine"])
@pytest.mark.parametrize("beam", [0, 10, 31, 50, 63])
def test_codebook_gain_peaks_at_the_steered_angle(mode, beam):
    yaw = -45.04
    angles = beam_angles_deg(N_BEAMS, -45, 45, mode)
    cb = beam_codebook(N_ANT, N_BEAMS, -45, 45, mode)
    for combine in ("coherent", "incoherent", "los"):
        g = beam_powers(_paths(angles[beam] + yaw), cb, yaw, combine)
        assert g.argmax() == beam
        # full array gain N on the steered beam, path power -90 dBm = 1e-9 mW
        assert g[beam] == pytest.approx(N_ANT * 1e-9, rel=1e-6)


def test_codebook_is_unit_norm_and_spans_the_range():
    cb = beam_codebook(N_ANT, N_BEAMS, -45, 45)
    assert np.allclose(np.linalg.norm(cb, axis=1), 1.0)
    a = beam_angles_deg(N_BEAMS, -45, 45, "angle")
    assert a[0] == -45 and a[-1] == 45 and np.allclose(np.diff(a), 90 / 63)
    s = np.sin(np.radians(beam_angles_deg(N_BEAMS, -45, 45, "sine")))
    assert np.allclose(np.diff(s), np.diff(s)[0])
    assert np.allclose(beam_angles_deg(N_BEAMS, 45, -45), a[::-1])  # reversed span = mirrored order


@pytest.mark.parametrize("mode", ["angle", "sine"])
@pytest.mark.parametrize("shift", [-5, 3])
def test_physical_grid_shift_matches_index_shift(mode, shift):
    base = beam_angles_deg(N_BEAMS, 45, -45, mode)  # mirrored order
    moved = beam_angles_deg(N_BEAMS, 45, -45, mode, shift)
    inner = np.arange(max(0, shift), N_BEAMS + min(0, shift))
    assert np.allclose(moved[inner], base[inner - shift])
    cb, cb_moved = beam_codebook(N_ANT, N_BEAMS, 45, -45, mode), beam_codebook(N_ANT, N_BEAMS, 45, -45, mode, shift=shift)
    for b in (20, 30, 40):
        p = _paths(base[b])
        assert beam_powers(p, cb_moved, 0.0).argmax() == reorient_beams(np.array([beam_powers(p, cb, 0.0).argmax()]), N_BEAMS, shift=shift)[0]


def test_yaw_and_elevation_conventions():
    # broadside (local azimuth 0) is the global azimuth == yaw; zenith pi/2 is horizontal
    assert spatial_frequency(30.0, 90.0, 30.0) == pytest.approx(0.0)
    assert spatial_frequency(120.0, 90.0, 30.0) == pytest.approx(1.0)
    assert spatial_frequency(60.0, 30.0, 30.0) == pytest.approx(0.25)
    assert local_azimuth_deg(-170.0, 45.0) == pytest.approx(145.0)


def test_front_only_drops_paths_behind_the_array():
    yaw = 0.0
    cb = beam_codebook(N_ANT, N_BEAMS)
    behind = _paths(180.0 - 20.0)  # aliases onto +20 deg for a ULA
    assert beam_powers(behind, cb, yaw).max() > 0
    assert beam_powers(behind, cb, yaw, front_only=True).max() == 0


def test_batched_powers_match_per_scene_and_padding_is_ignored():
    rng = np.random.default_rng(0)
    cb = beam_codebook(N_ANT, N_BEAMS)
    scenes = [_paths(rng.uniform(-60, 60, 5), rng.uniform(80, 100, 5), rng.uniform(-120, -90, 5),
                     (np.arange(5) == 0).astype(float), rng.uniform(-180, 180, 5), rng.uniform(1e-7, 3e-7, 5))
              for _ in range(3)]
    batch = {k: np.full((3, 7), -np.inf if k == "power_dbm" else np.nan) for k in scenes[0]}
    for i, s in enumerate(scenes):
        for k in s:
            batch[k][i, :5] = s[k]
    freqs = np.arange(8) * 0.05e9 / 512
    for combine in ("coherent", "incoherent", "los"):
        got = beam_powers(batch, cb, 10.0, combine, subcarrier_freqs_hz=freqs)
        want = np.stack([beam_powers(s, cb, 10.0, combine, subcarrier_freqs_hz=freqs) for s in scenes])
        assert np.allclose(got, want)


def test_mirroring_and_shift_are_consistent_on_beams_and_powers():
    assert reorient_beams(np.array([0, 5, 63]), 64, mirror=True).tolist() == [63, 58, 0]
    assert reorient_beams(np.array([0, 5, 63]), 64, shift=3).tolist() == [3, 8, 63]
    assert reorient_beams(np.array([10]), 64, mirror=True, shift=-2).tolist() == [51]
    rng = np.random.default_rng(1)
    p = rng.uniform(size=(50, 64))
    p[np.arange(50), rng.integers(8, 56, 50)] = 5.0  # peaks away from the edges
    for mirror in (False, True):
        for shift in (-4, 0, 3):
            assert np.array_equal(reorient_powers(p, mirror, shift).argmax(1), reorient_beams(p.argmax(1), 64, mirror, shift))
    assert np.array_equal(reorient_powers(reorient_powers(p, mirror=True), mirror=True), p)


def test_link_mask_uses_the_scenario_noise_floor():
    p = np.full((10, 64), 0.1)
    p[:3, 5] = 0.1 * 10 ** 0.35  # 3.5 dB above the floor
    p[3, 5] = 0.1 * 10 ** 0.25  # 2.5 dB
    assert link_mask(p, 3.0).tolist() == [True] * 3 + [False] * 7


def test_dataset_reuses_s31_passes_and_folds(tmp_path):
    rng = np.random.default_rng(2)
    seq = np.repeat([3, 4, 7, 9, 12, 15], [12, 9, 15, 10, 11, 14])
    n = len(seq)
    s31_index = np.arange(100, 100 + n)
    pd.DataFrame({"index": s31_index[::-1], "seq_index": seq[::-1]}).to_csv(tmp_path / "s31.csv", index=False)
    powers = rng.uniform(size=(n, 64)).astype(np.float32)
    np.save(tmp_path / "p.npy", powers)
    np.save(tmp_path / "i.npy", s31_index)
    ds = DeepVerseBeamDataset(str(tmp_path / "p.npy"), str(tmp_path / "i.npy"), None, str(tmp_path / "s31.csv"), seq_len=4)
    assert np.array_equal(ds.seq_index, seq)
    assert np.array_equal(ds.beams, powers.argmax(1))
    assert np.array_equal(ds.sequences[:, -1], ds.beams[ds.target_index])
    for start, g in zip(ds.window_starts, ds.group_ids):
        assert set(ds.seq_index[start : start + 5]) == {g}
    history, target = ds[0]
    assert history.shape == (4,) and int(target) == ds.beams[ds.target_index[0]]
    folds = kfold_indices(ds, 3, seed=0)
    assert sorted(np.concatenate([v for _, v in folds]).tolist()) == list(range(len(ds)))
    mirrored = DeepVerseBeamDataset(str(tmp_path / "p.npy"), str(tmp_path / "i.npy"), None, str(tmp_path / "s31.csv"), seq_len=4, mirror=True)
    assert np.array_equal(mirrored.beams, 63 - ds.beams)


def _windowed_twin(tmp_path, seq, seq_len=4):
    s31_index = np.arange(len(seq))
    pd.DataFrame({"index": s31_index, "seq_index": seq}).to_csv(tmp_path / "s31.csv", index=False)
    np.save(tmp_path / "p.npy", np.random.default_rng(3).uniform(size=(len(seq), 64)).astype(np.float32))
    np.save(tmp_path / "i.npy", s31_index)
    return DeepVerseBeamDataset(str(tmp_path / "p.npy"), str(tmp_path / "i.npy"), None, str(tmp_path / "s31.csv"), seq_len=seq_len)


def test_per_fold_selection_never_sees_validation_passes(tmp_path):
    from beammgmt.data.deepverse import choose_orientation, selection_mask

    seq = np.repeat(np.arange(10) * 3 + 1, 20)  # 10 passes x 20 frames
    ds = _windowed_twin(tmp_path, seq)
    rng = np.random.default_rng(4)
    link = rng.uniform(size=len(seq)) < 0.6
    as_built = rng.integers(10, 54, len(seq))
    for fold, (tr, va) in enumerate(kfold_indices(ds, 5, seed=0)):
        train_p, val_p = np.unique(ds.group_ids[tr]), np.unique(ds.group_ids[va])
        mask = selection_mask(ds.seq_index, train_p, link)
        assert not np.isin(ds.seq_index[mask], val_p).any()
        assert np.array_equal(mask, link & ~np.isin(ds.seq_index, val_p))
        # measured labels: training passes agree with as-built shifted +2, validation passes with mirrored -3;
        # the choice on the training mask must not move however the validation labels look
        is_val = np.isin(seq, val_p)
        s31_best = np.where(is_val, reorient_beams(as_built, 64, True, -3), reorient_beams(as_built, 64, False, 2))
        assert choose_orientation({0: as_built}, s31_best, mask, 64)[:3] == (0, False, 2)
        assert choose_orientation({0: as_built}, s31_best, link & is_val, 64)[:3] == (0, True, -3)
        s31_best[is_val] = rng.integers(0, 64, is_val.sum())
        assert choose_orientation({0: as_built}, s31_best, mask, 64)[:3] == (0, False, 2)


def test_per_fold_frac_selection_matches_pass_subset_and_labels_do_not_collide(tmp_path):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_dt31_perfold import pass_subset_passes
    from sim_to_real import arm_labels, pass_subset

    from beammgmt.data.deepverse import per_fold_powers_path

    seq = np.repeat(np.arange(12) * 2, 15)
    ds = _windowed_twin(tmp_path, seq)
    for fold, (tr, va) in enumerate(kfold_indices(ds, 5, seed=0)):
        for frac in (0.1, 0.25, 0.5):
            kept = pass_subset_passes(np.unique(ds.group_ids[tr]), frac, fold)
            assert np.array_equal(kept, np.unique(ds.group_ids[pass_subset(tr, ds.group_ids, frac, fold)]))
            assert not np.isin(kept, ds.group_ids[va]).any()
    assert per_fold_powers_path(2).name == "DT31_powers_fold2.npy"
    assert per_fold_powers_path(2, 0.25).name == "DT31_powers_fold2_frac0.25.npy"
    old = set(arm_labels("tf_beam", "", False)) | set(arm_labels("tf_beam", "_frac0.1", False))
    new = set(arm_labels("tf_beam", "", True)) | set(arm_labels("tf_beam", "_frac0.1", True))
    assert len(new) == 8 and not old & new and all("_pf" in a for a in new)


def test_geo_gps_matches_the_s31_pipeline(tmp_path):
    import json

    from beammgmt.data.deepsense6g import causal_positions, geo_features

    seq = np.repeat([2, 5, 8], [12, 10, 11])
    n = len(seq)
    flag = np.zeros(n, bool)
    flag[[0, 4, 5, 15, 30]] = True  # pass 2 starts interpolated
    pd.DataFrame({"index": np.arange(n), "seq_index": seq, "unit2_interpolated_position": flag}).to_csv(tmp_path / "s31.csv", index=False)
    np.save(tmp_path / "p.npy", np.random.default_rng(5).uniform(size=(n, 64)).astype(np.float32))
    np.save(tmp_path / "i.npy", np.arange(n))
    rng = np.random.default_rng(6)
    ue = np.c_[rng.uniform(-30, 30, (n, 2)), np.zeros(n)]
    (tmp_path / "m.json").write_text(json.dumps({"bs_xyz": [1.0, 2.0, 5.0], "scenes": [{"ue_xyz": u.tolist()} for u in ue]}))
    args = (str(tmp_path / "p.npy"), str(tmp_path / "i.npy"), str(tmp_path / "m.json"), str(tmp_path / "s31.csv"))
    ds = DeepVerseBeamDataset(*args, seq_len=4, modalities=("beam", "gps"), gps_mode="geo")
    rel = ue[:, :2] - [1.0, 2.0]
    want = geo_features(*causal_positions(rel, seq, flag), seq)
    np.testing.assert_allclose(ds.gps_features, want)
    assert ds.gps_features[0, -1] == 0  # no causal fix yet at the first frame, as on S31
    exact = DeepVerseBeamDataset(*args, seq_len=4, modalities=("beam", "gps"), gps_mode="geo", gps_s31_flags=False)
    np.testing.assert_allclose(exact.gps_features, geo_features(rel, np.ones(n, bool), seq))


def test_pass_subset_keeps_whole_passes_and_is_fixed_per_fold():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from sim_to_real import pass_subset

    group_ids = np.repeat(np.arange(10), 5)
    train = np.arange(40)  # passes 0-7
    a = pass_subset(train, group_ids, 0.25, fold=1)
    assert len(np.unique(group_ids[a])) == 2 and set(np.unique(group_ids[a])) <= set(range(8))
    assert all((group_ids[a] == g).sum() == 5 for g in np.unique(group_ids[a]))  # whole passes
    np.testing.assert_array_equal(a, pass_subset(train, group_ids, 0.25, fold=1))
    assert len(pass_subset(train, group_ids, 0.01, fold=0)) == 5  # at least one pass
