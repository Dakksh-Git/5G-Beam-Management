"""Registry, timestamp parsing and (when the raw data is present) agreement with the v1 dataset."""
import numpy as np
import pytest

from beammgmt.v2.data.registry import data_root, load_registry, sites
from beammgmt.v2.data.table import PASS_UID_SCALE, beam_to_steering, load_scenario, noise_floor, parse_timestamp
from beammgmt.v2.data.windows import build_windows, pass_kfold


def test_data_root_env(monkeypatch, tmp_path):
    monkeypatch.setenv("BEAMMGMT_DATA_ROOT", str(tmp_path))
    assert data_root() == tmp_path
    assert load_registry()["S34"].directory == tmp_path / "deepsense6g" / "scenario34"


def test_s32_s33_share_a_site_s34_does_not():
    reg = load_registry()
    assert reg["S32"].site == reg["S33"].site
    assert reg["S34"].site != reg["S32"].site and reg["S31"].site != reg["S32"].site
    assert sites(reg)[reg["S32"].site] == ["S32", "S33"]


def test_parse_timestamp_both_formats():
    assert parse_timestamp("['16-45-05-799']") == pytest.approx(16 * 3600 + 45 * 60 + 5.799)
    assert parse_timestamp("01:30:31-839374") == pytest.approx(3600 + 30 * 60 + 31.839374)
    assert np.isnan(parse_timestamp("not a time"))


def test_steering_range():
    u = beam_to_steering(np.arange(64))
    assert u[0] == -1 and u[-1] == 1 and np.all(np.diff(u) > 0)


def test_s34_matches_v1_dataset():
    if not load_registry()["S34"].available():
        pytest.skip("S34 raw data not found under BEAMMGMT_DATA_ROOT")
    from beammgmt.data.deepsense6g import DeepSense6GBeamDataset
    from beammgmt.data.splitting import kfold_indices

    spec = load_registry()["S34"]
    ds = DeepSense6GBeamDataset(str(spec.directory), spec.csv, seq_len=8, horizon=1, cache_dir=None)
    tab = load_scenario("S34", use_cache=False)
    assert np.array_equal(tab.powers, ds.powers) and np.array_equal(tab.beam, ds.beams)
    # link mask: v1 definition recomputed independently
    floor = noise_floor(ds.powers)
    v1_link = (ds.powers.max(axis=1) > 0) & (10 * np.log10(np.maximum(ds.powers.max(axis=1), 1e-12) / floor) >= 3.0)
    assert np.array_equal(tab.link, v1_link)
    rescore = pytest.importorskip("rescore_checkpoints")  # scripts/ on PYTHONPATH
    assert rescore.noise_floor(ds.powers) == pytest.approx(noise_floor(ds.powers))

    # Delta = 0.1 s with 8-frame windows vs v1 horizon=1, seq_len=8. v2 additionally drops samples whose next
    # frame is not within half a period of t + 0.1 s (timing gaps; v1 counts frames): documented tolerance 10 %.
    ws = build_windows(tab, 0.1, min_frames=8)
    assert 0.90 * len(ds) <= len(ws) <= len(ds)
    v1_pairs = set(zip((ds.window_starts + 7).tolist(), ds.target_index.tolist()))
    agree = sum(p in v1_pairs for p in zip(ws.t_idx.tolist(), ws.target_idx.tolist()))
    assert agree / len(ws) >= 0.98
    # Protocol A folds hold the same passes as v1
    f1 = [set(np.unique(ds.group_ids[va])) for _, va in kfold_indices(ds, 5, 0)]
    f2 = [set(np.unique(ws.pass_ids[va] % PASS_UID_SCALE)) for _, va in pass_kfold(ws, 5, 0)]
    assert f1 == f2
