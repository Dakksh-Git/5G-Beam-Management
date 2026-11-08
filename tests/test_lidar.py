import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from test_deepsense6g import NUM_BEAMS, _write_scenario
from torch.utils.data import DataLoader, Subset

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset, WindowBatches, lidar_feature_path
from beammgmt.models.lstm import MultimodalBeamLSTM
from beammgmt.models.multimodal import MultimodalBeamTransformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from extract_lidar_features import polar_counts, read_ply_xyz  # noqa: E402

SMALL = {"lidar_range_bins": 16, "lidar_angle_bins_in": 32, "lidar_angle_tokens": 8}


def test_polar_counts_bins_by_range_and_azimuth_and_drops_ground():
    xyz = np.array(
        [
            [10.2, 0.1, 0.0],  # 10 m, ~0 deg
            [0.0, 5.5, 0.5],  # 5 m, +90 deg
            [-3.0, -0.01, 0.2],  # 3 m, ~-180 deg
            [10.0, 0.0, -1.3],  # ground: dropped
            [10.0, 0.0, 5.0],  # overhead: dropped
            [100.0, 0.0, 0.0],  # beyond range: dropped
        ],
        dtype=np.float32,
    )
    c = polar_counts(xyz, range_bins=64, range_m=64.0, angle_bins=128, z_min=-1.0, z_max=3.0)
    assert c.sum() == 3
    assert c[10, 64] == 1  # azimuth 0 deg sits at bin 64 of -180..180
    assert c[5, 96] == 1  # +90 deg
    assert c[3, 127] + c[3, 0] == 1  # the -180/+180 wrap


def test_read_ply_xyz(tmp_path):
    path = tmp_path / "scan.ply"
    path.write_text(
        "ply\nformat ascii 1.0\nelement vertex 2\nproperty double x\nproperty double y\n"
        "property double z\nproperty ushort intensity\nend_header\n1.5 2.5 -0.5 7\n-4 0 1 255\n"
    )
    np.testing.assert_allclose(read_ply_xyz(path), [[1.5, 2.5, -0.5], [-4, 0, 1]])


def _inputs(batch=3, seq=6):
    return {
        "beam": torch.randint(0, 10, (batch, seq)),
        "gps": torch.randn(batch, seq, 2),
        "image": torch.randn(batch, seq, 4, 12),
        "lidar": torch.randn(batch, seq, 16, 32),
    }


@pytest.mark.parametrize("modalities", [("lidar",), ("beam", "lidar"), ("beam", "gps", "image", "lidar")])
def test_transformer_and_lstm_take_lidar(modalities):
    tf = MultimodalBeamTransformer(num_beams=10, modalities=modalities, embed_dim=16, num_heads=2, num_layers=1,
                                   ff_dim=32, image_feature_dim=12, image_width_bins=4, **SMALL)
    lstm = MultimodalBeamLSTM(num_beams=10, modalities=modalities, embed_dim=8, hidden_dim=16, image_feature_dim=12,
                              image_width_bins=4, strip_dim=4, **SMALL)
    assert tf(_inputs()).shape == (3, 10)
    assert lstm(_inputs()).shape == (3, 10)


def test_models_without_lidar_ignore_it_and_keep_their_parameters():
    """Adding the lidar modality must not change existing configs' state dicts (old checkpoints still load)."""
    model = MultimodalBeamTransformer(num_beams=10, modalities=("beam", "gps"), embed_dim=16, num_heads=2, num_layers=1)
    assert not any("lidar" in k for k in model.state_dict())
    model.eval()
    x = _inputs()
    torch.testing.assert_close(model(x), model({**x, "lidar": x["lidar"] * 3}))


@pytest.fixture
def lidar_dataset(tmp_path):
    seq_lengths = [12, 9, 15, 10]
    _write_scenario(tmp_path, seq_lengths, np.random.default_rng(5))
    n = sum(seq_lengths)
    maps = np.random.default_rng(8).normal(0.5, 2.0, size=(n, 8, 16)).astype(np.float16)
    np.save(lidar_feature_path(tmp_path, str(tmp_path), angle_bins=16, range_bins=8), maps)
    return DeepSense6GBeamDataset(scenario_dir=str(tmp_path), num_beams=NUM_BEAMS, seq_len=4, horizon=1,
                                  modalities=("beam", "lidar"), cache_dir=str(tmp_path),
                                  lidar_angle_bins=16, lidar_range_bins=8)


def test_lidar_features_are_standardised_and_batched_like_the_dataloader(lidar_dataset):
    feats = lidar_dataset.lidar_features.astype(np.float32)
    assert abs(feats.mean()) < 1e-2 and abs(feats.std() - 1) < 1e-2
    idx = np.arange(len(lidar_dataset))
    fast = next(iter(WindowBatches(lidar_dataset, idx, 5, shuffle=False, device="cpu")))
    slow = next(iter(DataLoader(Subset(lidar_dataset, idx), batch_size=5)))
    assert fast[0]["lidar"].shape == (5, 4, 8, 16)
    torch.testing.assert_close(fast[0]["lidar"], slow[0]["lidar"])
    torch.testing.assert_close(fast[1], slow[1])


def test_missing_lidar_file_says_how_to_make_it(tmp_path):
    _write_scenario(tmp_path, [10, 10], np.random.default_rng(1))
    with pytest.raises(FileNotFoundError, match="extract_lidar_features"):
        DeepSense6GBeamDataset(scenario_dir=str(tmp_path), num_beams=NUM_BEAMS, modalities=("lidar",), cache_dir=str(tmp_path))


def test_sector_counts_keeps_only_the_sector_and_bins_finely():
    from extract_lidar_features import sector_counts

    xyz = np.array(
        [
            [-10.0, 0.01, 0.0],  # az ~180 deg, 10 m: inside 132..245
            [-10.0, -10.0, 0.0],  # az 225 deg, 14.1 m: inside
            [10.0, 0.0, 0.0],  # az 0 deg: outside the sector
            [-10.0, 0.0, -0.8],  # ground: dropped
        ],
        dtype=np.float32,
    )
    c = sector_counts(xyz, range_bins=64, range_m=48.0, angle_bins=160, z_min=-0.6, z_max=3.0, az_lo=132.0, az_hi=245.0)
    assert c.sum() == 2
    assert c[13, int((180 - 132) / 113 * 160)] == 1  # 10 m / 0.75 m = bin 13
    assert c[18, int((225 - 132) / 113 * 160)] == 1
