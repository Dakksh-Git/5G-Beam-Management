import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Subset

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset, WindowBatches, image_feature_path, radar_feature_path
from beammgmt.data.splitting import kfold_indices
from beammgmt.eval.metrics import power_ratio
from beammgmt.models.lstm import MultimodalBeamLSTM
from test_deepsense6g import NUM_BEAMS, _write_scenario


@pytest.fixture
def multimodal_dataset(tmp_path):
    seq_lengths = [12, 9, 15, 10, 11, 14]
    _write_scenario(tmp_path, seq_lengths, np.random.default_rng(5))
    n = sum(seq_lengths)
    features = np.random.default_rng(6).normal(size=(n, 2, 3)).astype(np.float16)
    np.save(image_feature_path(tmp_path, str(tmp_path), 2), features)
    radar = np.random.default_rng(7).normal(-40, 6, size=(n, 8, 8)).astype(np.float16)
    np.save(radar_feature_path(tmp_path, str(tmp_path), angle_fft=8, range_bins=8), radar)
    return DeepSense6GBeamDataset(
        scenario_dir=str(tmp_path),
        num_beams=NUM_BEAMS,
        seq_len=4,
        horizon=2,
        modalities=("beam", "gps", "image", "radar"),
        image_width_bins=2,
        cache_dir=str(tmp_path),
        radar_angle_fft=8,
        radar_range_bins=8,
    )


def test_kfold_val_sets_partition_the_dataset_by_pass(multimodal_dataset):
    folds = kfold_indices(multimodal_dataset, n_folds=3, seed=0)
    assert len(folds) == 3

    all_val = np.concatenate([val for _, val in folds])
    assert sorted(all_val) == list(range(len(multimodal_dataset)))
    for train_idx, val_idx in folds:
        groups = multimodal_dataset.group_ids
        assert set(groups[train_idx]).isdisjoint(groups[val_idx])
        assert len(train_idx) + len(val_idx) == len(multimodal_dataset)


def test_window_batches_match_dataloader_batches(multimodal_dataset):
    indices = np.array([0, 3, 4, 9, 17, 20, 21])
    fast = list(WindowBatches(multimodal_dataset, indices, batch_size=3, shuffle=False, device="cpu"))
    slow = list(DataLoader(Subset(multimodal_dataset, indices.tolist()), batch_size=3, shuffle=False))

    assert len(fast) == len(slow) == 3
    for (fast_inputs, fast_target), (slow_inputs, slow_target) in zip(fast, slow):
        torch.testing.assert_close(fast_target, slow_target)
        assert fast_inputs.keys() == slow_inputs.keys()
        for name in fast_inputs:
            torch.testing.assert_close(fast_inputs[name], slow_inputs[name])


def test_window_batches_shuffle_covers_every_window_once(multimodal_dataset):
    indices = np.arange(len(multimodal_dataset))
    loader = WindowBatches(multimodal_dataset, indices, batch_size=4, shuffle=True, device="cpu", seed=1)
    first = torch.cat([target for _, target in loader])
    second = torch.cat([target for _, target in loader])
    expected = torch.from_numpy(multimodal_dataset.sequences[:, -1])
    assert sorted(first.tolist()) == sorted(expected.tolist())
    assert len(loader) == -(-len(indices) // 4)
    assert first.tolist() != second.tolist()  # a new order each epoch


def test_target_index_points_at_the_predicted_sample(multimodal_dataset):
    ds = multimodal_dataset
    np.testing.assert_array_equal(ds.beams[ds.target_index], ds.sequences[:, -1])


def test_power_ratio_by_hand():
    powers = torch.tensor([[1.0, 4.0, 2.0], [5.0, 1.0, 0.0]])
    logits = torch.tensor([[0.0, 0.1, 9.0], [9.0, 0.0, 0.0]])  # picks beam 2 (2/4), then beam 0 (5/5)
    assert power_ratio(logits, powers) == pytest.approx(0.75)


@pytest.mark.parametrize("modalities", [("beam",), ("image",), ("radar",), ("beam", "gps", "image", "radar")])
def test_multimodal_lstm_output_shape(modalities):
    model = MultimodalBeamLSTM(
        num_beams=10,
        modalities=modalities,
        embed_dim=8,
        hidden_dim=16,
        image_feature_dim=12,
        image_width_bins=4,
        strip_dim=4,
        radar_range_bins=16,
        radar_angle_fft=16,
        radar_angle_bins=4,
    )
    inputs = {
        "radar": torch.randn(3, 6, 16, 16),
        "beam": torch.randint(0, 10, (3, 6)),
        "gps": torch.randn(3, 6, 2),
        "image": torch.randn(3, 6, 4, 12),
    }
    assert model(inputs).shape == (3, 10)


def test_radar_features_are_standardised_and_batched(multimodal_dataset):
    radar = multimodal_dataset.radar_features.astype(np.float32)
    assert abs(radar.mean()) < 1e-2 and abs(radar.std() - 1) < 1e-2
    inputs, _ = multimodal_dataset[0]
    assert inputs["radar"].shape == (4, 8, 8)


def test_power_soft_targets_follow_measured_power():
    from beammgmt.data.deepsense6g import power_soft_targets

    powers = torch.tensor([[1.0, 10 ** -0.1, 0.01]])  # 0 dB, -1 dB, -20 dB
    q = power_soft_targets(powers, tau_db=1.0)
    assert q.sum().item() == pytest.approx(1.0)
    assert (q[0, 1] / q[0, 0]).item() == pytest.approx(np.exp(-1.0), rel=1e-4)
    assert q[0, 2].item() < 1e-8
    sharp = power_soft_targets(powers, tau_db=0.01)
    assert sharp.argmax().item() == 0 and sharp[0, 0].item() > 0.999


def test_soft_window_batches_train_with_cross_entropy(multimodal_dataset):
    loader = WindowBatches(multimodal_dataset, np.arange(10), batch_size=4, shuffle=True, device="cpu", soft_tau_db=1.0)
    inputs, targets = next(iter(loader))
    assert targets.shape == (4, NUM_BEAMS) and torch.allclose(targets.sum(1), torch.ones(4))
    logits = torch.zeros(4, NUM_BEAMS, requires_grad=True)
    torch.nn.functional.cross_entropy(logits, targets).backward()  # probability targets are accepted
    assert logits.grad is not None


def test_soft_mix_targets_are_the_paper_loss_mix(multimodal_dataset):
    """CE on (1-lam) one-hot + lam soft must equal (1-lam) CE_hard + lam CE_soft (arXiv 2607.00936 Eq. 9, CE form)."""
    from beammgmt.data.deepsense6g import power_soft_targets

    idx, lam = np.arange(12), 0.3
    hard = WindowBatches(multimodal_dataset, idx, batch_size=12, shuffle=False, device="cpu").targets
    soft = WindowBatches(multimodal_dataset, idx, batch_size=12, shuffle=False, device="cpu", soft_tau_db=8.686).targets
    mix = WindowBatches(multimodal_dataset, idx, batch_size=12, shuffle=False, device="cpu", soft_tau_db=8.686,
                        soft_mix=lam).targets
    assert torch.allclose(mix.sum(1), torch.ones(12))
    logits = torch.randn(12, NUM_BEAMS, generator=torch.Generator().manual_seed(0))
    ce = torch.nn.functional.cross_entropy
    assert ce(logits, mix).item() == pytest.approx((1 - lam) * ce(logits, hard).item() + lam * ce(logits, soft).item(), rel=1e-5)
    powers = torch.from_numpy(multimodal_dataset.powers[multimodal_dataset.target_index[idx]])
    assert torch.allclose(soft, power_soft_targets(powers, 8.686))
    # T = 2 on linear power (normalised sqrt) is the same distribution as tau = 20/ln(10) dB
    root = powers.sqrt() / powers.sqrt().sum(1, keepdim=True)
    assert torch.allclose(power_soft_targets(powers, 20 / np.log(10)), root, atol=1e-5)


def test_label_smoothing_targets_match_torch_label_smoothing(multimodal_dataset):
    idx, eps = np.arange(12), 0.3
    hard = WindowBatches(multimodal_dataset, idx, batch_size=12, shuffle=False, device="cpu").targets
    ls = WindowBatches(multimodal_dataset, idx, batch_size=12, shuffle=False, device="cpu", label_smoothing=eps).targets
    logits = torch.randn(12, NUM_BEAMS, generator=torch.Generator().manual_seed(1))
    ce = torch.nn.functional.cross_entropy
    assert ce(logits, ls).item() == pytest.approx(ce(logits, hard, label_smoothing=eps).item(), rel=1e-5)


def test_target_options_reject_ambiguous_combinations(multimodal_dataset):
    with pytest.raises(ValueError):
        WindowBatches(multimodal_dataset, np.arange(4), 4, False, "cpu", soft_mix=0.3)
    with pytest.raises(ValueError):
        WindowBatches(multimodal_dataset, np.arange(4), 4, False, "cpu", soft_tau_db=3.0, label_smoothing=0.1)
