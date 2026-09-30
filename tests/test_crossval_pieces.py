import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Subset

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset, WindowBatches, image_feature_path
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
    return DeepSense6GBeamDataset(
        scenario_dir=str(tmp_path),
        num_beams=NUM_BEAMS,
        seq_len=4,
        horizon=2,
        modalities=("beam", "gps", "image"),
        image_width_bins=2,
        cache_dir=str(tmp_path),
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


@pytest.mark.parametrize("modalities", [("beam",), ("image",), ("beam", "gps", "image")])
def test_multimodal_lstm_output_shape(modalities):
    model = MultimodalBeamLSTM(
        num_beams=10,
        modalities=modalities,
        embed_dim=8,
        hidden_dim=16,
        image_feature_dim=12,
        image_width_bins=4,
        strip_dim=4,
    )
    inputs = {
        "beam": torch.randint(0, 10, (3, 6)),
        "gps": torch.randn(3, 6, 2),
        "image": torch.randn(3, 6, 4, 12),
    }
    assert model(inputs).shape == (3, 10)
