import numpy as np

from beammgmt.data.splitting import split_dataset


class _FakeGroupedDataset:
    """Mimics DeepMIMOBeamDataset's tx_ids/row_ids without needing real scenario data."""

    def __init__(self, num_groups: int, sequences_per_group: int):
        self.tx_ids = np.repeat(np.arange(num_groups), sequences_per_group)
        self.row_ids = np.tile(np.arange(sequences_per_group), num_groups)

    def __len__(self):
        return len(self.tx_ids)

    def __getitem__(self, idx):
        return idx


def test_grouped_split_has_no_overlapping_groups():
    dataset = _FakeGroupedDataset(num_groups=10, sequences_per_group=100)
    train_set, val_set = split_dataset(dataset, val_split=0.1, seed=0)

    train_groups = {(dataset.tx_ids[i], dataset.row_ids[i]) for i in train_set.indices}
    val_groups = {(dataset.tx_ids[i], dataset.row_ids[i]) for i in val_set.indices}

    assert train_groups.isdisjoint(val_groups)
    assert len(train_set) + len(val_set) == len(dataset)


def test_grouped_split_respects_val_fraction_roughly():
    dataset = _FakeGroupedDataset(num_groups=20, sequences_per_group=50)
    train_set, val_set = split_dataset(dataset, val_split=0.2, seed=0)

    val_fraction = len(val_set) / len(dataset)
    assert 0.1 < val_fraction < 0.3


def test_ungrouped_dataset_falls_back_to_random_split():
    class _PlainDataset:
        def __len__(self):
            return 100

        def __getitem__(self, idx):
            return idx

    train_set, val_set = split_dataset(_PlainDataset(), val_split=0.1, seed=0)
    assert len(train_set) == 90
    assert len(val_set) == 10
