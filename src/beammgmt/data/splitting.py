import numpy as np
import torch
from torch.utils.data import Dataset, Subset, random_split


def split_dataset(dataset: Dataset, val_split: float, seed: int):
    """Random split, unless the dataset exposes tx_ids/row_ids (DeepMIMOBeamDataset).

    DeepMIMO sequences are overlapping sliding windows over each (tx_id, row_id)
    trajectory (stride 1, window size seq_len+1) -- consecutive sequences share all
    but one beam index. A plain random split puts near-duplicate windows from the
    same trajectory on both sides, leaking train information into val and inflating
    accuracy. Splitting whole (tx_id, row_id) trajectories instead keeps val genuinely
    unseen, matching the seen/unseen evaluation the field treats as the real test
    (docs/RESEARCH.md section 7).
    """
    if hasattr(dataset, "tx_ids") and hasattr(dataset, "row_ids"):
        group_key = dataset.tx_ids.astype(np.int64) * 100_000 + dataset.row_ids.astype(np.int64)
        unique_groups = np.unique(group_key)
        rng = np.random.default_rng(seed)
        rng.shuffle(unique_groups)

        n_val_groups = max(1, int(len(unique_groups) * val_split))
        val_groups = unique_groups[:n_val_groups]

        is_val = np.isin(group_key, val_groups)
        train_idx = np.where(~is_val)[0].tolist()
        val_idx = np.where(is_val)[0].tolist()
        return Subset(dataset, train_idx), Subset(dataset, val_idx)

    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size
    return random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(seed))
