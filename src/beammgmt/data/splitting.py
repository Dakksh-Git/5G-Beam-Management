import numpy as np
import torch
from torch.utils.data import Dataset, Subset, random_split


def _group_key(dataset: Dataset) -> np.ndarray | None:
    """Per-sequence trajectory id, or None if the dataset has no trajectory structure."""
    if hasattr(dataset, "group_ids"):  # DeepSense6GBeamDataset: one vehicle pass
        return np.asarray(dataset.group_ids, dtype=np.int64)
    if hasattr(dataset, "tx_ids") and hasattr(dataset, "row_ids"):  # DeepMIMOBeamDataset
        return dataset.tx_ids.astype(np.int64) * 100_000 + dataset.row_ids.astype(np.int64)
    return None


def split_dataset(dataset: Dataset, val_split: float, seed: int):
    """Random split, unless the dataset exposes trajectory ids (group_ids, or tx_ids/row_ids).

    Real-data sequences are overlapping sliding windows over each trajectory (stride 1,
    window size seq_len+1) -- consecutive sequences share all but one beam index. A
    plain random split puts near-duplicate windows from the same trajectory on both
    sides, leaking train information into val and inflating accuracy. Splitting whole
    trajectories instead keeps val genuinely unseen, matching the seen/unseen
    evaluation the field treats as the real test (docs/RESEARCH.md section 7).
    """
    group_key = _group_key(dataset)
    if group_key is not None:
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


def kfold_indices(dataset: Dataset, n_folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Grouped k-fold: (train_idx, val_idx) per fold, whole trajectories kept on one side.

    Every trajectory lands in exactly one fold's val set, so the folds' val sets
    partition the dataset. Requires a dataset with trajectory ids (see split_dataset).
    """
    group_key = _group_key(dataset)
    if group_key is None:
        raise ValueError("kfold_indices needs a dataset with trajectory ids")

    unique_groups = np.unique(group_key)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_groups)

    folds = []
    for val_groups in np.array_split(unique_groups, n_folds):
        is_val = np.isin(group_key, val_groups)
        folds.append((np.where(~is_val)[0], np.where(is_val)[0]))
    return folds


def inner_pass_split(train_idx: np.ndarray, group_ids: np.ndarray, frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Split a fold's training windows by pass into (fit, select): `frac` of the passes are held back.

    The select windows drive early stopping / epoch choice (protocol v2), so the outer
    validation fold never chooses anything. At least one pass goes to each side.
    """
    passes = np.unique(group_ids[train_idx])
    rng = np.random.default_rng(seed)
    n_sel = min(len(passes) - 1, max(1, int(round(frac * len(passes)))))
    held = rng.permutation(passes)[:n_sel]
    is_sel = np.isin(group_ids[train_idx], held)
    return train_idx[~is_sel], train_idx[is_sel]


def random_kfold_indices(n_windows: int, n_folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Plain random k-fold over windows, ignoring passes: the leaky split common in the literature.

    Only for measuring how much that split inflates scores (the "random-split control");
    every real result here uses `kfold_indices`.
    """
    order = np.random.default_rng(seed).permutation(n_windows)
    return [(np.sort(np.setdiff1d(order, val)), np.sort(val)) for val in np.array_split(order, n_folds)]


def random_inner_split(train_idx: np.ndarray, frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Random (fit, select) split of a fold's training windows, the random-split analogue of inner_pass_split."""
    perm = np.random.default_rng(seed).permutation(len(train_idx))
    n_sel = max(1, int(round(frac * len(train_idx))))
    return np.sort(train_idx[perm[n_sel:]]), np.sort(train_idx[perm[:n_sel]])


def subsample_train_passes(seq_index: np.ndarray, val_passes: np.ndarray, n: int, fold: int) -> np.ndarray:
    """`n` of one outer fold's training passes, drawn at random but fixed per fold (seed 500 + fold).

    Used by the small-data experiment, which shrinks the training set to the new scenarios' size
    while keeping the full validation folds. Candidates are every pass in the frame-level
    `seq_index` that is not a validation pass, so the camera fine-tune (frame level) and the
    sequence models (window level) draw exactly the same passes.
    """
    candidates = np.setdiff1d(np.unique(seq_index), val_passes)
    if n >= len(candidates):
        return candidates
    return np.sort(np.random.default_rng(500 + fold).permutation(candidates)[:n])
