import numpy as np

from beammgmt.data.splitting import random_inner_split, random_kfold_indices, subsample_train_passes


def test_random_kfold_partitions_windows():
    folds = random_kfold_indices(103, 5, seed=0)
    vals = np.concatenate([va for _, va in folds])
    assert sorted(vals) == list(range(103))
    for tr, va in folds:
        assert not set(tr) & set(va) and len(tr) + len(va) == 103


def test_random_inner_split_disjoint_and_complete():
    train = np.arange(10, 60)
    fit, sel = random_inner_split(train, 0.15, seed=1)
    assert not set(fit) & set(sel) and sorted(np.concatenate([fit, sel])) == list(train)
    assert len(sel) == 8


def test_subsample_train_passes_excludes_val_and_is_deterministic():
    seq_index = np.repeat(np.arange(40), 5)
    val = np.arange(0, 8)
    a = subsample_train_passes(seq_index, val, 12, fold=2)
    b = subsample_train_passes(seq_index, val, 12, fold=2)
    assert np.array_equal(a, b) and len(a) == 12 and not set(a) & set(val)
    assert not np.array_equal(a, subsample_train_passes(seq_index, val, 12, fold=3))
    assert len(subsample_train_passes(seq_index, val, 99, fold=0)) == 32
