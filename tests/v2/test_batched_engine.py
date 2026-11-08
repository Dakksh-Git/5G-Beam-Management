"""Batched training engine: equivalence to the v1 Trainer, replica independence, masking, selection.

Run on CPU (CUDA_VISIBLE_DEVICES=-1)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from beammgmt.data.deepsense6g import WindowBatches
from beammgmt.models.multimodal import MultimodalBeamTransformer
from beammgmt.train.trainer import Trainer
from beammgmt.utils.seed import set_seed
from beammgmt.v2.train.batched import BatchedTrainer, WindowTable, select_budgets

K, T, N = 12, 8, 150
KW = dict(embed_dim=16, num_heads=2, num_layers=2, ff_dim=32, dropout=0.0, max_seq_len=T, norm_first=True, token_norm=True)


def make_dataset(mods=("beam", "gps"), seed=0):
    rng = np.random.default_rng(seed)
    n_samples = N + T + 5
    beams = rng.integers(0, K, n_samples)
    starts = np.arange(N)
    seq = np.stack([beams[s : s + T + 1] for s in starts]).astype(np.int64)
    gps = rng.normal(size=(n_samples, 2)).astype(np.float32)
    ds = SimpleNamespace(sequences=seq, window_starts=starts, seq_len=T, modalities=mods, num_beams=K, gps_features=gps)
    return ds


def weight_diff(sd_a, sd_b, d=KW["embed_dim"]):
    """Max abs weight difference. The attention KEY bias has an exactly-zero true gradient (softmax is shift
    invariant in it), so Adam turns float noise into lr-sized random steps there; it cannot change any output and
    is excluded."""
    worst = 0.0
    for k, v in sd_b.items():
        a = sd_a[k].clone()
        v = v.clone()
        if k.endswith("in_proj_bias"):
            a[d : 2 * d] = 0
            v[d : 2 * d] = 0
        worst = max(worst, (a - v).abs().max().item())
    return worst


def build(seed, mods):
    set_seed(seed)
    return MultimodalBeamTransformer(num_beams=K, modalities=mods, gps_dim=2, **KW)


def v1_run(ds, mods, idx, val_idx, seed, epochs, tmp_path, lr=1e-3, wd=1e-4):
    model = build(seed, mods)
    tr = WindowBatches(ds, idx, 32, shuffle=True, device="cpu", seed=seed)
    va = WindowBatches(ds, val_idx, 32, shuffle=False, device="cpu")
    t = Trainer(model, tr, va, device="cpu", lr=lr, weight_decay=wd, log_dir=tmp_path / "l", checkpoint_dir=tmp_path / "c",
                run_name=f"s{seed}", verbose=False, grad_clip=1.0)
    t.fit(epochs)
    return model, t.selection_loss(va)


@pytest.mark.parametrize("mods", [("beam",), ("beam", "gps")])
def test_single_replica_matches_v1_trainer(tmp_path, mods):
    ds = make_dataset(mods)
    idx, val = np.arange(0, 100), np.arange(100, N)  # 100 = 3 full batches + a partial one
    model_v1, loss_v1 = v1_run(ds, mods, idx, val, seed=3, epochs=4, tmp_path=tmp_path)

    table = WindowTable.from_dataset(ds, "cpu")
    eng = BatchedTrainer([build(3, mods)], lr=1e-3, weight_decay=1e-4, grad_clip=1.0)
    res = eng.fit(table, [idx], epochs=4, batch_size=32, seeds=[3], select_sets=[val])
    diff = weight_diff(eng.state_dict(0), model_v1.state_dict())
    eng.load_into([m2 := build(99, mods)])
    model_v1.eval()
    m2.eval()
    x = torch.as_tensor(table.gather(torch.arange(N))[0]) if not table.side else table.gather(torch.arange(N))[0]
    with torch.no_grad():
        logit_diff = (model_v1(x) - m2(x)).abs().max().item()
    print("max abs weight diff vs v1:", diff, "| max abs logit diff:", logit_diff, "| loss diff:", abs(res.final_select_loss[0] - loss_v1))
    assert diff < 2e-5 and logit_diff < 1e-4
    assert abs(res.final_select_loss[0] - loss_v1) < 1e-5


def test_replicas_are_independent_and_masked(tmp_path):
    """3 replicas with different folds / sizes / budgets / lrs, each equal to its own v1 run."""
    mods = ("beam", "gps")
    ds = make_dataset(mods)
    sets = [np.arange(0, 100), np.arange(30, 150), np.arange(0, 70)]       # different sizes -> padding
    vals = [np.arange(100, 150), np.arange(0, 30), np.arange(70, 150)]
    epochs, lrs, seeds = [4, 2, 3], [1e-3, 2e-3, 5e-4], [0, 1, 2]
    table = WindowTable.from_dataset(ds, "cpu")
    eng = BatchedTrainer([build(s, mods) for s in seeds], lr=lrs, grad_clip=1.0)
    res = eng.fit(table, sets, epochs=epochs, batch_size=32, seeds=seeds, select_sets=vals)
    for i in range(3):
        model_v1, loss_v1 = v1_run(ds, mods, sets[i], vals[i], seeds[i], epochs[i], tmp_path, lr=lrs[i])
        d = weight_diff(eng.state_dict(i), model_v1.state_dict())
        assert d < 3e-5, (i, d)
        assert abs(res.final_select_loss[i] - loss_v1) < 2e-5
    assert np.isnan(res.train_loss[2:, 1]).all()  # replica 1 (2 epochs) idle afterwards
    assert (res.best_epoch >= 1).all() and (res.best_epoch <= np.array(epochs)).all()


def test_best_state_tracking_matches_best_epoch():
    mods = ("beam",)
    ds = make_dataset(mods)
    table = WindowTable.from_dataset(ds, "cpu")
    idx, val = np.arange(0, 100), np.arange(100, N)
    eng = BatchedTrainer([build(0, mods)], lr=5e-3)
    res = eng.fit(table, [idx], epochs=6, batch_size=32, seeds=[0], select_sets=[val])
    best_loss = eng.predict(table, [val], which="best")[0].item()
    assert best_loss == pytest.approx(res.best_select_loss[0], abs=1e-5)
    assert res.best_select_loss[0] <= res.select_loss[:, 0].min() + 1e-7


def test_budget_selection_helper():
    mods = ("beam",)
    ds = make_dataset(mods)
    table = WindowTable.from_dataset(ds, "cpu")
    idx, val = np.arange(0, 100), np.arange(100, N)
    budgets = [1, 3, 1, 3]
    groups = ["f0", "f0", "f1", "f1"]
    eng = BatchedTrainer([build(0, mods) for _ in range(4)], lr=3e-3)
    res = eng.fit(table, [idx] * 4, epochs=budgets, batch_size=32, seeds=[0] * 4, select_sets=[val] * 4)
    chosen = select_budgets(res, groups, budgets)
    assert set(chosen) == {"f0", "f1"}
    assert chosen["f0"][0] in (1, 3) and set(chosen["f0"][1]) == {1, 3}
    assert np.isfinite(res.final_select_loss).all()


def test_dropout_runs_and_replicas_differ():
    """Dropout on: vmap randomness='different' -> replicas with identical init+data diverge; loss falls."""
    kw = dict(KW, dropout=0.2)
    set_seed(0)
    models = [MultimodalBeamTransformer(num_beams=K, modalities=("beam",), **kw) for _ in range(2)]
    models[1].load_state_dict(models[0].state_dict())
    ds = make_dataset(("beam",))
    table = WindowTable.from_dataset(ds, "cpu")
    idx = np.arange(0, 100)
    eng = BatchedTrainer(models, lr=3e-3)
    torch.manual_seed(1)
    res = eng.fit(table, [idx, idx], epochs=5, batch_size=32, seeds=[0, 0])
    a, b = eng.state_dict(0), eng.state_dict(1)
    assert max((a[k] - b[k]).abs().max().item() for k in a) > 1e-6  # different dropout masks
    assert res.train_loss[-1].max() < res.train_loss[0].min()
