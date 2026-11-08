"""Deterministic CPU probe of the E1 control path (tf_beam_gps through BatchedTrainer, default CE).

``tests/v2/golden_e3_control.npz`` was produced by this probe on the code BEFORE any E3 change; the E3 test
asserts the current code reproduces it bit-for-bit (the control must not be retrained for E3)."""

from __future__ import annotations

import numpy as np
import torch

from beammgmt.v2.models.zoo import build_model
from beammgmt.v2.pipeline import _compat

NB, T, N, GD = 64, 8, 96, 4


def control_probe() -> dict[str, np.ndarray]:
    g = torch.Generator().manual_seed(123)
    hist = torch.randint(0, NB, (N, T), generator=g)
    tgt = torch.randint(0, NB, (N,), generator=g)
    steps = torch.randint(0, 50, (N, T), generator=g)
    side = {"gps": torch.randn(51, GD, generator=g)}
    table = _compat.WindowTable(hist, tgt, steps, side)
    models = [build_model("tf_beam_gps", NB, T, GD, seed=s) for s in (0, 1)]
    eng = _compat.BatchedTrainer(models, lr=1e-3, weight_decay=1e-4, grad_clip=1.0, device="cpu")
    torch.manual_seed(7)
    sets = [np.arange(0, 70), np.arange(10, 80)]
    res = eng.fit(table, sets, epochs=[2, 3], batch_size=32, seeds=[0, 1], select_sets=[np.arange(80, 96)] * 2)
    _, out = eng.predict(table, [np.arange(80, 96)] * 2, return_logits=True, which="final")
    return {"logits": np.stack([o[0].float().numpy() for o in out]), "train_loss": res.train_loss,
            "final_select_loss": res.final_select_loss}
