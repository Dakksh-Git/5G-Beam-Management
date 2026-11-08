"""Batched training engine: M independent replicas of one architecture in ONE process.

Why: the models are ~160k-parameter transformers on a few thousand 8-step windows, so
training is bound by Python launching tiny kernels, not by GPU arithmetic. Here the M
replicas (seeds x folds x epoch budgets of the SAME architecture) are stacked and run with
one kernel stream (``torch.func.vmap`` over ``functional_call``), so each launch does M
times the work.

Design
------
* Each replica is an ordinary ``nn.Module`` built (and seeded) by the caller, so its
  initial weights are exactly what the v1 ``Trainer`` would start from.
* The M replicas' parameters live in ONE flat leaf tensor ``flat`` of shape (M, P); the
  per-parameter views are ``torch.split`` slices of it. Gradient clipping and AdamW are
  therefore a handful of kernels on a single (M, P) tensor ("fused", vectorised over
  replicas, with per-replica lr / weight decay / epoch budget).
* Data: all replicas read one shared :class:`WindowTable` (the whole dataset on device);
  each replica has its own index set (so different folds train together), its own
  shuffling generator (``torch.randperm`` on a CPU generator seeded like
  ``WindowBatches`` -> identical batch order to v1 for the same seed) and its own
  dropout stream. Replicas with fewer windows / smaller budgets are masked, not dropped:
  padded samples get loss weight 0 and finished replicas get a frozen optimizer step
  (moments, step count and weights untouched), so a replica's trajectory does not
  depend on its neighbours.
* Per-replica epoch selection: validation (selection) loss is recorded every epoch per
  replica; the best-epoch weights are kept per replica (``best_flat``) next to the final
  ones, so the v2 recipe (cosine budget grid scored on the inner split, lowest wins) is a
  group-wise argmin over :class:`FitResult` (see :func:`select_budgets`).

Known limitations / ops:
* Dropout under vmap needs ``randomness="different"`` (default here). The replicas then
  draw different masks from the process-global RNG; per-replica *dropout* seeds cannot be
  set individually, so dropout-on runs match v1 in distribution, not bitwise. With
  dropout off (or eval) the engine matches v1 to float tolerance.
* Fused SDPA kernels (flash / mem-efficient) have no vmap rule; the engine forces the math
  backend (exact; fine for 9-token sequences).
* The nn.TransformerEncoderLayer inference fast path (``_transformer_encoder_layer_fwd``)
  has no batching rule; it is disabled while the engine runs (``torch.backends.mha``).
* ReduceLROnPlateau / patience early-stopping (``fit_early_stopping``) is not
  implemented: use the cosine-budget recipe (``epochs`` per replica) plus per-epoch
  best-state tracking. Models with ``aux_logits`` (gated fusion) are not supported.
* Models with batch-statistics buffers (BatchNorm) are not supported under vmap.
"""

from __future__ import annotations

import contextlib
import copy
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import torch
from torch import nn
from torch.func import functional_call, stack_module_state, vmap  # type: ignore[attr-defined]  # missing re-exports in torch stubs
from torch.nn import functional as F

# --------------------------------------------------------------------------- data


class WindowTable:
    """The whole windowed dataset on device; replicas pick rows by index.

    Mirrors ``WindowBatches``: beam-only datasets yield a bare (B, T) history tensor,
    otherwise a dict ``{"beam", "gps", "image", ...}`` gathered through ``steps``.
    ``targets`` may be class indices (N,) or soft target vectors (N, K).
    """

    def __init__(
        self,
        history: torch.Tensor,
        targets: torch.Tensor,
        steps: torch.Tensor | None = None,
        side: dict[str, torch.Tensor] | None = None,
    ) -> None:
        self.history, self.targets, self.steps = history, targets, steps
        self.side = side or {}

    @classmethod
    def from_dataset(cls, dataset: Any, device: str, targets: torch.Tensor | None = None) -> WindowTable:
        history = torch.from_numpy(dataset.sequences[:, :-1]).to(device)
        tgt = torch.from_numpy(dataset.sequences[:, -1]).to(device) if targets is None else targets.to(device)
        mods = dataset.modalities
        if mods == ("beam",):
            return cls(history, tgt)
        steps = torch.from_numpy(dataset.window_starts[:, None] + np.arange(dataset.seq_len)).to(device)
        side = {m: torch.from_numpy(getattr(dataset, f"{m}_features")).to(device)
                for m in ("gps", "image", "radar", "lidar") if m in mods}
        return cls(history, tgt, steps, side)

    def gather(self, rows: torch.Tensor) -> tuple[Any, torch.Tensor]:
        """rows: (...) long -> (inputs, targets) with leading dims `rows.shape`."""
        if not self.side:
            return self.history[rows], self.targets[rows]
        inputs = {"beam": self.history[rows]}
        s = cast(torch.Tensor, self.steps)[rows]
        for name, t in self.side.items():
            inputs[name] = t[s].float()
        return inputs, self.targets[rows]


# --------------------------------------------------------------------------- results


@dataclass
class FitResult:
    train_loss: npt.NDArray[Any]       # (epochs_run, M) mean train loss per epoch (nan once the replica has finished)
    select_loss: npt.NDArray[Any]      # (epochs_run, M) loss on each replica's selection set (nan if none / finished)
    epochs: npt.NDArray[Any]           # (M,) budget per replica
    best_epoch: npt.NDArray[Any]       # (M,) 1-based epoch of lowest selection loss (0 if no selection set)
    best_select_loss: npt.NDArray[Any] # (M,)
    final_select_loss: npt.NDArray[Any]  # (M,) selection loss at the replica's last epoch
    extra: dict[str, Any] = field(default_factory=dict)


def select_budgets(result: FitResult, groups: list[Any], budgets: list[Any]) -> dict[Any, Any]:
    """v2 recipe helper: replicas are (group, budget) pairs; per group the budget whose
    FINAL selection loss is lowest wins. Returns {group: (budget, {budget: loss})}."""
    out: dict[Any, Any] = {}
    for i, (g, b) in enumerate(zip(groups, budgets, strict=True)):
        out.setdefault(g, {})[b] = float(result.final_select_loss[i])
    return {g: (min(d, key=d.get), d) for g, d in out.items()}


@contextlib.contextmanager
def _no_fastpath() -> Iterator[None]:
    """Disable the nn.MultiheadAttention / TransformerEncoderLayer inference fast path (no vmap rule)."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    mha = torch.backends.mha
    prev = mha.get_fastpath_enabled()
    mha.set_fastpath_enabled(False)
    try:
        # the fused flash/efficient SDPA kernels have no vmap batching rule (silent per-replica loop
        # fallback); the math backend decomposes into batched matmuls and is exact for these tiny sequences
        with sdpa_kernel(SDPBackend.MATH):
            yield
    finally:
        mha.set_fastpath_enabled(prev)


# --------------------------------------------------------------------------- engine


class BatchedTrainer:
    """Train M same-architecture models together. See module docstring.

    models: list of freshly built (and seeded) nn.Modules, identical architecture.
    lr / weight_decay: float or per-replica sequence. grad_clip: max global norm per replica.
    """

    def __init__(self, models: list[nn.Module],
        lr: float | Sequence[float] = 1e-3,
        weight_decay: float | Sequence[float] = 1e-4,
        grad_clip: float | None = None,
        device: str = "cpu",
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        randomness: str = "different",
    ) -> None:
        self.M = M = len(models)
        self.device = device
        self.randomness = randomness
        self.grad_clip = grad_clip
        self.betas, self.eps = betas, eps
        self.lr = self._per_replica(lr)
        self.wd = self._per_replica(weight_decay)

        self.base = copy.deepcopy(models[0]).to("meta")
        for m in models:
            m.to(device)
        params, buffers = stack_module_state(models)
        self.names = list(params)
        self.shapes = [tuple(params[n].shape[1:]) for n in self.names]
        self.sizes = [int(np.prod(s)) if len(s) else 1 for s in self.shapes]
        self.P = sum(self.sizes)
        flat = torch.cat([params[n].detach().reshape(M, -1) for n in self.names], dim=1).contiguous()
        self.flat = flat.requires_grad_(True)
        self.buffers = {k: v.detach() for k, v in buffers.items()}
        self.best_flat: torch.Tensor | None = None
        self._reset_opt()

    # ---- helpers
    def _per_replica(self, v: float | Sequence[float]) -> torch.Tensor:
        t = torch.as_tensor(v, dtype=torch.float32, device=self.device)
        return t.expand(self.M).clone() if t.ndim == 0 else t.clone()

    def _reset_opt(self) -> None:
        self.m = torch.zeros_like(self.flat)
        self.v = torch.zeros_like(self.flat)
        self.t = torch.zeros(self.M, device=self.device)

    def _params(self, flat: torch.Tensor) -> dict[str, torch.Tensor]:
        parts = torch.split(flat, self.sizes, dim=1)
        return {n: p.reshape(self.M, *s) for n, p, s in zip(self.names, parts, self.shapes, strict=True)}

    def _forward(self, flat: torch.Tensor, x: Any, train: bool) -> torch.Tensor:
        self.base.train(train)

        def one(params: Any, buffers: Any, xi: Any) -> Any:
            return functional_call(self.base, (params, buffers), (xi,))

        with _no_fastpath():
            mapped = vmap(one, in_dims=(0, 0, 0), randomness=self.randomness)
            return cast(torch.Tensor, mapped(self._params(flat), self.buffers, x))

    @staticmethod
    def _weighted_ce(
        logits: torch.Tensor, targets: torch.Tensor, w: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(per-replica mean CE over valid samples, per-replica sum). logits (M,B,K), w (M,B)."""
        M, B, K = logits.shape
        ce = F.cross_entropy(logits.reshape(M * B, K), targets.reshape(M * B, *targets.shape[2:]),
                             reduction="none").view(M, B)
        total = (ce * w).sum(1)
        return total / w.sum(1).clamp(min=1.0), total

    @staticmethod
    def _expected_db_loss(
        logits: torch.Tensor, targets: torch.Tensor, w: torch.Tensor, loss_rows: torch.Tensor, ce_weight: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """E3 arm A2: per-replica mean and sum of ``sum_i softmax(z)_i * l_i + ce_weight * CE``.

        loss_rows (M,B,K): the per-frame dB loss of every beam (0 for the best beam). Valid samples weighted by w."""
        M, B, K = logits.shape
        ce = F.cross_entropy(logits.reshape(M * B, K), targets.reshape(M * B, *targets.shape[2:]),
                             reduction="none").view(M, B)
        edb = (torch.softmax(logits, dim=-1) * loss_rows).sum(-1)
        total = ((edb + ce_weight * ce) * w).sum(1)
        return total / w.sum(1).clamp(min=1.0), total

    # ---- optimizer (clip + AdamW, per-replica lr / wd / active mask)
    def _clip_and_step(self, lr_t: torch.Tensor, active: torch.Tensor) -> None:
        g = cast(torch.Tensor, self.flat.grad)
        if self.grad_clip:
            norm = g.pow(2).sum(1).sqrt()
            g = g * (self.grad_clip / (norm + 1e-6)).clamp(max=1.0)[:, None]
        b1, b2 = self.betas
        a = active.float()
        am = a[:, None]
        with torch.no_grad():
            lr_a = (lr_t * a)[:, None]
            self.flat.mul_(1 - lr_a * self.wd[:, None])
            self.t += a
            self.m.lerp_(g, (1 - b1) * am)
            self.v.mul_(1 - (1 - b2) * am).add_(g * g * ((1 - b2) * am))
            tt = self.t.clamp(min=1.0)
            bc1 = (1 - b1 ** tt)[:, None]
            bc2s = (1 - b2 ** tt).sqrt()[:, None]
            denom = (self.v.sqrt() / bc2s).add_(self.eps)
            self.flat.sub_((lr_a / bc1) * self.m / denom)
        self.flat.grad = None

    # ---- evaluation
    @staticmethod
    def _pad_rows(index_sets: Sequence[Any]) -> tuple[torch.Tensor, torch.Tensor, npt.NDArray[Any]]:
        n = np.array([len(ix) for ix in index_sets])
        rows = torch.zeros(len(index_sets), int(n.max()), dtype=torch.long)
        for i, ix in enumerate(index_sets):
            rows[i, : n[i]] = torch.as_tensor(np.asarray(ix), dtype=torch.long)
        valid = (torch.arange(rows.shape[1])[None] < torch.as_tensor(n)[:, None]).float()
        return rows, valid, n

    @torch.no_grad()
    def predict(
        self,
        table: WindowTable, index_sets: Sequence[Any],
        batch_size: int = 1024,
        return_logits: bool = False,
        which: str = "final",
    ) -> Any:
        """Per-replica mean loss on each replica's own index set; optionally (logits, targets) per replica."""
        flat = self.flat.detach() if which == "final" else cast(torch.Tensor, self.best_flat)
        rows, valid, n = self._pad_rows(index_sets)
        rows, valid = rows.to(self.device), valid.to(self.device)
        total = torch.zeros(self.M, device=self.device)
        chunks: list[torch.Tensor] = []
        for s in range(0, rows.shape[1], batch_size):
            x, y = table.gather(rows[:, s : s + batch_size])
            logits = self._forward(flat, x, train=False)
            total += self._weighted_ce(logits, y, valid[:, s : s + batch_size])[1]
            if return_logits:
                chunks.append(logits)
        loss = total / torch.as_tensor(n, device=self.device, dtype=torch.float32)
        if not return_logits:
            return loss
        logits, targets = torch.cat(chunks, dim=1), table.gather(rows)[1]
        return loss, [(logits[i, : n[i]], targets[i, : n[i]]) for i in range(self.M)]

    # ---- training
    def fit(self, table: WindowTable, train_sets: Sequence[Any], epochs: Any,
            batch_size: int = 128, seeds: Sequence[int] | None = None,
            select_sets: Sequence[Any] | None = None, select_table: WindowTable | None = None, warmup_epochs: int = 0,
            cosine: bool = True, select_batch_size: int = 1024,
            loss_table: torch.Tensor | None = None, ce_weight: float = 0.1) -> FitResult:
        """Train every replica for its own number of epochs (cosine decay over that budget).

        train_sets[m]: index array into `table` for replica m. seeds[m]: shuffle seed (same
        stream as ``WindowBatches(seed=...)``). select_sets[m]: per-replica selection /
        validation indices (into `select_table`, default `table`), scored every epoch; the
        best-epoch weights are kept in ``self.best_flat``.

        loss_table (E3, arm A2): (len(table), K) per-window dB loss of every beam. When given, the TRAINING loss is
        the expected-dB loss + ``ce_weight`` * CE; the selection loss (``predict``) stays hard CE. When None the
        default CE path below is exactly the original one.
        """
        M, dev = self.M, self.device
        epochs = np.broadcast_to(np.asarray(epochs), (M,)).astype(int).copy()
        seeds = list(range(M)) if seeds is None else list(seeds)
        gens = [torch.Generator().manual_seed(int(s)) for s in seeds]
        n = np.array([len(ix) for ix in train_sets])
        S = int(-(-n.max() // batch_size))
        steps_per = -(-n // batch_size)
        steps_per_t = torch.as_tensor(steps_per, device=dev)
        warm_steps = torch.as_tensor(np.maximum(1, warmup_epochs * steps_per), device=dev, dtype=torch.float32)
        ep_t = torch.as_tensor(epochs, device=dev, dtype=torch.float32)
        n_t = torch.as_tensor(n, device=dev, dtype=torch.float32)
        valid_all = (torch.arange(S * batch_size)[None] < torch.as_tensor(n)[:, None]).to(dev).float()
        sets = [np.asarray(ix) for ix in train_sets]

        sel_table = select_table or table
        best_loss = torch.full((M,), float("inf"), device=dev)
        best_epoch = torch.zeros(M, dtype=torch.long, device=dev)
        self.best_flat = self.flat.detach().clone() if select_sets is not None else None
        train_hist: list[torch.Tensor] = []
        sel_hist: list[torch.Tensor] = []
        final_sel = torch.full((M,), float("nan"), device=dev)
        nan = torch.full((M,), float("nan"), device=dev)

        for epoch in range(1, int(epochs.max()) + 1):
            rows = torch.zeros(M, S * batch_size, dtype=torch.long)
            for i in range(M):
                perm = torch.randperm(int(n[i]), generator=gens[i])
                rows[i, : n[i]] = torch.as_tensor(sets[i], dtype=torch.long)[perm]
            rows = rows.to(dev)
            ep_active = torch.as_tensor(epochs >= epoch, device=dev)
            cos = 0.5 * (1 + torch.cos(math.pi * (epoch - 1) / ep_t)) if cosine else torch.ones(M, device=dev)
            tl = torch.zeros(M, device=dev)
            for s in range(S):
                sl = slice(s * batch_size, (s + 1) * batch_size)
                x, y = table.gather(rows[:, sl])
                logits = self._forward(self.flat, x, train=True)
                if loss_table is None:
                    loss, tot = self._weighted_ce(logits, y, valid_all[:, sl])
                else:
                    loss, tot = self._expected_db_loss(logits, y, valid_all[:, sl], loss_table[rows[:, sl]], ce_weight)
                loss.sum().backward()  # type: ignore[no-untyped-call]  # torch stub lacks annotations
                active = ep_active & (s < steps_per_t)
                lr_t = self.lr * cos
                if warmup_epochs:
                    lr_t = lr_t * ((self.t + 1) / warm_steps).clamp(max=1.0)
                self._clip_and_step(lr_t, active)
                tl += tot.detach() * active.float()
            train_hist.append(torch.where(ep_active, tl / n_t, nan))
            if select_sets is not None:
                sel = torch.where(ep_active, self.predict(sel_table, select_sets, select_batch_size), nan)
                improved = ep_active & (sel < best_loss)
                best_loss = torch.where(improved, sel, best_loss)
                best_epoch = torch.where(improved, torch.full_like(best_epoch, epoch), best_epoch)
                self.best_flat = torch.where(improved[:, None], self.flat.detach(), cast(torch.Tensor, self.best_flat))
                sel_hist.append(sel)
                final_sel = torch.where(torch.as_tensor(epochs == epoch, device=dev), sel, final_sel)
        def stack(h: list[torch.Tensor]) -> npt.NDArray[Any]:  # single sync at the end
            return cast(npt.NDArray[Any], torch.stack(h).cpu().numpy())

        return FitResult(
            train_loss=stack(train_hist), epochs=epochs,
            select_loss=stack(sel_hist) if sel_hist else np.full((len(train_hist), M), np.nan),
            best_epoch=best_epoch.cpu().numpy(), best_select_loss=best_loss.cpu().numpy(),
            final_select_loss=final_sel.cpu().numpy(),
        )

    # ---- extraction
    def state_dict(self, i: int, which: str = "final") -> dict[str, torch.Tensor]:
        """Replica i's weights as a regular state_dict ('final', or 'best' selection epoch)."""
        flat = self.flat.detach() if which == "final" else cast(torch.Tensor, self.best_flat)
        sd = {n: p[i].clone() for n, p in self._params(flat).items()}
        sd.update({k: v[i].clone() for k, v in self.buffers.items()})
        return sd

    def load_into(self, models: list[nn.Module], which: str = "final") -> None:
        for i, m in enumerate(models):
            m.load_state_dict(self.state_dict(i, which))
