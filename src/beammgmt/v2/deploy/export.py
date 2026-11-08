"""ONNX export, INT8 quantisation, parity checks, CPU latency and complexity of the beam-prediction models.

Engineering measurements only: nothing here is a scientific result about model accuracy.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from beammgmt.v2.pipeline._compat import Arr

from .runtime import OnnxScorer, TorchScorer

OPSET = 17


class _Flat(nn.Module):
    """Positional-tensor wrapper (ONNX has no dict inputs): inputs in the order beam, gps for the active ones."""

    def __init__(self, model: Any, modalities: tuple[str, ...]) -> None:
        super().__init__()
        self.model = model
        self.modalities = modalities

    def forward(self, *xs: torch.Tensor) -> torch.Tensor:
        names = [m for m in ("beam", "gps") if m in self.modalities]
        out: torch.Tensor = self.model(dict(zip(names, xs, strict=True)))
        return out


def input_names(modalities: tuple[str, ...]) -> list[str]:
    return [m for m in ("beam", "gps") if m in modalities]


def example_inputs(modalities: tuple[str, ...], seq_len: int, gps_dim: int, batch: int = 2) -> tuple[torch.Tensor, ...]:
    xs: list[torch.Tensor] = []
    if "beam" in modalities:
        xs.append(torch.zeros(batch, seq_len, dtype=torch.int64))
    if "gps" in modalities:
        xs.append(torch.zeros(batch, seq_len, gps_dim, dtype=torch.float32))
    return tuple(xs)


def export_onnx(model: Any, modalities: tuple[str, ...], path: Path, seq_len: int, gps_dim: int) -> None:
    """FP32 ONNX, opset >= 17, dynamic batch axis on every input and on the logits."""
    names = input_names(modalities)
    path.parent.mkdir(parents=True, exist_ok=True)
    wrap = _Flat(model.eval(), modalities).eval()
    torch.backends.mha.set_fastpath_enabled(False)  # the fused encoder-layer kernel has no ONNX symbolic
    try:
        with torch.no_grad():
            torch.onnx.export(
                wrap, example_inputs(modalities, seq_len, gps_dim), str(path), input_names=names,
                output_names=["logits"], dynamic_axes={**{n: {0: "batch"} for n in names}, "logits": {0: "batch"}},
                opset_version=OPSET, dynamo=False,
            )
    finally:
        torch.backends.mha.set_fastpath_enabled(True)


def quantize_int8(src: Path, dst: Path) -> None:
    """Dynamic INT8 weight quantisation (onnxruntime): MatMul/Gemm weights int8, activations quantised on the fly."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)


def param_count(model: Any) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def flops_per_inference(model: Any, modalities: tuple[str, ...], seq_len: int, gps_dim: int) -> int:
    """FLOPs (2 x MACs) of one forward pass at batch 1, counted by torch's FlopCounterMode (matmuls, attention)."""
    from torch.utils.flop_counter import FlopCounterMode

    wrap = _Flat(model.eval(), modalities).eval()
    xs = example_inputs(modalities, seq_len, gps_dim, batch=1)
    torch.backends.mha.set_fastpath_enabled(False)  # the fused kernel is invisible to the counter
    try:
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            wrap(*xs)
    finally:
        torch.backends.mha.set_fastpath_enabled(True)
    return int(fc.get_total_flops())


def topk_sets(logits: Arr, k: int) -> Arr:
    return np.argsort(-logits, axis=1, kind="stable")[:, :k]


def compare_logits(ref: Arr, other: Arr, ks: tuple[int, ...] = (1, 3, 5, 8)) -> dict[str, float]:
    """Max abs logit difference and top-K agreement of ``other`` against ``ref``.

    ``top{K}_set_agree`` = mean |topK(ref) & topK(other)| / K;  ``top1_in_top{K}`` = share of frames where the
    reference's top-1 beam is within the other's top-K (the sweep that would still contain it)."""
    d = np.abs(ref - other)
    out: dict[str, float] = {"max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean())}
    for k in ks:
        a, b = topk_sets(ref, k), topk_sets(other, k)
        out[f"top{k}_set_agree"] = float(np.mean([len(set(x) & set(y)) / k for x, y in zip(a, b, strict=True)]))
        out[f"top1_in_top{k}"] = float(np.mean([r[0] in set(o) for r, o in zip(a, b, strict=True)]))
    out["top1_agree"] = out["top1_in_top1"]
    return out


@dataclass(frozen=True)
class Latency:
    batch: int
    threads: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    n: int


def measure_latency(
    path: Path, beam: Arr, gps: Arr, batch: int, threads: int, n_iter: int = 300, warmup: int = 30,
) -> Latency:
    """Wall-clock latency of ``session.run`` for one batch, after warm-up (inputs cycled from real windows)."""
    sc = OnnxScorer(path, threads=threads)
    n = len(beam)
    times: list[float] = []
    for i in range(warmup + n_iter):
        idx = (np.arange(batch) + i * batch) % n
        b, g = beam[idx], gps[idx]
        t0 = time.perf_counter()
        sc.batch(b, g)
        dt = (time.perf_counter() - t0) * 1e3
        if i >= warmup:
            times.append(dt)
    a = np.asarray(times)
    return Latency(batch, threads, float(np.percentile(a, 50)), float(np.percentile(a, 95)),
                   float(np.percentile(a, 99)), float(a.mean()), len(a))


def latency_dict(lat: Latency) -> dict[str, Any]:
    return asdict(lat)


def verify_onnx(model: Any, modalities: tuple[str, ...], path: Path, beam: Arr, gps: Arr) -> dict[str, float]:
    """PyTorch vs ONNX FP32 logits on the same windows."""
    ref = TorchScorer(model, modalities).batch(beam, gps)
    got = OnnxScorer(path).batch(beam, gps)
    return compare_logits(ref, got)
