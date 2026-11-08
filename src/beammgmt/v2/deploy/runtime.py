"""Score functions: the 64 beam logits for one window, from an ONNX file or an in-memory PyTorch model."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from beammgmt.v2.pipeline._compat import Arr

ScoreFn = Callable[[Arr, Arr], Arr]  # (beam (L,), gps (L, D)) -> logits (64,)


class OnnxScorer:
    """onnxruntime CPU session over a (possibly INT8) export; feeds only the inputs the graph declares."""

    def __init__(self, path: str | Path, threads: int = 1) -> None:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.session: Any = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.input_names: list[str] = [i.name for i in self.session.get_inputs()]

    def batch(self, beam: Arr, gps: Arr) -> Arr:
        """beam (B, L) int64, gps (B, L, D) float32 -> logits (B, 64) float32."""
        feed: dict[str, Arr] = {}
        if "beam" in self.input_names:
            feed["beam"] = np.ascontiguousarray(beam, dtype=np.int64)
        if "gps" in self.input_names:
            feed["gps"] = np.ascontiguousarray(gps, dtype=np.float32)
        out: Any = self.session.run(None, feed)[0]
        return np.asarray(out, dtype=np.float32)

    def __call__(self, beam: Arr, gps: Arr) -> Arr:
        return np.asarray(self.batch(beam[None], gps[None])[0])


class TorchScorer:
    """The same interface over an ``nn.Module`` (used by tests and for ONNX parity checks)."""

    def __init__(self, model: Any, modalities: tuple[str, ...]) -> None:
        self.model = model.eval()
        self.modalities = modalities

    def batch(self, beam: Arr, gps: Arr) -> Arr:
        inp: dict[str, torch.Tensor] = {"beam": torch.from_numpy(np.ascontiguousarray(beam, dtype=np.int64))}
        if "gps" in self.modalities:
            inp["gps"] = torch.from_numpy(np.ascontiguousarray(gps, dtype=np.float32))
        with torch.no_grad():
            out = self.model(inp)
        return np.asarray(out.float().numpy(), dtype=np.float32)

    def __call__(self, beam: Arr, gps: Arr) -> Arr:
        return np.asarray(self.batch(beam[None], gps[None])[0])
