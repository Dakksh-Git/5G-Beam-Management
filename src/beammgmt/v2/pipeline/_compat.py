"""Adapters to the older (v1 and not-yet-annotated v2) code.

Everything untyped that the pipeline calls goes through here, typed as ``Any`` at the boundary, so the
pipeline modules stay strictly typed and keep passing ``mypy`` whatever happens to the annotations of
the modules they call.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from beammgmt.data import deepsense6g as _ds
from beammgmt.data import splitting as _split
from beammgmt.models import multimodal as _mm
from beammgmt.utils import seed as _seed
from beammgmt.v2.data import windows as _win
from beammgmt.v2.train import batched as _batched

Arr = npt.NDArray[Any]

geo_features: Callable[..., Arr] = _ds.geo_features
inner_pass_split: Callable[..., tuple[Arr, Arr]] = _split.inner_pass_split
pass_kfold: Callable[..., list[tuple[Arr, Arr]]] = _win.pass_kfold
build_windows: Callable[..., Any] = _win.build_windows
set_seed: Callable[[int], None] = _seed.set_seed
MultimodalBeamTransformer: Callable[..., Any] = _mm.MultimodalBeamTransformer
BatchedTrainer: Callable[..., Any] = _batched.BatchedTrainer
WindowTable: Callable[..., Any] = _batched.WindowTable
select_budgets: Callable[..., dict[Any, Any]] = _batched.select_budgets

__all__ = ["Arr", "geo_features", "inner_pass_split", "pass_kfold", "build_windows", "set_seed",
           "MultimodalBeamTransformer", "BatchedTrainer", "WindowTable", "select_budgets", "np"]
