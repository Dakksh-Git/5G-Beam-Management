"""Tidy result table and markdown rendering (no tabulate dependency)."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from . import metrics as M

__all__ = ["kpi_row", "kpi_table", "to_markdown"]


def kpi_row(name: str, powers: npt.NDArray[Any], ranking: npt.NDArray[Any], mask: npt.NDArray[Any] | None = None,
            ks: tuple[int, ...] = (1, 2, 4, 8),
            tolerances: tuple[float, ...] = (0.25, 0.5, 1.0)) -> list[dict[str, Any]]:
    """One tidy row per K for a predictor: overhead curve plus the TR 38.843 KPIs of its top-1 beam."""
    pred = ranking[:, 0]
    loss1 = M.frame_db_loss(powers, pred)
    base = {"model": name, "top1": M.top1_accuracy(powers, pred, mask),
            "avg_l1_rsrp_diff_db": M.avg_l1_rsrp_diff(loss1, mask),
            "margin_1db": M.margin_accuracy(loss1, 1.0, mask),
            "power_ratio": M.power_ratio(powers, pred, mask),
            **{f"within_{t}db": M.tolerance_accuracy(loss1, t, mask) for t in tolerances}}
    if ranking.shape[1] >= 3:
        ok = M.valid_frames(powers) if mask is None else (np.asarray(mask, bool) & M.valid_frames(powers))
        base["dba"] = M.dba(ranking[ok], M.true_best(powers)[ok])
    rows = []
    for c in M.overhead_curve(powers, ranking, ks, mask):
        rows.append({**base, **c})
    return rows


def kpi_table(
    entries: dict[str, npt.NDArray[Any]],
    powers: npt.NDArray[Any],
    mask: npt.NDArray[Any] | None = None,
    **kw: Any,
) -> pd.DataFrame:
    """``entries`` maps model name -> ranking (N, K); returns the tidy table, one row per (model, K)."""
    return pd.DataFrame([r for name, rk in entries.items() for r in kpi_row(name, powers, rk, mask, **kw)])


def to_markdown(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    """GitHub-flavoured markdown table."""
    cells = [[format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v) for v in row]
             for row in df.itertuples(index=False)]
    head = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in cells]
    return "\n".join(lines)
