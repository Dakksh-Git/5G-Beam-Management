# ruff: noqa: E501  (markdown table rows)
"""E1 metrics, pre-registered contrast families (Holm per site), MDE and the results tables.

Frames scored are the *link* frames (strongest beam >= 3 dB above the scenario noise floor, v1 definition,
evaluated at the target frame). Learned models are scored per seed and averaged per frame (seed-averaged
dB loss / hit indicator), as v1 `compare_models` does; the pass is the independent unit for every
confidence interval and p-value.

Contrast families, per site (Holm within each family):

* P (primary), 12 tests: dB(K) of tf_beam_gps minus dB(K) of gbm, 4 horizons x K in {1, 2, 4}.
* H, 4 tests: dB(K=1) of tf_beam_gps minus sample-and-hold, 4 horizons.
* S (secondary, context), 24 tests: tf_beam_gps minus tf_gps and minus tf_beam, 4 horizons x K in {1, 2, 4}.

A contrast is a difference of dB losses, so negative favours tf_beam_gps. Verdict: "win" if the Holm-adjusted
p <= 0.05 and the mean difference is negative, "loss" if adjusted p <= 0.05 and positive; otherwise "ties" if
the site MDE of that test is <= 0.01 dB, else "unresolved". `ci_adj` is the Bonferroni(m) bootstrap interval of
the family (a conservative stand-in for Holm-adjusted coverage); `ci` is the unadjusted 95% pass bootstrap.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from beammgmt.v2.eval import metrics as M
from beammgmt.v2.eval import report
from beammgmt.v2.eval import stats as S

from ._compat import Arr

PRIMARY_KS = (1, 2, 4)
KPI_KS = tuple(range(1, 10))
HORIZONS = (0.1, 0.5, 1.0, 2.0)
TIE_MDE_DB = 0.01
N_BOOT = 5000
ALPHA = 0.05
LEARNED = ("tf_gps", "tf_beam", "tf_beam_gps")
BASELINE_ORDER = ("full_sweep", "hold", "hier_8x8", "gps_knn", "gbm")


@dataclass
class HorizonData:
    """Everything needed to score one (site, horizon), aligned to the common set of test windows."""

    horizon: float
    powers: Arr  # (n, 64)
    groups: Arr  # (n,) pass ids
    mask: Arr  # (n,) link & valid frames
    rankings: dict[str, list[Arr]]  # model -> per seed list of (n, 64) rankings (one entry for baselines)
    stats: dict[str, Any]
    n_windows_total: int
    padded_frac: float


def link_valid_mask(link_at_target: Arr, powers: Arr) -> Arr:
    link: Arr = np.asarray(link_at_target, bool) & np.asarray(M.valid_frames(powers), bool)
    return link


def seed_avg_db(d: HorizonData, model: str, k: int) -> Arr:
    return np.asarray(np.mean([M.served_loss_db(d.powers, r, k) for r in d.rankings[model]], axis=0))


def model_rows(d: HorizonData, model: str) -> list[dict[str, Any]]:
    """Tidy KPI rows (one per K) of a model, averaged over its seeds."""
    per_seed = [report.kpi_row(model, d.powers, r, d.mask, ks=KPI_KS) for r in d.rankings[model]]
    rows: list[dict[str, Any]] = []
    for i in range(len(per_seed[0])):
        row: dict[str, Any] = dict(per_seed[0][i])
        for key, v in row.items():
            if isinstance(v, float):
                row[key] = float(np.nanmean([ps[i][key] for ps in per_seed]))
        rows.append(row)
    return rows


def _boot_ci(diff: Arr, groups: Arr, rng: np.random.Generator, alpha: float, n_boot: int = N_BOOT) -> tuple[float, float]:
    passes = np.unique(groups)
    sums = np.array([diff[groups == p].sum() for p in passes])
    counts = np.array([(groups == p).sum() for p in passes])
    idx = rng.integers(0, len(passes), (n_boot, len(passes)))
    boot = sums[idx].sum(1) / np.maximum(counts[idx].sum(1), 1)
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


@dataclass(frozen=True)
class ContrastSpec:
    family: str
    horizon: float
    k: int
    a: str
    b: str


def contrast_specs() -> list[ContrastSpec]:
    """The pre-registered contrasts of ONE site, in a fixed order (12 P + 4 H + 24 S)."""
    specs = [ContrastSpec("P", h, k, "tf_beam_gps", "gbm") for h in HORIZONS for k in PRIMARY_KS]
    specs += [ContrastSpec("H", h, 1, "tf_beam_gps", "hold") for h in HORIZONS]
    specs += [ContrastSpec("S", h, k, "tf_beam_gps", b) for b in ("tf_gps", "tf_beam") for h in HORIZONS for k in PRIMARY_KS]
    return specs


def contrast_specs_family(fam: str) -> list[ContrastSpec]:
    return [s for s in contrast_specs() if s.family == fam]


def verdict(r: dict[str, Any]) -> str:
    if r["reject_holm"]:
        return "win" if r["mean_db_diff"] < 0 else "loss"
    return "ties" if r["mde"] <= TIE_MDE_DB else "unresolved"


def _diff(d: HorizonData, r: dict[str, Any]) -> tuple[Arr, Arr]:
    a, b = seed_avg_db(d, r["a"], r["k"]), seed_avg_db(d, r["b"], r["k"])
    keep = d.mask & ~np.isnan(a - b)
    return np.asarray((a - b)[keep]), np.asarray(d.groups[keep])


def run_contrasts(site: str, data: dict[float, HorizonData], seed: int = 20261108) -> list[dict[str, Any]]:
    """All pre-registered contrasts that can be formed from `data` (horizons/models missing are skipped)."""
    rows: list[dict[str, Any]] = []
    for i, sp in enumerate(contrast_specs()):
        d = data.get(sp.horizon)
        if d is None or sp.a not in d.rankings or sp.b not in d.rankings:
            continue
        a, b = seed_avg_db(d, sp.a, sp.k), seed_avg_db(d, sp.b, sp.k)
        ps = S.paired_contrast(a, b, d.groups, np.random.default_rng(seed + i), N_BOOT, d.mask)
        row: dict[str, Any] = {"site": site, "family": sp.family, "horizon": sp.horizon, "k": sp.k, "a": sp.a, "b": sp.b,
                               "mean_db_diff": ps.mean, "ci_lo": ps.ci_lo, "ci_hi": ps.ci_hi, "p": ps.p,
                               "n_passes": ps.n_passes, "_i": i}
        diff, g = _diff(d, row)
        mde = S.mde_per_site(diff, g)
        row.update({"n_frames": int(len(diff)), "mde": float(mde["mde"]), "se": float(mde["se"])})
        rows.append(row)
    for fam in ("P", "H", "S"):
        sel = [r for r in rows if r["family"] == fam]
        if not sel:
            continue
        # Holm is defined over the whole declared family; a partial run adjusts over the tests present
        adj, rej = S.holm([r["p"] for r in sel], ALPHA)
        m = len(contrast_specs_family(fam))
        for r, pa, rj in zip(sel, adj, rej, strict=True):
            r["p_holm"], r["reject_holm"], r["family_size"] = float(pa), bool(rj), len(sel)
            diff, g = _diff(data[r["horizon"]], r)
            lo, hi = _boot_ci(diff, g, np.random.default_rng(seed + 10_000 + r["_i"]), ALPHA / m)
            r["ci_adj_lo"], r["ci_adj_hi"] = lo, hi
            r["verdict"] = verdict(r)
    for r in rows:
        r.pop("_i")
    return rows


# ------------------------------------------------------------------ tables


def horizon_summary(d: HorizonData, site: str) -> dict[str, Any]:
    models = [m for m in (*LEARNED, *BASELINE_ORDER) if m in d.rankings]
    return {
        "site": site, "horizon": d.horizon, "n_windows_total": d.n_windows_total, "n_scored_windows": int(len(d.powers)),
        "n_link_frames": int(d.mask.sum()), "n_passes": int(len(np.unique(d.groups))), "padded_frac": d.padded_frac,
        "window_stats": d.stats, "n_seeds": {m: len(d.rankings[m]) for m in models},
        "models": {m: model_rows(d, m) for m in models},
    }


def _row_at(rows: list[dict[str, Any]], k: int) -> dict[str, Any]:
    return next(r for r in rows if r["k"] == k)


def _fmt(v: Any, nd: int = 3, pct: bool = False) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    return f"{100 * v:.1f}%" if pct else f"{v:.{nd}f}"


def to_markdown(results: dict[str, Any]) -> str:
    out = ["# E1 results DRAFT (tables only, no interpretation)", "",
           "Generated by `scripts/v2_run_e1.py`. dB values are the mean link-frame dB loss of the best beam among the "
           "predictor's top K (lower is better); learned models are averaged over seeds per frame. "
           "Overhead reduction is 1 - K/64.", ""]
    out += ["## Data and drops", "", "| site | horizon (s) | candidate windows | kept | dropped | dropped past pass end | dropped gap | "
            "scored windows | link frames | passes | padded-window share |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for site, sres in results["sites"].items():
        for hs in sres["horizons"].values():
            st = hs["window_stats"]
            out.append(f"| {site} | {hs['horizon']} | {st['candidates']} | {st['kept']} | {st['dropped']} ({_fmt(st['drop_frac'], pct=True)}) | "
                       f"{st['dropped_past_pass_end']} | {st['dropped_gap']} | {hs['n_scored_windows']} | {hs['n_link_frames']} | "
                       f"{hs['n_passes']} | {_fmt(hs['padded_frac'], pct=True)} |")
    for site, sres in results["sites"].items():
        out += ["", f"## {site}: overhead and KPIs"]
        for hs in sres["horizons"].values():
            out += ["", f"### {site}, horizon {hs['horizon']} s", "",
                    "| model | seeds | dB K=1 | dB K=2 | dB K=4 | hit K=1 | hit K=4 | 1 dB margin | avg L1-RSRP diff (dB) | "
                    "within 0.25 dB | within 0.5 dB |", "|---|---|---|---|---|---|---|---|---|---|---|"]
            for m, rows in hs["models"].items():
                r1, r2, r4 = _row_at(rows, 1), _row_at(rows, 2), _row_at(rows, 4)
                out.append(f"| {m} | {hs['n_seeds'][m]} | {_fmt(r1['mean_db_loss'])} | {_fmt(r2['mean_db_loss'])} | "
                           f"{_fmt(r4['mean_db_loss'])} | {_fmt(r1['topk_hit'], pct=True)} | {_fmt(r4['topk_hit'], pct=True)} | "
                           f"{_fmt(r1['margin_1db'], pct=True)} | {_fmt(r1['avg_l1_rsrp_diff_db'])} | "
                           f"{_fmt(r1['within_0.25db'], pct=True)} | {_fmt(r1['within_0.5db'], pct=True)} |")
            out += ["", "| reference at its own sweep size | beams measured | overhead reduction | dB loss | hit |", "|---|---|---|---|---|"]
            if "hold" in hs["models"]:
                for k in (1, 3, 5, 9):
                    r = _row_at(hs["models"]["hold"], k)
                    name = "sample-and-hold" if k == 1 else f"hold + local sweep K={k}"
                    out.append(f"| {name} | {k} | {_fmt(1 - k / 64, pct=True)} | {_fmt(r['mean_db_loss'])} | {_fmt(r['topk_hit'], pct=True)} |")
            if "hier_8x8" in hs["models"]:
                r = _row_at(hs["models"]["hier_8x8"], 8)
                out.append(f"| hierarchical 8+8 (wide beams emulated, approximate) | 16 | {_fmt(1 - 16 / 64, pct=True)} | "
                           f"{_fmt(r['mean_db_loss'])} | {_fmt(r['topk_hit'], pct=True)} |")
            if "full_sweep" in hs["models"]:
                out.append("| full sweep | 64 | 0.0% | 0.000 | 100.0% |")
            out += ["", "Overhead curve, dB loss by K (link frames):", "",
                    "| model | " + " | ".join(f"K={k}" for k in KPI_KS) + " |", "|---|" + "---|" * len(KPI_KS)]
            for m, rows in hs["models"].items():
                out.append(f"| {m} | " + " | ".join(_fmt(_row_at(rows, k)["mean_db_loss"]) for k in KPI_KS) + " |")
        out += ["", f"### {site}: pre-registered contrasts (negative = tf_beam_gps better)", "",
                "| family | horizon | K | contrast | mean dB diff | 95% CI | CI (Bonferroni family) | p | p Holm | MDE (dB) | passes | verdict |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sres["contrasts"]:
            out.append(f"| {r['family']} | {r['horizon']} | {r['k']} | {r['a']} - {r['b']} | {_fmt(r['mean_db_diff'], 4)} | "
                       f"[{_fmt(r['ci_lo'], 4)}, {_fmt(r['ci_hi'], 4)}] | [{_fmt(r['ci_adj_lo'], 4)}, {_fmt(r['ci_adj_hi'], 4)}] | "
                       f"{_fmt(r['p'], 4)} | {_fmt(r['p_holm'], 4)} | {_fmt(r['mde'], 4)} | {r['n_passes']} | {r['verdict']} |")
    return "\n".join(out) + "\n"
