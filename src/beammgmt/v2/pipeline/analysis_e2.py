# ruff: noqa: E501  (markdown table rows)
"""E2 contrast families (Holm per held-out site), verdicts and the results tables.

Frames scored are the held-out site's *link* frames of every window except those of its calibration pass.
Learned models are seed-averaged per frame; the pass is the unit of every CI and p-value (as in E1).
A contrast is a difference of dB losses, so negative favours the first predictor.

Per held-out site (names: ``CAL`` = tf_beam_gps calibrated LOSO, ``ZS`` = zero-shot, ``E1REF`` = the E1
tf_beam_gps of that site, matched on frames):

* T (primary), 12 tests: CAL - hold at equal K in {1, 3, 5}, 4 horizons;
* G (transfer gap), 12 tests: CAL - E1REF on the frames both scored;
* S (secondary, context), 36 tests, one Holm family: CAL - ZS, tf_beam - hold, CAL - gbm, 4 horizons x 3 K.

Verdicts. T and S: "transfers" (T) / "better" (S) if the Holm-adjusted p <= 0.05 with a negative mean, "worse"
if positive, else "ties" if the site MDE <= 0.01 dB, else "unresolved". G: "no measurable gap" if the
family-adjusted CI lies within +-0.01 dB, else "gap" (CAL worse) / "cal better" if Holm rejects, else
"unresolved". ``ci_adj`` is the Bonferroni(m) bootstrap interval of the declared family size (the E1 stand-in
for Holm-adjusted coverage).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from beammgmt.v2.eval import stats as S

from .analysis import (
    ALPHA,
    HORIZONS,
    KPI_KS,
    N_BOOT,
    TIE_MDE_DB,
    HorizonData,
    _boot_ci,
    _fmt,
    _row_at,
    model_rows,
    seed_avg_db,
)

CAL, ZS, E1REF = "tf_beam_gps_cal", "tf_beam_gps_zs", "e1_tf_beam_gps"
LEARNED_E2 = ("tf_beam", ZS, CAL)
KS = (1, 3, 5)
GAP_EQUIV_DB = 0.01
BASELINE_ORDER = ("full_sweep", "hold", "hier_8x8", "gbm")
FAMILY_SIZES = {"T": 12, "G": 12, "S": 36}


@dataclass(frozen=True)
class Spec:
    family: str
    horizon: float
    k: int
    a: str
    b: str


def contrast_specs() -> list[Spec]:
    specs = [Spec("T", h, k, CAL, "hold") for h in HORIZONS for k in KS]
    specs += [Spec("G", h, k, CAL, E1REF) for h in HORIZONS for k in KS]
    specs += [Spec("S", h, k, a, b) for a, b in ((CAL, ZS), ("tf_beam", "hold"), (CAL, "gbm")) for h in HORIZONS for k in KS]
    return specs


def verdict(r: dict[str, Any]) -> str:
    if r["family"] == "G":
        if r["ci_adj_lo"] >= -GAP_EQUIV_DB and r["ci_adj_hi"] <= GAP_EQUIV_DB:
            return "no measurable gap"
        if r["reject_holm"]:
            return "gap" if r["mean_db_diff"] > 0 else "cal better"
        return "unresolved"
    if r["reject_holm"]:
        if r["mean_db_diff"] < 0:
            return "transfers" if r["family"] == "T" else "better"
        return "worse"
    return "ties" if r["mde"] <= TIE_MDE_DB else "unresolved"


def _diff(d: HorizonData, r: dict[str, Any]) -> tuple[Any, Any]:
    a, b = seed_avg_db(d, r["a"], r["k"]), seed_avg_db(d, r["b"], r["k"])
    keep = d.mask & ~np.isnan(a - b)
    return np.asarray((a - b)[keep]), np.asarray(d.groups[keep])


def run_contrasts(
    site: str, data: dict[float, HorizonData], gdata: dict[float, HorizonData], seed: int = 20261109,
) -> list[dict[str, Any]]:
    """Every pre-registered contrast that can be formed (missing horizons/models/E1 files are skipped)."""
    rows: list[dict[str, Any]] = []
    for i, sp in enumerate(contrast_specs()):
        d = (gdata if sp.family == "G" else data).get(sp.horizon)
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
    for fam, m in FAMILY_SIZES.items():
        sel = [r for r in rows if r["family"] == fam]
        if not sel:
            continue
        adj, rej = S.holm([r["p"] for r in sel], ALPHA)  # a partial run adjusts over the tests present
        for r, pa, rj in zip(sel, adj, rej, strict=True):
            r["p_holm"], r["reject_holm"], r["family_size"] = float(pa), bool(rj), len(sel)
            diff, g = _diff((gdata if fam == "G" else data)[r["horizon"]], r)
            lo, hi = _boot_ci(diff, g, np.random.default_rng(seed + 10_000 + r["_i"]), ALPHA / m)
            r["ci_adj_lo"], r["ci_adj_hi"] = lo, hi
            r["verdict"] = verdict(r)
    for r in rows:
        r.pop("_i")
    return rows


def subset(d: HorizonData, keep: Any) -> HorizonData:
    """The windows ``keep`` (index array into d's rows) of a HorizonData; seeds and models untouched."""
    return HorizonData(d.horizon, d.powers[keep], d.groups[keep], d.mask[keep],
                       {m: [r[keep] for r in rs] for m, rs in d.rankings.items()}, d.stats, d.n_windows_total, d.padded_frac)


def horizon_summary(d: HorizonData, site: str, extra: dict[str, Any]) -> dict[str, Any]:
    models = [m for m in (*LEARNED_E2, *BASELINE_ORDER) if m in d.rankings]
    return {
        "site": site, "horizon": d.horizon, "n_windows_total": d.n_windows_total, "n_scored_windows": int(len(d.powers)),
        "n_link_frames": int(d.mask.sum()), "n_passes": int(len(np.unique(d.groups))), "padded_frac": d.padded_frac,
        "window_stats": d.stats, "n_seeds": {m: len(d.rankings[m]) for m in models},
        "models": {m: model_rows(d, m) for m in models}, **extra,
    }


def to_markdown(results: dict[str, Any]) -> str:
    out = ["# E2 results DRAFT (tables only, no interpretation)", "",
           "Generated by `scripts/v2_run_e2.py`. dB values are the mean link-frame dB loss of the best beam among the "
           "predictor's top K (lower is better); learned models are averaged over seeds per frame. The calibration pass "
           "of each held-out site is excluded for every predictor. Overhead reduction is 1 - K/64.", ""]
    out += ["## Calibration (fitted on the first pass in time of each site; a = 45.3 fixed)", "",
            "| site | zero-shot reference bearing (deg) | fitted theta (deg) | b | boresight-equivalent (deg) | note estimate (deg) | RMSE (beams) | frames | calibration pass |",
            "|---|---|---|---|---|---|---|---|---|"]
    for site, c in results.get("calibration", {}).items():
        out.append(f"| {site} | {_fmt(c['zero_shot_reference_deg'], 1)} | {_fmt(c['theta_deg'], 1)} | {_fmt(c['b'], 1)} | "
                   f"{_fmt(c['boresight_deg'], 1)} | {c.get('note_estimate_deg', '-')} | {_fmt(c['rmse_beams'], 2)} | {c['n_frames']} | {c['pass_uid']} |")
    out += ["", "## Data and drops", "", "| held-out site | horizon (s) | candidate windows (all sites) | kept | dropped | scored windows (site, minus calibration pass) | link frames | passes |",
            "|---|---|---|---|---|---|---|---|"]
    for site, sres in results["sites"].items():
        for hs in sres["horizons"].values():
            st = hs["window_stats"]
            out.append(f"| {site} | {hs['horizon']} | {st['candidates']} | {st['kept']} | {st['dropped']} ({_fmt(st['drop_frac'], pct=True)}) | "
                       f"{hs['n_scored_windows']} | {hs['n_link_frames']} | {hs['n_passes']} |")
    for site, sres in results["sites"].items():
        out += ["", f"## Held-out {site}"]
        for hs in sres["horizons"].values():
            out += ["", f"### {site}, horizon {hs['horizon']} s", "",
                    "| model | seeds | dB K=1 | dB K=3 | dB K=5 | hit K=1 | hit K=5 | 1 dB margin | avg L1-RSRP diff (dB) |",
                    "|---|---|---|---|---|---|---|---|---|"]
            for m, rows in hs["models"].items():
                r1, r3, r5 = _row_at(rows, 1), _row_at(rows, 3), _row_at(rows, 5)
                out.append(f"| {m} | {hs['n_seeds'][m]} | {_fmt(r1['mean_db_loss'])} | {_fmt(r3['mean_db_loss'])} | {_fmt(r5['mean_db_loss'])} | "
                           f"{_fmt(r1['topk_hit'], pct=True)} | {_fmt(r5['topk_hit'], pct=True)} | {_fmt(r1['margin_1db'], pct=True)} | {_fmt(r1['avg_l1_rsrp_diff_db'])} |")
            if "hold" in hs["models"]:
                out += ["", "| reference at its own sweep size | beams measured | overhead reduction | dB loss | hit |", "|---|---|---|---|---|"]
                for k in (1, 3, 5):
                    r = _row_at(hs["models"]["hold"], k)
                    name = "sample-and-hold" if k == 1 else f"hold + local sweep K={k}"
                    out.append(f"| {name} | {k} | {_fmt(1 - k / 64, pct=True)} | {_fmt(r['mean_db_loss'])} | {_fmt(r['topk_hit'], pct=True)} |")
                if "hier_8x8" in hs["models"]:
                    r = _row_at(hs["models"]["hier_8x8"], 8)
                    out.append(f"| hierarchical 8+8 (wide beams emulated, approximate) | 16 | {_fmt(1 - 16 / 64, pct=True)} | {_fmt(r['mean_db_loss'])} | {_fmt(r['topk_hit'], pct=True)} |")
                if "full_sweep" in hs["models"]:
                    out.append("| full sweep | 64 | 0.0% | 0.000 | 100.0% |")
            ref = hs.get("e1_reference")
            if ref:
                vals = ", ".join(f"{m} K={k}: {_fmt(_row_at(ref['models'][m], k)['mean_db_loss'])}" for m in (E1REF, CAL) for k in KS)
                out += ["", f"Known-site reference on the {ref['n_link_frames']} link frames both scored: {vals}.", ""]
            elif hs.get("e1_reference_missing"):
                out += ["", f"Family G skipped for this cell: {hs['e1_reference_missing']}", ""]
            out += ["", "Overhead curve, dB loss by K (link frames):", "",
                    "| model | " + " | ".join(f"K={k}" for k in KPI_KS) + " |", "|---|" + "---|" * len(KPI_KS)]
            for m, rows in hs["models"].items():
                out.append(f"| {m} | " + " | ".join(_fmt(_row_at(rows, k)["mean_db_loss"]) for k in KPI_KS) + " |")
        out += ["", f"### {site}: pre-registered contrasts (negative = first predictor better)", "",
                "| family | horizon | K | contrast | mean dB diff | 95% CI | CI (Bonferroni family) | p | p Holm | MDE (dB) | passes | verdict |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sres["contrasts"]:
            out.append(f"| {r['family']} | {r['horizon']} | {r['k']} | {r['a']} - {r['b']} | {_fmt(r['mean_db_diff'], 4)} | "
                       f"[{_fmt(r['ci_lo'], 4)}, {_fmt(r['ci_hi'], 4)}] | [{_fmt(r['ci_adj_lo'], 4)}, {_fmt(r['ci_adj_hi'], 4)}] | "
                       f"{_fmt(r['p'], 4)} | {_fmt(r['p_holm'], 4)} | {_fmt(r['mde'], 4)} | {r['n_passes']} | {r['verdict']} |")
    san = results.get("sanity")
    if san:
        out += ["", "## Sanity checks", "", "| site | horizon | full sweep dB (K=64 ranking at K=1) | hold dB K=1 (E2 frames) | hold dB K=1 (standalone site windows, same frames) |", "|---|---|---|---|---|"]
        for s in san:
            out.append(f"| {s['site']} | {s['horizon']} | {_fmt(s['full_sweep_db'], 6)} | {_fmt(s['hold_k1_db'], 6)} | {_fmt(s['hold_k1_db_standalone'], 6)} |")
    return "\n".join(out) + "\n"
