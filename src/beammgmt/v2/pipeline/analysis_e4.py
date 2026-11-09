# ruff: noqa: E501  (markdown table rows)
"""E4 contrast families (Holm per held-out site), verdicts, summary rule and the results tables.

Frames scored are the held-out site's link frames of every window outside A_max (the first max(N) passes of
each of its scenarios), the same for every arm. Learned arms are seed-averaged per frame; the pass is the unit
of every CI and p-value. A contrast is a difference of dB losses, so negative favours the first predictor.

Per held-out site:

* F (primary), 3 N x 4 horizons x 3 K = 36 tests: ft_N - loso;
* R (secondary), 36 tests: ft_N - scratch_N;
* C (context, unadjusted CIs, no verdicts): ft_N - hold, scratch_N - hold; and on the E1-matched frames,
  ft_max - E1 tf_beam_gps.

Verdicts. F: "adapts" if Holm rejects with a negative mean, "hurts" if positive, else "ties" if the site MDE
<= 0.01 dB, else "unresolved". R: "pretraining helps" / "scratch better" / "ties" / "unresolved".
Summary: a site benefits at N if F has >= 1 "adapts" and no "hurts" cell at that N; fine-tuning is recommended
at the smallest N where >= 6 of 8 sites benefit and no site has a "hurts" cell at that N.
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
from .analysis_e2 import BASELINE_ORDER, E1REF, KS

__all__ = ["seed_avg_db"]
SEED = 20261110
MIN_SITES_BENEFIT = 6
ADJUSTED = ("F", "R")


def FT_MAX(n_grid: tuple[int, ...]) -> str:  # noqa: N802  (a name builder, read like a constant)
    return f"ft_{max(n_grid)}"


@dataclass(frozen=True)
class Spec:
    family: str
    horizon: float
    k: int
    a: str
    b: str
    n: int


def contrast_specs(n_grid: tuple[int, ...]) -> list[Spec]:
    specs = [Spec("F", h, k, f"ft_{n}", "loso", n) for n in n_grid for h in HORIZONS for k in KS]
    specs += [Spec("R", h, k, f"ft_{n}", f"scratch_{n}", n) for n in n_grid for h in HORIZONS for k in KS]
    specs += [Spec("C", h, k, f"{arm}_{n}", "hold", n) for arm in ("ft", "scratch") for n in n_grid for h in HORIZONS for k in KS]
    specs += [Spec("C", h, k, FT_MAX(n_grid), E1REF, max(n_grid)) for h in HORIZONS for k in KS]
    return specs


def verdict(r: dict[str, Any]) -> str:
    if r["family"] == "C":
        return "-"
    if r["reject_holm"]:
        if r["mean_db_diff"] < 0:
            return "adapts" if r["family"] == "F" else "pretraining helps"
        return "hurts" if r["family"] == "F" else "scratch better"
    return "ties" if r["mde"] <= TIE_MDE_DB else "unresolved"


def _diff(d: HorizonData, a: str, b: str, k: int) -> tuple[Any, Any]:
    x, y = seed_avg_db(d, a, k), seed_avg_db(d, b, k)
    keep = d.mask & ~np.isnan(x - y)
    return np.asarray((x - y)[keep]), np.asarray(d.groups[keep])


def run_contrasts(
    site: str, data: dict[float, HorizonData], gdata: dict[float, HorizonData], n_grid: tuple[int, ...], seed: int = SEED,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, sp in enumerate(contrast_specs(n_grid)):
        d = (gdata if sp.b == E1REF else data).get(sp.horizon)
        if d is None or sp.a not in d.rankings or sp.b not in d.rankings:
            continue
        a, b = seed_avg_db(d, sp.a, sp.k), seed_avg_db(d, sp.b, sp.k)
        ps = S.paired_contrast(a, b, d.groups, np.random.default_rng(seed + i), N_BOOT, d.mask)
        diff, g = _diff(d, sp.a, sp.b, sp.k)
        mde = S.mde_per_site(diff, g)
        rows.append({"site": site, "family": sp.family, "n": sp.n, "horizon": sp.horizon, "k": sp.k, "a": sp.a, "b": sp.b,
                     "mean_db_diff": ps.mean, "ci_lo": ps.ci_lo, "ci_hi": ps.ci_hi, "p": ps.p, "n_passes": ps.n_passes,
                     "n_frames": int(len(diff)), "mde": float(mde["mde"]), "se": float(mde["se"]), "_i": i, "_d": d})
    declared = {f: sum(1 for s in contrast_specs(n_grid) if s.family == f) for f in ADJUSTED}
    for fam in ADJUSTED:
        sel = [r for r in rows if r["family"] == fam]
        if not sel:
            continue
        adj, rej = S.holm([r["p"] for r in sel], ALPHA)  # a partial run adjusts over the tests present
        for r, pa, rj in zip(sel, adj, rej, strict=True):
            r["p_holm"], r["reject_holm"], r["family_size"] = float(pa), bool(rj), len(sel)
            diff, g = _diff(r["_d"], r["a"], r["b"], r["k"])
            lo, hi = _boot_ci(diff, g, np.random.default_rng(seed + 10_000 + r["_i"]), ALPHA / declared[fam])
            r["ci_adj_lo"], r["ci_adj_hi"] = lo, hi
    for r in rows:
        if r["family"] == "C":
            r["p_holm"], r["reject_holm"], r["ci_adj_lo"], r["ci_adj_hi"] = float("nan"), False, float("nan"), float("nan")
        r["verdict"] = verdict(r)
        r.pop("_i")
        r.pop("_d")
    return rows


def summary(sites: dict[str, Any], n_grid: tuple[int, ...], n_sites: int, min_sites: int = MIN_SITES_BENEFIT) -> dict[str, Any]:
    """The pre-registered reading rule over the held-out sites present."""
    per_n: dict[str, Any] = {}
    recommended: int | None = None
    for n in n_grid:
        benefit, hurts = [], []
        for site, s in sites.items():
            v = [r["verdict"] for r in s["contrasts"] if r["family"] == "F" and r["n"] == n]
            if "hurts" in v:
                hurts.append(site)
            elif "adapts" in v:
                benefit.append(site)
        ok = len(benefit) >= min_sites and not hurts and len(sites) == n_sites
        per_n[str(n)] = {"sites_benefit": benefit, "sites_hurt": hurts, "meets_rule": ok}
        if ok and recommended is None:
            recommended = n
    return {"per_n": per_n, "recommended_n": recommended, "sites_present": len(sites), "sites_expected": n_sites,
            "min_sites": min_sites}


def horizon_summary(d: HorizonData, site: str, extra: dict[str, Any]) -> dict[str, Any]:
    learned = sorted((m for m in d.rankings if m == "loso" or m.startswith(("ft_", "scratch_"))),
                     key=lambda m: (m != "loso", m.split("_")[0] == "scratch", int(m.split("_")[1]) if "_" in m else 0))
    models = [*learned, *(m for m in BASELINE_ORDER if m in d.rankings)]
    return {
        "site": site, "horizon": d.horizon, "n_scored_windows": int(len(d.powers)), "n_link_frames": int(d.mask.sum()),
        "n_passes": int(len(np.unique(d.groups))), "window_stats": d.stats, "n_seeds": {m: len(d.rankings[m]) for m in models},
        "models": {m: model_rows(d, m) for m in models}, **extra,
    }


def to_markdown(results: dict[str, Any]) -> str:
    rc = results["recipe"]
    out = ["# E4 results DRAFT (tables only, no interpretation)", "",
           "Generated by `scripts/v2_run_e4.py` from the design in `docs/v2/experiments/E4_site_adaptation.md`. dB values are the "
           "mean link-frame dB loss of the best beam among the predictor's top K (lower is better); learned arms are averaged over "
           "seeds per frame. Every arm is scored on the held-out site's windows outside A_max (the first "
           f"{max(results['n_grid'])} passes of each of its scenarios). Fine-tune: lr {rc['ft_lr']:g}, {rc['ft_steps']} steps; "
           f"scratch: lr {rc['scratch_lr']:g}, {rc['scratch_steps']} steps; batch {rc['batch']}, fixed in advance, not tuned.", ""]
    for s, why in results.get("flags", {}).items():
        out.append(f"* **Flag (fixed in advance), {s}:** {why}; GPS calibration there is unreliable.")
    sm = results.get("summary", {})
    out += ["", "## Reading rule (pre-registered)", "",
            f"A site benefits at N if family F has at least one 'adapts' cell and no 'hurts' cell at that N. Recommended N: the "
            f"smallest N with at least {sm.get('min_sites', MIN_SITES_BENEFIT)} of {sm.get('sites_expected', '?')} sites benefiting "
            "and no site hurt.", "", "| N | sites that benefit | sites with a 'hurts' cell | rule met |", "|---|---|---|---|"]
    for n, v in sm.get("per_n", {}).items():
        out.append(f"| {n} | {len(v['sites_benefit'])}: {', '.join(v['sites_benefit']) or '-'} | {', '.join(v['sites_hurt']) or '-'} | {'yes' if v['meets_rule'] else 'no'} |")
    rec = sm.get("recommended_n")
    out += ["", f"**Recommended N:** {rec if rec is not None else 'none (not recommended with this recipe)'} "
            f"({sm.get('sites_present', 0)} of {sm.get('sites_expected', '?')} sites present).", ""]
    out += ["## Adaptation cost (labelled full-sweep passes)", "", "| site | N | passes | frames | link frames | seconds of driving |", "|---|---|---|---|---|---|"]
    for site, s in results["sites"].items():
        for n, c in s["adaptation_cost"].items():
            out.append(f"| {site} | {n} | {c['passes']} | {c['frames']} | {c['link_frames']} | {_fmt(c['seconds'], 1)} |")
    out += ["", "## Verdict counts per site (families F and R)", "", "| site | family | N | " + " | ".join(("adapts/helps", "hurts/worse", "ties", "unresolved")) + " |", "|---|---|---|---|---|---|---|"]
    for site, s in results["sites"].items():
        for fam in ADJUSTED:
            for n in results["n_grid"]:
                v = [r["verdict"] for r in s["contrasts"] if r["family"] == fam and r["n"] == n]
                if not v:
                    continue
                good = v.count("adapts") + v.count("pretraining helps")
                bad = v.count("hurts") + v.count("scratch better")
                out.append(f"| {site} | {fam} | {n} | {good} | {bad} | {v.count('ties')} | {v.count('unresolved')} |")
    for site, s in results["sites"].items():
        out += ["", f"## Held-out {site}"]
        for hs in s["horizons"].values():
            out += ["", f"### {site}, horizon {hs['horizon']} s ({hs['n_scored_windows']} windows, {hs['n_link_frames']} link frames, {hs['n_passes']} passes)", "",
                    "| model | seeds | dB K=1 | dB K=3 | dB K=5 | hit K=1 | hit K=5 | 1 dB margin |", "|---|---|---|---|---|---|---|---|"]
            for m, rows in hs["models"].items():
                r1, r3, r5 = _row_at(rows, 1), _row_at(rows, 3), _row_at(rows, 5)
                out.append(f"| {m} | {hs['n_seeds'][m]} | {_fmt(r1['mean_db_loss'])} | {_fmt(r3['mean_db_loss'])} | {_fmt(r5['mean_db_loss'])} | "
                           f"{_fmt(r1['topk_hit'], pct=True)} | {_fmt(r5['topk_hit'], pct=True)} | {_fmt(r1['margin_1db'], pct=True)} |")
            out += ["", "Overhead curve, dB loss by K (link frames):", "", "| model | " + " | ".join(f"K={k}" for k in KPI_KS) + " |", "|---|" + "---|" * len(KPI_KS)]
            for m, rows in hs["models"].items():
                out.append(f"| {m} | " + " | ".join(_fmt(_row_at(rows, k)["mean_db_loss"]) for k in KPI_KS) + " |")
            ref = hs.get("e1_reference")
            if ref:
                vals = ", ".join(f"{m} K={k}: {_fmt(_row_at(rows, k)['mean_db_loss'])}" for m, rows in ref["models"].items() for k in KS)
                out += ["", f"Known-site reference ({ref['e1_site']}, {ref['n_link_frames']} link frames both scored): {vals}."]
            tr = hs.get("training", {})
            if tr:
                out += ["", "| arm | training windows | epochs | train loss first -> last (mean over seeds) |", "|---|---|---|---|"]
                for a, f in tr.items():
                    out.append(f"| {a} | {f['n_train']} | {f['epochs']} | {_fmt(float(np.mean(f['train_loss_first'])), 4)} -> {_fmt(float(np.mean(f['train_loss_last'])), 4)} |")
            lv = hs.get("loso_vs_e2b")
            if lv:
                out += ["", f"Sanity, refit base vs E2b `tf_beam_gps_cal` on {lv['windows']} windows: K=1 {_fmt(lv['loso_k1_db'], 4)} vs "
                        f"{_fmt(lv['e2b_cal_k1_db'], 4)} dB (difference {_fmt(lv['diff_db'], 4)})."]
        out += ["", f"### {site}: contrasts (negative = first predictor better; family C is context, unadjusted)", "",
                "| family | N | horizon | K | contrast | mean dB diff | 95% CI | CI (Bonferroni family) | p | p Holm | MDE (dB) | passes | verdict |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in s["contrasts"]:
            out.append(f"| {r['family']} | {r['n']} | {r['horizon']} | {r['k']} | {r['a']} - {r['b']} | {_fmt(r['mean_db_diff'], 4)} | "
                       f"[{_fmt(r['ci_lo'], 4)}, {_fmt(r['ci_hi'], 4)}] | [{_fmt(r['ci_adj_lo'], 4)}, {_fmt(r['ci_adj_hi'], 4)}] | "
                       f"{_fmt(r['p'], 4)} | {_fmt(r['p_holm'], 4)} | {_fmt(r['mde'], 4)} | {r['n_passes']} | {r['verdict']} |")
    san = results.get("sanity")
    if san:
        out += ["", "## Sanity checks", "", "| site | horizon | full sweep dB | hold dB K=1 (E4 test windows) | hold dB K=1 (standalone site windows) |", "|---|---|---|---|---|"]
        for x in san:
            out.append(f"| {x['site']} | {x['horizon']} | {_fmt(x['full_sweep_db'], 6)} | {_fmt(x['hold_k1_db'], 6)} | {_fmt(x['hold_k1_db_standalone'], 6)} |")
    return "\n".join(out) + "\n"
