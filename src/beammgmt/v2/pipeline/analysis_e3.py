# ruff: noqa: E501  (markdown table rows)
"""E3 contrasts, adoption rule and tables (docs/v2/experiments/E3_model_improvements.md).

Control = the E1 ``tf_beam_gps`` score files. Families A1..A4, per site and per arm, 12 tests each
(4 horizons x K in {1, 2, 4}): dB(arm) - dB(control), pass-level paired, Holm within (site, arm).
Context only (no Holm, not primary): A4 minus the best single arm (A1..A3, the one with the lowest mean dB in
that cell, so the comparison is slightly optimistic for the single arm's rival).

Per test: ``improves`` = Holm rejects and the arm is better (negative difference); ``worse`` = Holm rejects and
the arm is worse; ``negligible`` = improves with a gain below 0.005 dB. Adoption: an arm is adopted if it improves
in >= 1 cell at >= 3 of the 4 sites and is never significantly worse in any cell.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from beammgmt.v2.eval import metrics as M
from beammgmt.v2.eval import stats as S

from . import analysis as A
from ._compat import Arr

CONTROL = "tf_beam_gps"
ARMS = ("a1", "a2", "a3", "a4")
SINGLE_ARMS = ("a1", "a2", "a3")
NEGLIGIBLE_DB = 0.005
MIN_SITES = 3
N_SITES = 4
FAMILY_SIZE = len(A.HORIZONS) * len(A.PRIMARY_KS)


@dataclass
class E3Data:
    base: A.HorizonData  # rankings keyed CONTROL (if present) and the arms present
    n_real: Arr  # (n,) real history steps per scored window
    seq_len: int

    @property
    def full_history(self) -> Arr:
        return np.asarray(self.n_real >= self.seq_len)


def _cell_specs() -> list[tuple[float, int]]:
    return [(h, k) for h in A.HORIZONS for k in A.PRIMARY_KS]


def _contrast_row(site: str, fam: str, h: float, k: int, a: str, b: str, d: A.HorizonData, rng_seed: int) -> dict[str, Any]:
    x, y = A.seed_avg_db(d, a, k), A.seed_avg_db(d, b, k)
    ps = S.paired_contrast(x, y, d.groups, np.random.default_rng(rng_seed), A.N_BOOT, d.mask)
    row: dict[str, Any] = {"site": site, "family": fam, "horizon": h, "k": k, "a": a, "b": b, "mean_db_diff": ps.mean,
                           "ci_lo": ps.ci_lo, "ci_hi": ps.ci_hi, "p": ps.p, "n_passes": ps.n_passes}
    keep = d.mask & ~np.isnan(x - y)
    diff, g = np.asarray((x - y)[keep]), np.asarray(d.groups[keep])
    mde = S.mde_per_site(diff, g)
    row.update({"n_frames": int(len(diff)), "mde": float(mde["mde"]), "se": float(mde["se"]), "_diff": diff, "_g": g})
    return row


def run_arm_contrasts(site: str, data: dict[float, E3Data], seed: int = 20261108) -> list[dict[str, Any]]:
    """Family A_k rows (arm - control) for every arm/horizon present; Holm per arm over the arm's present tests."""
    rows: list[dict[str, Any]] = []
    cells = _cell_specs()
    for ai, arm in enumerate(ARMS):
        fam_rows: list[dict[str, Any]] = []
        for ci, (h, k) in enumerate(cells):
            e = data.get(h)
            if e is None or CONTROL not in e.base.rankings or arm not in e.base.rankings:
                continue
            fam_rows.append(_contrast_row(site, arm.upper(), h, k, arm, CONTROL, e.base, seed + 100 * ai + ci))
        if not fam_rows:
            continue
        adj, rej = S.holm([r["p"] for r in fam_rows], A.ALPHA)
        for r, pa, rj in zip(fam_rows, adj, rej, strict=True):
            r["p_holm"], r["reject_holm"], r["family_size"] = float(pa), bool(rj), len(fam_rows)
            rng = np.random.default_rng(seed + 10_000 + 100 * ai + cells.index((r["horizon"], r["k"])))
            lo, hi = A._boot_ci(r["_diff"], r["_g"], rng, A.ALPHA / FAMILY_SIZE)
            r["ci_adj_lo"], r["ci_adj_hi"] = lo, hi
            r["improves"] = bool(rj and r["mean_db_diff"] < 0)
            r["worse"] = bool(rj and r["mean_db_diff"] > 0)
            r["negligible"] = bool(r["improves"] and -r["mean_db_diff"] < NEGLIGIBLE_DB)
            if r["improves"]:
                r["verdict"] = "improves (negligible)" if r["negligible"] else "improves"
            elif r["worse"]:
                r["verdict"] = "worse"
            else:
                r["verdict"] = "ties" if r["mde"] <= A.TIE_MDE_DB else "unresolved"
        rows += fam_rows
    for r in rows:
        r.pop("_diff")
        r.pop("_g")
    return rows


def run_context(site: str, data: dict[float, E3Data], seed: int = 20261109) -> list[dict[str, Any]]:
    """A4 minus the best single arm (context only, unadjusted)."""
    rows: list[dict[str, Any]] = []
    for ci, (h, k) in enumerate(_cell_specs()):
        e = data.get(h)
        if e is None or not all(a in e.base.rankings for a in ("a4", *SINGLE_ARMS)):
            continue
        d = e.base
        means = {a: float(np.nanmean(A.seed_avg_db(d, a, k)[d.mask])) for a in SINGLE_ARMS}
        best = min(means, key=lambda a: means[a])
        r = _contrast_row(site, "context", h, k, "a4", best, d, seed + ci)
        r.pop("_diff")
        r.pop("_g")
        rows.append(r)
    return rows


def adoption(per_site_rows: dict[str, list[dict[str, Any]]], sites_expected: int = N_SITES) -> dict[str, Any]:
    """Pre-registered adoption rule per arm. ``complete`` is False unless all 4 sites x 12 tests are present."""
    out: dict[str, Any] = {}
    for arm in ARMS:
        impr_sites, impr_sites_non_negl, worse_cells, n_tests = [], [], [], 0
        sites_with_arm = set()
        for site, rows in per_site_rows.items():
            mine = [r for r in rows if r["family"] == arm.upper()]
            if mine:
                sites_with_arm.add(site)
            n_tests += len(mine)
            if any(r["improves"] for r in mine):
                impr_sites.append(site)
            if any(r["improves"] and not r["negligible"] for r in mine):
                impr_sites_non_negl.append(site)
            worse_cells += [(site, r["horizon"], r["k"]) for r in mine if r["worse"]]
        out[arm] = {
            "sites_improved": sorted(impr_sites), "sites_improved_excluding_negligible": sorted(impr_sites_non_negl),
            "significantly_worse_cells": worse_cells, "n_tests": n_tests, "n_sites": len(sites_with_arm),
            "complete": bool(len(sites_with_arm) == sites_expected and n_tests == sites_expected * FAMILY_SIZE),
            "adopted": bool(len(impr_sites) >= MIN_SITES and not worse_cells),
            "adopted_excluding_negligible": bool(len(impr_sites_non_negl) >= MIN_SITES and not worse_cells),
        }
    return out


# ------------------------------------------------------------------ tables


def _row_at(rows: list[dict[str, Any]], k: int) -> dict[str, Any]:
    return next(r for r in rows if r["k"] == k)


def summary(e: E3Data, site: str) -> dict[str, Any]:
    d = e.base
    models = [m for m in (CONTROL, *ARMS) if m in d.rankings]
    split: dict[str, Any] = {}
    full = e.full_history
    for m in models:
        split[m] = {}
        for k in A.PRIMARY_KS:
            db = A.seed_avg_db(d, m, k)
            split[m][str(k)] = {"full_history": M.nan_mean(db, d.mask & full), "pass_start": M.nan_mean(db, d.mask & ~full)}
    return {
        "site": site, "horizon": d.horizon, "n_scored_windows": int(len(d.powers)), "n_link_frames": int(d.mask.sum()),
        "n_passes": int(len(np.unique(d.groups))), "n_full_history_link": int((d.mask & full).sum()),
        "n_pass_start_link": int((d.mask & ~full).sum()), "n_seeds": {m: len(d.rankings[m]) for m in models},
        "models": {m: A.model_rows(d, m) for m in models}, "history_split_db": split,
    }


def _fmt(v: Any, nd: int = 3, pct: bool = False) -> str:
    return A._fmt(v, nd, pct)


def to_markdown(results: dict[str, Any]) -> str:
    out = ["# E3 results DRAFT (tables only, no interpretation)", "",
           "Generated by `scripts/v2_run_e3.py`. Control = E1 `tf_beam_gps` score files. dB values are the mean link-frame dB "
           "loss of the best beam among the predictor's top K (lower is better), averaged over seeds per frame.", ""]
    for site, sres in results["sites"].items():
        out += ["", f"## {site}"]
        for hs in sres["horizons"].values():
            out += ["", f"### {site}, horizon {hs['horizon']} s ({hs['n_link_frames']} link frames, {hs['n_passes']} passes; "
                    f"full-history {hs['n_full_history_link']}, pass-start {hs['n_pass_start_link']})", "",
                    "| model | seeds | dB K=1 | dB K=2 | dB K=4 | hit K=1 | hit K=4 | 1 dB margin | avg L1-RSRP diff (dB) | within 0.25 dB | within 0.5 dB |",
                    "|---|---|---|---|---|---|---|---|---|---|---|"]
            for m, rows in hs["models"].items():
                r1, r2, r4 = _row_at(rows, 1), _row_at(rows, 2), _row_at(rows, 4)
                out.append(f"| {m} | {hs['n_seeds'][m]} | {_fmt(r1['mean_db_loss'])} | {_fmt(r2['mean_db_loss'])} | {_fmt(r4['mean_db_loss'])} | "
                           f"{_fmt(r1['topk_hit'], pct=True)} | {_fmt(r4['topk_hit'], pct=True)} | {_fmt(r1['margin_1db'], pct=True)} | "
                           f"{_fmt(r1['avg_l1_rsrp_diff_db'])} | {_fmt(r1['within_0.25db'], pct=True)} | {_fmt(r1['within_0.5db'], pct=True)} |")
            out += ["", "Overhead curve, dB loss by K (link frames):", "",
                    "| model | " + " | ".join(f"K={k}" for k in A.KPI_KS) + " |", "|---|" + "---|" * len(A.KPI_KS)]
            for m, rows in hs["models"].items():
                out.append(f"| {m} | " + " | ".join(_fmt(_row_at(rows, k)["mean_db_loss"]) for k in A.KPI_KS) + " |")
            out += ["", "Full-history / pass-start split, dB loss:", "",
                    "| model | K=1 full | K=1 start | K=2 full | K=2 start | K=4 full | K=4 start |", "|---|---|---|---|---|---|---|"]
            for m, sp in hs["history_split_db"].items():
                out.append(f"| {m} | " + " | ".join(f"{_fmt(sp[str(k)]['full_history'])} | {_fmt(sp[str(k)]['pass_start'])}" for k in A.PRIMARY_KS) + " |")
        if sres["contrasts"]:
            out += ["", f"### {site}: pre-registered contrasts (arm - control; negative = arm better; Holm per arm within site)", "",
                    "| family | horizon | K | mean dB diff | 95% CI | CI (Bonferroni family) | p | p Holm | MDE (dB) | passes | verdict |",
                    "|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in sres["contrasts"]:
                out.append(f"| {r['family']} | {r['horizon']} | {r['k']} | {_fmt(r['mean_db_diff'], 4)} | [{_fmt(r['ci_lo'], 4)}, {_fmt(r['ci_hi'], 4)}] | "
                           f"[{_fmt(r['ci_adj_lo'], 4)}, {_fmt(r['ci_adj_hi'], 4)}] | {_fmt(r['p'], 4)} | {_fmt(r['p_holm'], 4)} | "
                           f"{_fmt(r['mde'], 4)} | {r['n_passes']} | {r['verdict']} |")
        if sres["context"]:
            out += ["", f"### {site}: context, A4 minus best single arm (unadjusted, not primary)", "",
                    "| horizon | K | best single arm | mean dB diff | 95% CI | p | passes |", "|---|---|---|---|---|---|---|"]
            for r in sres["context"]:
                out.append(f"| {r['horizon']} | {r['k']} | {r['b']} | {_fmt(r['mean_db_diff'], 4)} | [{_fmt(r['ci_lo'], 4)}, {_fmt(r['ci_hi'], 4)}] | "
                           f"{_fmt(r['p'], 4)} | {r['n_passes']} |")
    out += ["", "## Adoption rule", "",
            "| arm | sites improved | sites improved (excluding negligible) | significantly worse cells | tests | complete | adopted | adopted (excluding negligible) |",
            "|---|---|---|---|---|---|---|---|"]
    for arm, a in results.get("adoption", {}).items():
        out.append(f"| {arm.upper()} | {', '.join(a['sites_improved']) or '-'} | {', '.join(a['sites_improved_excluding_negligible']) or '-'} | "
                   f"{len(a['significantly_worse_cells'])} | {a['n_tests']} | {a['complete']} | {a['adopted']} | {a['adopted_excluding_negligible']} |")
    return "\n".join(out) + "\n"
