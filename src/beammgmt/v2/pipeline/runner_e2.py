# ruff: noqa: E501
"""Orchestration of E2 (leave one site out): docs/v2/experiments/E2_leave_one_site_out.md.

Layout under ``out_dir`` (default outputs/v2/e2)::

    <held-out site>/scores_<model>_h<horizon>.npz   tf_beam, tf_beam_gps_zs, tf_beam_gps_cal (learned LOSO); gbm
    logs/ timings.jsonl e2_results.json

Models: ``tf_beam`` (beam history only), ``tf_beam_gps_zs`` (GPS relative to the site's mean traffic direction,
no labels), ``tf_beam_gps_cal`` (GPS relative to theta fitted on the site's first pass in time), ``gbm``
(HistGradientBoosting on the other sites with the calibrated site-agnostic features + last beam).

All four sites are pooled into ONE frame table per horizon. For every held-out site the training set is all
windows of the other sites, the budget is chosen on an inner 15% pass split of those windows stratified by
site, and the test set is the held-out site's windows minus its calibration pass (first pass in time), the
same frames for every predictor. All held-out sites of a learned model train in ONE ``BatchedTrainer`` (via
the E1 ``run_learned``: folds are held-out sites). Score files use the E1 layout (``fold`` is 0, ``t_idx`` /
``target_idx`` are rows of the POOLED table; ``site_offset`` converts them to rows of the standalone site
table, which is how the E1 score files are matched).
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from beammgmt.v2.data.table import FrameTable, pool
from beammgmt.v2.data.windows import WindowSet
from beammgmt.v2.eval import baselines as B
from beammgmt.v2.eval import metrics as M

from . import analysis_e2 as A
from ._compat import Arr
from .analysis import HORIZONS, HorizonData, link_valid_mask, model_rows
from .baselines import NUM_BEAMS, deterministic_rankings, gps_features
from .features import WindowInputs, build_inputs, make_windows
from .fit import run_learned
from .folds_e2 import check_loso, make_loso_folds
from .runner import is_done, save_scores
from .siteagnostic import SiteFeatures, build_site_features, with_positions
from .sites import N_SEEDS, SITES, SITES_E2B, horizon_tag, load_site_table, site_dirname, site_spec

log = logging.getLogger("e2")
MODELS = ("tf_beam", A.ZS, A.CAL)
ZOO_NAME = {"tf_beam": "tf_beam", A.ZS: "tf_beam_gps", A.CAL: "tf_beam_gps"}
BUDGET_GRID = (5, 10, 20, 40, 80)  # union of the E1 grids; the pooled training set has no per-site grid
NOTE_BORESIGHT_DEG: dict[str, tuple[float, ...]] = {  # docs/v2/notes/beam_orientation.md (label-based)
    "S9": (86.0,), "S31": (143.0,), "S32+S33": (49.0, 40.0), "S34": (154.0,),
    # per-scenario calibration units (E2b; S1-S8 from the 2026-11-08 addendum)
    "S32": (49.0,), "S33": (40.0,), "S1": (83.0,), "S2": (90.0,), "S3": (280.0,), "S4": (270.0,), "S5": (99.0,),
    "S6": (77.0,), "S7": (235.0,), "S8": (87.0,),
}
SEED_GBM = 0


@dataclass
class E2Config:
    out_dir: Path
    sites: tuple[str, ...] = tuple(SITES)  # held-out sites to run
    pool_sites: tuple[str, ...] = tuple(SITES)  # every site in the pooled table (the training universe)
    horizons: tuple[float, ...] = HORIZONS
    models: tuple[str, ...] = MODELS
    device: str = "cpu"
    n_seeds: int = N_SEEDS
    budget_grid: tuple[int, ...] = BUDGET_GRID
    baselines: bool = True
    e1_dir: Path | None = None
    tables: dict[str, FrameTable] = field(default_factory=dict)  # preloaded standalone site tables (tests)
    per_scenario_calibration: bool = False  # E2b: calibrate (and drop the first pass of) each scenario
    flags: dict[str, str] = field(default_factory=dict)  # held-out site -> caveat fixed in advance (E2b)


@dataclass
class Universe:
    """The pooled table of all sites and the site facts that do not depend on the horizon."""

    tables: dict[str, FrameTable]  # standalone site tables
    pooled: FrameTable
    site_of_frame: Arr
    offset: dict[str, int]
    features: SiteFeatures
    scenario_offset: dict[str, int] = field(default_factory=dict)  # first pooled row of each scenario


def build_universe(cfg: E2Config) -> Universe:
    tables = {s: cfg.tables.get(s) or load_site_table(s) for s in cfg.pool_sites}
    pooled = pool([tables[s] for s in cfg.pool_sites])
    lens = [len(tables[s]) for s in cfg.pool_sites]
    site_of_frame = np.repeat(np.array(cfg.pool_sites), lens)
    offset = dict(zip(cfg.pool_sites, np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(int).tolist(), strict=True))
    units = pooled.scenario if cfg.per_scenario_calibration else None
    sc = pooled.scenario
    starts = np.flatnonzero(np.concatenate([[True], sc[1:] != sc[:-1]]))
    scenario_offset = {str(sc[i]): int(i) for i in starts}
    return Universe(tables, pooled, site_of_frame, offset, build_site_features(pooled, site_of_frame, units),
                    scenario_offset)


def _circ(x: float, y: float) -> float:
    return abs((x - y + 180.0) % 360.0 - 180.0)


def calibration_report(u: Universe) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for s, c in u.features.calibrations.items():
        notes = NOTE_BORESIGHT_DEG.get(s, ())
        site = u.features.unit_site.get(s, s)
        extra = {} if site == s else {"site": site}
        out[s] = {**extra, **c.as_dict(), "zero_shot_reference_deg": u.features.references_deg[s],
                  "note_estimate_deg": "/".join(f"{v:g}" for v in notes) or "-",
                  "diff_boresight_to_note_deg": [_circ(c.boresight_deg, v) for v in notes],
                  "diff_theta_to_note_deg": [_circ(c.theta_deg, v) for v in notes]}
    return out


@dataclass
class Horizon:
    h: float
    ws: WindowSet
    site_of_window: Arr
    inp_zs: WindowInputs
    inp_cal: WindowInputs
    ws_cal: WindowSet


def build_horizon(u: Universe, h: float) -> Horizon:
    ws = make_windows(u.pooled, h)
    ws_zs = dataclasses.replace(ws, table=with_positions(u.pooled, u.features.pos_zero_shot))
    ws_cal = dataclasses.replace(ws, table=with_positions(u.pooled, u.features.pos_calibrated))
    return Horizon(h, ws, u.site_of_frame[ws.t_idx], build_inputs(ws_zs), build_inputs(ws_cal), ws_cal)


def score_path(cfg: E2Config, site: str, model: str, h: float) -> Path:
    return cfg.out_dir / site_dirname(site) / f"scores_{model}_h{horizon_tag(h)}.npz"


def _timings(cfg: E2Config, rec: dict[str, Any]) -> None:
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    with (cfg.out_dir / "timings.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")


def run_horizon(cfg: E2Config, u: Universe, h: float) -> Horizon:
    hz = build_horizon(u, h)
    held = list(cfg.sites)
    cal_pass = u.features.cal_passes
    folds = make_loso_folds(hz.ws, hz.site_of_window, held, cal_pass)
    check_loso(hz.ws, hz.site_of_window, folds, held, cal_pass)
    log.info("h=%s: %d windows over %d sites; test sizes %s", h, len(hz.ws), len(cfg.pool_sites),
             {s: len(f.test) for s, f in zip(held, folds, strict=True)})

    def save(site: str, model: str, scores: Arr, pos: Arr, seeds: Arr, **extra: Any) -> None:
        save_scores(score_path(cfg, site, model, h), scores, pos, np.zeros(len(pos), np.int64), seeds, hz.ws,
                    site_offset=u.offset[site], cal_pass=np.asarray(cal_pass[site]), **extra)

    if cfg.baselines:
        todo = [(s, f) for s, f in zip(held, folds, strict=True) if not is_done(score_path(cfg, s, "gbm", h), 1, 1)]
        if todo:
            _, gbm_x = gps_features(hz.ws_cal)
            t0 = time.perf_counter()
            for s, f in todo:
                sc = B.gradient_boosting_scores(gbm_x[f.train], hz.inp_cal.target[f.train], gbm_x[f.test],
                                                num_beams=NUM_BEAMS, seed=SEED_GBM)
                save(s, "gbm", sc[None].astype(np.float32), f.test, np.zeros(1, np.int64))
            log.info("h=%s gbm done for %s (%.0fs)", h, [s for s, _ in todo], time.perf_counter() - t0)

    for model in cfg.models:
        todo = [(s, f) for s, f in zip(held, folds, strict=True) if not is_done(score_path(cfg, s, model, h), 1, cfg.n_seeds)]
        if not todo:
            log.info("h=%s %s: done, skipped", h, model)
            continue
        subs = [dataclasses.replace(f, fold=j) for j, (_, f) in enumerate(todo)]
        inp = hz.inp_cal if model == A.CAL else hz.inp_zs
        t0 = time.perf_counter()
        res = run_learned(ZOO_NAME[model], inp, subs, cfg.budget_grid, cfg.n_seeds, cfg.device)
        wall = time.perf_counter() - t0
        for j, (s, _) in enumerate(todo):
            m = res.fold == j
            save(s, model, res.scores[:, m], res.window_pos[m], res.seeds, budgets=res.budgets[j:j + 1],
                 budget_grid=res.budget_grid, select_loss=res.select_loss[j:j + 1])
        _timings(cfg, {"horizon": h, "model": model, "held_out": [s for s, _ in todo], "seconds": wall,
                       "stage_seconds": res.seconds, "budgets": res.budgets.tolist(),
                       "n_train": [len(f.train) for _, f in todo]})
        log.info("h=%s %s done in %.0fs, budgets %s", h, model, wall, dict(zip([s for s, _ in todo], res.budgets.tolist(), strict=True)))
    return hz


def _align(z: dict[str, Arr], pos: Arr) -> Arr:
    """Row order of the saved windows that lists ``pos`` (sorted subset of z['window_pos'])."""
    wp = z["window_pos"]
    sorter = np.argsort(wp)
    return np.asarray(sorter[np.searchsorted(wp, pos, sorter=sorter)])


def e1_site_within(site: str) -> str | None:
    """The E1 site whose scenarios lie inside ``site``: the site itself in E2; in E2b e.g. S9 inside
    tempe_mcallister_s8s9 (family G is then computed on those scenarios' frames only)."""
    if site in SITES:
        return site
    if site not in SITES_E2B:  # a site outside both registries (synthetic tests): its own E1 directory, as in E2
        return site
    mine = set(site_spec(site).scenarios)
    return next((e for e, spec in SITES.items() if set(spec.scenarios) <= mine), None)


def _e1_reference(cfg: E2Config, u: Universe, hz: Horizon, site: str) -> tuple[dict[str, Any] | None, str]:
    """E1 tf_beam_gps score file of the site (or of the E1 site inside it) on E2 window positions, or (None, why)."""
    if cfg.e1_dir is None:
        return None, "no E1 directory given"
    e1_site = e1_site_within(site)
    if e1_site is None:
        return None, "no E1 site lies within this site (family G not available)"
    p = cfg.e1_dir / site_dirname(e1_site) / f"scores_tf_beam_gps_h{horizon_tag(hz.h)}.npz"
    if not p.exists():
        return None, f"E1 file {p} is absent"
    z = np.load(p)
    # rows of the E1 site table -> pooled rows; the E1 site table is its scenarios pooled in the same order
    off = u.offset[site] if e1_site == site else u.scenario_offset[SITES[e1_site].scenarios[0]]
    t_e2 = z["t_idx"].astype(np.int64) + off
    tgt_e2 = z["target_idx"].astype(np.int64) + off
    ws = hz.ws
    k = np.searchsorted(ws.t_idx, t_e2)
    k = np.minimum(k, len(ws) - 1)
    ok = (ws.t_idx[k] == t_e2) & (ws.target_idx[k] == tgt_e2) & (ws.pass_ids[k] == z["pass_uid"])
    if not ok.all():
        return None, f"E1 file {p}: {int((~ok).sum())} windows do not match the E2 windows"
    return {"scores": z["scores"], "window_pos": k.astype(np.int64), "n_folds": len(np.unique(z["fold"])),
            "e1_site": e1_site}, ""


def assemble(cfg: E2Config, u: Universe, hz: Horizon, site: str) -> tuple[HorizonData | None, HorizonData | None, dict[str, Any]]:
    """(main data, E1-matched data or None, extra facts) of a held-out site and horizon."""
    files: dict[str, dict[str, Arr]] = {}
    for m in (*MODELS, "gbm"):
        p = score_path(cfg, site, m, hz.h)
        if p.exists():
            z = np.load(p)
            files[m] = {k: z[k] for k in ("scores", "window_pos", "seed")}
    if not files:
        return None, None, {}
    pos = np.sort(np.array(list(set.intersection(*(set(f["window_pos"].tolist()) for f in files.values())))))
    inp = hz.inp_zs
    rankings: dict[str, list[Arr]] = {}
    for m, f in files.items():
        order = _align(f, pos)
        rankings[m] = [M.rank_from_scores(f["scores"][s][order]) for s in range(f["scores"].shape[0])]
    for m, r in deterministic_rankings(inp, pos).items():
        rankings[m] = [r]
    powers = inp.powers[pos]
    mask = link_valid_mask(hz.ws.table.link[hz.ws.target_idx[pos]], powers)
    main = HorizonData(hz.h, powers, hz.ws.pass_ids[pos], mask, rankings, hz.ws.stats, len(hz.ws), inp.padded_frac)
    cp = u.features.cal_passes[site]
    extra: dict[str, Any] = {"calibration_pass": int(cp) if isinstance(cp, int) else [int(x) for x in cp], "_pos": pos}
    ref, why = _e1_reference(cfg, u, hz, site)
    gdata = None
    if ref is not None and A.CAL in rankings:
        common = np.intersect1d(pos, ref["window_pos"])
        rows = np.searchsorted(pos, common)
        order = _align({"window_pos": ref["window_pos"]}, common)
        gdata = A.subset(main, rows)
        gdata.rankings[A.E1REF] = [M.rank_from_scores(ref["scores"][s][order]) for s in range(ref["scores"].shape[0])]
        extra["e1_folds_present"] = int(ref["n_folds"])
        extra["e1_matched_windows"] = int(len(common))
        if ref["e1_site"] != site:
            extra["e1_reference_site"] = ref["e1_site"]
    elif A.CAL in rankings:
        extra["e1_reference_missing"] = why
        log.warning("family G skipped for %s h=%s: %s", site, hz.h, why)
    return main, gdata, extra


def sanity_row(u: Universe, hz: Horizon, site: str, d: HorizonData, pos: Arr) -> dict[str, Any]:
    """Full sweep scores 0 dB; hold K=1 on the pooled windows equals hold K=1 on the standalone site windows."""
    full = float(np.nanmean(M.served_loss_db(d.powers, d.rankings["full_sweep"][0], 1)[d.mask]))
    hold = float(np.nanmean(M.served_loss_db(d.powers, d.rankings["hold"][0], 1)[d.mask]))
    ws_s = make_windows(u.tables[site], hz.h)
    inp_s = build_inputs(ws_s)
    t_site = hz.ws.t_idx[pos] - u.offset[site]  # the same frames as rows of the standalone site table
    k = np.searchsorted(ws_s.t_idx, t_site)
    if (ws_s.t_idx[np.minimum(k, len(ws_s) - 1)] != t_site).any():
        raise AssertionError("pooled windows are not standalone windows")
    rk = B.hold_ranking(inp_s.beam_hist[k, -1], NUM_BEAMS)
    loss_s = M.served_loss_db(inp_s.powers[k], rk, 1)
    mask_s = link_valid_mask(ws_s.table.link[ws_s.target_idx[k]], inp_s.powers[k])
    return {"site": site, "horizon": hz.h, "full_sweep_db": full, "hold_k1_db": hold,
            "hold_k1_db_standalone": float(np.nanmean(loss_s[mask_s]))}


def analyse(cfg: E2Config, u: Universe, hzs: dict[float, Horizon]) -> dict[str, Any]:
    results: dict[str, Any] = {"spec": "docs/v2/experiments/E2_leave_one_site_out.md",
                               "calibration": calibration_report(u), "sites": {}, "sanity": []}
    if cfg.per_scenario_calibration or cfg.flags:
        results["design"] = {"per_scenario_calibration": cfg.per_scenario_calibration,
                             "pool_sites": list(cfg.pool_sites), "flags": dict(cfg.flags)}
    for site in cfg.sites:
        data: dict[float, HorizonData] = {}
        gdata: dict[float, HorizonData] = {}
        horizons: dict[str, Any] = {}
        for h in cfg.horizons:
            hz = hzs.get(h) or build_horizon(u, h)
            d, g, extra = assemble(cfg, u, hz, site)
            if d is None:
                continue
            pos = extra.pop("_pos")
            data[h] = d
            if g is not None:
                gdata[h] = g
                extra["e1_reference"] = {"n_link_frames": int(g.mask.sum()),
                                         "models": {m: model_rows(g, m) for m in (A.E1REF, A.CAL)}}
            horizons[horizon_tag(h)] = A.horizon_summary(d, site, extra)
            if "hold" in d.rankings:
                results["sanity"].append(sanity_row(u, hz, site, d, pos))
        if not data:
            continue
        results["sites"][site] = {"horizons": horizons, "contrasts": A.run_contrasts(site, data, gdata)}
    return results


def write_results(cfg: E2Config, results: dict[str, Any], md_path: Path | None) -> None:
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "e2_results.json").write_text(json.dumps(results, indent=1, default=float))
    if md_path is not None:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md = A.to_markdown(results)
        design = results.get("design")
        if design:
            head, _, rest = md.partition("\n")
            lines = [f"**Design E2b:** {len(design['pool_sites'])} sites, calibration per scenario "
                     "(each scenario's first pass in time is excluded from scoring). Family G is computed only on the "
                     "frames of an E1 site inside the held-out site: S31 within tempe_s31, S9 within "
                     "tempe_mcallister_s8s9, S32+S33, S34; it is not available at the other four sites."]
            lines += [f"* **Flag (fixed in advance), {s}:** {why}; GPS calibration there is unreliable." for s, why in design["flags"].items()]
            md = head + "\n\n" + "\n".join(lines) + "\n" + rest
        md_path.write_text(md, encoding="utf-8")


def run_all(cfg: E2Config, md_path: Path | None = None) -> dict[str, Any]:
    u = build_universe(cfg)
    cal = calibration_report(u)
    for s, c in cal.items():
        log.info("calibration %s: theta=%.1f deg b=%.1f boresight-equiv=%.1f deg (note %s) rmse=%.2f beams n=%d pass=%d",
                 s, c["theta_deg"], c["b"], c["boresight_deg"], c["note_estimate_deg"], c["rmse_beams"], c["n_frames"], c["pass_uid"])
    hzs = {h: run_horizon(cfg, u, h) for h in cfg.horizons}
    results = analyse(cfg, u, hzs)
    write_results(cfg, results, md_path)
    return results
