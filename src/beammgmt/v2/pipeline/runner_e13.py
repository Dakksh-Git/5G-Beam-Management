# ruff: noqa: E501
"""E13: BM-Case2 with a fixed Set B (docs/v2/experiments/E13_fixed_setb_case2.md).

Stages (resumable from the files under ``out_dir``, default outputs/v2/e13):

1. models (GPU, one process): for N in (8, 16) the ``tf_gps`` transformer on [calibrated GPS ; Set-B features] tokens
   (no beam history). The LOSO base uses the E2b folds, a budget selected on the inner split, and a 3-seed refit,
   then the ft_2 fine-tune on A_2. Exported to INT8 ONNX; parity of the run-time Set-B input against the training
   table.
2. replays (CPU, one process per site x condition): Set-B arms, the no-model Set-B arms, and ft_2/hybu at the same
   beams per frame, on the E7 test drives, C0 and C1.
3. analysis: regression against E7/E8, families A and H, reading rules RR1-RR2, the loss vs beams frontier and the
   open- vs closed-loop gap. Written to e13_results.json and the DRAFT.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from beammgmt.v2.deploy.export import export_onnx, quantize_int8
from beammgmt.v2.deploy.hybrid import Hybrid
from beammgmt.v2.deploy.policy import PolicyConfig
from beammgmt.v2.deploy.replay import Adaptive, Hold, Strategy, replay_drive
from beammgmt.v2.deploy.runtime import OnnxScorer, TorchScorer
from beammgmt.v2.deploy.setb import SETS, SetB, table_features
from beammgmt.v2.deploy.tracking import Hierarchical, Tracker
from beammgmt.v2.eval import metrics as M
from beammgmt.v2.models.zoo import MODEL_MODALITIES, build_model

from ._compat import Arr
from .analysis import _fmt, link_valid_mask
from .features import WindowInputs, to_window_table
from .fit import NUM_BEAMS, predict_sets, refit, select_epoch_budgets
from .folds_e2 import check_loso, make_loso_folds
from .runner_e2 import BUDGET_GRID, Horizon, Universe, build_horizon, build_universe
from .runner_e4 import check_split, make_split
from .runner_e5 import FT, N_ADAPT, H, model_path, site_frames, state_dict_from_flat
from .runner_e7 import DELTA_DB, E7Config, ScenarioSpec, condition_cfg, scenario_specs
from .runner_e10 import finetune
from .runner_e12 import contrasts
from .sites import site_dirname

log = logging.getLogger("e13")

ZOO_SB = "tf_gps"
NS = (8, 16)
KS_SB = (1, 3)
MATCH = sorted({n + k for n in NS for k in KS_SB})  # 9, 11, 17, 19
CONDITIONS = ("C0", "C1")
SEED_BOOT = 20261125
SMOKE_SITES = ("S34", "tempe_s5")
RR1_MIN, RR2_MIN = 5, 6
FAMILY_A = [(f"sb{n}:K{k}", f"sb{n}:hold{k}") for n in NS for k in KS_SB]
FAMILY_H = [(f"sb{n}:K{k}", f"hybu:K{n + k}") for n in NS for k in KS_SB]
PARITY_FRAMES = 400


@dataclass
class E13Config:
    out_dir: Path
    e7: E7Config
    device: str = "cuda"
    workers: int = 8
    smoke: bool = False

    @property
    def sites(self) -> tuple[str, ...]:
        return SMOKE_SITES if self.smoke else self.e7.sites

    @property
    def n_seeds(self) -> int:
        return 1 if self.smoke else self.e7.e5.n_seeds

    @property
    def ft_steps(self) -> int:
        return 20 if self.smoke else 200


def arm(n: int) -> str:
    return f"sb{n}"


def arm_path(cfg: E13Config, site: str, a: str, seed: int, ext: str = ".pt") -> Path:
    if a == FT:
        return model_path(cfg.e7.e5, site, FT, seed, ext)
    return cfg.out_dir / "models" / site_dirname(site) / f"{a}_seed{seed}{ext}"


def setb_inputs(u: Universe, hz: Horizon, n: int) -> WindowInputs:
    """The calibrated window inputs with every frame's token = [GPS features ; Set-B features] (pad row zeros)."""
    inp = hz.inp_cal
    fb = table_features(np.asarray(u.pooled.powers), SETS[n])
    if len(fb) + 1 != len(inp.gps_side):
        raise AssertionError("Set-B features do not align with the GPS side table")
    side = np.concatenate([inp.gps_side, np.vstack([fb, np.zeros((1, n), np.float32)])], axis=1).astype(np.float32)
    return dataclasses.replace(inp, gps_side=side)


# --------------------------------------------------------------------------- stage 1: models


def _save(cfg: E13Config, site: str, a: str, sds: list[dict[str, torch.Tensor]]) -> None:
    for k, sd in enumerate(sds):
        p = arm_path(cfg, site, a, k)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(sd, p)


def _open(cfg: E13Config, site: str, a: str, scores: Arr, pos: Arr) -> None:
    p = cfg.out_dir / "models" / site_dirname(site) / f"open_{a}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, scores=scores, window_pos=pos)


def train_models(cfg: E13Config, u: Universe) -> dict[str, Any]:
    report_path = cfg.out_dir / "models" / "models.json"
    S_ = cfg.n_seeds
    if report_path.exists() and all(arm_path(cfg, s, arm(n), k).exists() for s in cfg.sites for n in NS for k in range(S_)):
        return dict(json.loads(report_path.read_text()))
    e4 = cfg.e7.e5.e4()
    hz = build_horizon(u, H)
    held = list(cfg.sites)
    splits = {s: make_split(u, hz, s, e4.n_grid) for s in held}
    for s, sp in splits.items():
        check_split(u, hz, s, sp)
    cal = u.features.cal_passes
    folds = make_loso_folds(hz.ws, hz.site_of_window, held, cal)
    check_loso(hz.ws, hz.site_of_window, folds, held, cal)
    grid = (2,) if cfg.smoke else BUDGET_GRID
    report: dict[str, Any] = {"steps": cfg.ft_steps, "seeds": S_, "sets": {str(n): SETS[n].tolist() for n in NS}, "arms": {}}
    for n in NS:
        a = arm(n)
        inp = setb_inputs(u, hz, n)
        table = to_window_table(inp, MODEL_MODALITIES[ZOO_SB], cfg.device)
        t0 = time.perf_counter()
        budgets, sel_losses = select_epoch_budgets(ZOO_SB, table, inp, folds, grid, cfg.device)
        t_sel = time.perf_counter() - t0
        t0 = time.perf_counter()
        eng, rep = refit(ZOO_SB, table, inp, folds, budgets, S_, cfg.device)
        t_refit = time.perf_counter() - t0
        log.info("%s base: budgets %s (select %.0fs, refit %.0fs)", a, dict(zip(held, budgets.tolist(), strict=True)), t_sel, t_refit)
        pos, fold_id, scores = predict_sets(eng, table, [splits[s].test for s in held], rep, S_)
        flat, bufs = eng.flat.detach().cpu(), {k: v.detach().cpu() for k, v in eng.buffers.items()}
        del eng
        base: dict[str, list[dict[str, torch.Tensor]]] = {s: [] for s in held}
        for j, (fi, seed) in enumerate(rep):
            base[held[fi]].append(state_dict_from_flat(build_model(ZOO_SB, NUM_BEAMS, inp.seq_len, inp.gps_dim, seed=seed), flat[j],
                                                       {k: v[j] for k, v in bufs.items()}))
        entry: dict[str, Any] = {"gps_dim": inp.gps_dim, "seconds": {"select": t_sel, "refit": t_refit}, "sites": {}}
        for i, s in enumerate(held):
            m = fold_id == i
            _open(cfg, s, f"{a}_loso", scores[:, m], pos[m])
            sp = splits[s]
            sc, sds, facts = finetune(ZOO_SB, table, inp, [sp.adapt[N_ADAPT]] * S_, sp.test, base[s], cfg.ft_steps, cfg.device)
            _save(cfg, s, a, sds)
            _open(cfg, s, a, sc, sp.test)
            entry["sites"][s] = {"budget": int(budgets[i]), "select_loss": dict(zip(map(str, grid), sel_losses[i].tolist(), strict=True)),
                                 "ft": facts}
        report["arms"][a] = entry
        del table
        if cfg.device.startswith("cuda"):
            torch.cuda.empty_cache()
    report_path.write_text(json.dumps(report, indent=1))
    return report


def export_models(cfg: E13Config, seq_len: int, gps_dim: int) -> None:
    for s in cfg.sites:
        for n in NS:
            for k in range(cfg.n_seeds):
                fp, q = arm_path(cfg, s, arm(n), k, ".onnx"), arm_path(cfg, s, arm(n), k, ".int8.onnx")
                if fp.exists() and q.exists():
                    continue
                m = build_model(ZOO_SB, NUM_BEAMS, seq_len, gps_dim + n, seed=k)
                m.load_state_dict(torch.load(arm_path(cfg, s, arm(n), k), map_location="cpu", weights_only=True), strict=True)
                export_onnx(m.eval(), MODEL_MODALITIES[ZOO_SB], fp, seq_len, gps_dim + n)
                quantize_int8(fp, q)


class _Tap:
    """Wraps a scorer and keeps every (frame of the newest observation, gps+Set-B input) it was called with."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.cur = -1
        self.calls: list[tuple[int, Arr]] = []

    def __call__(self, beam: Arr, gps: Arr) -> Arr:
        self.calls.append((self.cur, gps.copy()))
        return np.asarray(self.inner(beam, gps))


class _TapSetB(SetB):
    def __init__(self, beams: Arr, k: int, tap: _Tap) -> None:
        super().__init__(beams, k, "model", tap)
        self.tap = tap

    def decide(self, ctx: Any) -> Any:
        self.tap.cur = ctx.cur
        return super().decide(ctx)


def parity(cfg: E13Config, u: Universe, specs: dict[str, list[ScenarioSpec]]) -> dict[str, Any]:
    """C0 closed loop: the run-time Set-B features equal the training-table features of the same window (any served
    history), and FP32 vs INT8 logits agree. One drive per site, the first ``PARITY_FRAMES`` model calls."""
    hz = build_horizon(u, H)
    out: dict[str, Any] = {}
    for n in NS:
        inp = setb_inputs(u, hz, n)
        side = inp.gps_side
        for s in cfg.sites:
            d = specs[s][0].drives[0]
            rows = np.flatnonzero(u.pooled.pass_uid == int(d.name.removeprefix("pass")))
            m = build_model(ZOO_SB, NUM_BEAMS, inp.seq_len, inp.gps_dim, seed=0)
            m.load_state_dict(torch.load(arm_path(cfg, s, arm(n), 0), map_location="cpu", weights_only=True), strict=True)
            tap = _Tap(TorchScorer(m.eval(), MODEL_MODALITIES[ZOO_SB]))
            st = _TapSetB(SETS[n], 1, tap)
            replay_drive(d, st, condition_cfg("C0", specs[s][0].noise_floor))
            q = OnnxScorer(arm_path(cfg, s, arm(n), 0, ".int8.onnx"))
            diffs, agree, nb = [], [], 0
            t_of = {int(r): i for i, r in enumerate(hz.ws.t_idx)}
            for cur, g in tap.calls[:PARITY_FRAMES]:
                w = t_of.get(int(rows[cur]))
                if w is None:
                    continue
                want = side[inp.steps[w]][:, -n:]
                nb += 1
                diffs.append(float(np.abs(g[:, -n:] - want).max()))
                fp = tap.inner(np.zeros(inp.seq_len, np.int64), g)
                agree.append(int(np.argmax(fp) == np.argmax(q(np.zeros(inp.seq_len, np.int64), g))))
            out[f"{arm(n)}:{s}"] = {"windows": nb, "max_abs_setb_feature_diff": max(diffs) if diffs else float("nan"),
                                    "int8_top1_agreement": float(np.mean(agree)) if agree else float("nan")}
    return out


# --------------------------------------------------------------------------- stage 2: replays


@dataclass
class SiteJob:
    site: str
    cond: str
    scenarios: list[ScenarioSpec]
    models: dict[str, str]
    n_seeds: int


def strategies_for(job: SiteJob, spec: ScenarioSpec, scorers: dict[str, OnnxScorer]) -> list[Strategy]:
    out: list[Strategy] = [Hold(1, refresh_every=10), Hierarchical()]
    for n in NS:
        out.append(SetB(SETS[n], 0, "only"))
        out += [SetB(SETS[n], k, "hold") for k in KS_SB]
    for k in range(job.n_seeds):
        ft = scorers[f"{FT}:s{k}"]
        for K in (3, *MATCH):
            out.append(Adaptive(ft, PolicyConfig(k_min=K, k_max=K, min_conf=0.0), f"{FT}:K{K}:s{k}"))
            out.append(Hybrid(ft, Tracker(spec.geometry, 3, spec.alpha), K, "union", f"hybu:K{K}:s{k}"))
        for n in NS:
            out += [SetB(SETS[n], K, "model", scorers[f"{arm(n)}:s{k}"], f"sb{n}:K{K}:s{k}") for K in KS_SB]
    return out


def replay_site(job: SiteJob) -> dict[str, Any]:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    scorers = {k: OnnxScorer(v) for k, v in job.models.items()}
    res: dict[str, list[dict[str, Any]]] = {}
    for spec in job.scenarios:
        rcfg = condition_cfg(job.cond, spec.noise_floor)
        for st in strategies_for(job, spec, scorers):
            rows = res.setdefault(st.name, [])
            for d in spec.drives:
                r = replay_drive(d, st, rcfg)
                rows.append({**r.as_dict(), "beams_swept": r.beams_swept, "eval_frames": r.eval_frames,
                             "eval_loss": r.eval_loss, "eval_served": r.eval_served, "scenario": spec.scenario})
    return {"site": job.site, "cond": job.cond, "seconds": time.perf_counter() - t0, "results": res}


def e13_replay_path(cfg: E13Config, site: str, cond: str) -> Path:
    return cfg.out_dir / "replay" / f"{site_dirname(site)}__{cond}.json"


def run_replays(cfg: E13Config, specs: dict[str, list[ScenarioSpec]]) -> None:
    todo = [(s, c) for s in cfg.sites for c in CONDITIONS if not e13_replay_path(cfg, s, c).exists()]
    if not todo:
        return
    (cfg.out_dir / "replay").mkdir(parents=True, exist_ok=True)
    arms = [FT, *(arm(n) for n in NS)]
    jobs = [SiteJob(s, c, specs[s], {f"{a}:s{k}": str(arm_path(cfg, s, a, k, ".int8.onnx")) for a in arms for k in range(cfg.n_seeds)},
                    cfg.n_seeds) for s, c in todo]
    jobs.sort(key=lambda j: -sum(len(sp.drives) for sp in j.scenarios))
    with ProcessPoolExecutor(max_workers=min(cfg.workers, len(jobs))) as ex:
        for r in ex.map(replay_site, jobs):
            e13_replay_path(cfg, r["site"], r["cond"]).write_text(json.dumps(r))
            log.info("replay %s %s done in %.0fs", r["site"], r["cond"], r["seconds"])


# --------------------------------------------------------------------------- stage 3: analysis


def regression(cfg: E13Config, site: str, cond: str, rep: dict[str, Any]) -> dict[str, Any]:
    e7 = cfg.e7.out_dir / "replay" / f"{site_dirname(site)}__{cond}.json"
    e8 = cfg.e7.e5.out_dir.parent / ("e8/smoke" if cfg.smoke else "e8") / "replay" / f"{site_dirname(site)}__{cond}.json"
    seeds = range(cfg.n_seeds)
    names = {e7: ["hold_local_n1+refresh10", "hier_8x8", *(f"{FT}:K3:s{k}" for k in seeds)], e8: [f"hybu:K3:s{k}" for k in seeds]}
    out: dict[str, bool] = {}
    for p, ns in names.items():
        if not p.exists():
            continue
        theirs = json.loads(p.read_text())["results"]
        for n in ns:
            a, b = rep["results"].get(n), theirs.get(n)
            out[f"{p.parent.parent.name}:{n}"] = bool(a is not None and b is not None and len(a) == len(b) and all(
                x["drive"] == y["drive"] and x["eval_frames"] == y["eval_frames"] and x["eval_loss"] == y["eval_loss"]
                for x, y in zip(a, b, strict=True)))
    return {"identical": out, "all_identical": bool(out) and all(out.values())}


def open_loop(cfg: E13Config, u: Universe, hz: Horizon, site: str, f: Any) -> dict[str, Any]:
    """K=1 loss on the E4 test windows (true Set-B features) on the frames the closed loop scores, against the C0
    closed loop (the exposure-bias gap; expected ~0 for the Set-B arms by construction)."""
    out: dict[str, Any] = {}
    for n in NS:
        p = cfg.out_dir / "models" / site_dirname(site) / f"open_{arm(n)}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        tgt = hz.ws.target_idx[z["window_pos"]]
        _, ia, ib = np.intersect1d(tgt, f.rows, return_indices=True)
        if not len(ia):
            continue
        powers = hz.inp_cal.powers[z["window_pos"]][ia]
        sc = z["scores"][: cfg.n_seeds]
        B = SETS[n]
        for K in KS_SB:
            losses = []
            for s in range(sc.shape[0]):
                r = sc[s][ia].astype(np.float64).copy()
                r[:, B] = -np.inf  # the extra K come from outside B; B itself is always swept
                order = M.rank_from_scores(r)[:, :K]
                sweep = np.concatenate([order, np.broadcast_to(B, (len(order), len(B)))], axis=1)
                losses.append(M.served_loss_db(powers, sweep, sweep.shape[1]))
            mask = link_valid_mask(hz.ws.table.link[hz.ws.target_idx[z["window_pos"][ia]]], powers)
            op = np.mean(losses, axis=0)
            out[f"{arm(n)}:K{K}"] = {"open": float(np.nanmean(op[mask])), "closed": float(f.loss[f"{arm(n)}:K{K}"][ib][mask].mean()),
                                     "frames": int(mask.sum())}
    return out


def summary(sites: dict[str, Any], n_sites: int) -> dict[str, Any]:
    def pick(s: str, fam: str, a: str) -> dict[str, Any] | None:
        for r in sites.get(s, {}).get("conds", {}).get("C1", {}).get(fam, []):
            if r["a"] == a:
                return dict(r)
        return None

    a1 = [s for s in sites if (r := pick(s, "A", "sb8:K3")) and r["reject_holm"] and r["mean_db_diff"] < 0]
    h1 = [s for s in sites if (r := pick(s, "H", "sb8:K3")) and r["not_worse"]]
    full = len(sites) == n_sites
    return {"rr1_sb8k3_better_than_sb8hold3": a1, "rr1_ai_adds_value_over_set_b": len(a1) >= RR1_MIN and full,
            "rr2_sb8k3_not_worse_than_hybu_k11": h1, "rr2_case2_matches_hybrid_at_equal_beams": len(h1) >= RR2_MIN and full,
            "delta_db": DELTA_DB}


def analyse(cfg: E13Config, u: Universe) -> dict[str, Any]:
    hz = build_horizon(u, H)
    results: dict[str, Any] = {"spec": "docs/v2/experiments/E13_fixed_setb_case2.md", "smoke": cfg.smoke, "delta_db": DELTA_DB,
                               "sets": {str(n): SETS[n].tolist() for n in NS}, "sites": {}}
    for name in ("models.json", "parity.json"):
        p = cfg.out_dir / "models" / name
        if p.exists():
            results[name.removesuffix(".json")] = json.loads(p.read_text())
    e10 = cfg.e7.e5.out_dir.parent / "e10" / "e10_results.json"
    e10_open = json.loads(e10.read_text())["sites"] if e10.exists() and not cfg.smoke else {}
    for i_s, s in enumerate(cfg.sites):
        site: dict[str, Any] = {"conds": {}}
        for i_c, c in enumerate(CONDITIONS):
            p = e13_replay_path(cfg, s, c)
            if not p.exists():
                continue
            rep = json.loads(p.read_text())
            f = site_frames(u, rep)
            seed = SEED_BOOT + 1000 * i_c + 100 * i_s
            site["conds"][c] = {"pooled": f.pooled, "n_frames": int(len(f.groups)), "regression": regression(cfg, s, c, rep),
                                "A": contrasts("A", FAMILY_A, f.loss, f.groups, seed),
                                "H": contrasts("H", FAMILY_H, f.loss, f.groups, seed + 50)}
            if c == "C0":
                site["open_vs_closed"] = open_loop(cfg, u, hz, s, f)
                ft = e10_open.get(s, {}).get("open_loop", {}).get(FT, {}).get("K1")
                if ft:
                    site["open_vs_closed"][f"{FT}:K1 (E10)"] = ft
        if site["conds"]:
            results["sites"][s] = site
    results["summary"] = summary(results["sites"], len(cfg.sites))
    results["regression_all_identical"] = all(v["regression"]["all_identical"] for st in results["sites"].values() for v in st["conds"].values())
    return results


def to_markdown(r: dict[str, Any]) -> str:
    sm = r["summary"]
    out = ["# E13 results DRAFT (tables only, no interpretation)" + (" — SMOKE (not analysed)" if r["smoke"] else ""), "",
           "Generated by `scripts/v2_run_e13.py` from `docs/v2/experiments/E13_fixed_setb_case2.md`. E7 test drives, lag 1, "
           "C0 exact and C1 (1 dB error + NR L1-RSRP). Learned arms average their seeds per frame. Negative = the Set-B arm "
           f"better. B8 = {r['sets']['8']}; B16 = {r['sets']['16']}.", "",
           "## Reading rules (pre-registered, C1)", "",
           f"* **RR1 AI value over Set B:** sb8:K3 better than sb8:hold3 at {len(sm['rr1_sb8k3_better_than_sb8hold3'])} "
           f"({', '.join(sm['rr1_sb8k3_better_than_sb8hold3']) or '-'}). **Adds value: {'yes' if sm['rr1_ai_adds_value_over_set_b'] else 'no'}** "
           f"(needs >= {RR1_MIN} of 8).",
           f"* **RR2 parity at equal beams:** sb8:K3 not worse than hybu:K11 at {len(sm['rr2_sb8k3_not_worse_than_hybu_k11'])} "
           f"({', '.join(sm['rr2_sb8k3_not_worse_than_hybu_k11']) or '-'}). **Matches: {'yes' if sm['rr2_case2_matches_hybrid_at_equal_beams'] else 'no'}** "
           f"(needs >= {RR2_MIN} of 8).",
           f"* Regression (reference arms = E7/E8 per drive): {r['regression_all_identical']}", "",
           "## Contrasts", "", "| site | cond | family | contrast | mean dB diff | CI adj | p Holm | passes | verdict |", "|---|---|---|---|---|---|---|---|---|"]
    for s, v in r["sites"].items():
        for c in CONDITIONS:
            for fam in ("A", "H"):
                for x in v["conds"].get(c, {}).get(fam, []):
                    out.append(f"| {s} | {c} | {fam} | {x['a']} - {x['b']} | {_fmt(x['mean_db_diff'], 4)} | [{_fmt(x['ci_adj_lo'], 4)}, "
                               f"{_fmt(x['ci_adj_hi'], 4)}] | {_fmt(x['p_holm'], 4)} | {x['n_passes']} | {x['verdict']} |")
    par = r.get("parity", {})
    if par:
        out += ["", "## Parity (C0 closed loop vs training table)", "", "| arm:site | windows | max abs Set-B feature diff | INT8 top-1 agreement |", "|---|---|---|---|"]
        for k, x in par.items():
            out.append(f"| {k} | {x['windows']} | {_fmt(x['max_abs_setb_feature_diff'], 6)} | {_fmt(x['int8_top1_agreement'], 3)} |")
    out += ["", "## Open vs closed loop (C0)", "", "| site | arm | open | closed | frames |", "|---|---|---|---|---|"]
    for s, v in r["sites"].items():
        for a, x in v.get("open_vs_closed", {}).items():
            out.append(f"| {s} | {a} | {_fmt(x['open'], 3)} | {_fmt(x['closed'], 3)} | {x.get('frames', '-')} |")
    out += ["", "## Loss vs beams per frame (per site; seed means)", ""]
    for s, v in r["sites"].items():
        for c in CONDITIONS:
            e = v["conds"].get(c)
            if not e:
                continue
            out += [f"### {s} {c} ({e['n_frames']} scored frames)", "", "| strategy | beams/frame | overhead | loss (dB) | outage |", "|---|---|---|---|---|"]
            for n, x in sorted(e["pooled"].items(), key=lambda kv: kv[1]["overhead"]):
                out.append(f"| {n} | {_fmt(x['overhead'] * NUM_BEAMS, 2)} | {_fmt(x['overhead'])} | {_fmt(x['loss_db'])} | {_fmt(x['outage'])} |")
            out.append("")
    return "\n".join(out) + "\n"


def run_all(cfg: E13Config, md_path: Path | None = None, analyse_only: bool = False) -> dict[str, Any]:
    u = build_universe(cfg.e7.e5.e4().e2())
    if not analyse_only:
        train_models(cfg, u)
        hz = build_horizon(u, H)
        export_models(cfg, int(hz.inp_cal.seq_len), int(hz.inp_cal.gps_dim))
        specs = scenario_specs(cfg.e7, u)
        pp = cfg.out_dir / "models" / "parity.json"
        if not pp.exists():
            pp.write_text(json.dumps(parity(cfg, u, specs), indent=1))
        log.info("models ready")
        run_replays(cfg, specs)
    res = analyse(cfg, u)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "e13_results.json").write_text(json.dumps(res, indent=1, default=float))
    if md_path is not None:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(to_markdown(res), encoding="utf-8")
    return res
