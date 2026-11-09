# ruff: noqa: E501
"""E5: closed-loop deployment replay at unseen sites with the E4 recipe (docs/v2/experiments/E5_deployment_replay.md).

Stages (each resumable from its files under ``out_dir``, default outputs/v2/e5):

1. models (GPU): the E4 ``loso`` and ``ft_2`` models at Delta = 0.1 s for every held-out site and seed, retrained
   with the E4 code and saved as state dicts; their test logits are compared with the E4 score files.
2. export (CPU): ONNX FP32 + dynamic INT8 of every model; open-loop parity of the deployment input builder against
   the E4 logits, and INT8 vs FP32 agreement.
3. replay (CPU, one process per site): ``deploy.replay`` over the E4 test passes with served-beam history, INT8
   models, per-scenario noise floor.
4. analysis: families D (ft_2 fixed K - hold at equal K) and L (ft_2 - loso at equal K), Holm per site, the reading
   rule, context tables. Written to e5_results.json and the DRAFT.
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from beammgmt.v2.data.table import FrameTable
from beammgmt.v2.deploy.export import compare_logits, export_onnx, quantize_int8
from beammgmt.v2.deploy.inputs import build_model_inputs
from beammgmt.v2.deploy.monitor import DriftMonitor, MonitorConfig
from beammgmt.v2.deploy.policy import PolicyConfig
from beammgmt.v2.deploy.replay import (
    Adaptive,
    Context,
    Drive,
    DriveResult,
    FullSweep,
    Hold,
    ReplayConfig,
    Strategy,
    drives_from_table,
    replay_drive,
)
from beammgmt.v2.deploy.runtime import OnnxScorer, TorchScorer
from beammgmt.v2.eval import baselines as B
from beammgmt.v2.eval import metrics as M
from beammgmt.v2.eval import stats as S
from beammgmt.v2.models.zoo import MODEL_MODALITIES, build_model

from ._compat import Arr
from .analysis import ALPHA, N_BOOT, TIE_MDE_DB, _boot_ci, _fmt
from .features import to_window_table
from .fit import NUM_BEAMS, predict_sets, refit
from .folds_e2 import check_loso, make_loso_folds
from .runner_e2 import Universe, build_horizon, build_universe
from .runner_e4 import ZOO, E4Config, check_split, e2b_budget, make_split, train_arm
from .runner_e4 import score_path as e4_score_path
from .siteagnostic import with_positions
from .sites import N_SEEDS, SITES_E2B, site_dirname

log = logging.getLogger("e5")
H = 0.1
N_ADAPT = 2
ARMS = ("loso", f"ft_{N_ADAPT}")
FT = f"ft_{N_ADAPT}"
KS = (1, 3, 5)
HOLD_N = {1: 0, 3: 1, 5: 2}
OP_A = {"mass": 0.9, "k_max": 16, "min_conf": 0.15}
SEED = 20261111
MIN_SITES = 6
PARITY_SAMPLE = 1500
FLAGS = {"tempe_s3_s4": "S3/S4 beam-vs-bearing fits R2 0.59/0.85", "az_s7": "S7 beam-vs-bearing fit R2 0.64, 36% link frames, 5 Hz"}


@dataclass
class E5Config:
    out_dir: Path
    e4_dir: Path
    e2b_dir: Path
    sites: tuple[str, ...] = tuple(SITES_E2B)
    pool_sites: tuple[str, ...] = tuple(SITES_E2B)
    device: str = "cpu"
    n_seeds: int = N_SEEDS
    workers: int = 8
    tables: dict[str, FrameTable] = field(default_factory=dict)
    ft_steps: int = 200  # the E4 recipe (runner_e4.FT_STEPS)
    base_budget: int | None = None  # smoke only
    max_drives: int | None = None  # smoke only: the first drives of each scenario

    def e4(self) -> E4Config:
        return E4Config(out_dir=self.e4_dir, e2b_dir=self.e2b_dir, sites=self.sites, pool_sites=self.pool_sites,
                        horizons=(H,), device=self.device, n_seeds=self.n_seeds, n_grid=(1, 2, 4), tables=self.tables,
                        ft_steps=self.ft_steps, base_budget=self.base_budget)


def model_path(cfg: E5Config, site: str, arm: str, seed: int, ext: str = ".pt") -> Path:
    return cfg.out_dir / "models" / site_dirname(site) / f"{arm}_seed{seed}{ext}"


# --------------------------------------------------------------------------- stage 1: models


def state_dict_from_flat(model: Any, flat_row: torch.Tensor, buffers: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """State dict of one replica of a ``BatchedTrainer`` (its flat parameter row and its buffer slices)."""
    out: dict[str, torch.Tensor] = {}
    off = 0
    for name, p in model.named_parameters():
        n = p.numel()
        out[name] = flat_row[off : off + n].view(p.shape).clone()
        off += n
    if off != flat_row.numel():
        raise AssertionError("flat weights do not match the model's parameters")
    out.update({k: v.clone() for k, v in buffers.items()})
    return out


def _load(cfg: E5Config, site: str, arm: str, seed: int, seq_len: int, gps_dim: int) -> Any:
    m = build_model(ZOO, NUM_BEAMS, seq_len, gps_dim, seed=seed)
    m.load_state_dict(torch.load(model_path(cfg, site, arm, seed), map_location="cpu", weights_only=True), strict=True)
    return m.eval()


def train_models(cfg: E5Config, u: Universe) -> dict[str, Any]:
    """Stage 1. Returns the reproduction report (max |logit diff| vs the E4 score files per site and arm)."""
    report_path = cfg.out_dir / "models" / "models.json"
    if report_path.exists() and all(model_path(cfg, s, a, k).exists() for s in cfg.sites for a in ARMS for k in range(cfg.n_seeds)):
        return dict(json.loads(report_path.read_text()))
    e4 = cfg.e4()
    hz = build_horizon(u, H)
    held = list(cfg.sites)
    cal = u.features.cal_passes
    folds = make_loso_folds(hz.ws, hz.site_of_window, held, cal)
    check_loso(hz.ws, hz.site_of_window, folds, held, cal)
    splits = {s: make_split(u, hz, s, e4.n_grid) for s in held}
    for s, sp in splits.items():
        check_split(u, hz, s, sp)
    inp = hz.inp_cal
    table = to_window_table(inp, MODEL_MODALITIES[ZOO], cfg.device)
    budgets = np.array([cfg.base_budget or e2b_budget(e4, s, H) for s in held], dtype=np.int64)
    t0 = time.perf_counter()
    eng, rep = refit(ZOO, table, inp, folds, budgets, cfg.n_seeds, cfg.device)
    pos, fold_id, scores = predict_sets(eng, table, [splits[s].test for s in held], rep, cfg.n_seeds)
    log.info("base refit (budgets %s) in %.0fs", budgets.tolist(), time.perf_counter() - t0)
    flat, bufs = eng.flat.detach().cpu(), {k: v.detach().cpu() for k, v in eng.buffers.items()}
    got: dict[tuple[str, str], Arr] = {}
    base: dict[str, tuple[torch.Tensor, dict[str, torch.Tensor]]] = {}
    for i, s in enumerate(held):
        rows = [j for j, (f, _) in enumerate(rep) if f == i]
        base[s] = (eng.flat.detach()[rows].clone(), {k: v[rows].clone() for k, v in eng.buffers.items()})
        got[(s, "loso")] = scores[:, fold_id == i]
        for j in rows:
            seed = rep[j][1]
            m = build_model(ZOO, NUM_BEAMS, inp.seq_len, inp.gps_dim, seed=seed)
            sd = state_dict_from_flat(m, flat[j], {k: v[j] for k, v in bufs.items()})
            model_path(cfg, s, "loso", seed).parent.mkdir(parents=True, exist_ok=True)
            torch.save(sd, model_path(cfg, s, "loso", seed))
    del eng
    for s in held:
        sp = splits[s]
        w: list[Any] = []
        sc, facts = train_arm(e4, table, inp, sp.adapt[N_ADAPT], sp.test, base[s], out_weights=w)
        got[(s, FT)] = sc
        fl, bf = w[0]
        for seed in range(cfg.n_seeds):
            m = build_model(ZOO, NUM_BEAMS, inp.seq_len, inp.gps_dim, seed=seed)
            torch.save(state_dict_from_flat(m, fl[seed], {k: v[seed] for k, v in bf.items()}), model_path(cfg, s, FT, seed))
        log.info("%s %s: %d windows, %d epochs", s, FT, facts["n_train"], facts["epochs"])
    repro: dict[str, Any] = {}
    for (s, a), sc in got.items():
        p = e4_score_path(e4, s, a, H)
        if not p.exists():
            repro.setdefault(s, {})[a] = {"e4_file": "absent"}
            continue
        z = np.load(p)
        same = bool(np.array_equal(z["window_pos"], splits[s].test))
        diff = float(np.abs(z["scores"] - sc).max()) if same and z["scores"].shape == sc.shape else float("nan")
        repro.setdefault(s, {})[a] = {"same_windows": same, "max_abs_logit_diff_vs_e4": diff}
    out = {"seq_len": int(inp.seq_len), "gps_dim": int(inp.gps_dim), "budgets": dict(zip(held, budgets.tolist(), strict=True)),
           "reproduction": repro}
    report_path.write_text(json.dumps(out, indent=1))
    if cfg.device.startswith("cuda"):
        torch.cuda.empty_cache()
    return out


# --------------------------------------------------------------------------- stage 2: export + parity


def export_models(cfg: E5Config, seq_len: int, gps_dim: int) -> None:
    mods = MODEL_MODALITIES[ZOO]
    for s in cfg.sites:
        for a in ARMS:
            for k in range(cfg.n_seeds):
                fp, q = model_path(cfg, s, a, k, ".onnx"), model_path(cfg, s, a, k, ".int8.onnx")
                if q.exists() and fp.exists():
                    continue
                export_onnx(_load(cfg, s, a, k, seq_len, gps_dim), mods, fp, seq_len, gps_dim)
                quantize_int8(fp, q)


def drive_index(table: FrameTable, uid: int) -> Arr:
    """Pooled rows of one pass in drive order (the order ``drives_from_table`` uses)."""
    return np.flatnonzero(table.pass_uid == uid)


def parity(cfg: E5Config, u: Universe, seq_len: int, gps_dim: int) -> dict[str, Any]:
    """Open-loop parity: replay inputs built from the TRUE beams vs the E4 ft_2 logits (PyTorch, seed 0), and INT8 vs
    FP32 ONNX on the same inputs."""
    hz = build_horizon(u, H)
    tab = with_positions(u.pooled, u.features.pos_calibrated)
    out: dict[str, Any] = {}
    rng = np.random.default_rng(SEED)
    for s in cfg.sites:
        p = e4_score_path(cfg.e4(), s, FT, H)
        if not p.exists():
            out[s] = {"e4_file": "absent"}
            continue
        z = np.load(p)
        wp = z["window_pos"]
        pick = np.sort(rng.choice(len(wp), min(PARITY_SAMPLE, len(wp)), replace=False))
        beams, gpss = [], []
        drives: dict[int, tuple[Drive, Arr]] = {}
        for k in wp[pick]:
            uid = int(hz.ws.pass_ids[k])
            if uid not in drives:
                rows = drive_index(tab, uid)
                drives[uid] = (drives_from_table(tab, np.array([uid]))[0], rows)
            d, rows = drives[uid]
            j = int(np.searchsorted(rows, hz.ws.target_idx[k]))
            cur = int(np.searchsorted(rows, hz.ws.t_idx[k]))
            ctx = Context(d, ReplayConfig(seq_len=seq_len, lag=j - cur), j, np.asarray(tab.beam[rows], np.int64))
            hb, hp, hv, _, lead = ctx.history()
            b, g = build_model_inputs(hb, hp, hv, seq_len, lead=lead)
            beams.append(b)
            gpss.append(g)
        bb, gg = np.stack(beams), np.stack(gpss)
        torch_logits = TorchScorer(_load(cfg, s, FT, 0, seq_len, gps_dim), MODEL_MODALITIES[ZOO]).batch(bb, gg)
        fp = OnnxScorer(model_path(cfg, s, FT, 0, ".onnx")).batch(bb, gg)
        q = OnnxScorer(model_path(cfg, s, FT, 0, ".int8.onnx")).batch(bb, gg)
        ref = z["scores"][0][pick]
        out[s] = {"windows": int(len(pick)), "max_abs_logit_diff_torch_vs_e4": float(np.abs(torch_logits - ref).max()),
                  "max_abs_logit_diff_onnx_vs_torch": float(np.abs(fp - torch_logits).max()),
                  "int8_vs_fp32": compare_logits(fp, q)}
    return out


# --------------------------------------------------------------------------- stage 3: replay


@dataclass
class SiteJob:
    site: str
    scenarios: list[tuple[str, float, list[Drive]]]  # (scenario, noise floor, drives)
    models: dict[str, str]  # "<arm>:s<seed>" -> INT8 path
    n_seeds: int


def strategies_for(job: SiteJob) -> list[Strategy]:
    out: list[Strategy] = [FullSweep(), Hold(0), Hold(1), Hold(2)]
    for a in ARMS:
        for k in range(job.n_seeds):
            sc = OnnxScorer(job.models[f"{a}:s{k}"])
            for K in KS:
                out.append(Adaptive(sc, PolicyConfig(k_min=K, k_max=K, min_conf=0.0), f"{a}:K{K}:s{k}"))
            out.append(Adaptive(sc, PolicyConfig(**OP_A), f"{a}:adaptive_A:s{k}"))  # type: ignore[arg-type]
            mon = DriftMonitor(MonitorConfig(reference_size=150, window=300, n_bins=5, check_every=25, flag_streams=("loss_db",)))
            out.append(Adaptive(sc, PolicyConfig(**OP_A), f"{a}:adaptive_A+monitor:s{k}", monitor=mon))  # type: ignore[arg-type]
    return out


def _result_dict(r: DriveResult) -> dict[str, Any]:
    return {**r.as_dict(), "beams_swept": r.beams_swept, "eval_frames": r.eval_frames, "eval_loss": r.eval_loss}


def replay_site(job: SiteJob) -> dict[str, Any]:
    """One held-out site: every strategy over every drive (monitors persist across the site's drives)."""
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    res: dict[str, list[dict[str, Any]]] = {}
    for st in strategies_for(job):
        rows: list[dict[str, Any]] = []
        for sc, nf, drives in job.scenarios:
            cfg = ReplayConfig(noise_floor=nf, lag=1)
            for d in drives:
                rows.append({**_result_dict(replay_drive(d, st, cfg)), "scenario": sc})
        res[st.name] = rows
    return {"site": job.site, "seconds": time.perf_counter() - t0, "results": res}


def site_jobs(cfg: E5Config, u: Universe) -> list[SiteJob]:
    hz = build_horizon(u, H)
    tab = with_positions(u.pooled, u.features.pos_calibrated)
    jobs = []
    for s in cfg.sites:
        sp = make_split(u, hz, s, cfg.e4().n_grid)
        test_uids = np.unique(hz.ws.pass_ids[sp.test])
        scen = []
        for sc in dict.fromkeys(tab.scenario[u.site_of_frame == s].tolist()):
            m = tab.scenario == sc
            uids = np.intersect1d(test_uids, np.unique(tab.pass_uid[m]))
            if cfg.max_drives is not None:
                uids = uids[: cfg.max_drives]
            scen.append((str(sc), float(M.noise_floor(tab.powers[m])), drives_from_table(tab, uids)))
        models = {f"{a}:s{k}": str(model_path(cfg, s, a, k, ".int8.onnx")) for a in ARMS for k in range(cfg.n_seeds)}
        jobs.append(SiteJob(s, scen, models, cfg.n_seeds))
    return jobs


def replay_path(cfg: E5Config, site: str) -> Path:
    return cfg.out_dir / "replay" / f"{site_dirname(site)}.json"


def run_replays(cfg: E5Config, u: Universe) -> None:
    jobs = [j for j in site_jobs(cfg, u) if not replay_path(cfg, j.site).exists()]
    if not jobs:
        return
    (cfg.out_dir / "replay").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=min(cfg.workers, len(jobs))) as ex:
        for r in ex.map(replay_site, jobs):
            replay_path(cfg, r["site"]).write_text(json.dumps(r))
            log.info("replay %s done in %.0fs", r["site"], r["seconds"])


# --------------------------------------------------------------------------- stage 4: analysis


@dataclass
class SiteFrames:
    groups: Arr  # pass uid of every scored frame
    rows: Arr  # pooled row of every scored frame
    loss: dict[str, Arr]  # strategy (seeds averaged) -> per-frame dB loss
    pooled: dict[str, dict[str, float]]  # strategy -> overhead / loss / outage / fallbacks (seed means)
    reasons: dict[str, dict[str, float]]


def _strategy_base(name: str) -> tuple[str, int | None]:
    head, _, tail = name.rpartition(":s")
    return (head, int(tail)) if head and tail.isdigit() else (name, None)


def site_frames(u: Universe, rep: dict[str, Any]) -> SiteFrames:
    keys: Arr | None = None
    per: dict[str, list[Arr]] = {}
    pooled_seed: dict[str, list[dict[str, float]]] = {}
    reasons_seed: dict[str, list[dict[str, int]]] = {}
    rows_all: Arr | None = None
    groups: Arr | None = None
    for name, drives in rep["results"].items():
        base, _ = _strategy_base(name)
        loss = np.concatenate([np.asarray(d["eval_loss"], np.float64) for d in drives]) if drives else np.zeros(0)
        k = np.concatenate([np.asarray(d["eval_frames"], np.int64) + 10_000_000 * i for i, d in enumerate(drives)]) if drives else np.zeros(0, np.int64)
        if keys is None:
            keys = k
            uid = [int(d["drive"].removeprefix("pass")) for d in drives]
            groups = np.concatenate([np.full(len(d["eval_frames"]), uid[i]) for i, d in enumerate(drives)])
            rows_all = np.concatenate([drive_index(u.pooled, uid[i])[np.asarray(d["eval_frames"], np.int64)] for i, d in enumerate(drives)])
        elif not np.array_equal(keys, k):
            raise AssertionError(f"{rep['site']}: strategy {name} scored different frames")
        per.setdefault(base, []).append(loss)
        nf = sum(d["n_frames"] for d in drives)
        ne = sum(d["n_eval"] for d in drives)
        outage = sum(d["outage_frac"] * d["n_eval"] for d in drives if d["n_eval"])
        pooled_seed.setdefault(base, []).append({
            "overhead": sum(d["beams_swept"] for d in drives) / (nf * NUM_BEAMS), "loss_db": float(loss.mean()) if len(loss) else float("nan"),
            "outage": outage / ne if ne else float("nan"), "fallbacks": float(sum(d["n_fallback"] for d in drives)), "frames": float(nf)})
        rs: dict[str, int] = {}
        for d in drives:
            for r_, c in d["reasons"].items():
                rs[r_] = rs.get(r_, 0) + c
        reasons_seed.setdefault(base, []).append(rs)
    assert groups is not None and rows_all is not None
    loss_avg = {b: np.mean(v, axis=0) for b, v in per.items()}
    pooled = {b: {k: float(np.mean([x[k] for x in v])) for k in v[0]} | {"seeds": float(len(v))} for b, v in pooled_seed.items()}
    reasons = {b: {r_: float(np.mean([x.get(r_, 0) for x in v])) for r_ in {r_ for x in v for r_ in x}} for b, v in reasons_seed.items()}
    return SiteFrames(groups, rows_all, loss_avg, pooled, reasons)


def contrast_specs() -> list[tuple[str, int, str, str]]:
    hold = {1: "sample_and_hold", 3: "hold_local_n1", 5: "hold_local_n2"}
    specs = [("D", K, f"{FT}:K{K}", hold[K]) for K in KS]
    specs += [("L", K, f"{FT}:K{K}", f"loso:K{K}") for K in KS]
    return specs


def verdict(r: dict[str, Any]) -> str:
    if r["reject_holm"]:
        return "better" if r["mean_db_diff"] < 0 else "worse"
    return "ties" if r["mde"] <= TIE_MDE_DB else "unresolved"


def run_contrasts(site: str, f: SiteFrames, seed: int = SEED) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, (fam, K, a, b) in enumerate(contrast_specs()):
        if a not in f.loss or b not in f.loss:
            continue
        ps = S.paired_contrast(f.loss[a], f.loss[b], f.groups, np.random.default_rng(seed + i), N_BOOT)
        diff = f.loss[a] - f.loss[b]
        mde = S.mde_per_site(diff, f.groups)
        rows.append({"site": site, "family": fam, "k": K, "a": a, "b": b, "mean_db_diff": ps.mean, "ci_lo": ps.ci_lo,
                     "ci_hi": ps.ci_hi, "p": ps.p, "n_passes": ps.n_passes, "n_frames": int(len(diff)),
                     "mde": float(mde["mde"]), "_i": i})
    for fam in ("D", "L"):
        sel = [r for r in rows if r["family"] == fam]
        if not sel:
            continue
        adj, rej = S.holm([r["p"] for r in sel], ALPHA)
        for r, pa, rj in zip(sel, adj, rej, strict=True):
            r["p_holm"], r["reject_holm"], r["family_size"] = float(pa), bool(rj), len(sel)
            lo, hi = _boot_ci(f.loss[r["a"]] - f.loss[r["b"]], f.groups, np.random.default_rng(seed + 10_000 + r["_i"]), ALPHA / len(KS))
            r["ci_adj_lo"], r["ci_adj_hi"] = lo, hi
            r["verdict"] = verdict(r)
    for r in rows:
        r.pop("_i")
    return rows


def open_vs_closed(cfg: E5Config, u: Universe, site: str, f: SiteFrames) -> dict[str, Any]:
    """Open-loop (E4 offline windows) vs closed-loop loss of ft_2 and hold at equal K, on the frames both score."""
    p = e4_score_path(cfg.e4(), site, FT, H)
    if not p.exists():
        return {}
    hz = build_horizon(u, H)
    z = np.load(p)
    wp = z["window_pos"]
    tgt = hz.ws.target_idx[wp]
    common, ia, ib = np.intersect1d(tgt, f.rows, return_indices=True)
    powers = hz.inp_cal.powers[wp][ia]
    out: dict[str, Any] = {"frames": int(len(common))}
    hold_rank = B.hold_ranking(hz.inp_cal.beam_hist[wp][ia, -1], NUM_BEAMS)
    hold = {1: "sample_and_hold", 3: "hold_local_n1", 5: "hold_local_n2"}
    for K in KS:
        ft_open = np.mean([M.served_loss_db(powers, M.rank_from_scores(z["scores"][s][ia]), K) for s in range(z["scores"].shape[0])], axis=0)
        h_open = M.served_loss_db(powers, hold_rank, K)
        out[f"K{K}"] = {"ft_open": float(np.nanmean(ft_open)), "ft_closed": float(f.loss[f"{FT}:K{K}"][ib].mean()),
                        "hold_open": float(np.nanmean(h_open)), "hold_closed": float(f.loss[hold[K]][ib].mean())}
    return out


def summary(sites: dict[str, Any], n_sites: int) -> dict[str, Any]:
    better, worse = [], []
    for s, v in sites.items():
        d = [r["verdict"] for r in v["contrasts"] if r["family"] == "D"]
        if "worse" in d:
            worse.append(s)
        elif "better" in d:
            better.append(s)
    ok = len(better) >= MIN_SITES and not worse and len(sites) == n_sites
    return {"sites_better": better, "sites_worse": worse, "deployable_over_baseline": ok, "sites_present": len(sites),
            "sites_expected": n_sites, "min_sites": MIN_SITES}


def analyse(cfg: E5Config, u: Universe, models: dict[str, Any], par: dict[str, Any]) -> dict[str, Any]:
    results: dict[str, Any] = {"spec": "docs/v2/experiments/E5_deployment_replay.md", "horizon": H, "adapt_passes": N_ADAPT,
                               "operating_point_A": OP_A, "flags": {s: w for s, w in FLAGS.items() if s in cfg.sites},
                               "models": models, "parity": par, "sites": {}}
    for s in cfg.sites:
        p = replay_path(cfg, s)
        if not p.exists():
            continue
        rep = json.loads(p.read_text())
        f = site_frames(u, rep)
        results["sites"][s] = {"n_drives": len(next(iter(rep["results"].values()))), "n_frames_scored": int(len(f.groups)),
                               "pooled": f.pooled, "fallback_reasons": f.reasons, "contrasts": run_contrasts(s, f),
                               "open_vs_closed": open_vs_closed(cfg, u, s, f), "replay_seconds": rep["seconds"]}
    results["summary"] = summary(results["sites"], len(cfg.sites))
    return results


def to_markdown(r: dict[str, Any]) -> str:
    out = ["# E5 results DRAFT (tables only, no interpretation)", "",
           "Generated by `scripts/v2_run_e5.py` from `docs/v2/experiments/E5_deployment_replay.md`. Closed-loop replay "
           "(served-beam history, lag 1 frame, Delta = 0.1 s) of the E4 test passes with INT8 ONNX models; learned "
           "strategies are averaged over 3 seeds per frame. dB loss is against the oracle best beam over link frames "
           "(lower is better); overhead = beams swept / 64.", ""]
    for s, why in r.get("flags", {}).items():
        out.append(f"* **Flag (fixed in advance), {s}:** {why}; GPS calibration there is unreliable.")
    sm = r["summary"]
    out += ["", "## Reading rule (pre-registered)", "",
            f"Family D: {FT} with fixed K minus hold at the same K (K=1 sample-and-hold, K=3 hold+local n=1, K=5 hold+local n=2). "
            f"A site counts if it has at least one 'better' and no 'worse' cell; deployable over the baseline if at least "
            f"{sm['min_sites']} of {sm['sites_expected']} sites count and none is worse.", "",
            f"* sites better: {len(sm['sites_better'])} ({', '.join(sm['sites_better']) or '-'})",
            f"* sites with a 'worse' cell: {', '.join(sm['sites_worse']) or '-'}",
            f"* **deployable over the baseline: {'yes' if sm['deployable_over_baseline'] else 'no'}** "
            f"({sm['sites_present']} of {sm['sites_expected']} sites present)", ""]
    out += ["## Contrasts (negative = first strategy better)", "",
            "| site | family | K | contrast | mean dB diff | 95% CI | CI (Bonferroni family) | p | p Holm | MDE | passes | verdict |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, v in r["sites"].items():
        for c in v["contrasts"]:
            out.append(f"| {s} | {c['family']} | {c['k']} | {c['a']} - {c['b']} | {_fmt(c['mean_db_diff'], 4)} | "
                       f"[{_fmt(c['ci_lo'], 4)}, {_fmt(c['ci_hi'], 4)}] | [{_fmt(c['ci_adj_lo'], 4)}, {_fmt(c['ci_adj_hi'], 4)}] | "
                       f"{_fmt(c['p'], 4)} | {_fmt(c['p_holm'], 4)} | {_fmt(c['mde'], 4)} | {c['n_passes']} | {c['verdict']} |")
    for s, v in r["sites"].items():
        out += ["", f"## {s} ({v['n_drives']} drives, {v['n_frames_scored']} scored link frames)", "",
                "| strategy | overhead | loss (dB) | outage | fallbacks (mean per seed) | fallback reasons |", "|---|---|---|---|---|---|"]
        for name, m in v["pooled"].items():
            rs = ", ".join(f"{k} {x:g}" for k, x in sorted(v["fallback_reasons"].get(name, {}).items())) or "-"
            out.append(f"| {name} | {_fmt(m['overhead'])} | {_fmt(m['loss_db'])} | {_fmt(m['outage'])} | {_fmt(m['fallbacks'], 1)} | {rs} |")
        oc = v.get("open_vs_closed")
        if oc:
            out += ["", f"Open loop (E4 offline windows) vs closed loop on {oc['frames']} shared frames, dB:", "",
                    "| K | ft_2 open | ft_2 closed | hold open | hold closed |", "|---|---|---|---|---|"]
            for K in KS:
                x = oc[f"K{K}"]
                out.append(f"| {K} | {_fmt(x['ft_open'])} | {_fmt(x['ft_closed'])} | {_fmt(x['hold_open'])} | {_fmt(x['hold_closed'])} |")
    out += ["", "## Sanity checks", "", "Model reproduction vs the E4 score files (max |logit diff|):", ""]
    for s, v in r["models"].get("reproduction", {}).items():
        out.append(f"* {s}: " + "; ".join(f"{a} {_fmt(x.get('max_abs_logit_diff_vs_e4', float('nan')), 6)}" for a, x in v.items()))
    out += ["", "Open-loop parity (deployment input builder + PyTorch vs E4 ft_2 logits, seed 0) and INT8 vs FP32:", "",
            "| site | windows | max logit diff vs E4 | ONNX vs PyTorch | INT8 top-1 agreement | INT8 max logit diff |", "|---|---|---|---|---|---|"]
    for s, v in r["parity"].items():
        if "windows" not in v:
            continue
        q = v["int8_vs_fp32"]
        out.append(f"| {s} | {v['windows']} | {_fmt(v['max_abs_logit_diff_torch_vs_e4'], 6)} | {_fmt(v['max_abs_logit_diff_onnx_vs_torch'], 6)} | "
                   f"{_fmt(q.get('top1_agree', float('nan')), pct=True)} | {_fmt(q.get('max_abs_diff', float('nan')), 4)} |")
    return "\n".join(out) + "\n"


def run_all(cfg: E5Config, md_path: Path | None = None, analyse_only: bool = False) -> dict[str, Any]:
    u = build_universe(cfg.e4().e2())
    if analyse_only:
        models = json.loads((cfg.out_dir / "models" / "models.json").read_text())
    else:
        models = train_models(cfg, u)
        export_models(cfg, models["seq_len"], models["gps_dim"])
    par_path = cfg.out_dir / "parity.json"
    if par_path.exists():
        par = json.loads(par_path.read_text())
    else:
        par = parity(cfg, u, models["seq_len"], models["gps_dim"])
        par_path.write_text(json.dumps(par, indent=1))
    if not analyse_only:
        run_replays(cfg, u)
    results = analyse(cfg, u, models, par)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "e5_results.json").write_text(json.dumps(results, indent=1, default=float))
    if md_path is not None:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(to_markdown(results), encoding="utf-8")
    return results
