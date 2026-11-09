# ruff: noqa: E501
"""E10: exposure bias in closed-loop beam prediction (docs/v2/experiments/E10_exposure_bias.md).

Stages (resumable from the files under ``out_dir``, default outputs/v2/e10):

1. models (GPU, one process): ``gps_2`` (tf_gps LOSO base + the ft_2 fine-tune recipe), ``noise_2`` and ``dagger_2``
   (tf_beam_gps fine-tuned from the E5 LOSO base on the A_2 windows plus 3 perturbed or rolled-out history copies),
   exported to INT8 ONNX. Rollouts are closed loop on the A_2 passes (C0, lag 1, K=1) with FP32 PyTorch models.
2. replays (CPU, one process per site x condition): every arm at K=1 and K=3 on the E7 test drives, C0 and C1.
3. analysis: regression against E5/E7/E8, families M (K=1) and D (K=3), open loop on the E4 test windows, recovery
   time, reading rules RR1-RR3. Written to e10_results.json and the DRAFT.
"""

from __future__ import annotations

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
from beammgmt.v2.deploy.policy import Decision, PolicyConfig
from beammgmt.v2.deploy.replay import Adaptive, Context, Drive, Hold, Strategy, drives_from_table, replay_drive
from beammgmt.v2.deploy.runtime import OnnxScorer, TorchScorer
from beammgmt.v2.deploy.tracking import Tracker
from beammgmt.v2.eval import metrics as M
from beammgmt.v2.eval import stats as S
from beammgmt.v2.models.zoo import MODEL_MODALITIES, build_model

from ._compat import Arr
from .analysis import ALPHA, N_BOOT, _boot_ci, _fmt
from .features import WindowInputs, to_window_table
from .fit import BATCH, NUM_BEAMS, predict_sets, refit
from .folds_e2 import check_loso, make_loso_folds
from .runner_e2 import Horizon, Universe, build_horizon, build_universe
from .runner_e4 import FT_LR, FT_STEPS, ZOO, _engine, check_split, e2b_budget, epochs_for, make_split
from .runner_e4 import score_path as e4_score_path
from .runner_e5 import FT, N_ADAPT, H, model_path, replay_path, site_frames, state_dict_from_flat
from .runner_e7 import DELTA_DB, E7Config, ScenarioSpec, condition_cfg, not_worse, scenario_specs, verdict
from .siteagnostic import with_positions
from .sites import site_dirname

log = logging.getLogger("e10")

GPS_ZOO = "tf_gps"
NEW_ARMS = ("gps_2", "noise_2", "dagger_2")
ARMS = (FT, *NEW_ARMS)
ROUNDS = 3
KS = (1, 3)
SEED_NOISE = 20261122
SEED_BOOT = 20261121
CONDITIONS = ("C0", "C1")
MIN_MECH = 6
MIN_PRACTICAL = 5
MIN_NOT_WORSE = 7
SMOKE_SITES = ("S34", "tempe_s5")


@dataclass
class E10Config:
    out_dir: Path
    e7: E7Config
    device: str = "cuda"
    workers: int = 8
    smoke: bool = False  # 2 sites, 1 seed, 20 fine-tune steps, 2-epoch base, A_2 drives (via e7.smoke)

    @property
    def sites(self) -> tuple[str, ...]:
        return SMOKE_SITES if self.smoke else self.e7.sites

    @property
    def n_seeds(self) -> int:
        return 1 if self.smoke else self.e7.e5.n_seeds

    @property
    def ft_steps(self) -> int:
        return 20 if self.smoke else FT_STEPS


def arm_path(cfg: E10Config, site: str, arm: str, seed: int, ext: str = ".pt") -> Path:
    if arm == FT:
        return model_path(cfg.e7.e5, site, FT, seed, ext)
    return cfg.out_dir / "models" / site_dirname(site) / f"{arm}_seed{seed}{ext}"


def arm_zoo(arm: str) -> str:
    return GPS_ZOO if arm == "gps_2" else ZOO


# --------------------------------------------------------------------------- stage 1: models


def window_hist(hz: Horizon, w: Arr, beam_full: Arr) -> Arr:
    """History beams of windows ``w`` built from a per-frame beam array exactly as ``features.build_inputs``."""
    ws = hz.ws_cal
    L = hz.inp_cal.seq_len
    offsets = np.arange(L, dtype=np.int64) - (L - 1)
    frames = ws.t_idx[w][:, None] + offsets[None, :]
    real = frames >= ws.win_start[w][:, None]
    return np.asarray(beam_full[np.where(real, frames, ws.win_start[w][:, None])], dtype=np.int64)


def augmented(inp: WindowInputs, w: Arr, hists: list[Arr]) -> tuple[WindowInputs, list[Arr]]:
    """``inp`` plus one block per history copy (the windows ``w`` with replaced history beams); returns the inputs and
    the row indices of each block."""
    n = len(inp.beam_hist)
    blocks: list[Arr] = [np.arange(n + i * len(w), n + (i + 1) * len(w)) for i in range(len(hists))]
    rep = np.concatenate([np.arange(n)] + [w] * len(hists))
    return WindowInputs(beam_hist=np.concatenate([inp.beam_hist, *hists]), steps=inp.steps[rep], gps_side=inp.gps_side,
                        target=inp.target[rep], powers=inp.powers[rep], n_real=inp.n_real[rep], seq_len=inp.seq_len), blocks


def finetune(name: str, table: Any, inp: WindowInputs, train_sets: list[Arr], test_idx: Arr, base: list[dict[str, torch.Tensor]],
             steps: int, device: str) -> tuple[Arr, list[dict[str, torch.Tensor]], dict[str, Any]]:
    """The ft_2 recipe (FT_LR, ``steps`` steps, BATCH) on one train set per seed replica, from per-seed base state dicts."""
    models = []
    for k, sd in enumerate(base):
        m = build_model(name, NUM_BEAMS, inp.seq_len, inp.gps_dim, seed=k)
        m.load_state_dict(sd, strict=True)
        models.append(m)
    eng = _engine(models, FT_LR, device)
    ep = [epochs_for(steps, len(t)) for t in train_sets]
    res = eng.fit(table, train_sets, epochs=ep, batch_size=BATCH, seeds=list(range(len(base))))
    _, _, scores = predict_sets(eng, table, [test_idx], [(0, k) for k in range(len(base))], len(base))
    flat, bufs = eng.flat.detach().cpu(), {k: v.detach().cpu() for k, v in eng.buffers.items()}
    sds = [state_dict_from_flat(build_model(name, NUM_BEAMS, inp.seq_len, inp.gps_dim, seed=k), flat[k],
                                {b: v[k] for b, v in bufs.items()}) for k in range(len(base))]
    tl = np.asarray(res.train_loss, dtype=np.float64)
    del eng, models
    return scores, sds, {"epochs": ep, "n_train": [int(len(t)) for t in train_sets],
                         "train_loss_first": tl[0].tolist(), "train_loss_last": tl[-1].tolist()}


class _Capture:
    """Wraps a strategy and keeps the replay's served-beam array (filled in place by ``replay_drive``)."""

    def __init__(self, inner: Strategy) -> None:
        self.inner, self.name = inner, inner.name
        self.served: Arr | None = None

    def reset(self) -> None:
        self.inner.reset()

    def decide(self, ctx: Context) -> Decision:
        self.served = ctx.served
        return self.inner.decide(ctx)

    def feedback(self, ctx: Context, decision: Decision, swept_power: Arr) -> None:
        self.inner.feedback(ctx, decision, swept_power)


def rollout(u: Universe, sd: dict[str, torch.Tensor], inp: WindowInputs, drives: list[tuple[Drive, Arr, float]]) -> Arr:
    """Per-frame beam array of the pooled table: the true best beam, with the A_2 frames replaced by the beams the model
    SERVED in a closed-loop K=1 replay (C0, lag 1, FP32 PyTorch on the CPU)."""
    m = build_model(ZOO, NUM_BEAMS, inp.seq_len, inp.gps_dim, seed=0)
    m.load_state_dict(sd, strict=True)
    scorer = TorchScorer(m.cpu().eval(), MODEL_MODALITIES[ZOO])
    out = np.asarray(u.pooled.beam, dtype=np.int64).copy()
    for d, rows, nf in drives:
        cap = _Capture(Adaptive(scorer, PolicyConfig(k_min=1, k_max=1, min_conf=0.0), "rollout"))
        replay_drive(d, cap, condition_cfg("C0", nf))
        assert cap.served is not None
        out[rows] = cap.served
    return out


def a2_drives(u: Universe, site: str, hz: Horizon) -> tuple[list[tuple[Drive, Arr, float]], Arr]:
    """(drive, pooled rows, scenario noise floor) of the site's A_2 passes, and the pooled rows they cover."""
    sp = make_split(u, hz, site, (1, 2, 4))
    tab = with_positions(u.pooled, u.features.pos_calibrated)
    out = []
    for d in drives_from_table(tab, np.asarray(sp.adapt_passes[N_ADAPT])):
        rows = np.flatnonzero(u.pooled.pass_uid == int(d.name.removeprefix("pass")))
        sc = u.pooled.scenario[rows[0]]
        out.append((d, rows, float(M.noise_floor(u.pooled.powers[u.pooled.scenario == sc]))))
    return out, np.concatenate([r for _, r, _ in out])


def train_models(cfg: E10Config, u: Universe) -> dict[str, Any]:
    report_path = cfg.out_dir / "models" / "models.json"
    S_ = cfg.n_seeds
    if report_path.exists() and all(arm_path(cfg, s, a, k).exists() for s in cfg.sites for a in NEW_ARMS for k in range(S_)):
        return dict(json.loads(report_path.read_text()))
    e4 = cfg.e7.e5.e4()
    hz = build_horizon(u, H)
    inp = hz.inp_cal
    held = list(cfg.sites)
    splits = {s: make_split(u, hz, s, e4.n_grid) for s in held}
    for s, sp in splits.items():
        check_split(u, hz, s, sp)
    report: dict[str, Any] = {"steps": cfg.ft_steps, "seeds": S_, "sites": {}}
    rng = np.random.default_rng(SEED_NOISE)
    # gps_2: tf_gps LOSO base (E2b budgets of tf_beam_gps) + the ft_2 fine-tune
    cal = u.features.cal_passes
    folds = make_loso_folds(hz.ws, hz.site_of_window, held, cal)
    check_loso(hz.ws, hz.site_of_window, folds, held, cal)
    budgets = np.array([2 if cfg.smoke else e2b_budget(e4, s, H) for s in held], dtype=np.int64)
    table_g = to_window_table(inp, MODEL_MODALITIES[GPS_ZOO], cfg.device)
    t0 = time.perf_counter()
    eng, rep = refit(GPS_ZOO, table_g, inp, folds, budgets, S_, cfg.device)
    log.info("gps base refit (budgets %s) in %.0fs", budgets.tolist(), time.perf_counter() - t0)
    flat, bufs = eng.flat.detach().cpu(), {k: v.detach().cpu() for k, v in eng.buffers.items()}
    gbase: dict[str, list[dict[str, torch.Tensor]]] = {s: [] for s in held}
    for j, (f, seed) in enumerate(rep):
        gbase[held[f]].append(state_dict_from_flat(build_model(GPS_ZOO, NUM_BEAMS, inp.seq_len, inp.gps_dim, seed=seed), flat[j],
                                                   {k: v[j] for k, v in bufs.items()}))
    del eng
    scores: dict[str, dict[str, Arr]] = {s: {} for s in held}
    for s in held:
        sp = splits[s]
        sc, sds, facts = finetune(GPS_ZOO, table_g, inp, [sp.adapt[N_ADAPT]] * S_, sp.test, gbase[s], cfg.ft_steps, cfg.device)
        _save(cfg, s, "gps_2", sds)
        scores[s]["gps_2"] = sc
        report["sites"].setdefault(s, {})["gps_2"] = facts
    del table_g
    # noise_2 and dagger_2: tf_beam_gps from the E5 LOSO base
    for s in held:
        sp = splits[s]
        w = sp.adapt[N_ADAPT]
        drives, a2_rows = a2_drives(u, s, hz)
        base = [torch.load(model_path(cfg.e7.e5, s, "loso", k), map_location="cpu", weights_only=True) for k in range(S_)]
        cur = [torch.load(model_path(cfg.e7.e5, s, FT, k), map_location="cpu", weights_only=True) for k in range(S_)]
        if not np.array_equal(window_hist(hz, w, np.asarray(u.pooled.beam)), inp.beam_hist[w]):
            raise AssertionError(f"{s}: window_hist does not reproduce build_inputs")
        hists: list[list[Arr]] = [[] for _ in range(S_)]
        site_rep: dict[str, Any] = {}
        offsets: Arr | None = None
        for r in range(1, ROUNDS + 1):
            t0 = time.perf_counter()
            served = [rollout(u, cur[k], inp, drives) for k in range(S_)]
            if r == 1:  # the noise distribution: served - true best over the A_2 frames, pooled over seeds
                truth = np.asarray(u.pooled.beam, np.int64)[a2_rows]
                offsets = np.concatenate([sv[a2_rows] - truth for sv in served])
                site_rep["miss_rate_k1"] = float(np.mean(offsets != 0))
                site_rep["offset_hist"] = {int(v): int(c) for v, c in zip(*np.unique(offsets, return_counts=True), strict=True)}
            for k in range(S_):
                hists[k].append(window_hist(hz, w, served[k]))
            aug, blocks = augmented(inp, w, [h for k in range(S_) for h in hists[k]])
            per_seed = [np.concatenate([w] + [blocks[k * r + i] for i in range(r)]) for k in range(S_)]
            table = to_window_table(aug, MODEL_MODALITIES[ZOO], cfg.device)
            sc, cur, facts = finetune(ZOO, table, aug, per_seed, sp.test, base, cfg.ft_steps, cfg.device)
            del table
            site_rep[f"dagger_round{r}"] = facts | {"rollout_s": time.perf_counter() - t0,
                                                    "rollout_miss_rate": [float(np.mean(sv[a2_rows] != np.asarray(u.pooled.beam)[a2_rows])) for sv in served]}
            log.info("%s dagger round %d: miss rates %s", s, r, site_rep[f"dagger_round{r}"]["rollout_miss_rate"])
        _save(cfg, s, "dagger_2", cur)
        scores[s]["dagger_2"] = sc
        assert offsets is not None
        noise_h = []
        for _k in range(S_):
            for _i in range(ROUNDS):
                full = np.asarray(u.pooled.beam, np.int64).copy()
                full[a2_rows] = np.clip(full[a2_rows] + rng.choice(offsets, size=len(a2_rows)), 0, NUM_BEAMS - 1)
                noise_h.append(window_hist(hz, w, full))
        aug, blocks = augmented(inp, w, noise_h)
        per_seed = [np.concatenate([w] + blocks[k * ROUNDS:(k + 1) * ROUNDS]) for k in range(S_)]
        table = to_window_table(aug, MODEL_MODALITIES[ZOO], cfg.device)
        sc, sds, facts = finetune(ZOO, table, aug, per_seed, sp.test, base, cfg.ft_steps, cfg.device)
        _save(cfg, s, "noise_2", sds)
        scores[s]["noise_2"] = sc
        site_rep["noise_2"] = facts
        # recipe check: the plain ft_2 fine-tune from the loaded E5 base, compared with the E4 ft_2 logits
        table0 = to_window_table(inp, MODEL_MODALITIES[ZOO], cfg.device)
        sc0, _, _ = finetune(ZOO, table0, inp, [w] * S_, sp.test, base, cfg.ft_steps, cfg.device)
        del table, table0
        p = e4_score_path(e4, s, FT, H)
        if p.exists() and not cfg.smoke:
            z = np.load(p)
            site_rep["ft_2_recipe_max_abs_logit_diff_vs_e4"] = float(np.abs(z["scores"][:S_] - sc0).max())
        report["sites"].setdefault(s, {}).update(site_rep)
        for a in NEW_ARMS:
            np.savez_compressed(cfg.out_dir / "models" / site_dirname(s) / f"open_{a}.npz", scores=scores[s][a], window_pos=sp.test)
        if cfg.device.startswith("cuda"):
            torch.cuda.empty_cache()
    report_path.write_text(json.dumps(report, indent=1))
    return report


def _save(cfg: E10Config, site: str, arm: str, sds: list[dict[str, torch.Tensor]]) -> None:
    for k, sd in enumerate(sds):
        p = arm_path(cfg, site, arm, k)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(sd, p)


def export_models(cfg: E10Config, seq_len: int, gps_dim: int) -> None:
    for s in cfg.sites:
        for a in NEW_ARMS:
            for k in range(cfg.n_seeds):
                fp, q = arm_path(cfg, s, a, k, ".onnx"), arm_path(cfg, s, a, k, ".int8.onnx")
                if fp.exists() and q.exists():
                    continue
                m = build_model(arm_zoo(a), NUM_BEAMS, seq_len, gps_dim, seed=k)
                m.load_state_dict(torch.load(arm_path(cfg, s, a, k), map_location="cpu", weights_only=True), strict=True)
                export_onnx(m.eval(), MODEL_MODALITIES[arm_zoo(a)], fp, seq_len, gps_dim)
                quantize_int8(fp, q)


# --------------------------------------------------------------------------- stage 2: replays


@dataclass
class SiteJob:
    site: str
    cond: str
    scenarios: list[ScenarioSpec]
    models: dict[str, str]  # "<arm>:s<seed>" -> INT8 path
    n_seeds: int


def strategies_for(job: SiteJob, spec: ScenarioSpec, scorers: dict[str, OnnxScorer]) -> list[Strategy]:
    out: list[Strategy] = [Hold(1, refresh_every=10)]
    for k in range(job.n_seeds):
        for a in ARMS:
            out += [Adaptive(scorers[f"{a}:s{k}"], PolicyConfig(k_min=K, k_max=K, min_conf=0.0), f"{a}:K{K}:s{k}") for K in KS]
        out.append(Hybrid(scorers[f"{FT}:s{k}"], Tracker(spec.geometry, 3, spec.alpha), 3, "union", f"hybu:K3:s{k}"))
        out.append(Hybrid(scorers[f"dagger_2:s{k}"], Tracker(spec.geometry, 3, spec.alpha), 3, "union", f"hybud:K3:s{k}"))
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


def e10_replay_path(cfg: E10Config, site: str, cond: str) -> Path:
    return cfg.out_dir / "replay" / f"{site_dirname(site)}__{cond}.json"


def run_replays(cfg: E10Config, u: Universe) -> None:
    todo = [(s, c) for s in cfg.sites for c in CONDITIONS if not e10_replay_path(cfg, s, c).exists()]
    if not todo:
        return
    specs = scenario_specs(cfg.e7, u)
    (cfg.out_dir / "replay").mkdir(parents=True, exist_ok=True)
    jobs = [SiteJob(s, c, specs[s], {f"{a}:s{k}": str(arm_path(cfg, s, a, k, ".int8.onnx")) for a in ARMS for k in range(cfg.n_seeds)},
                    cfg.n_seeds) for s, c in todo]
    with ProcessPoolExecutor(max_workers=min(cfg.workers, len(jobs))) as ex:
        for r in ex.map(replay_site, jobs):
            e10_replay_path(cfg, r["site"], r["cond"]).write_text(json.dumps(r))
            log.info("replay %s %s done in %.0fs", r["site"], r["cond"], r["seconds"])


# --------------------------------------------------------------------------- stage 3: analysis


def contrast_specs() -> list[tuple[str, int, str, str]]:
    m = [("M", 1, f"{a}:K1", f"{FT}:K1") for a in NEW_ARMS]
    d = [("D", 3, f"{a}:K3", f"{FT}:K3") for a in ("noise_2", "dagger_2")]
    return m + d


def run_contrasts(site: str, cond: str, f: Any, seed: int = SEED_BOOT) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, (fam, K, a, b) in enumerate(contrast_specs()):
        ps = S.paired_contrast(f.loss[a], f.loss[b], f.groups, np.random.default_rng(seed + i), N_BOOT)
        rows.append({"site": site, "cond": cond, "family": fam, "k": K, "a": a, "b": b, "mean_db_diff": ps.mean,
                     "ci_lo": ps.ci_lo, "ci_hi": ps.ci_hi, "p": float((ps.p * N_BOOT + 1) / (N_BOOT + 1)),
                     "n_passes": ps.n_passes, "_i": i})
    for fam in ("M", "D"):
        sel = [r for r in rows if r["family"] == fam]
        adj, rej = S.holm([r["p"] for r in sel], ALPHA)
        for r, pa, rj in zip(sel, adj, rej, strict=True):
            lo, hi = _boot_ci(f.loss[r["a"]] - f.loss[r["b"]], f.groups, np.random.default_rng(seed + 10_000 + r["_i"]), ALPHA / len(sel))
            r.update({"p_holm": float(pa), "reject_holm": bool(rj), "ci_adj_lo": lo, "ci_adj_hi": hi})
            r["verdict"] = verdict(r)
            r["not_worse"] = not_worse(r)
    for r in rows:
        r.pop("_i")
    return rows


def regression(cfg: E10Config, site: str, cond: str, rep: dict[str, Any]) -> dict[str, Any]:
    """ft_2:K3 = E7 (C0, C1); ft_2:K1 = E5 (C0); hybu:K3 = E8 (C0, C1); per drive, exactly."""
    refs: dict[str, Path] = {"e7": cfg.e7.out_dir / "replay" / f"{site_dirname(site)}__{cond}.json",
                             "e8": cfg.e7.e5.out_dir.parent / ("e8/smoke" if cfg.smoke else "e8") / "replay" / f"{site_dirname(site)}__{cond}.json"}
    names = {"e7": [f"{FT}:K3:s{k}" for k in range(cfg.n_seeds)], "e8": [f"hybu:K3:s{k}" for k in range(cfg.n_seeds)]}
    if cond == "C0" and not cfg.smoke:
        refs["e5"] = replay_path(cfg.e7.e5, site)
        names["e5"] = [f"{FT}:K1:s{k}" for k in range(cfg.n_seeds)]
    out: dict[str, bool] = {}
    for src, p in refs.items():
        if not p.exists():
            continue
        theirs = json.loads(p.read_text())["results"]
        for n in names[src]:
            a, b = rep["results"].get(n), theirs.get(n)
            out[f"{src}:{n}"] = bool(a is not None and b is not None and len(a) == len(b) and all(
                x["drive"] == y["drive"] and x["eval_frames"] == y["eval_frames"] and x["eval_loss"] == y["eval_loss"]
                for x, y in zip(a, b, strict=True)))
    return {"identical": out, "all_identical": bool(out) and all(out.values())}


def open_loop(cfg: E10Config, u: Universe, hz: Horizon, site: str, f: Any) -> dict[str, Any]:
    """K=1/3 loss on the E4 test windows (genie histories), on the frames the closed loop scores."""
    out: dict[str, Any] = {}
    for a in ARMS:
        p = e4_score_path(cfg.e7.e5.e4(), site, FT, H) if a == FT else cfg.out_dir / "models" / site_dirname(site) / f"open_{a}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        tgt = hz.ws.target_idx[z["window_pos"]]
        _, ia, ib = np.intersect1d(tgt, f.rows, return_indices=True)
        if len(ia) == 0:  # e.g. the smoke run replays A_2 drives, which hold no test window
            continue
        powers = hz.inp_cal.powers[z["window_pos"]][ia]
        sc = z["scores"][: cfg.n_seeds]
        for K in KS:
            op = np.mean([M.served_loss_db(powers, M.rank_from_scores(sc[s][ia]), K) for s in range(sc.shape[0])], axis=0)
            out.setdefault(a, {})[f"K{K}"] = {"open": float(np.nanmean(op)), "closed": float(f.loss[f"{a}:K{K}"][ib].mean()),
                                               "frames": int(len(ia))}
    return out


def recovery(rep: dict[str, Any], name: str) -> dict[str, float]:
    """Scored frames from a > 1 dB miss until the next frame within 1 dB (per drive, censored at the drive end)."""
    from .runner_e5 import _strategy_base

    lengths: list[int] = []
    censored = 0
    for n, rows in rep["results"].items():
        if _strategy_base(n)[0] != name:
            continue
        for r in rows:
            x = np.asarray(r["eval_loss"]) > 1.0
            i = 0
            while i < len(x):
                if x[i]:
                    j = i
                    while j < len(x) and x[j]:
                        j += 1
                    if j == len(x):
                        censored += 1
                    else:
                        lengths.append(j - i)
                    i = j
                else:
                    i += 1
    a = np.asarray(lengths, dtype=np.float64)
    return {"episodes": float(len(a) + censored), "censored": float(censored),
            "median": float(np.median(a)) if a.size else float("nan"), "mean": float(a.mean()) if a.size else float("nan")}


def summary(sites: dict[str, Any], n_sites: int) -> dict[str, Any]:
    def pick(s: str, cond: str, a: str, K: int) -> dict[str, Any] | None:
        for r in sites[s]["conds"].get(cond, {}).get("contrasts", []):
            if r["a"] == f"{a}:K{K}" and r["k"] == K:
                return dict(r)
        return None

    mech = []
    for s, v in sites.items():
        ol = v.get("open_loop", {})
        g = pick(s, "C0", "gps_2", 1)
        if g and FT in ol and "gps_2" in ol and ol[FT]["K1"]["open"] < ol["gps_2"]["K1"]["open"] and not g["verdict"].startswith("worse"):
            mech.append(s)
    out: dict[str, Any] = {"rr1_sites": mech, "rr1_exposure_bias_supported": len(mech) >= MIN_MECH and len(sites) == n_sites}
    for a in ("noise_2", "dagger_2"):
        k1 = [s for s in sites if (r := pick(s, "C1", a, 1)) and r["verdict"] == "better (practical)"]
        k3 = [s for s in sites if (r := pick(s, "C1", a, 3)) and r["not_worse"]]
        out[f"rr2_{a}"] = {"k1_practically_better": k1, "k3_not_worse": k3,
                           "mitigates": len(k1) >= MIN_PRACTICAL and len(k3) >= MIN_NOT_WORSE and len(sites) == n_sites}
    return out


def analyse(cfg: E10Config, u: Universe) -> dict[str, Any]:
    hz = build_horizon(u, H)
    results: dict[str, Any] = {"spec": "docs/v2/experiments/E10_exposure_bias.md", "smoke": cfg.smoke, "delta_db": DELTA_DB, "sites": {}}
    mp = cfg.out_dir / "models" / "models.json"
    if mp.exists():
        results["models"] = json.loads(mp.read_text())
    for s in cfg.sites:
        site: dict[str, Any] = {"conds": {}}
        for c in CONDITIONS:
            p = e10_replay_path(cfg, s, c)
            if not p.exists():
                continue
            rep = json.loads(p.read_text())
            f = site_frames(u, rep)
            site["conds"][c] = {"pooled": f.pooled, "contrasts": run_contrasts(s, c, f), "regression": regression(cfg, s, c, rep),
                                "recovery": {f"{a}:K{K}": recovery(rep, f"{a}:K{K}") for a in ARMS for K in KS}}
            if c == "C0":
                site["open_loop"] = open_loop(cfg, u, hz, s, f)
        if site["conds"]:
            results["sites"][s] = site
    results["summary"] = summary(results["sites"], len(cfg.sites))
    results["regression_all_identical"] = all(v["regression"]["all_identical"] for st in results["sites"].values() for v in st["conds"].values())
    return results


def to_markdown(r: dict[str, Any]) -> str:
    sm = r["summary"]
    out = ["# E10 results DRAFT (tables only, no interpretation)" + (" — SMOKE (not analysed)" if r["smoke"] else ""), "",
           "Generated by `scripts/v2_run_e10.py` from `docs/v2/experiments/E10_exposure_bias.md`. E7 test drives, lag 1, C0 "
           "exact and C1 (1 dB error + NR L1-RSRP). Learned arms average their seeds per frame. Negative = the new arm better.", "",
           "## Reading rules (pre-registered)", "",
           f"* **RR1 mechanism** (C0, K=1): sites where ft_2 is better open loop but not better closed loop than gps_2: "
           f"{', '.join(sm['rr1_sites']) or '-'} ({len(sm['rr1_sites'])}). **Exposure bias supported: "
           f"{'yes' if sm['rr1_exposure_bias_supported'] else 'no'}** (needs >= {MIN_MECH}).",
           *[f"* **RR2 {a}** (C1): K=1 practically better at {len(v['k1_practically_better'])} ({', '.join(v['k1_practically_better']) or '-'}); "
             f"K=3 not worse at {len(v['k3_not_worse'])}. **Mitigates: {'yes' if v['mitigates'] else 'no'}** (needs >= {MIN_PRACTICAL} and >= {MIN_NOT_WORSE})."
             for a, v in ((k.removeprefix("rr2_"), v) for k, v in sm.items() if k.startswith("rr2_"))],
           f"* Regression (ft_2 = E5/E7, hybu = E8, per drive): {r['regression_all_identical']}", "",
           "## Contrasts", "", "| site | cond | family | contrast | mean dB diff | CI adj | p Holm | verdict |", "|---|---|---|---|---|---|---|---|"]
    for s, v in r["sites"].items():
        for c in CONDITIONS:
            for x in v["conds"].get(c, {}).get("contrasts", []):
                out.append(f"| {s} | {c} | {x['family']} | {x['a']} - {x['b']} | {_fmt(x['mean_db_diff'], 4)} | [{_fmt(x['ci_adj_lo'], 4)}, "
                           f"{_fmt(x['ci_adj_hi'], 4)}] | {_fmt(x['p_holm'], 4)} | {x['verdict']} |")
    out += ["", "## Open vs closed loop (C0) and recovery", "", "| site | arm | K1 open | K1 closed | K3 open | K3 closed | K1 recovery median (C0/C1) |", "|---|---|---|---|---|---|---|"]
    for s, v in r["sites"].items():
        for a, o in v.get("open_loop", {}).items():
            rc = [v["conds"].get(c, {}).get("recovery", {}).get(f"{a}:K1", {}).get("median", float("nan")) for c in CONDITIONS]
            out.append(f"| {s} | {a} | {_fmt(o['K1']['open'], 3)} | {_fmt(o['K1']['closed'], 3)} | {_fmt(o['K3']['open'], 3)} | "
                       f"{_fmt(o['K3']['closed'], 3)} | {_fmt(rc[0], 1)} / {_fmt(rc[1], 1)} |")
    out += ["", "## Pooled loss per site (dB; overhead)", ""]
    for s, v in r["sites"].items():
        for c in CONDITIONS:
            e = v["conds"].get(c)
            if not e:
                continue
            out += [f"### {s} {c}", "", "| strategy | overhead | loss (dB) | outage |", "|---|---|---|---|"]
            for n, m in sorted(e["pooled"].items()):
                out.append(f"| {n} | {_fmt(m['overhead'])} | {_fmt(m['loss_db'])} | {_fmt(m['outage'])} |")
            out.append("")
    return "\n".join(out) + "\n"


def run_all(cfg: E10Config, md_path: Path | None = None, analyse_only: bool = False) -> dict[str, Any]:
    u = build_universe(cfg.e7.e5.e4().e2())
    if not analyse_only:
        rep = train_models(cfg, u)
        hz = build_horizon(u, H)
        export_models(cfg, int(hz.inp_cal.seq_len), int(hz.inp_cal.gps_dim))
        log.info("models ready: %s", list(rep.get("sites", {})))
        run_replays(cfg, u)
    res = analyse(cfg, u)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "e10_results.json").write_text(json.dumps(res, indent=1, default=float))
    if md_path is not None:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(to_markdown(res), encoding="utf-8")
    return res
