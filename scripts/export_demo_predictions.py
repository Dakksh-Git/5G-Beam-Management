"""Add the E5 closed-loop predictions to an exported demo bundle (see docs/DEMO_DASHBOARD_PLAN.md, stage 2).

    python scripts/export_demo_bundle.py              # the raw-data bundle first
    python scripts/export_demo_predictions.py         # then this (CPU, about a minute)

For every pass of the bundle that is an E4/E5 TEST drive of its site (Scenario 9 -> tempe_mcallister_s8s9,
Scenario 31 -> tempe_s31), the drive is replayed frame by frame exactly as in E5 (served-beam history, INT8 models
of seed 0, lag 1 frame) with these strategies:

    hold_local_n1   hold + local sweep, K = 3 (the charter's baseline)
    loso_K3         the model trained on the other 7 sites, top 3
    ft_2_K3         the same model fine-tuned on 2 passes of the site (the recommended recipe), top 3
    ft_2_adaptive   the recipe with the adaptive policy A (mass 0.9, k_max 16, min_conf 0.15)
    hybu_K3         the union hybrid (E8): the scenario's self-calibrating tracker + ft_2, K = 3; the default policy
                    confirmed by E8b and served by the per-UE API of the service

and demo/data/<scenario>/pass_<seq>/pred.json is written: per frame the swept beams, the served beam, its dB loss
against the best beam, the model's top 3 with softmax probabilities, the confidence and any fallback reason. Passes
used for calibration / adaptation are marked in the manifest instead (they are not test drives). Nothing here is
a training-set prediction.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np

from beammgmt.v2.deploy.hybrid import Hybrid
from beammgmt.v2.deploy.policy import Decision, PolicyConfig, softmax
from beammgmt.v2.deploy.replay import Adaptive, Context, Hold, ReplayConfig, drives_from_table, replay_drive
from beammgmt.v2.deploy.runtime import OnnxScorer
from beammgmt.v2.deploy.tracking import Geometry, Tracker
from beammgmt.v2.eval import metrics as M
from beammgmt.v2.pipeline.runner_e2 import build_horizon, build_universe
from beammgmt.v2.pipeline.runner_e5 import FT, OP_A, E5Config, H, model_path
from beammgmt.v2.pipeline.runner_e4 import make_split
from beammgmt.v2.pipeline.siteagnostic import with_positions

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_SITE = {"scenario9": ("S9", "tempe_mcallister_s8s9"), "scenario31": ("S31", "tempe_s31")}
LABELS = {
    "hold_local_n1": "Hold + local sweep (K=3), baseline",
    "hold_local_n2": "Hold + local sweep (K=5), baseline",
    "loso_K3": "Model from 7 other sites, top 3",
    "hybu_K3": "Union hybrid: tracker + fine-tuned model, K=3 (recommended)",
    "ft_2_K3": "Fine-tuned on 2 passes, top 3",
    "ft_2_adaptive": "Fine-tuned, adaptive K with fallback",
    "ft_2_K1": "Fine-tuned, top 1 only (fails in closed loop)",
}
SEEDS = (0, 1, 2)


class Recorder:
    """Wraps a strategy (and its scorer) and records every decision of a drive."""

    def __init__(self, inner: Any, scorer: Any = None) -> None:
        self.inner, self.name = inner, inner.name
        self.rows: list[dict[str, Any]] = []
        self.last_scores: np.ndarray | None = None
        if scorer is not None:
            def spy(b: np.ndarray, g: np.ndarray) -> np.ndarray:
                self.last_scores = np.asarray(scorer(b, g))
                return self.last_scores
            inner.scorer = spy

    def reset(self) -> None:
        self.rows = []
        self.inner.reset()

    def decide(self, ctx: Context) -> Decision:
        self.last_scores = None
        dec: Decision = self.inner.decide(ctx)
        row: dict[str, Any] = {"swept": [int(b) for b in dec.beams], "n_swept": int(dec.beams.size),
                               "reason": dec.reason if dec.fallback else ""}
        trk = getattr(self.inner, "last_tracker", None)
        if trk is not None:  # union hybrid: the beam the GPS tracker contributed (the model fills the rest)
            row["tracker"] = int(trk)
        if self.last_scores is not None:
            p = softmax(np.asarray(self.last_scores, np.float64))
            top = np.argsort(-p)[:3]
            row["top"] = [[int(b), round(float(p[b]), 3)] for b in top]
        self.rows.append(row)
        return dec

    def feedback(self, ctx: Context, decision: Decision, swept_power: np.ndarray) -> None:
        self.inner.feedback(ctx, decision, swept_power)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", default=str(ROOT / "demo" / "data"))
    ap.add_argument("--e5", default=str(ROOT / "outputs" / "v2" / "e5"))
    a = ap.parse_args()
    cfg = E5Config(out_dir=Path(a.e5), e4_dir=ROOT / "outputs" / "v2" / "e4", e2b_dir=ROOT / "outputs" / "v2" / "e2b")
    u = build_universe(cfg.e4().e2())
    hz = build_horizon(u, H)
    tab = with_positions(u.pooled, u.features.pos_calibrated)
    for scen, (sc, site) in BUNDLE_SITE.items():
        mpath = Path(a.bundle) / scen / "manifest.json"
        if not mpath.exists():
            print(f"{scen}: not in the bundle, skipped")
            continue
        man = json.loads(mpath.read_text())
        sp = make_split(u, hz, site, cfg.e4().n_grid)
        test_uids = set(np.unique(hz.ws.pass_ids[sp.test]).tolist())
        adapt2 = set(sp.adapt_passes[2].tolist())
        num = int(sc[1:])
        m = tab.scenario == sc
        nf = float(M.noise_floor(tab.powers[m]))
        rcfg = ReplayConfig(noise_floor=nf, lag=1)
        sc_ft = OnnxScorer(model_path(cfg, site, FT, 0, ".int8.onnx"))
        sc_lo = OnnxScorer(model_path(cfg, site, "loso", 0, ".int8.onnx"))
        seed_scorers = {(arm, sd): OnnxScorer(model_path(cfg, site, arm, sd, ".int8.onnx"))
                        for arm in (FT, "loso") for sd in SEEDS}
        e2b = json.loads((ROOT / "outputs" / "v2" / "e2b" / "e2_results.json").read_text())
        hz01 = [h for h in e2b["sites"][site]["horizons"].values() if float(h["horizon"]) == H][0]
        hier = [r for r in hz01["models"]["hier_8x8"] if r.get("k") == 1][0]["mean_db_loss"]
        cal = u.features.calibrations[sc]
        geo = Geometry(float(cal.theta), float(cal.b), float(cal.a), float(cal.boresight_rad))
        alpha = float(json.loads((ROOT / "outputs" / "v2" / "e7" / "e7_results.json").read_text())["sites"][site]["alpha"][sc])

        def hybu(scorer: Any) -> Hybrid:
            return Hybrid(scorer, Tracker(geo, 3, alpha), 3, "union", "hybu_K3")
        for entry in man["passes"]:
            uid = num * 1_000_000 + int(entry["seq"])
            if uid not in test_uids:
                entry["prediction"] = None
                entry["prediction_note"] = ("used to calibrate and fine-tune the model (not a test drive)" if uid in adapt2
                                            else "not a test drive of E4/E5")
                continue
            rows = np.flatnonzero(tab.pass_uid == uid)
            drive = drives_from_table(tab, np.array([uid]))[0]
            strategies = {
                "hybu_K3": Recorder(hybu(sc_ft), sc_ft),
                "hold_local_n1": Recorder(Hold(1)),
                "hold_local_n2": Recorder(Hold(2)),
                "loso_K3": Recorder(Adaptive(sc_lo, PolicyConfig(k_min=3, k_max=3, min_conf=0.0), "loso_K3"), sc_lo),
                "ft_2_K3": Recorder(Adaptive(sc_ft, PolicyConfig(k_min=3, k_max=3, min_conf=0.0), "ft_2_K3"), sc_ft),
                "ft_2_adaptive": Recorder(Adaptive(sc_ft, PolicyConfig(**OP_A), "ft_2_adaptive"), sc_ft),  # type: ignore[arg-type]
                "ft_2_K1": Recorder(Adaptive(sc_ft, PolicyConfig(k_min=1, k_max=1, min_conf=0.0), "ft_2_K1"), sc_ft),
            }
            # the same model strategies with each of the 3 seeds (summaries only): the page shows seed 0 per frame
            seed_policies = {"loso_K3": ("loso", PolicyConfig(k_min=3, k_max=3, min_conf=0.0)),
                             "ft_2_K3": (FT, PolicyConfig(k_min=3, k_max=3, min_conf=0.0)),
                             "ft_2_adaptive": (FT, PolicyConfig(**OP_A)),  # type: ignore[arg-type]
                             "ft_2_K1": (FT, PolicyConfig(k_min=1, k_max=1, min_conf=0.0))}
            # beam -> compass bearing from the BS, by inverting the scenario's first-pass calibration (E2b):
            # beam = a sin(bearing - theta) + b  =>  bearing = theta + asin((beam - b) / a), clipped to the codebook span
            c = u.features.calibrations[sc]
            fj = json.loads((Path(a.bundle) / scen / entry["dir"] / "frames.json").read_text())["frames"]
            beam_brg = np.degrees(c.theta + np.arcsin(np.clip((np.array([f["beam"] for f in fj]) - c.b) / c.a, -1, 1)))
            ue_brg = np.degrees(np.arctan2([f["east"] for f in fj], [f["north"] for f in fj]))
            err = np.abs((beam_brg - ue_brg + 180.0) % 360.0 - 180.0)
            p = M.sanitize_powers(drive.powers)
            best = np.nanmax(np.where(np.isnan(p), -np.inf, p), axis=1)
            out: dict[str, Any] = {"uid": uid, "site": site, "csv_index": [int(x) for x in tab.row[rows]],
                                   "best": [int(np.nanargmax(np.where(np.isnan(r), -np.inf, r))) for r in p],
                                   "link": [bool(x) for x in drive.link], "strategies": {},
                                   "snr_db": [round(float(10 * np.log10(max(b_, 1e-30) / nf)), 2) for b_ in best],
                                   "seeds": "per-frame decisions are INT8 seed 0; summary_seeds gives seeds 0, 1, 2",
                                   "reference": {"hier_8x8_loss_db": float(hier), "hier_8x8_overhead": 16 / 64,
                                                 "note": "E2b, 0.1 s, open loop; wide beams emulated as the mean of 8 "
                                                         "narrow beams (optimistic); memoryless, so valid closed loop"},
                                   "beam_to_bearing": {"theta_deg": float(np.degrees(c.theta)), "b": float(c.b), "a": float(c.a),
                                                       "check_median_abs_deg_true_beam_vs_user": float(np.median(err))}}
            for key, rec in strategies.items():
                res = replay_drive(drive, rec, rcfg)  # type: ignore[arg-type]
                served = []
                for j, row in enumerate(rec.rows):
                    sw = row["swept"]
                    srv = sw[int(np.argmax(p[j, sw]))] if np.isfinite(p[j, sw]).any() else sw[0]
                    served.append(srv)
                    row["served"] = int(srv)
                    row["loss_db"] = round(float(10 * np.log10(best[j] / p[j, srv])), 3) if np.isfinite(p[j, srv]) and p[j, srv] > 0 else None
                    row["swept"] = sw[:16]  # a full sweep is stored as its first 16 beams; n_swept keeps the count
                out["strategies"][key] = {"label": LABELS[key], "frames": rec.rows, "summary": res.as_dict()}
                if key == "hybu_K3":
                    out["strategies"][key]["summary_seeds"] = [
                        replay_drive(drive, hybu(seed_scorers[(FT, sd)]), rcfg).as_dict() for sd in SEEDS]
                if key in seed_policies:
                    arm, pol = seed_policies[key]
                    out["strategies"][key]["summary_seeds"] = [
                        replay_drive(drive, Adaptive(seed_scorers[(arm, sd)], pol, key), rcfg).as_dict() for sd in SEEDS]
            (Path(a.bundle) / scen / entry["dir"] / "pred.json").write_text(json.dumps(out))
            entry["prediction"] = "pred.json"
            entry["n_scored"] = int(sum(out["link"]))  # frames with a usable link: the drive menu shows it
            s = out["strategies"]
            print(f"{scen} pass {entry['seq']}: beam->bearing check {np.median(err):.1f} deg; " + ", ".join(f"{k} {v['summary']['mean_loss_db']:.3f} dB" for k, v in s.items()))
        mpath.write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
