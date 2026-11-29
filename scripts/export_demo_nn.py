"""Add the model's internals (attention, token sizes, beam probabilities) to the demo bundle for the "Inside the model" view.

    python scripts/export_demo_bundle.py          # the raw-data bundle
    python scripts/export_demo_predictions.py     # the closed-loop decisions (pred.json)
    python scripts/export_demo_nn.py              # then this (CPU, about a minute)

For every test drive of the bundle, the drive is replayed exactly as export_demo_predictions.py replays the union
hybrid (hybu_K3: INT8 seed-0 ft_2 scorer, the scenario's self-calibrating tracker, K = 3, lag 1 frame). The input
the scorer receives at each frame is recorded and run through the FP32 checkpoint of the same model one layer at a
time, recording the attention weights of every head. Checks, all of which must pass:

* the layer-by-layer forward equals ``model.forward`` (max abs logit difference <= 1e-4);
* the replay's swept and served beams equal the hybu_K3 decisions in pred.json frame by frame;
* the FP32 and INT8 top-1 beams are counted and written into nn.json (they agree on most frames, not all).

Writes demo/data/<scenario>/pass_<seq>/nn.json and marks the pass with "nn": "nn.json" in the manifest. Attention is
stored as uint8 (weight x 255, base64, layer-head-query-key order) to keep the files small; it is a display copy.
Like the rest of the bundle, the output is DeepSense-derived and is not committed (demo/data is git-ignored).
"""

import argparse
import base64
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import torch

from beammgmt.v2.deploy.hybrid import Hybrid
from beammgmt.v2.deploy.replay import ReplayConfig, drives_from_table, replay_drive
from beammgmt.v2.deploy.runtime import OnnxScorer
from beammgmt.v2.deploy.tracking import Geometry, Tracker
from beammgmt.v2.eval import metrics as M
from beammgmt.v2.models.zoo import build_model
from beammgmt.v2.pipeline.runner_e2 import build_horizon, build_universe
from beammgmt.v2.pipeline.runner_e4 import ZOO, make_split
from beammgmt.v2.pipeline.runner_e5 import FT, H, E5Config, model_path
from beammgmt.v2.pipeline.siteagnostic import with_positions

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_SITE = {"scenario9": ("S9", "tempe_mcallister_s8s9"), "scenario31": ("S31", "tempe_s31")}
NUM_BEAMS = 64


class Capture:
    """Wraps the INT8 scorer and records every (beam, gps) input it is called with."""

    def __init__(self, inner: Any) -> None:
        self.inner, self.calls = inner, []

    def __call__(self, b: np.ndarray, g: np.ndarray) -> np.ndarray:
        out = np.asarray(self.inner(b, g))
        self.calls.append((np.array(b, copy=True), np.array(g, copy=True), out))
        return out

    def batch(self, b: np.ndarray, g: np.ndarray) -> np.ndarray:
        return self.inner.batch(b, g)


class FrameTagger:
    """Strategy wrapper: remembers which frame each scorer call belongs to, and the decision of every frame."""

    def __init__(self, inner: Hybrid, cap: Capture) -> None:
        self.inner, self.cap, self.name = inner, cap, inner.name
        self.call_frame: list[int] = []
        self.rows: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.inner.reset(); self.cap.calls.clear(); self.call_frame.clear(); self.rows.clear()

    def decide(self, ctx: Any) -> Any:
        n0 = len(self.cap.calls)
        dec = self.inner.decide(ctx)
        self.call_frame += [ctx.j] * (len(self.cap.calls) - n0)
        trk = getattr(self.inner, "last_tracker", None)
        self.rows.append({"swept": [int(b) for b in dec.beams], "tracker": None if trk is None else int(trk),
                          "reason": dec.reason if dec.fallback else ""})
        return dec

    def feedback(self, ctx: Any, decision: Any, swept_power: np.ndarray) -> None:
        self.inner.feedback(ctx, decision, swept_power)


@torch.no_grad()
def internals(model: Any, b: np.ndarray, g: np.ndarray) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Layer-by-layer forward of the tf_beam_gps model: token norms per stage, attention (L, H, T, T), logits."""
    inp = {"beam": torch.as_tensor(b)[None], "gps": torch.as_tensor(g)[None]}
    beam_tok = model.pos_encoding(model.beam_embedding(inp["beam"])) + model.modality_embedding["beam"]
    gps_tok = model.pos_encoding(model.gps_encoder(inp["gps"])) + model.modality_embedding["gps"]
    x = torch.cat([model.cls_token, beam_tok, gps_tok], 1)
    norms, attn = [x[0].norm(dim=-1).numpy()], []
    for layer in model.encoder.layers:  # pre-LN (norm_first): x + SA(LN1 x), then x + FF(LN2 x); eval, no dropout
        h = layer.norm1(x)
        a, w = layer.self_attn(h, h, h, need_weights=True, average_attn_weights=False)
        x = x + a
        x = x + layer.linear2(layer.activation(layer.linear1(layer.norm2(x))))
        norms.append(x[0].norm(dim=-1).numpy())
        attn.append(w[0].numpy())
    logits = model.head(model.encoder.norm(x)[:, 0])[0]
    ref = model(inp)[0]
    diff = float((logits - ref).abs().max())
    if diff > 1e-4:
        raise AssertionError(f"layer-by-layer forward differs from model.forward by {diff}")
    return norms, np.stack(attn), logits.numpy()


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
        num = int(sc[1:])
        nf = float(M.noise_floor(tab.powers[tab.scenario == sc]))
        rcfg = ReplayConfig(noise_floor=nf, lag=1)
        cap = Capture(OnnxScorer(model_path(cfg, site, FT, 0, ".int8.onnx")))
        cal = u.features.calibrations[sc]
        geo = Geometry(float(cal.theta), float(cal.b), float(cal.a), float(cal.boresight_rad))
        alpha = float(json.loads((ROOT / "outputs" / "v2" / "e7" / "e7_results.json").read_text())["sites"][site]["alpha"][sc])
        strat = FrameTagger(Hybrid(cap, Tracker(geo, 3, alpha), 3, "union", "hybu_K3"), cap)
        model = None
        for entry in man["passes"]:
            entry.pop("nn", None)
            uid = num * 1_000_000 + int(entry["seq"])
            if uid not in test_uids or not entry.get("prediction"):
                continue
            pdir = Path(a.bundle) / scen / entry["dir"]
            pred = json.loads((pdir / entry["prediction"]).read_text())
            drive = drives_from_table(tab, np.array([uid]))[0]
            replay_drive(drive, strat, rcfg)  # type: ignore[arg-type]
            hyb = pred["strategies"]["hybu_K3"]["frames"]
            if len(hyb) != len(strat.rows):
                raise AssertionError(f"{scen} pass {entry['seq']}: {len(strat.rows)} frames vs {len(hyb)} in pred.json")
            for j, (mine, theirs) in enumerate(zip(strat.rows, hyb)):
                if mine["swept"][:16] != theirs["swept"] or mine["tracker"] != theirs.get("tracker"):
                    raise AssertionError(f"{scen} pass {entry['seq']} frame {j}: replay differs from pred.json")
            if model is None:
                gdim = int(strat.cap.calls[0][1].shape[-1])
                model = build_model(ZOO, NUM_BEAMS, int(strat.cap.calls[0][0].shape[-1]), gdim, seed=0)
                model.load_state_dict(torch.load(model_path(cfg, site, FT, 0), map_location="cpu"))
                model.eval()
            frames: list[dict[str, Any] | None] = [None] * len(drive)
            agree = 0
            for (b, g, int8_scores), j in zip(strat.cap.calls, strat.call_frame):
                norms, attn, logits = internals(model, b, g)
                pr = np.exp(logits - logits.max()); pr /= pr.sum()
                top_fp32, top_int8 = int(np.argmax(pr)), int(np.argmax(int8_scores))
                agree += int(top_fp32 == top_int8)
                q = np.clip(np.rint(attn * 255.0), 0, 255).astype(np.uint8)
                frames[j] = {
                    "beam_hist": [int(x) for x in b],
                    "gps": [[round(float(r[0]) * 50.0, 2), round(float(r[1]) * 50.0, 2), int(r[-1] > 0.5)] for r in g],
                    "tok_norm": [[round(float(v), 2) for v in n] for n in norms],
                    "attn_u8": base64.b64encode(q.tobytes()).decode("ascii"),
                    "probs": [round(float(v), 4) for v in pr],
                    "int8_top1": top_int8,
                }
            n_calls = len(strat.cap.calls)
            out = {"uid": uid, "site": site, "strategy": "hybu_K3",
                   "model": f"ft_2 seed 0 ({ZOO}, FP32 checkpoint of the served INT8 model)",
                   "shape": {"layers": int(attn.shape[0]), "heads": int(attn.shape[1]), "tokens": int(attn.shape[2]),
                             "seq_len": int(len(b)), "params": int(sum(p.numel() for p in model.parameters()))},
                   "pos": [[round(float(x), 2), round(float(y), 2)] for x, y in np.nan_to_num(drive.pos)],
                   "frames": frames, "n_calls": n_calls, "fp32_int8_top1_agree": agree,
                   "note": "frames without a model call are full-sweep fallbacks (no history yet, or invalid input)"}
            (pdir / "nn.json").write_text(json.dumps(out, separators=(",", ":")))
            entry["nn"] = "nn.json"
            kb = (pdir / "nn.json").stat().st_size // 1024
            print(f"{scen} pass {entry['seq']}: {n_calls} model calls of {len(drive)} frames, replay == pred.json, "
                  f"FP32/INT8 top-1 agree {agree}/{n_calls}, {kb} KB")
        mpath.write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
