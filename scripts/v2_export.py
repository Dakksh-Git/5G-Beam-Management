"""Engineering artefact: train a SMALL-BUDGET model on CPU, export to ONNX FP32 + dynamic INT8, measure.

NOT a result: the models are trained for a few epochs on one fold of S34 (Delta = 0.1 s) with no tuning, only to
have real weights and real windows for parity, latency and size measurements.

    python scripts/v2_export.py --out outputs/v2/deploy --epochs 8

Writes <out>/<model>.onnx, <model>.int8.onnx, <model>.pt and <out>/export_report.json.
"""

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # CPU only (the GPU belongs to E1)
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import torch
from torch import nn

from beammgmt.v2.deploy import export as ex
from beammgmt.v2.deploy.runtime import OnnxScorer, TorchScorer
from beammgmt.v2.models.zoo import MODEL_MODALITIES, build_model
from beammgmt.v2.pipeline.features import build_inputs, make_windows
from beammgmt.v2.pipeline.folds import make_folds
from beammgmt.v2.pipeline.sites import SEQ_LEN, load_site_table

log = logging.getLogger("v2_export")
SITE, HORIZON, MODELS = "S34", 0.1, ("tf_gps", "tf_beam_gps")


def train_cpu(model: nn.Module, mods: tuple[str, ...], beam: Any, gps: Any, y: Any, epochs: int, seed: int) -> list[float]:
    """Plain cosine-schedule AdamW cross-entropy loop (batch 128), the v2 recipe's optimiser settings."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    n = len(y)
    steps = epochs * ((n + 127) // 128)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    bt, gt, yt = torch.from_numpy(beam), torch.from_numpy(gps), torch.from_numpy(y)
    losses = []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, 128):
            idx = perm[i : i + 128]
            inp = {"beam": bt[idx]}
            if "gps" in mods:
                inp["gps"] = gt[idx]
            loss = nn.functional.cross_entropy(model(inp), yt[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss) * len(idx)
        losses.append(tot / n)
    model.eval()
    return losses


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/v2/deploy")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--iters", type=int, default=300)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.set_num_threads(4)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    table = load_site_table(SITE)
    ws = make_windows(table, HORIZON)
    inp = build_inputs(ws)
    fd = make_folds(ws)[0]
    beam = inp.beam_hist
    gps = inp.gps_side[inp.steps].astype(np.float32)
    y = inp.target
    log.info("%s dt=%.1fs: %d windows, fold0 train %d / test %d, gps_dim %d", SITE, HORIZON, len(ws), len(fd.train),
             len(fd.test), inp.gps_dim)

    report: dict[str, Any] = {
        "note": "engineering measurements on an untuned, small-budget model; not an accuracy result",
        "site": SITE, "horizon_s": HORIZON, "epochs": a.epochs, "fold": 0, "n_train": len(fd.train),
        "n_test": len(fd.test), "seq_len": SEQ_LEN, "gps_dim": inp.gps_dim, "opset": ex.OPSET, "models": {},
    }
    te = fd.test
    for name in MODELS:
        mods = MODEL_MODALITIES[name]
        model = build_model(name, 64, SEQ_LEN, inp.gps_dim, seed=0)
        losses = train_cpu(model, mods, beam[fd.train], gps[fd.train], y[fd.train], a.epochs, seed=0)
        torch.save(model.state_dict(), out / f"{name}.pt")
        fp32, int8 = out / f"{name}.onnx", out / f"{name}.int8.onnx"
        ex.export_onnx(model, mods, fp32, SEQ_LEN, inp.gps_dim)
        ex.quantize_int8(fp32, int8)

        ref = TorchScorer(model, mods).batch(beam[te], gps[te])
        f32 = OnnxScorer(fp32).batch(beam[te], gps[te])
        q8 = OnnxScorer(int8).batch(beam[te], gps[te])
        rank_hit = lambda lg, k: float(np.mean([y[te][i] in set(np.argsort(-lg[i])[:k]) for i in range(len(te))]))  # noqa: E731
        lat: dict[str, Any] = {}
        for tag, path in (("fp32", fp32), ("int8", int8)):
            for threads in (1, 4):
                for b in (1, 64):
                    lt = ex.measure_latency(path, beam[te], gps[te], b, threads, n_iter=a.iters)
                    lat[f"{tag}_b{b}_t{threads}"] = ex.latency_dict(lt)
        report["models"][name] = {
            "params": ex.param_count(model), "flops_per_inference_b1": ex.flops_per_inference(model, mods, SEQ_LEN, inp.gps_dim),
            "size_bytes": {"fp32": fp32.stat().st_size, "int8": int8.stat().st_size},
            "train_loss_first_last": [losses[0], losses[-1]],
            "onnx_vs_torch_fp32": ex.compare_logits(ref, f32),
            "int8_vs_fp32": ex.compare_logits(f32, q8),
            "heldout_target_hit": {f"{tag}_top{k}": rank_hit(lg, k) for tag, lg in (("fp32", f32), ("int8", q8)) for k in (1, 3, 8)},
            "latency": lat,
        }
        log.info("%s: parity max|d|=%.2e, int8 top1 agree %.3f, size %d -> %d", name,
                 report["models"][name]["onnx_vs_torch_fp32"]["max_abs_diff"],
                 report["models"][name]["int8_vs_fp32"]["top1_agree"], fp32.stat().st_size, int8.stat().st_size)
    (out / "export_report.json").write_text(json.dumps(report, indent=2))
    log.info("wrote %s", out / "export_report.json")


if __name__ == "__main__":
    main()
