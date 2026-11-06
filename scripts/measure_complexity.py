"""Model complexity and inference latency per configuration (3GPP TR 38.843 reports model
complexity next to accuracy; docs/AUDIT_20261106.md, missing for "industrial grade").

For each config: trainable parameters, forward FLOPs for one prediction (torch's flop
counter, multiply-add = 2 FLOPs), and median latency of a batch-1 forward pass on the
chosen device (after warm-up). Input shapes match the S31 protocol: 8 history steps,
geo GPS features (18), camera log-probs (1 x 64), radar/LiDAR maps at their cached sizes.

    python scripts/measure_complexity.py --device cpu --out outputs/complexity_cpu.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from beammgmt.eval.protocol import CONFIGS, build_model

SHAPES = {  # per history step
    "gps": (18,),
    "image": (1, 64),
    "radar": (128, 64),
    "lidar": (64, 128),
}


def make_inputs(mods, seq_len, num_beams, batch, device):
    x = {}
    for m in mods:
        if m == "beam":
            x[m] = torch.randint(0, num_beams, (batch, seq_len), device=device)
        else:
            x[m] = torch.randn(batch, seq_len, *SHAPES[m], device=device)
    return x


def extras(kind, mods, recipe):
    e = {}
    if "gps" in mods:
        e["gps_dim"] = SHAPES["gps"][0]
    if "image" in mods:
        e.update(image_width_bins=SHAPES["image"][0], image_feature_dim=SHAPES["image"][1])
    if recipe == "v2":
        e["token_norm"] = True
        e.update({"norm_first": True} if kind == "transformer" else {"strip_dim": 64})
    return e


@torch.no_grad()
def measure(name, recipe, device, seq_len=8, num_beams=64, reps=200):
    kind, mods = CONFIGS[name]
    model = build_model(kind, mods, num_beams, seq_len, **extras(kind, mods, recipe)).to(device).eval()
    x = make_inputs(mods, seq_len, num_beams, 1, device)
    model.train()  # eval mode takes the fused TransformerEncoderLayer fast path, which the counter cannot see
    with FlopCounterMode(display=False) as fc:
        model(x)
    flops = fc.get_total_flops()
    for m in model.modules():  # the counter does not see the fused LSTM kernel: 4 gates x (in + h) x h MACs per step
        if isinstance(m, torch.nn.LSTM):
            sizes = [m.input_size] + [m.hidden_size] * (m.num_layers - 1)
            flops += seq_len * sum(8 * m.hidden_size * (i + m.hidden_size) for i in sizes)
    model.eval()
    for _ in range(20):
        model(x)
    times = []
    for _ in range(reps):
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    return {
        "config": name, "recipe": recipe, "device": device,
        "params": int(sum(p.numel() for p in model.parameters())),
        "flops": int(flops), "latency_ms_median": 1e3 * float(np.median(times)),
        "latency_ms_p95": 1e3 * float(np.percentile(times, 95)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["tf_beam", "lstm_beam", "tf_gps", "tf_image", "tf_all", "lstm_all",
                                                     "tf_radar", "tf_lidar"])
    ap.add_argument("--recipe", default="v2", choices=("v1", "v2"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1, help="CPU threads (1 = a single core, like an embedded target)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    rows = [measure(c, args.recipe, args.device) for c in args.configs]
    print(f"{'config':>12} {'params':>9} {'MFLOPs':>8} {'median ms':>10} {'p95 ms':>8}")
    for r in rows:
        print(f"{r['config']:>12} {r['params']:>9} {r['flops'] / 1e6:>8.2f} {r['latency_ms_median']:>10.3f} {r['latency_ms_p95']:>8.3f}")
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
