"""Benchmark: v1 Trainer (1 replica) vs the batched engine (M = 1, 5, 15 replicas) on S34 tf_gps (recipe v2).

Replicas are folds x seeds of the same architecture: M=5 -> 5 folds x seed 0, M=15 -> 5 folds x 3 seeds.
One GPU process; board power is sampled with nvidia-smi during each timed section.

    python scripts/v2_bench_batched.py --epochs 5 --out outputs/v2_bench_batched.json
"""

import argparse
import json
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset, WindowBatches
from beammgmt.data.splitting import kfold_indices
from beammgmt.eval.protocol import build_model, model_extras
from beammgmt.train.trainer import Trainer
from beammgmt.utils.seed import set_seed
from beammgmt.v2.train.batched import BatchedTrainer, WindowTable

NVSMI = r"C:\Windows\System32\DriverStore\FileRepository\nvlti.inf_amd64_fb30b03d287a3534\nvidia-smi.exe"


class PowerMeter:
    def __init__(self):
        self.samples, self._stop = [], threading.Event()

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run([NVSMI, "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
                self.samples.append(float(out))
            except Exception:
                pass
            self._stop.wait(0.3)

    def __enter__(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()

    @property
    def mean_w(self):
        return float(np.mean(self.samples)) if self.samples else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario-dir", default=r"C:\5G-Beam-Management\data\raw\deepsense6g\scenario34")
    ap.add_argument("--csv-name", default="scenario34.csv")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--sizes", type=int, nargs="+", default=[1, 5, 15])
    ap.add_argument("--out", default="outputs/v2_bench_batched.json")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)

    cache = tempfile.mkdtemp()
    ds = DeepSense6GBeamDataset(args.scenario_dir, args.csv_name, seq_len=8, horizon=1, modalities=("beam", "gps"),
                                gps_mode="geo", cache_dir=cache)
    folds = kfold_indices(ds, 5, seed=0)
    extra = model_extras("transformer", ("gps",), ds, "v2")

    def make(seed):
        set_seed(seed)
        return build_model("transformer", ("gps",), ds.num_beams, 8, **extra)

    results = []
    print(f"device={device} windows={len(ds)} params={sum(p.numel() for p in make(0).parameters())}")

    # (a) v1 Trainer, one replica (fold 0, seed 0)
    tr_idx, va_idx = folds[0]
    tl = WindowBatches(ds, tr_idx, args.batch_size, shuffle=True, device=device, seed=0)
    vl = WindowBatches(ds, va_idx, args.batch_size, shuffle=False, device=device)
    t = Trainer(make(0), tl, vl, device=device, log_dir=tempfile.mkdtemp(), checkpoint_dir=tempfile.mkdtemp(),
                verbose=False, grad_clip=1.0)
    t.fit(1)  # warm-up (cuda context, kernels)
    sync()
    with PowerMeter() as pm:
        t0 = time.perf_counter()
        t.fit(args.epochs)
        sync()
        dt = time.perf_counter() - t0
    results.append({"engine": "v1 Trainer", "M": 1, "s_per_epoch": dt / args.epochs, "watts": pm.mean_w})
    print(results[-1])

    # (b) batched engine
    table = WindowTable.from_dataset(ds, device)
    for M in args.sizes:
        assign = [(i % 5, i // 5) for i in range(M)]  # (fold, seed)
        models = [make(seed) for _, seed in assign]
        train_sets = [folds[f][0] for f, _ in assign]
        val_sets = [folds[f][1] for f, _ in assign]
        eng = BatchedTrainer(models, grad_clip=1.0, device=device)
        kw = dict(batch_size=args.batch_size, seeds=[s for _, s in assign], select_sets=val_sets)
        eng.fit(table, train_sets, epochs=1, **kw)  # warm-up
        sync()
        with PowerMeter() as pm:
            t0 = time.perf_counter()
            eng.fit(table, train_sets, epochs=args.epochs, **kw)
            sync()
            dt = time.perf_counter() - t0
        results.append({"engine": "batched", "M": M, "s_per_epoch": dt / args.epochs, "watts": pm.mean_w})
        print(results[-1])

    base = results[0]["s_per_epoch"]
    print("\n| engine | M | s/epoch | s/epoch/replica | speedup per replica vs v1 | watts |\n|---|---|---|---|---|---|")
    for r in results:
        r["s_per_replica_epoch"] = r["s_per_epoch"] / r["M"]
        r["speedup_vs_v1"] = base / r["s_per_replica_epoch"]
        print(f"| {r['engine']} | {r['M']} | {r['s_per_epoch']:.3f} | {r['s_per_replica_epoch']:.3f} | "
              f"{r['speedup_vs_v1']:.1f}x | {r['watts']:.0f} |")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
