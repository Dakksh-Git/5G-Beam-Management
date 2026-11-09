r"""Run pre-registered experiments E6 (docs/v2/experiments/E6_drift_monitor.md) and E6b (E6b_monitor_fault.md).
CPU only; needs the E5 models.

    set PYTHONPATH=src;scripts
    python scripts/v2_run_e6.py                 # E6: replay (one process per site) + analysis
    python scripts/v2_run_e6.py --analyse-only  # rebuild e6_results.json / the DRAFT from the replay files
    python scripts/v2_run_e6.py --smoke         # 2 drives per scenario, writes to <out>/smoke
    python scripts/v2_run_e6.py --fault-deg 30  # E6b: rotated-array fault; outputs/v2/e6b, E6b_results_DRAFT.md
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from beammgmt.v2.pipeline.runner_e5 import E5Config
from beammgmt.v2.pipeline.runner_e6 import run_all, run_e6b

from v2_run_e2 import ROOT


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "v2" / "e6"))
    ap.add_argument("--e5", default=str(ROOT / "outputs" / "v2" / "e5"))
    ap.add_argument("--draft", default=str(ROOT / "docs" / "v2" / "experiments" / "E6_results_DRAFT.md"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--fault-deg", type=float, default=None, help="E6b: rotate every test-drive position by this angle")
    a = ap.parse_args()
    e6_out = Path(a.out)
    out, draft = Path(a.out), Path(a.draft)
    if a.fault_deg is not None:
        out = ROOT / "outputs" / "v2" / "e6b"
        draft = ROOT / "docs" / "v2" / "experiments" / "E6b_results_DRAFT.md"
    kw = {"out_dir": Path(a.e5), "e4_dir": ROOT / "outputs" / "v2" / "e4", "e2b_dir": ROOT / "outputs" / "v2" / "e2b"}
    cfg = E5Config(**kw)
    if a.smoke:
        cfg, out = E5Config(max_drives=2, **kw), out / "smoke"
        draft = out / "smoke_DRAFT.md"
    (out / "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(out / "logs" / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log"),
                                  logging.StreamHandler(sys.stdout)])
    if a.fault_deg is not None:
        run_e6b(cfg, out, draft, a.fault_deg, e6_out, a.workers, a.analyse_only)
    else:
        run_all(cfg, out, draft, a.workers, a.analyse_only)
    logging.getLogger("e6").info("done; results in %s", out)


if __name__ == "__main__":
    main()
