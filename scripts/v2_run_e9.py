r"""Run pre-registered experiment E9 (docs/v2/experiments/E9_system_replay.md). CPU only; needs the E5 models and the
E7/E8 replays.

    set PYTHONPATH=src;scripts
    python scripts/v2_run_e9.py                 # GPS grid + C1u replays (process pool) + analysis
    python scripts/v2_run_e9.py --analyse-only  # rebuild e9_results.json / the DRAFT from the replay files
    python scripts/v2_run_e9.py --smoke         # A_2 passes, cells (0,0) and (2,1), writes to <out>/smoke
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from beammgmt.v2.pipeline.runner_e5 import E5Config
from beammgmt.v2.pipeline.runner_e7 import E7Config
from beammgmt.v2.pipeline.runner_e9 import E9Config, run_all

from v2_run_e2 import ROOT


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "v2" / "e9"))
    ap.add_argument("--draft", default=str(ROOT / "docs" / "v2" / "experiments" / "E9_results_DRAFT.md"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    out, draft = Path(a.out), Path(a.draft)
    if a.smoke:
        out = out / "smoke"
        draft = out / "smoke_DRAFT.md"
    (out / "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(out / "logs" / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log"),
                                  logging.StreamHandler(sys.stdout)])
    e5 = E5Config(out_dir=ROOT / "outputs" / "v2" / "e5", e4_dir=ROOT / "outputs" / "v2" / "e4",
                  e2b_dir=ROOT / "outputs" / "v2" / "e2b")
    e7_out, e8_out = ROOT / "outputs" / "v2" / "e7", ROOT / "outputs" / "v2" / "e8"
    e7 = E7Config(out_dir=e7_out / "smoke" if a.smoke else e7_out, e5=e5, workers=a.workers, smoke=a.smoke)
    cfg = E9Config(out_dir=out, e7=e7, e8_dir=e8_out / "smoke" if a.smoke else e8_out, workers=a.workers, smoke=a.smoke)
    res = run_all(cfg, draft, a.analyse_only)
    res["code_commit"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                                        text=True).stdout.strip()
    (out / "e9_results.json").write_text(json.dumps(res, indent=1, default=float))
    sm = res["grid"]["summary"]
    logging.getLogger("e9").info("EXIT done; RR1 %s; RR3 %s; regression %s", sm.get("rr1_network_side"),
                                 sm.get("rr3_robust"), sm.get("regression_all_identical"))


if __name__ == "__main__":
    main()
