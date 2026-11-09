r"""Run pre-registered experiment E10 (docs/v2/experiments/E10_exposure_bias.md). GPU for the models (one job), CPU
for the replays; needs the E5 models and the E7/E8 replays.

    set PYTHONPATH=src;scripts
    python scripts/v2_run_e10.py                 # models + export + replays + analysis
    python scripts/v2_run_e10.py --analyse-only  # rebuild e10_results.json / the DRAFT
    python scripts/v2_run_e10.py --smoke         # 2 sites, 1 seed, 20 steps, A_2 drives; writes to <out>/smoke
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

from beammgmt.v2.pipeline.runner_e5 import E5Config
from beammgmt.v2.pipeline.runner_e7 import E7Config
from beammgmt.v2.pipeline.runner_e10 import E10Config, run_all

from v2_run_e2 import ROOT


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "v2" / "e10"))
    ap.add_argument("--draft", default=str(ROOT / "docs" / "v2" / "experiments" / "E10_results_DRAFT.md"))
    ap.add_argument("--device", default="cuda")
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
                  e2b_dir=ROOT / "outputs" / "v2" / "e2b", device=a.device)
    e7_out = ROOT / "outputs" / "v2" / "e7"
    e7 = E7Config(out_dir=e7_out / "smoke" if a.smoke else e7_out, e5=e5, workers=a.workers, smoke=a.smoke)
    cfg = E10Config(out_dir=out, e7=e7, device=a.device, workers=a.workers, smoke=a.smoke)
    res = run_all(cfg, draft, a.analyse_only)
    res["code_commit"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                                        text=True).stdout.strip()
    (out / "e10_results.json").write_text(json.dumps(res, indent=1, default=float))
    sm = res["summary"]
    logging.getLogger("e10").info("EXIT done; RR1 %s; regression %s", sm["rr1_exposure_bias_supported"],
                                  res["regression_all_identical"])


if __name__ == "__main__":
    main()
