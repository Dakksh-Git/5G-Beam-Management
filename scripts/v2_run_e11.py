r"""Run pre-registered experiment E11 (docs/v2/experiments/E11_conformal_shortlist.md). CPU only; needs the E5 models and the
E7 replays.

    set PYTHONPATH=src;scripts
    python scripts/v2_run_e11.py                 # calibration + replays + analysis
    python scripts/v2_run_e11.py --analyse-only  # rebuild e11_results.json / the DRAFT
    python scripts/v2_run_e11.py --smoke         # 2 sites, R=10, A_2 drives as test; writes to <out>/smoke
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
from beammgmt.v2.pipeline.runner_e11 import E11Config, run_all

from v2_run_e2 import ROOT


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "v2" / "e11"))
    ap.add_argument("--draft", default=str(ROOT / "docs" / "v2" / "experiments" / "E11_results_DRAFT.md"))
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
    e7_out = ROOT / "outputs" / "v2" / "e7"
    e7 = E7Config(out_dir=e7_out / "smoke" if a.smoke else e7_out, e5=e5, workers=a.workers, smoke=a.smoke)
    cfg = E11Config(out_dir=out, e7=e7, workers=a.workers, smoke=a.smoke)
    res = run_all(cfg, draft, a.analyse_only)
    res["code_commit"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                                        text=True).stdout.strip()
    (out / "e11_results.json").write_text(json.dumps(res, indent=1, default=float))
    sm = res["summary"]
    logging.getLogger("e11").info("EXIT done; RR1 %s; RR2 %s; regression %s", sm["rr1_valid"], sm["rr2_efficient"],
                                  sm["regression_all_identical"])


if __name__ == "__main__":
    main()
