r"""Run pre-registered experiment E8 (docs/v2/experiments/E8_hybrid.md). CPU only; needs the E5 models.

    set PYTHONPATH=src;scripts
    python scripts/v2_run_e8.py                 # selection + replay (one process per site x condition) + analysis
    python scripts/v2_run_e8.py --analyse-only  # rebuild e8_results.json / the DRAFT from the replay files
    python scripts/v2_run_e8.py --smoke         # A_2 adaptation passes only (no test drives), writes to <out>/smoke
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
from beammgmt.v2.pipeline.runner_e7 import E7Config
from beammgmt.v2.pipeline.runner_e8 import E8Config, run_all

from v2_run_e2 import ROOT


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "v2" / "e8"))
    ap.add_argument("--e5", default=str(ROOT / "outputs" / "v2" / "e5"))
    ap.add_argument("--draft", default=str(ROOT / "docs" / "v2" / "experiments" / "E8_results_DRAFT.md"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    out, draft = Path(a.out), Path(a.draft)
    if a.smoke:
        out = out / "smoke"
        draft = out / "smoke_DRAFT.md"
    e5 = E5Config(out_dir=Path(a.e5), e4_dir=ROOT / "outputs" / "v2" / "e4", e2b_dir=ROOT / "outputs" / "v2" / "e2b")
    (out / "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(out / "logs" / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log"),
                                  logging.StreamHandler(sys.stdout)])
    e7_out = ROOT / "outputs" / "v2" / "e7"
    e7 = E7Config(out_dir=e7_out / "smoke" if a.smoke else e7_out, e5=e5, workers=a.workers, smoke=a.smoke)
    run_all(E8Config(out_dir=out, e7=e7), draft, a.analyse_only)
    logging.getLogger("e8").info("EXIT done; results in %s", out)


if __name__ == "__main__":
    main()
