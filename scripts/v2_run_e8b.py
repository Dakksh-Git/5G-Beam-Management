r"""Run pre-registered experiment E8b (docs/v2/experiments/E8b_union_confirm.md): the E8 arms on the unused passes 3-4
of each scenario, analysed pooled over sites. CPU only.

    set PYTHONPATH=src;scripts
    python scripts/v2_run_e8b.py
"""

import json
import logging
import os
import subprocess
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from beammgmt.v2.pipeline.runner_e2 import build_universe
from beammgmt.v2.pipeline.runner_e5 import E5Config
from beammgmt.v2.pipeline.runner_e7 import E7Config
from beammgmt.v2.pipeline.runner_e8 import E8Config, analyse_pooled, run_replays

from v2_run_e2 import ROOT


def main() -> None:
    out = ROOT / "outputs" / "v2" / "e8b"
    (out / "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(out / "logs" / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log"),
                                  logging.StreamHandler(sys.stdout)])
    e5 = E5Config(out_dir=ROOT / "outputs" / "v2" / "e5", e4_dir=ROOT / "outputs" / "v2" / "e4",
                  e2b_dir=ROOT / "outputs" / "v2" / "e2b")
    e7 = E7Config(out_dir=ROOT / "outputs" / "v2" / "e7", e5=e5, workers=8, drive_set="fresh")
    cfg = E8Config(out_dir=out, e7=e7)
    u = build_universe(e5.e4().e2())
    run_replays(cfg, u)
    res = analyse_pooled(cfg, u)
    res["code_commit"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                                        text=True).stdout.strip()
    (out / "e8b_results.json").write_text(json.dumps(res, indent=1, default=float))
    logging.getLogger("e8b").info("EXIT done; confirmed=%s", res["confirmed"])


if __name__ == "__main__":
    main()
