r"""Run pre-registered experiment E4 (docs/v2/experiments/E4_site_adaptation.md).

    set PYTHONPATH=src;scripts
    set BEAMMGMT_DATA_ROOT=C:\5G-Beam-Management\data\raw
    python scripts/v2_run_e4.py --device cuda             # the whole experiment (resumable)
    python scripts/v2_run_e4.py --smoke --device cuda     # 0.1 s, 1-epoch base, 5-step arms; writes to <out>/smoke
    python scripts/v2_run_e4.py --analyse-only            # rebuild e4_results.json / the DRAFT from saved scores

Needs the E2b score files (--e2b-dir, default outputs/v2/e2b): the base model of every held-out site is refit
for the budget E2b chose. Finished units (score files) are skipped on restart. Logs go to <out>/logs/.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

from beammgmt.v2.pipeline.analysis import HORIZONS
from beammgmt.v2.pipeline.runner_e4 import E4Config, run_all
from beammgmt.v2.pipeline.sites import N_SEEDS, SITES_E2B

from v2_run_e2 import ROOT, default_e1_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sites", nargs="+", default=list(SITES_E2B), choices=list(SITES_E2B), help="held-out sites")
    ap.add_argument("--horizons", nargs="+", type=float, default=list(HORIZONS))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "v2" / "e4"))
    ap.add_argument("--e2b-dir", default=str(ROOT / "outputs" / "v2" / "e2b"))
    ap.add_argument("--e1-dir", default=str(default_e1_dir()), help="E1 score files (context reference)")
    ap.add_argument("--draft", default=str(ROOT / "docs" / "v2" / "experiments" / "E4_results_DRAFT.md"))
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    kw = {"sites": tuple(args.sites), "device": args.device, "n_seeds": args.seeds, "e2b_dir": Path(args.e2b_dir),
          "e1_dir": Path(args.e1_dir)}
    cfg = E4Config(out_dir=Path(args.out), horizons=tuple(args.horizons), **kw)
    draft: Path | None = Path(args.draft)
    if args.smoke:
        cfg = E4Config(out_dir=Path(args.out) / "smoke", horizons=(0.1,), ft_steps=5, scratch_steps=5, base_budget=1, **kw)
        draft = Path(args.out) / "smoke" / "E4_smoke_DRAFT.md"
    (cfg.out_dir / "logs").mkdir(parents=True, exist_ok=True)
    logfile = cfg.out_dir / "logs" / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(logfile), logging.StreamHandler(sys.stdout)])
    logging.getLogger("e4").info("config %s", cfg)
    run_all(cfg, draft, analyse_only=args.analyse_only)
    logging.getLogger("e4").info("done; results in %s", cfg.out_dir)


if __name__ == "__main__":
    main()
