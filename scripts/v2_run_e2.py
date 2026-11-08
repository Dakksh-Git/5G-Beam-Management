r"""Run pre-registered experiment E2 (docs/v2/experiments/E2_leave_one_site_out.md).

    set PYTHONPATH=src;scripts
    set BEAMMGMT_DATA_ROOT=C:\5G-Beam-Management\data\raw
    python scripts/v2_run_e2.py --device cuda                         # the whole experiment (resumable)
    python scripts/v2_run_e2.py --sites S34 --horizons 0.1 --models tf_beam --device cuda
    python scripts/v2_run_e2.py --smoke --device cuda                 # all 4 held-out sites, 0.1 s, 1 seed, 2 epochs
    python scripts/v2_run_e2.py --analyse-only                        # rebuild e2_results.json / the DRAFT from saved scores

Finished units (score files) are skipped on restart. Logs go to <out>/logs/. The E1 score files
(--e1-dir, default outputs/v2/e1) are the known-site reference of family G; absent files skip family G.
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

from beammgmt.v2.pipeline.analysis import HORIZONS
from beammgmt.v2.pipeline.runner_e2 import MODELS, E2Config, analyse, build_universe, run_all, write_results
from beammgmt.v2.pipeline.sites import N_SEEDS, SITES

ROOT = Path(__file__).resolve().parents[1]


def default_e1_dir() -> Path:
    here = ROOT / "outputs" / "v2" / "e1"
    root = os.environ.get("BEAMMGMT_DATA_ROOT")
    return here if here.exists() or not root else Path(root).resolve().parents[1] / "outputs" / "v2" / "e1"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sites", nargs="+", default=list(SITES), choices=list(SITES), help="held-out sites")
    ap.add_argument("--horizons", nargs="+", type=float, default=list(HORIZONS))
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "v2" / "e2"))
    ap.add_argument("--e1-dir", default=str(default_e1_dir()), help="E1 score files (family G reference)")
    ap.add_argument("--draft", default=str(ROOT / "docs" / "v2" / "experiments" / "E2_results_DRAFT.md"))
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="all held-out sites, 0.1 s, 1 seed, 2 epochs; writes to <out>/smoke")
    args = ap.parse_args()

    out = Path(args.out)
    cfg = E2Config(out_dir=out, sites=tuple(args.sites), horizons=tuple(args.horizons), models=tuple(args.models),
                   device=args.device, n_seeds=args.seeds, baselines=not args.no_baselines, e1_dir=Path(args.e1_dir))
    draft: Path | None = Path(args.draft)
    if args.smoke:
        cfg = E2Config(out_dir=out / "smoke", sites=tuple(args.sites), horizons=(0.1,), models=tuple(args.models),
                       device=args.device, n_seeds=1, budget_grid=(2,), e1_dir=Path(args.e1_dir))
        draft = None
    (cfg.out_dir / "logs").mkdir(parents=True, exist_ok=True)
    logfile = cfg.out_dir / "logs" / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(logfile), logging.StreamHandler(sys.stdout)])
    logging.getLogger("e2").info("config %s", cfg)
    if args.analyse_only:
        write_results(cfg, analyse(cfg, build_universe(cfg), {}), draft)
    else:
        run_all(cfg, draft)
    logging.getLogger("e2").info("done; results in %s", cfg.out_dir)


if __name__ == "__main__":
    main()
