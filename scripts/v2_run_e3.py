r"""Run pre-registered experiment E3 (docs/v2/experiments/E3_model_improvements.md).

    set PYTHONPATH=src;scripts
    set BEAMMGMT_DATA_ROOT=C:\5G-Beam-Management\data\raw
    python scripts/v2_run_e3.py --device cuda                  # all arms, sites, horizons (resumable)
    python scripts/v2_run_e3.py --sites S34 --horizons 0.1 --arms a1 a2 --device cuda
    python scripts/v2_run_e3.py --smoke --device cuda          # S34, 0.1 s, 1 fold, 1 seed, 2 epochs, all 4 arms
    python scripts/v2_run_e3.py --analyse-only                 # rebuild e3_results.json / the DRAFT from saved scores

The control is read from the E1 score files (--e1-dir), never retrained. Without them the contrast step is skipped.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

from beammgmt.v2.models.zoo import ARM_NAMES
from beammgmt.v2.pipeline.analysis import HORIZONS
from beammgmt.v2.pipeline.runner_e3 import DEFAULT_E1_DIR, E3Config, analyse, run_all, write_results
from beammgmt.v2.pipeline.sites import N_FOLDS, N_SEEDS, SITES, load_site_table

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sites", nargs="+", default=list(SITES), choices=list(SITES))
    ap.add_argument("--horizons", nargs="+", type=float, default=list(HORIZONS))
    ap.add_argument("--arms", nargs="+", default=list(ARM_NAMES), choices=list(ARM_NAMES))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--e1-dir", default=str(DEFAULT_E1_DIR))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "v2" / "e3"))
    ap.add_argument("--draft", default=str(ROOT / "docs" / "v2" / "experiments" / "E3_results_DRAFT.md"))
    ap.add_argument("--folds", type=int, default=N_FOLDS)
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="S34, 0.1 s, 1 fold, 1 seed, epochs (1, 2), all 4 arms; writes to <out>/smoke")
    args = ap.parse_args()

    out = Path(args.out)
    cfg = E3Config(out_dir=out, e1_dir=Path(args.e1_dir), sites=tuple(args.sites), horizons=tuple(args.horizons),
                   arms=tuple(args.arms), device=args.device, n_folds=args.folds, n_seeds=args.seeds)
    draft: Path | None = Path(args.draft)
    if args.smoke:
        cfg = E3Config(out_dir=out / "smoke", e1_dir=Path(args.e1_dir), sites=("S34",), horizons=(0.1,), arms=tuple(args.arms),
                       device=args.device, n_folds=1, n_seeds=1, budget_override=(1, 2))
        draft = None
    (cfg.out_dir / "logs").mkdir(parents=True, exist_ok=True)
    logfile = cfg.out_dir / "logs" / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(logfile), logging.StreamHandler(sys.stdout)])
    logging.getLogger("e3").info("config %s", cfg)
    if args.analyse_only:
        tables = {s: load_site_table(s) for s in cfg.sites}
        write_results(cfg, analyse(cfg, tables), draft)
    else:
        run_all(cfg, draft)
    logging.getLogger("e3").info("done; results in %s", cfg.out_dir)


if __name__ == "__main__":
    main()
