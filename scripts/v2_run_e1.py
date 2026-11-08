r"""Run pre-registered experiment E1 (docs/v2/experiments/E1_protocolA_benchmark.md).

    set PYTHONPATH=src;scripts
    set BEAMMGMT_DATA_ROOT=C:\5G-Beam-Management\data\raw
    python scripts/v2_run_e1.py --device cuda                      # the whole experiment (resumable)
    python scripts/v2_run_e1.py --sites S34 --horizons 0.1 --models tf_gps --device cuda
    python scripts/v2_run_e1.py --smoke --device cuda              # S34, 0.1 s, 1 fold, 1 seed, 2 epochs, tf_gps
    python scripts/v2_run_e1.py --analyse-only                     # rebuild e1_results.json / the DRAFT from saved scores

Finished units (score files) are skipped on restart. Logs go to <out>/logs/.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

from beammgmt.v2.pipeline.analysis import HORIZONS, LEARNED
from beammgmt.v2.pipeline.runner import RunConfig, analyse, run_all, write_results
from beammgmt.v2.pipeline.sites import N_FOLDS, N_SEEDS, SITES, load_site_table

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sites", nargs="+", default=list(SITES), choices=list(SITES))
    ap.add_argument("--horizons", nargs="+", type=float, default=list(HORIZONS))
    ap.add_argument("--models", nargs="+", default=list(LEARNED), choices=list(LEARNED))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "v2" / "e1"))
    ap.add_argument("--draft", default=str(ROOT / "docs" / "v2" / "experiments" / "E1_results_DRAFT.md"))
    ap.add_argument("--folds", type=int, default=N_FOLDS)
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="S34, 0.1 s, 1 fold, 1 seed, 2 epochs, tf_gps; writes to <out>/smoke")
    args = ap.parse_args()

    out = Path(args.out)
    cfg = RunConfig(out_dir=out, sites=tuple(args.sites), horizons=tuple(args.horizons), models=tuple(args.models),
                    device=args.device, n_folds=args.folds, n_seeds=args.seeds, baselines=not args.no_baselines)
    draft: Path | None = Path(args.draft)
    if args.smoke:
        cfg = RunConfig(out_dir=out / "smoke", sites=("S34",), horizons=(0.1,), models=("tf_gps",), device=args.device,
                        n_folds=1, n_seeds=1, budget_override=(2,))
        draft = None
    (cfg.out_dir / "logs").mkdir(parents=True, exist_ok=True)
    logfile = cfg.out_dir / "logs" / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(logfile), logging.StreamHandler(sys.stdout)])
    logging.getLogger("e1").info("config %s", cfg)
    if args.analyse_only:
        tables = {s: load_site_table(s) for s in cfg.sites}
        write_results(cfg, analyse(cfg, tables), draft)
    else:
        run_all(cfg, draft)
    logging.getLogger("e1").info("done; results in %s", cfg.out_dir)


if __name__ == "__main__":
    main()
