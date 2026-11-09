r"""Run pre-registered experiment E5 (docs/v2/experiments/E5_deployment_replay.md).

    set PYTHONPATH=src;scripts
    set BEAMMGMT_DATA_ROOT=C:\5G-Beam-Management\data\raw
    python scripts/v2_run_e5.py --device cuda             # models (GPU), export + parity + replay (CPU), analysis
    python scripts/v2_run_e5.py --smoke --device cuda     # 1-epoch base, 5-step fine-tune, 3 drives per scenario
    python scripts/v2_run_e5.py --analyse-only            # rebuild e5_results.json / the DRAFT from saved files

Needs the E2b score files (base budgets) and the E4 score files (reproduction and open-loop references). Every
stage is skipped when its files exist. Logs go to <out>/logs/.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

from beammgmt.v2.pipeline.runner_e5 import E5Config, run_all
from beammgmt.v2.pipeline.sites import N_SEEDS, SITES_E2B

from v2_run_e2 import ROOT


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sites", nargs="+", default=list(SITES_E2B), choices=list(SITES_E2B))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "v2" / "e5"))
    ap.add_argument("--e4-dir", default=str(ROOT / "outputs" / "v2" / "e4"))
    ap.add_argument("--e2b-dir", default=str(ROOT / "outputs" / "v2" / "e2b"))
    ap.add_argument("--draft", default=str(ROOT / "docs" / "v2" / "experiments" / "E5_results_DRAFT.md"))
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    kw = {"sites": tuple(args.sites), "device": args.device, "n_seeds": args.seeds, "workers": args.workers,
          "e4_dir": Path(args.e4_dir), "e2b_dir": Path(args.e2b_dir)}
    cfg = E5Config(out_dir=Path(args.out), **kw)
    draft: Path | None = Path(args.draft)
    if args.smoke:
        cfg = E5Config(out_dir=Path(args.out) / "smoke", ft_steps=5, base_budget=1, max_drives=3, **kw)
        draft = Path(args.out) / "smoke" / "E5_smoke_DRAFT.md"
    (cfg.out_dir / "logs").mkdir(parents=True, exist_ok=True)
    logfile = cfg.out_dir / "logs" / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(logfile), logging.StreamHandler(sys.stdout)])
    logging.getLogger("e5").info("config %s", cfg)
    run_all(cfg, draft, analyse_only=args.analyse_only)
    logging.getLogger("e5").info("done; results in %s", cfg.out_dir)


if __name__ == "__main__":
    main()
