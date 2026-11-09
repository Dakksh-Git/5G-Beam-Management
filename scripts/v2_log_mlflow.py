"""Log the v2 experiment results (E1-E5) into a local MLflow store, from the committed result files.

    python scripts/v2_log_mlflow.py                     # rebuilds outputs/v2/mlflow.db from the results JSON
    mlflow ui --backend-store-uri sqlite:///outputs/v2/mlflow.db --port 5000   # browse at http://127.0.0.1:5000

Nothing is retrained: the store is derived from outputs/v2/e*/e*_results.json (the confirmatory numbers stay in
those files and the DRAFT tables), so it is rebuilt from scratch on every run. Layout: one MLflow experiment per
pre-registered experiment; one run per held-out site and horizon (E1-E4) or per site (E5) with
* params: experiment, site, horizon, design file;
* metrics: ``<model>.dB_K<k>`` (link-frame mean dB loss) and ``<model>.top1`` for K in 1, 3, 5;
  E5: ``<strategy>.overhead`` / ``.loss_db`` / ``.outage`` / ``.fallbacks``;
* tags: verdict counts per contrast family (``verdicts.<family>``);
and one ``summary`` run per experiment holding the results JSON and the DRAFT tables as artifacts.
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = {  # name -> (results JSON, DRAFT tables, design)
    "E1_known_site": ("outputs/v2/e1/e1_results.json", "docs/v2/experiments/E1_results_DRAFT.md", "E1_protocolA_benchmark.md"),
    "E2_unseen_site_4": ("outputs/v2/e2/e2_results.json", "docs/v2/experiments/E2_results_DRAFT.md", "E2_leave_one_site_out.md"),
    "E2b_unseen_site_8": ("outputs/v2/e2b/e2_results.json", "docs/v2/experiments/E2b_results_DRAFT.md", "E2_leave_one_site_out.md"),
    "E3_model_changes": ("outputs/v2/e3/e3_results.json", "docs/v2/experiments/E3_results_DRAFT.md", "E3_model_improvements.md"),
    "E4_site_adaptation": ("outputs/v2/e4/e4_results.json", "docs/v2/experiments/E4_results_DRAFT.md", "E4_site_adaptation.md"),
    "E5_deployment_replay": ("outputs/v2/e5/e5_results.json", "docs/v2/experiments/E5_results_DRAFT.md", "E5_deployment_replay.md"),
    "E6_drift_monitor": ("outputs/v2/e6/e6_results.json", "docs/v2/experiments/E6_results_DRAFT.md", "E6_drift_monitor.md"),
    "E6b_monitor_fault": ("outputs/v2/e6b/e6b_results.json", "docs/v2/experiments/E6b_results_DRAFT.md", "E6b_monitor_fault.md"),
}
KS = (1, 3, 5)


def _clean(name: str) -> str:
    return "".join(c if c.isalnum() or c in "_-./ " else "_" for c in name)


def verdict_tags(contrasts: list[dict[str, Any]], horizon: float | None = None) -> dict[str, str]:
    by: dict[str, Counter[str]] = {}
    for c in contrasts:
        if horizon is not None and c.get("horizon") != horizon:
            continue
        fam = str(c["family"]) + (f"_N{c['n']}" if "n" in c else "")
        by.setdefault(fam, Counter())[str(c.get("verdict", "-"))] += 1
    return {f"verdicts.{f}": ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())) for f, cnt in by.items()}


def model_metrics(models: dict[str, list[dict[str, Any]]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for m, rows in models.items():
        for r in rows:
            if r.get("k") in KS:
                if r.get("mean_db_loss") is not None:
                    out[f"{_clean(m)}.dB_K{r['k']}"] = float(r["mean_db_loss"])
                if r["k"] == 1 and r.get("top1") is not None:
                    out[f"{_clean(m)}.top1"] = float(r["top1"])
    return {k: v for k, v in out.items() if v == v}  # drop NaN


def log_experiment(name: str, res_path: Path, draft: Path, design: str) -> int:
    r = json.loads(res_path.read_text())
    mlflow.set_experiment(name)
    n = 0
    with mlflow.start_run(run_name="summary"):
        mlflow.set_tags({"design": f"docs/v2/experiments/{design}", "kind": "summary"})
        for key in ("summary", "adoption"):
            if isinstance(r.get(key), dict):
                mlflow.log_dict(r[key], f"{key}.json")
        mlflow.log_artifact(str(res_path))
        if draft.exists():
            mlflow.log_artifact(str(draft))
    for site, v in r.get("sites", {}).items():
        if "horizons" in v:
            for hs in v["horizons"].values():
                h = float(hs["horizon"])
                with mlflow.start_run(run_name=f"{site} h={h:g}s"):
                    mlflow.log_params({"experiment": name, "site": site, "horizon_s": h, "design": design,
                                       "n_link_frames": hs.get("n_link_frames"), "n_passes": hs.get("n_passes")})
                    mlflow.log_metrics(model_metrics(hs["models"]))
                    mlflow.set_tags(verdict_tags(v.get("contrasts", []), h))
                n += 1
        else:  # E5: one run per site
            with mlflow.start_run(run_name=site):
                mlflow.log_params({"experiment": name, "site": site, "horizon_s": r.get("horizon"), "design": design,
                                   "n_drives": v.get("n_drives"), "n_frames_scored": v.get("n_frames_scored")})
                met = {f"{_clean(s)}.{k}": float(x) for s, m in v["pooled"].items()
                       for k, x in m.items() if k in ("overhead", "loss_db", "outage", "fallbacks")}
                mlflow.log_metrics({k: x for k, x in met.items() if x == x})
                mlflow.set_tags(verdict_tags(v.get("contrasts", [])))
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(ROOT / "outputs" / "v2" / "mlflow.db"))
    a = ap.parse_args()
    db = Path(a.db)
    if db.exists():
        db.unlink()  # derived data: rebuilt from the results files every time
    art = db.parent / "mlartifacts"
    mlflow.set_tracking_uri(f"sqlite:///{db.as_posix()}")
    os.environ["MLFLOW_ARTIFACT_ROOT"] = art.as_uri()
    for name, (res, draft, design) in EXPERIMENTS.items():
        p = ROOT / res
        if not p.exists():
            print(f"{name}: {p} absent, skipped")
            continue
        mlflow.create_experiment(name, artifact_location=(art / name).as_uri()) if mlflow.get_experiment_by_name(name) is None else None
        print(f"{name}: {log_experiment(name, p, ROOT / draft, design)} runs")
    print(f"store: {db}")


if __name__ == "__main__":
    main()
