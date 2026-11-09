r"""Write the life-cycle sidecars (deploy.lcm, schema beammgmt.lcm/1) of the deployed E5 models, and verify them.

    set PYTHONPATH=src;scripts
    python scripts/v2_lcm_sidecars.py                 # every site, every seed: <model>.int8.onnx.json
    python scripts/v2_lcm_sidecars.py --verify        # + session parity: per scenario, the first E7 test drive
                                                      #   replayed through a deploy.session UE session with the
                                                      #   sidecar's policy must serve exactly E8's hybu:K3 beams (C1)

The sidecar records identity (file hash), scope (site, scenarios, per-scenario calibration and tracker gain),
provenance (protocol, adaptation passes, data-manifest hash, code commit), parity (E5) and the evaluated closed-loop
losses (E7/E8, C1) with the recommended policy. The service refuses to run a model whose sidecar does not match.
"""

import argparse
import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from beammgmt.v2.deploy import lcm
from beammgmt.v2.deploy.inputs import gps_dim
from beammgmt.v2.deploy.runtime import OnnxScorer
from beammgmt.v2.pipeline.sites import SEQ_LEN, SITES_E2B

from v2_run_e2 import ROOT

CODEBOOK = "DeepSense 6G 60 GHz: 64-beam receive codebook at the base station (uplink power measurement), beam 0-63"
POLICY = "hybu:K3"  # E8b: the union hybrid, confirmed as the single default policy (C1, pooled)


def load(p: Path) -> dict[str, Any]:
    return dict(json.loads(p.read_text())) if p.exists() else {}


def site_meta(root: Path, site: str, commit: str) -> dict[str, Any]:
    out = root / "outputs" / "v2"
    cal = load(out / "e2b" / "e2_results.json").get("calibration", {})
    e7 = load(out / "e7" / "e7_results.json").get("sites", {}).get(site, {})
    e8 = load(out / "e8" / "e8_results.json").get("sites", {}).get(site, {})
    e5 = load(out / "e5" / "e5_results.json")
    e4 = load(out / "e4" / "e4_results.json").get("sites", {}).get(site, {})
    manifest = root / "docs" / "v2" / "data_manifest.json"
    man = load(manifest).get("scenarios", {})
    scen = {}
    for sc in SITES_E2B[site].scenarios:
        c = cal.get(sc, {})
        scen[sc] = {k: c.get(k) for k in ("theta_deg", "a", "b", "boresight_deg", "rmse_beams", "pass_uid")}
        scen[sc]["tracker_alpha"] = e7.get("alpha", {}).get(sc)
        scen[sc]["powers_sha256"] = man.get(sc, {}).get("powers_sha256")
    c1_8 = e8.get("conds", {}).get("C1", {}).get("pooled", {})
    c1_7 = e7.get("conds", {}).get("C1", {}).get("pooled", {})
    return {
        "arch": "tf_beam_gps", "seq_len": SEQ_LEN, "gps_dim": gps_dim(), "num_beams": 64, "horizon_s": 0.1,
        "codebook": CODEBOOK, "site": site, "scenarios": scen,
        "training": {"protocol": "E2b leave-one-site-out base on the 7 other sites, then the ft_2 fine-tune (lr 1e-4, "
                                 "200 steps, batch 128) on A_2 = the first 2 passes of every scenario of the site",
                     "adaptation_cost": e4.get("adaptation_cost", {}).get("2"),
                     "data_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.exists() else None,
                     "spec": ["docs/v2/experiments/E4_site_adaptation.md", "docs/v2/experiments/E5_deployment_replay.md"]},
        "parity": {"e5": e5.get("parity", {}).get(site)},
        "validation": {"condition": "C1 (1 dB measurement error + NR L1-RSRP), E7 test drives, lag 1",
                       "loss_db": {"hybu:K3": c1_8.get("hybu:K3", {}).get("loss_db"),
                                   "ft_2:K3": c1_8.get("ft_2:K3", {}).get("loss_db"),
                                   "trk:K3": c1_8.get("trk:K3", {}).get("loss_db"),
                                   "hold_local_n1+refresh10": c1_7.get("hold_local_n1+refresh10", {}).get("loss_db")},
                       "sources": ["outputs/v2/e7/e7_results.json", "outputs/v2/e8/e8_results.json"]},
        "recommended_policy": POLICY, "code_commit": commit, "created": dt.date.today().isoformat(),
    }


def verify(root: Path, models: dict[str, list[Path]]) -> dict[str, Any]:
    """Session parity against the E8 replay (hybu:K3, seed 0, C1): served beams on every scored frame."""
    from beammgmt.v2.deploy.replay import ReplayConfig, drive_seed, observe
    from beammgmt.v2.deploy.session import UESession, make_strategy
    from beammgmt.v2.eval.metrics import sanitize_powers, valid_frames
    from beammgmt.v2.pipeline.runner_e5 import E5Config
    from beammgmt.v2.pipeline.runner_e7 import E7Config, condition_cfg, scenario_specs
    from beammgmt.v2.pipeline.runner_e2 import build_universe

    out = root / "outputs" / "v2"
    e5 = E5Config(out_dir=out / "e5", e4_dir=out / "e4", e2b_dir=out / "e2b")
    e7 = E7Config(out_dir=out / "e7", e5=e5)
    u = build_universe(e5.e4().e2())
    specs = scenario_specs(e7, u)
    res: dict[str, Any] = {}
    for site, paths in models.items():
        sc_meta = lcm.load(paths[0])
        assert sc_meta is not None
        e8 = json.loads((out / "e8" / "replay" / f"{site.replace('+', '_')}__C1.json").read_text())["results"]["hybu:K3:s0"]
        by_drive = {r["drive"]: r for r in e8}
        scorer = OnnxScorer(paths[0])
        for spec in specs[site]:
            d = spec.drives[0]
            g = lcm.geometry_for(sc_meta["scenarios"][spec.scenario])
            assert g is not None
            cfg = condition_cfg("C1", spec.noise_floor)
            s = UESession(d.name, make_strategy("hybu", 3, scorer, g[0], g[1]), ReplayConfig())
            p = sanitize_powers(d.powers)
            ok = valid_frames(d.powers)
            err = drive_seed(cfg, d.name).normal(0.0, cfg.meas_sigma_db, (len(d), 64))
            for j in range(len(d)):
                dec = s.decide(float(d.t_s[j]))
                sw = None
                if ok[j]:
                    obs = observe(p[j, dec.beams], err[j, dec.beams], cfg)
                    sw = {int(b): float(v) for b, v in zip(dec.beams, obs, strict=True)}
                s.report(d.pos[j].tolist(), bool(d.gps_valid[j]), sw)
            ref = by_drive[d.name]
            mine = [int(s.served[j]) for j in ref["eval_frames"]]
            res[f"{site}/{spec.scenario}/{d.name}"] = {"frames": len(mine), "identical": mine == ref["eval_served"],
                                                        "mismatches": int(np.sum(np.array(mine) != np.array(ref["eval_served"])))}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT), help="repository whose outputs/v2 holds the models and results")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    root = Path(a.root)
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    models: dict[str, list[Path]] = {}
    for site in SITES_E2B:
        d = root / "outputs" / "v2" / "e5" / "models" / site.replace("+", "_")
        paths = sorted(d.glob("ft_2_seed*.int8.onnx"))
        if not paths:
            print(f"{site}: no models under {d}")
            continue
        meta = site_meta(root, site, commit)
        for p in paths:
            meta_k = {**meta, "inputs": OnnxScorer(p).input_names, "seed": int(p.name.split("seed")[1].split(".")[0])}
            lcm.write(p, meta_k)
            chk = lcm.check(lcm.load(p), p, meta_k["inputs"], next(iter(meta["scenarios"])), 64, SEQ_LEN, gps_dim())
            if not chk.ok:
                raise SystemExit(f"{p}: freshly written sidecar fails its own check: {chk.reasons}")
        models[site] = paths
        print(f"{site}: {len(paths)} sidecars")
    if a.verify:
        rep = verify(root, models)
        for k, v in rep.items():
            print(k, v)
        ok = all(v["identical"] for v in rep.values())
        for paths in models.values():
            for p in paths:
                doc = lcm.load(p)
                assert doc is not None
                site_rep = {k: v for k, v in rep.items() if k.startswith(doc["site"] + "/")}
                doc["parity"]["session_vs_e8_replay"] = {"policy": POLICY, "seed_checked": 0, "condition": "C1",
                                                          "drives": site_rep, "all_identical": all(v["identical"] for v in site_rep.values())}
                lcm.sidecar_path(p).write_text(json.dumps(doc, indent=1, sort_keys=True))
        print("SESSION PARITY:", "PASS" if ok else "FAIL")
        if not ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
