"""Pre-registered confirmatory analysis on the untouched scenarios S32, S33, S34
(docs/PREREGISTRATION_S32_S34.md). Frozen with the pre-registration: the hypotheses, pairs,
metric, strata, correction and decision rule below are not to be edited after any confirmatory
model result exists; a change after that point is reported as a deviation in the results doc.

Per scenario (5-fold pass-grouped CV x 3 seeds, frozen recipe), primary family at horizon 1,
link stratum (SNR >= 3 dB over the scenario floor), metric = dB loss of the served beam,
two-sided paired sign-flip test over drive passes, Holm over the family (alpha 0.05):

  P1 GPS       tf_gps_conf            - tf_beam_conf          (predicted < 0)
  P2 camera    tf_all_camprob_conf    - tf_gps_conf           (S31 predicts ~0; see equivalence)
  P3 overhead  c2_rsrp_gps_k8 @ M=2   - setb_now_k8 @ M=2     (same 10 beams/step; predicted < 0)
  P4 overhead  c2_rsrp_gps_k8 @ M=2   - refine_now_k8 window  (10 vs ~16 beams/step; predicted < 0)

Camera equivalence: the 95% pass-bootstrap CI of P2 lies inside +/- 10% of tf_gps_conf's mean
link dB loss.

Across scenarios (combine step): a hypothesis is CONFIRMED when it is Holm-significant in the
predicted direction in at least 2 of the 3 scenarios and significant in the opposite direction
in none; REFUTED when significant in the opposite direction in at least 2; otherwise
INCONCLUSIVE. For P2: "camera helps" needs P2 Holm-significant < 0 in >= 2 scenarios;
"camera adds nothing" needs equivalence in >= 2 and a significant gain in none.
S32 and S33 share a base-station site (about 5 m apart), so they are not independent
environments; S34 is about 70 m away. The verdict reports this.

Everything else is secondary (no correction, reported as such): horizon 5, the all-frames
stratum, top-1 accuracy, tf_image_camprob_conf vs tf_gps_conf, LSTM vs transformer, models vs
persistence, BM-Case2 with camera vs without, M = 1 and K = 16.

    python scripts/confirmatory_analysis.py --scenario 34
    python scripts/confirmatory_analysis.py --combine 32 33 34
    python scripts/confirmatory_analysis.py --scenario 31 --dev-check   # code check on the S31 dev results
"""

import argparse
import json
from pathlib import Path

import numpy as np

from compare_case2 import load_arm
from compare_models import pass_stats, per_frame_scores
from beammgmt.data.deepsense6g import DeepSense6GBeamDataset

SCENARIOS = {"32": "scenario32_dev.csv", "33": "scenario33_dev.csv", "34": "scenario34.csv",
             "31": "scenario31_dev.csv"}  # 31 = development scenario, --dev-check only
ALPHA = 0.05
EQUIV_FRACTION = 0.10
PRIMARY = [  # (id, A, B, predicted sign of A - B; 0 = two-sided with equivalence check)
    ("P1_gps", "tf_gps_conf", "tf_beam_conf", -1),
    ("P2_camera", "tf_all_camprob_conf", "tf_gps_conf", 0),
    ("P3_overhead_equal_beams", "c2_rsrp_gps_k8@m2", "setb_now_k8@m2", -1),
    ("P4_overhead_vs_refine", "c2_rsrp_gps_k8@m2", "refine_now_k8@refine", -1),
]
SECONDARY_SEQ = [  # sequence-model pairs, both horizons, both strata, both metrics
    ("tf_gps_conf", "tf_beam_conf"), ("tf_all_camprob_conf", "tf_gps_conf"),
    ("tf_image_camprob_conf", "tf_gps_conf"), ("lstm_beam_conf", "tf_beam_conf"),
    ("lstm_all_camprob_conf", "tf_all_camprob_conf"), ("tf_gps_conf", "persistence"),
    ("tf_beam_conf", "persistence"),
]
SECONDARY_C2 = [
    ("c2_rsrp_gps_k8@m2", "setb_now_k8@m2"), ("c2_rsrp_gps_k8@m2", "refine_now_k8@refine"),
    ("c2_rsrp_gps_cam_k8@m2", "c2_rsrp_gps_k8@m2"), ("c2_rsrp_gps_k8@m2", "c2_rsrp_k8@m2"),
    ("c2_rsrp_gps_k8@m1", "oracle_persist_k8@m1"), ("c2_rsrp_gps_k16@m2", "refine_now_k16@refine"),
]


def holm(pvals: list[float], alpha: float = ALPHA) -> list[bool]:
    """Holm step-down: reject flags in the input order."""
    order = np.argsort(pvals)
    reject = [False] * len(pvals)
    for rank, i in enumerate(order):
        if pvals[i] > alpha / (len(pvals) - rank):
            break
        reject[i] = True
    return reject


def persistence_npz(ds, folds, h):
    """npz-like dict for the 'beam stays where it was' baseline (true last history beam)."""
    z = {}
    for f, (_, va) in enumerate(folds):
        z[f"h{h}_f{f}_rows"] = ds.target_index[va]
        z[f"persistence_h{h}_f{f}_s0_top5"] = ds.beams[ds.window_starts[va] + ds.seq_len - 1][:, None]
    return z


def scenario_rows(n: str, out_dir: Path, seeds: int, rng, dev_check: bool = False):
    from beammgmt.data.splitting import kfold_indices

    tag = "v2g" if dev_check else "conf"  # S31 dev results carry the _v2g labels (grid 10..80)
    lab = (lambda x: x.replace("_conf", "_v2g")) if dev_check else (lambda x: x)

    sc_dir, csv = f"data/raw/deepsense6g/scenario{n}", SCENARIOS[n]
    base = Path(f"outputs/crossval_s{n}")
    files = {"a": base / f"rescored_{tag}_a_frames.npz", "b": base / f"rescored_{tag}_b_frames.npz"}
    npz_files = {k: np.load(v) for k, v in files.items()}
    labels = {"a": [lab(x) for x in ("tf_gps_conf", "tf_beam_conf", "lstm_beam_conf")],
              "b": [lab(x) for x in ("tf_image_camprob_conf", "tf_all_camprob_conf", "lstm_all_camprob_conf")]}
    frames_c2 = base / "frames_case2"
    rows = []
    for h in (1, 5):
        ds = DeepSense6GBeamDataset(sc_dir, csv, seq_len=8, horizon=h, modalities=("beam",))
        npz = {lab: npz_files[k] for k, labs in labels.items() for lab in labs}
        npz["persistence"] = persistence_npz(ds, kfold_indices(ds, 5, seed=0), h)
        seed_counts = {lab: (1 if lab == "persistence" else seeds) for lab in npz}
        cache, groups, link, _ = per_frame_scores(sc_dir, csv, h, npz, seed_counts, dataset=ds)
        strata = {"all": np.ones(len(link), bool), "link": link}

        def seq_row(a, b, stratum, metric):
            a, b = lab(a), lab(b)
            d = cache[a][metric][strata[stratum]] - cache[b][metric][strata[stratum]]
            obs, lo, hi, p, n_pass = pass_stats(d, groups[strata[stratum]], rng, n_boot=10000)
            return {"scenario": n, "horizon": h, "a": a, "b": b, "stratum": stratum, "metric": metric, "diff": obs,
                    "ci": [lo, hi], "p": p, "passes": n_pass, "a_mean": float(cache[a][metric][strata[stratum]].mean()),
                    "b_mean": float(cache[b][metric][strata[stratum]].mean())}

        def c2_row(a, b, stratum):
            la, ga, lk, _ = load_arm(frames_c2, a, h, 5)
            lb, gb, _, _ = load_arm(frames_c2, b, h, 5)
            assert np.array_equal(ga, gb)
            mask = np.ones(len(la), bool) if stratum == "all" else lk.astype(bool)
            obs, lo, hi, p, n_pass = pass_stats(la[mask] - lb[mask], ga[mask], rng, n_boot=10000)
            return {"scenario": n, "horizon": h, "a": a, "b": b, "stratum": stratum, "metric": "db", "diff": obs,
                    "ci": [lo, hi], "p": p, "passes": n_pass, "a_mean": float(la[mask].mean()), "b_mean": float(lb[mask].mean())}

        for a, b in SECONDARY_SEQ:
            for stratum in strata:
                for metric in ("db", "top1"):
                    rows.append({**seq_row(a, b, stratum, metric), "role": "secondary"})
        for a, b in SECONDARY_C2:
            for stratum in strata:
                try:
                    rows.append({**c2_row(a, b, stratum), "role": "secondary"})
                except SystemExit as e:  # K = 16 is optional
                    print(f"  skipped {a} - {b}: {e}")
        if h == 1:
            prim = []
            for pid, a, b, sign in PRIMARY:
                r = c2_row(a, b, "link") if "@" in a else seq_row(a, b, "link", "db")
                prim.append({**r, "role": "primary", "id": pid, "predicted_sign": sign})
            for r, rej in zip(prim, holm([r["p"] for r in prim])):
                r["holm_reject"] = bool(rej)
                r["rel_diff"] = r["diff"] / r["b_mean"] if r["b_mean"] else float("nan")  # share of B's loss
                r["direction"] = int(np.sign(r["diff"])) if rej else 0
                if r["id"] == "P2_camera":
                    margin = EQUIV_FRACTION * r["b_mean"]
                    r["equiv_margin_db"] = margin
                    r["equivalent"] = bool(-margin < r["ci"][0] and r["ci"][1] < margin)
            rows.extend(prim)
    out = out_dir / (f"s{n}_devcheck.json" if dev_check else f"s{n}_confirmatory.json")
    out.write_text(json.dumps(rows, indent=1))
    print(f"\n== S{n} primary family (h1, link, dB loss, Holm over {len(PRIMARY)}) ==")
    for r in rows:
        if r["role"] == "primary":
            extra = f" equivalent={r['equivalent']} (margin {r['equiv_margin_db']:.4f})" if "equivalent" in r else ""
            print(f"  {r['id']:26} {r['a']} - {r['b']}: {r['diff']:+.4f} dB CI [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] "
                  f"({100 * r['rel_diff']:+.1f}% of B) p={r['p']:.4f} holm_reject={r['holm_reject']} ({r['passes']} passes){extra}")
    print(f"wrote {out}")


def combine(scenarios, out_dir: Path):
    prim = [r for n in scenarios for r in json.loads((out_dir / f"s{n}_confirmatory.json").read_text())
            if r["role"] == "primary"]
    verdicts = {}
    for pid, _, _, sign in PRIMARY:
        mine = [r for r in prim if r["id"] == pid]
        if sign != 0:
            pro = sum(r["direction"] == sign for r in mine)
            con = sum(r["direction"] == -sign for r in mine)
            v = "CONFIRMED" if pro >= 2 and con == 0 else "REFUTED" if con >= 2 else "INCONCLUSIVE"
        else:
            gain = sum(r["direction"] == -1 for r in mine)
            equiv = sum(r["equivalent"] for r in mine)
            v = ("CAMERA HELPS" if gain >= 2 else "CAMERA ADDS NOTHING (equivalent)" if equiv >= 2 and gain == 0
                 else "INCONCLUSIVE")
        verdicts[pid] = {"verdict": v, "per_scenario": {r["scenario"]: {k: r[k] for k in ("diff", "rel_diff", "ci", "p", "holm_reject")}
                                                        for r in mine}}
        print(f"{pid:26} {v:34} " + "  ".join(f"S{r['scenario']} {r['diff']:+.4f} p={r['p']:.4f}{'*' if r['holm_reject'] else ''}"
                                              for r in mine))
    print("note: S32 and S33 share a base-station site; S34 is a separate site.")
    (out_dir / "confirmatory_verdicts.json").write_text(json.dumps(verdicts, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=list(SCENARIOS))
    ap.add_argument("--combine", nargs="+", choices=list(SCENARIOS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--dev-check", action="store_true", help="run on the S31 development results to test this script")
    ap.add_argument("--out-dir", default="outputs/confirm")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.scenario:
        if (args.scenario == "31") != args.dev_check:
            raise SystemExit("--dev-check goes with --scenario 31 only")
        scenario_rows(args.scenario, out_dir, args.seeds, np.random.default_rng(0), args.dev_check)
    if args.combine:
        combine(args.combine, out_dir)


if __name__ == "__main__":
    main()
