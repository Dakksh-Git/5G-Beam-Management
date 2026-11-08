"""Exploratory (2026-11-08): does the BM-Case2 result survive quantised L1-RSRP reports?

The quantised runs (outputs/rsrp_quant/s{n}/{abs1,diff2}, crossval_case2.py --rsrp-quant) feed every
model input and every serving decision with quantised powers; the dB loss is still scored on the true
power. For each scenario and scheme this reports, pass-level (scripts/compare_models.pass_stats):

  * the confirmatory contrasts re-run under quantisation:
      P3-q  c2_rsrp_gps_k8@m2 - setb_now_k8@m2         (same 10 beams/step)
      P4-q  c2_rsrp_gps_k8@m2 - refine_now_k8@refine   (10 vs ~16 beams/step)
  * the cost of quantisation per arm, quantised - exact (outputs/crossval_s{n}/frames_case2), same frames.

    python scripts/rsrp_quant_analysis.py 34 33 32 31
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_case2 import load_arm  # noqa: E402
from compare_models import pass_stats  # noqa: E402

LEARNED = "c2_rsrp_gps_k8@m2"
CONTRASTS = [("P3q", LEARNED, "setb_now_k8@m2"), ("P4q", LEARNED, "refine_now_k8@refine"),
             ("gps_vs_rsrp_q", LEARNED, "c2_rsrp_k8@m2")]
COST_ARMS = [LEARNED, "c2_rsrp_k8@m2", "setb_now_k8@m2", "refine_now_k8@refine", "c2_rsrp_gps_k16@m2",
             "setb_now_k16@m2"]
SCHEMES = ("abs1", "diff2")


def stat(a, ga, b, gb, mask, rng):
    assert np.array_equal(ga, gb), "arms cover different frames"
    obs, lo, hi, p, n = pass_stats(a[mask] - b[mask], ga[mask], rng)
    return {"diff_db": obs, "ci": [lo, hi], "p": p, "passes": n, "a_mean": float(a[mask].mean()),
            "b_mean": float(b[mask].mean()), "rel": float(obs / b[mask].mean()) if b[mask].mean() else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenarios", nargs="+")
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 5])
    ap.add_argument("--out", default="outputs/rsrp_quant/rsrp_quant_analysis.json")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    rows = []
    done = Path("outputs/supervisor.log").read_text(errors="ignore").replace("\0", "")
    for n in args.scenarios:
        exact = Path(f"outputs/crossval_s{n}/frames_case2")
        for q in SCHEMES:
            qdir = Path(f"outputs/rsrp_quant/s{n}/{q}/frames_case2")
            if f"UNIT_EXIT quant_s{n}_{q} 0" not in done:
                print(f"S{n} {q}: unit not finished, skipped")
                continue
            for h in args.horizons:
                cache = {}

                def arm(d, a):
                    if (d, a) not in cache:
                        cache[(d, a)] = load_arm(d, a, h, 5)[:3]
                    return cache[(d, a)]

                print(f"\n== S{n} {q} h{h} (link frames; dB loss, pass-level 95% CI, sign-flip p) ==")
                for name, a, b in CONTRASTS:
                    la, ga, link = arm(qdir, a)
                    lb, gb, _ = arm(qdir, b)
                    r = stat(la, ga, lb, gb, link.astype(bool), rng)
                    ea, ega, elink = arm(exact, a)
                    eb, egb, _ = arm(exact, b)
                    re_ = stat(ea, ega, eb, egb, elink.astype(bool), rng)
                    print(f"  {name:14} quantised {r['diff_db']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] "
                          f"p={r['p']:.4f} ({100 * r['rel']:+.0f}%)   exact {re_['diff_db']:+.3f} ({100 * re_['rel']:+.0f}%)")
                    rows.append({"scenario": n, "scheme": q, "horizon": h, "kind": "contrast", "name": name,
                                 "a": a, "b": b, "quantised": r, "exact": re_})
                for a in COST_ARMS:
                    lq, gq, link = arm(qdir, a)
                    le, ge, _ = arm(exact, a)
                    r = stat(lq, gq, le, ge, link.astype(bool), rng)
                    print(f"  cost {a:22} {r['b_mean']:.3f} -> {r['a_mean']:.3f} dB: {r['diff_db']:+.3f} "
                          f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] p={r['p']:.4f}")
                    rows.append({"scenario": n, "scheme": q, "horizon": h, "kind": "cost", "arm": a, **r})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=1))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
