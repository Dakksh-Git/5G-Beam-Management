"""Exploratory post-hoc metrics on saved held-out predictions (NOT part of the frozen confirmatory analysis).

Added 2026-11-07 after the literature review (docs/RESEARCH_NOTES.md, follow-ups 1, 3 and 5).
Reads only the saved per-frame top-5 predictions (`rescored_*_frames.npz`); no training, no
change to any pre-registered number. Three things, per scenario, horizon and stratum:

1. DBA score (ITU 2022 challenge, arXiv 2209.07519; K = 3, Delta = 5), per frame
   1 - mean_{k=1..3} min(min_{k'<=k} |y_k' - y| / Delta, 1), averaged over frames.
   Caveat for comparisons: the challenge scores the CURRENT beam from a window; ours are
   1- and 5-step-ahead predictions under pass-grouped CV.
2. 3GPP Top-K/1 with additional measurement (TR 38.843): measure the K predicted beams,
   serve the strongest measured one. Reported for K = 1..4 (Rel-19 reports up to 4 beams)
   as hit rate (true best beam in the top K) and dB loss of the served beam.
3. Late fusion of the GPS model (tf_gps_*) and the camera model (tf_image_camprob_*),
   rule fixed before looking: arithmetic mean of the two softmax distributions, equal
   weights, same seed paired. Only the top-5 probabilities were saved, so each model's
   remaining mass is spread uniformly over its other 59 beams (an approximation).
   Compared with GPS alone and with the early-fusion model (tf_all_camprob_*) on dB loss
   and top-1, pass-bootstrap CI and sign-flip p as in the confirmatory analysis, but
   exploratory: no Holm correction, no claim attached.

    PYTHONPATH="src;scripts" python scripts/post_hoc_metrics.py 9 31 32 34 [33]
"""

import argparse
import json
from pathlib import Path

import numpy as np

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset
from beammgmt.data.splitting import kfold_indices
from compare_models import frame_db_loss, noise_floor, pass_stats

SC = {  # scenario: (dir, csv, frames-file pattern, label tag)
    "9": ("scenario9", "scenario9.csv", "outputs/crossval/rescored_v2g_{}_frames.npz", "v2g"),
    "31": ("scenario31", "scenario31_dev.csv", "outputs/crossval_s31/rescored_v2g_{}_frames.npz", "v2g"),
    "32": ("scenario32", "scenario32_dev.csv", "outputs/crossval_s32/rescored_conf_{}_frames.npz", "conf"),
    "33": ("scenario33", "scenario33_dev.csv", "outputs/crossval_s33/rescored_conf_{}_frames.npz", "conf"),
    "34": ("scenario34", "scenario34.csv", "outputs/crossval_s34/rescored_conf_{}_frames.npz", "conf"),
}
NB, SEEDS, FOLDS, DELTA = 64, 3, 5, 5.0


def full_probs(top5, top5p):
    """(N, 5) indices + probs -> (N, 64) with the leftover mass spread over the other beams."""
    p = np.repeat(((1.0 - top5p.sum(1)) / (NB - 5))[:, None], NB, axis=1)
    np.put_along_axis(p, top5.astype(int), top5p, axis=1)
    return p


def frame_metrics(top, target, powers):
    """Per-frame metrics for one seed's (N, >=4) ranked beam list."""
    top = top.astype(int)
    pen = np.minimum(np.abs(top[:, :3] - target[:, None]) / DELTA, 1.0)
    out = {"dba": 1.0 - np.minimum.accumulate(pen, axis=1).mean(1)}
    measured = np.where(powers > 0, powers, np.inf).min(axis=1, keepdims=True)
    pw = np.where(powers > 0, powers, measured)
    for k in range(1, 5):
        served = top[np.arange(len(top)), pw[np.arange(len(top))[:, None], top[:, :k]].argmax(1)]
        out[f"hit{k}"] = (top[:, :k] == target[:, None]).any(1).astype(float)
        out[f"db{k}"] = frame_db_loss(powers, served)
    return out


def persistence_top(ds, va):
    """Ranked list of the 'beam stays' baseline: last beam, then nearest neighbours (lower index first)."""
    last = ds.beams[ds.window_starts[va] + ds.seq_len - 1]
    dist = np.abs(np.arange(NB)[None, :] - last[:, None]) + np.arange(NB)[None, :] * 1e-4
    return np.argsort(dist, axis=1)[:, :5]


def run(n, rng):
    d, csv, pat, tag = SC[n]
    z = {}
    for part in "ab":
        f = np.load(pat.format(part))
        z.update({k: f[k] for k in f.files})
    gps, cam, early = f"tf_gps_{tag}", f"tf_image_camprob_{tag}", f"tf_all_camprob_{tag}"
    out = {"scenario": n, "horizons": {}}
    for h in (1, 5):
        ds = DeepSense6GBeamDataset(f"data/raw/deepsense6g/{d}", csv, seq_len=8, horizon=h, modalities=("beam",))
        folds = kfold_indices(ds, FOLDS, seed=0)
        rows = np.concatenate([ds.target_index[va] for _, va in folds])
        groups = np.concatenate([ds.group_ids[va] for _, va in folds])
        powers, target = ds.powers[rows], ds.beams[rows]
        snr = 10 * np.log10(np.maximum(ds.powers.max(1), 1e-12) / noise_floor(ds.powers))
        link = (powers.max(1) > 0) & (snr[rows] >= 3.0)
        labels = sorted({k.split(f"_h{h}_")[0] for k in z if f"_h{h}_f0_s0_top5" in k and not k.endswith("p")})
        per = {}  # label -> metric -> per-frame array (seed-averaged)
        for lab in labels + ["late_gps_cam", "persistence"]:
            acc = []
            for f, (_, va) in enumerate(folds):
                assert np.array_equal(z[f"h{h}_f{f}_rows"], ds.target_index[va]), f"S{n} h{h} fold {f}: rows differ"
                sel = slice(sum(len(v) for _, v in folds[:f]), sum(len(v) for _, v in folds[: f + 1]))
                if lab == "persistence":
                    tops = [persistence_top(ds, va)]
                elif lab == "late_gps_cam":
                    tops = []
                    for s in range(SEEDS):
                        k1, k2 = f"{gps}_h{h}_f{f}_s{s}", f"{cam}_h{h}_f{f}_s{s}"
                        p = 0.5 * full_probs(z[k1 + "_top5"], z[k1 + "_top5p"].astype(np.float64)) + 0.5 * full_probs(
                            z[k2 + "_top5"], z[k2 + "_top5p"].astype(np.float64))
                        tops.append(np.argsort(-p, axis=1)[:, :5])
                else:
                    tops = [z[f"{lab}_h{h}_f{f}_s{s}_top5"] for s in range(SEEDS)]
                    assert all(t.shape[0] == len(va) for t in tops)
                ms = [frame_metrics(t, target[sel], powers[sel]) for t in tops]
                acc.append({k: np.mean([m[k] for m in ms], 0) for k in ms[0]})
            per[lab] = {k: np.concatenate([a[k] for a in acc]) for k in acc[0]}
        res = {"frames": {"all": int(len(rows)), "link": int(link.sum())}, "models": {}, "late_fusion": []}
        for lab, m in per.items():
            res["models"][lab] = {st: {k: float(v[mask].mean()) for k, v in m.items()}
                                  for st, mask in (("all", np.ones(len(rows), bool)), ("link", link))}
        for other in (gps, early):
            for st, mask in (("all", np.ones(len(rows), bool)), ("link", link)):
                for metric, key in (("db", "db1"), ("top1", "hit1")):
                    diff = per["late_gps_cam"][key][mask] - per[other][key][mask]
                    obs, lo, hi, p, npass = pass_stats(diff, groups[mask], rng, n_boot=10000)
                    res["late_fusion"].append({"a": "late_gps_cam", "b": other, "stratum": st, "metric": metric,
                                               "diff": obs, "ci": [lo, hi], "p": p, "passes": npass})
        out["horizons"][str(h)] = res
        print(f"\n== S{n} h{h}  frames all {len(rows)}, link {link.sum()}")
        print(f"{'model':>24} | {'DBA':>5} | {'top-K hit K=1..4 (%)':>23} | {'served dB loss K=1..4 (link)':>29}")
        for lab in labels + ["late_gps_cam", "persistence"]:
            a, lk = res["models"][lab]["all"], res["models"][lab]["link"]
            hits = " ".join(f"{100 * a[f'hit{k}']:5.1f}" for k in range(1, 5))
            dbs = " ".join(f"{lk[f'db{k}']:6.3f}" for k in range(1, 5))
            print(f"{lab:>24} | {a['dba']:.3f} | {hits} | {dbs}")
        for r in res["late_fusion"]:
            if r["stratum"] == "link":
                print(f"  late_gps_cam - {r['b']:<20} link {r['metric']:>4}: {r['diff']:+.4f} "
                      f"[{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] p {r['p']:.4f} ({r['passes']} passes)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenarios", nargs="+", choices=list(SC))
    ap.add_argument("--out-dir", default="outputs/posthoc")
    args = ap.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for n in args.scenarios:
        res = run(n, rng)
        Path(args.out_dir, f"posthoc_s{n}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
