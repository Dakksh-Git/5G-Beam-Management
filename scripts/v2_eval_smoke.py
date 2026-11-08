"""Smoke test of the v2 evaluation harness on S34, horizon 1, against saved v1 predictions.

Reads the v1 per-frame predictions (rescored_conf_a_frames.npz, label tf_gps_conf: top-5 beams
per frame, 3 seeds, 5 pass-grouped folds), rebuilds the same fold/row logic as
compare_models.per_frame_scores, prints the overhead curve and TR 38.843 KPIs next to the
baselines, and asserts that link-frame top-1 and dB loss agree with v1.

    PYTHONPATH=src;scripts python scripts/v2_eval_smoke.py [--data-root DIR] [--frames NPZ]
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset
from beammgmt.data.splitting import kfold_indices
from beammgmt.v2.eval import baselines as Bs
from beammgmt.v2.eval import metrics as M
from beammgmt.v2.eval import report
from compare_models import per_frame_scores

LABEL, H, FOLDS, SEEDS, SEQ = "tf_gps_conf", 1, 5, 3, 8
KS = (1, 2, 3, 4, 5, 8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario-dir", default=r"C:\5G-Beam-Management\data\raw\deepsense6g\scenario34")
    ap.add_argument("--frames", default=r"C:\5G-Beam-Management\outputs\crossval_s34\rescored_conf_a_frames.npz")
    ap.add_argument("--cache-dir", default=str(Path(tempfile.gettempdir()) / "v2_eval_smoke_cache"))
    args = ap.parse_args()

    ds = DeepSense6GBeamDataset(args.scenario_dir, "scenario34.csv", seq_len=SEQ, horizon=H, modalities=("beam", "gps"),
                                cache_dir=args.cache_dir)
    npz = np.load(args.frames)
    folds = kfold_indices(ds, FOLDS, seed=0)
    for f, (_, va) in enumerate(folds):
        assert np.array_equal(npz[f"h{H}_f{f}_rows"], ds.target_index[va]), f"fold {f} rows differ"

    floor = M.noise_floor(ds.powers)  # whole scenario, NaN->0 powers as in v1
    ranks = {"tf_gps (v1 saved)": [], "full sweep": [], "sample-and-hold/hold+local": [], "hierarchical 8+8": [],
             "GPS k-NN": [], "grad. boosting (gps+last beam)": []}
    seed_ranks, _rows, groups, pw, folds_id = [], [], [], [], []
    last_gps = ds.gps_features[ds.window_starts + SEQ - 1]
    first_gps = ds.gps_features[ds.window_starts]
    last_beam = ds.sequences[:, SEQ - 1]
    feats = np.hstack([last_gps, last_gps - first_gps, last_beam[:, None]])
    for f, (tr, va) in enumerate(folds):
        tgt = ds.target_index[va]
        pw.append(ds.powers[tgt]); groups.append(ds.group_ids[va]); folds_id.append(np.full(len(va), f))
        seed_ranks.append([npz[f"{LABEL}_h{H}_f{f}_s{s}_top5"] for s in range(SEEDS)])
        ranks["full sweep"].append(Bs.full_sweep_ranking(ds.powers[tgt]))
        ranks["sample-and-hold/hold+local"].append(Bs.hold_ranking(last_beam[va], 64))
        ranks["hierarchical 8+8"].append(Bs.hierarchical_search(ds.powers[tgt], groups=8).ranking)
        knn = Bs.GpsKnn(k=15).fit_on_passes(last_gps[tr], ds.beams[ds.target_index[tr]], ds.group_ids[tr], np.unique(ds.group_ids[tr]))
        ranks["GPS k-NN"].append(M.rank_from_scores(knn.predict_scores(last_gps[va], ds.group_ids[va]), 16))
        gb = Bs.gradient_boosting_scores(feats[tr], ds.beams[ds.target_index[tr]], feats[va])
        ranks["grad. boosting (gps+last beam)"].append(M.rank_from_scores(gb, 16))
        print(f"fold {f} done", flush=True)
    powers = np.concatenate(pw)
    gid = np.concatenate(groups)
    link = M.link_mask(powers, floor=floor)
    print(f"S34 h{H}: {len(powers)} frames, {len(np.unique(gid))} passes, link-present {link.mean():.1%}, "
          f"invalid(all-zero) frames {int((~M.valid_frames(powers)).sum())}")

    # v1 model: top-5 per seed; metrics averaged over seeds per frame (as v1 does)
    seeds_cat = [np.concatenate([seed_ranks[f][s] for f in range(FOLDS)]) for s in range(SEEDS)]
    loss_seed = lambda k: np.mean([M.served_loss_db(powers, r, k) for r in seeds_cat], axis=0)  # noqa: E731
    top1_seed = np.mean([M.topk_hit(powers, r, 1) for r in seeds_cat], axis=0)

    # agreement with v1 compare_models.per_frame_scores (same dataset/folds/seeds)
    cache, g1, link1, _ = per_frame_scores(args.scenario_dir, "scenario34.csv", H, {LABEL: npz}, SEEDS, FOLDS, SEQ, dataset=ds)
    assert np.array_equal(g1, gid) and np.array_equal(link1, link), "link mask / pass ids differ from v1"
    np.testing.assert_allclose(top1_seed, cache[LABEL]["top1"], atol=1e-12)
    np.testing.assert_allclose(loss_seed(1), cache[LABEL]["db"], atol=1e-5)  # v1 computes in float32
    t1, db1 = top1_seed[link].mean() * 100, loss_seed(1)[link].mean()
    print(f"v1 agreement OK: tf_gps link top-1 {t1:.2f}% (v1 docs: 48.65%), link dB loss {db1:.4f}")
    assert abs(t1 - 48.654) < 0.01, t1

    ref = M.overhead_curve(powers, seeds_cat[0], KS[:5], link)  # shape check only
    assert len(ref) == 5
    print("\n== overhead curve on link frames: mean dB loss (top-K hit %) ; overhead reduction 1-K/64 ==")
    header = f"{'predictor':34}" + "".join(f"  K={k:<2} ({1 - k / 64:.0%})" .rjust(18) for k in KS)
    print(header)
    line = f"{'tf_gps v1 (mean of 3 seeds)':34}"
    for k in KS:
        if k <= 5:
            hit = np.mean([M.topk_hit(powers, r, k) for r in seeds_cat], axis=0)[link].mean() * 100
            line += f"{loss_seed(k)[link].mean():10.3f} ({hit:4.1f}%)".rjust(18)
        else:
            line += "n/a (top-5 saved)".rjust(18)
    print(line)
    for name in ["full sweep", "sample-and-hold/hold+local", "hierarchical 8+8", "GPS k-NN", "grad. boosting (gps+last beam)"]:
        rk = np.concatenate(ranks[name])
        line = f"{name:34}"
        for k in KS:
            if k > rk.shape[1]:
                line += "n/a".rjust(18)
                continue
            r = M.overhead_curve(powers, rk, (k,), link)[0]
            line += f"{r['mean_db_loss']:10.3f} ({r['topk_hit'] * 100:4.1f}%)".rjust(18)
        print(line)
    print(f"(hierarchical row is K-independent: it always measures {Bs.hierarchical_cost(64, 8)} beams (8 wide + 8 narrow) = 75% reduction; "
          f"hold+local K=3,5,9 are the 3rd/5th columns)")

    print("\n== TR 38.843 KPIs of the top-1 beam, link frames ==")
    entries = {n: np.concatenate(v) for n, v in ranks.items() if n != "tf_gps (v1 saved)"}
    entries["tf_gps v1 (seed 0)"] = seeds_cat[0]
    kp = report.kpi_table(entries, powers, link, ks=(1,))
    cols = ["model", "top1", "margin_1db", "within_0.25db", "within_0.5db", "avg_l1_rsrp_diff_db", "power_ratio"]
    print(report.to_markdown(kp[cols]))
    print("\nOK")


if __name__ == "__main__":
    main()
