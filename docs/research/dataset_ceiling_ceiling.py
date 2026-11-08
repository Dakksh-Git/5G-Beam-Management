"""Dataset-ceiling analysis (CPU, numpy/scipy only). Run from repo root with PYTHONPATH=src;scripts."""
import json, sys, numpy as np
from scipy.spatial import cKDTree
from beammgmt.data.deepsense6g import DeepSense6GBeamDataset, _relative_position_m
from beammgmt.data.splitting import kfold_indices
from rescore_checkpoints import noise_floor
from compare_models import frame_db_loss

SC = {"S9": ("scenario9", "scenario9.csv"), "S31": ("scenario31", "scenario31_dev.csv"), "S32": ("scenario32", "scenario32_dev.csv"),
      "S33": ("scenario33", "scenario33_dev.csv"), "S34": ("scenario34", "scenario34.csv")}
OUT = {}


def floored(powers):
    meas = np.where(powers > 0, powers, np.inf).min(axis=1, keepdims=True)
    return np.where(powers > 0, powers, meas)


def gaps(powers, mask):
    srt = np.sort(floored(powers), axis=1)[:, ::-1]
    return (10 * np.log10(srt[:, 0] / srt[:, 1]))[mask]


def vote(tree, trlab, q, k):
    dist, ix = tree.query(q, k=k)
    if k == 1:
        dist, ix = dist[:, None], ix[:, None]
    lab = trlab[ix]
    w = 1.0 / (dist + 0.25)
    sc = np.zeros((len(q), 64))
    np.add.at(sc, (np.repeat(np.arange(len(q)), ix.shape[1]), lab.ravel()), w.ravel())
    return sc


def run(name):
    d, csv = SC[name]
    R = {}
    ds1 = DeepSense6GBeamDataset(f"data/raw/deepsense6g/{d}", csv, seq_len=8, horizon=1, modalities=("beam",))
    pw, beams = ds1.powers, ds1.beams
    floor = noise_floor(pw)
    snr = 10 * np.log10(np.maximum(pw.max(1), 1e-12) / floor)
    link_all = (pw.max(1) > 0) & (snr >= 3.0)
    seq = ds1.seq_index
    cnt = np.unique(seq, return_counts=True)[1]
    R["n_frames"] = int(len(beams)); R["n_passes"] = int(len(cnt)); R["frames_per_pass_median"] = float(np.median(cnt))
    R["noise_floor"] = floor; R["frac_link_all_frames"] = float(link_all.mean()); R["frac_nolink"] = float(1 - link_all.mean())
    R["n_distinct_best_beams_link"] = int(len(np.unique(beams[link_all])))
    # 1. ambiguity over all link frames
    g = gaps(pw, link_all)
    R["ambiguity"] = {f"gap<={t}dB": float((g <= t).mean()) for t in (0.5, 1, 3)}
    R["ambiguity"]["median_gap_db"] = float(np.median(g))
    second = np.argsort(-floored(pw), axis=1)[:, 1]
    R["loss_always_2nd_db_link"] = float(frame_db_loss(pw, second)[link_all].mean())
    R["frac_2nd_adjacent_beam"] = float((np.abs(second - beams) == 1)[link_all].mean())
    R["frac_2nd_within2beams"] = float((np.abs(second - beams) <= 2)[link_all].mean())
    # 2. jitter
    pos = _relative_position_m(ds1.ue_positions, ds1.bs_position)
    same = seq[1:] == seq[:-1]
    disp = np.linalg.norm(pos[1:] - pos[:-1], axis=1)
    R["speed_m_per_frame_pcts(10,50,90)"] = np.percentile(disp[same], [10, 50, 90]).tolist()
    both = same & link_all[1:] & link_all[:-1]
    pj = np.abs(10 * np.log10(np.maximum(pw[1:].max(1), 1e-12) / np.maximum(pw[:-1].max(1), 1e-12)))
    for thr in (0.02, 0.05, 0.1):
        m = both & (disp < thr)
        if m.sum() > 20:
            ch = beams[1:][m] != beams[:-1][m]
            R[f"still<{thr}m"] = {"n": int(m.sum()), "beam_changes": float(ch.mean()),
                                  "mean_abs_beamchange_when_changed": float(np.abs(beams[1:][m][ch] - beams[:-1][m][ch]).mean()) if ch.any() else 0.0,
                                  "best_power_jitter_db_median": float(np.median(pj[m])), "p90": float(np.percentile(pj[m], 90))}
        else:
            R[f"still<{thr}m"] = {"n": int(m.sum())}
    R["consec_link_beam_change_rate"] = float((beams[1:][both] != beams[:-1][both]).mean())
    R["consec_link_|dbeam|_pcts(50,90,99)"] = np.percentile(np.abs(beams[1:][both] - beams[:-1][both]), [50, 90, 99]).tolist()
    R["consec_best_power_jitter_db_median"] = float(np.median(pj[both]))
    R["gps_step_zero_frac"] = float((disp[same] == 0).mean())
    # 3 + 4 per horizon
    for h in (1, 5):
        ds = DeepSense6GBeamDataset(f"data/raw/deepsense6g/{d}", csv, seq_len=8, horizon=h, modalities=("beam",))
        folds = kfold_indices(ds, 5, seed=0)
        tgt, cur = ds.target_index, ds.window_starts + 7
        vel = np.zeros_like(pos); vel[1:] = pos[1:] - pos[:-1]; vel[1:][~same] = 0
        H = {"windows": int(len(tgt))}
        H["per_fold"] = [{"train_windows": int(len(tr)), "val_windows": int(len(va)), "train_passes": int(len(np.unique(ds.group_ids[tr]))),
                          "val_passes": int(len(np.unique(ds.group_ids[va])))} for tr, va in folds]
        unseen_cls, unseen_frames, unseen_link = [], [], []
        keys = ("persist", "knn1_cur", "knn15_cur", "knn15_curvel", "knn15_tgtpos_oracle", "radius_mode_tgtpos")
        acc = {k: [] for k in keys}; dbl = {k: [] for k in keys}
        top3 = {k: [] for k in ("knn15_cur", "knn15_tgtpos_oracle")}
        linkm, rows, agree = [], [], []
        for f, (tr, va) in enumerate(folds):
            trb, vab = beams[tgt[tr]], beams[tgt[va]]
            lk = link_all[tgt[va]]
            seen = np.isin(vab, np.unique(trb))
            unseen_cls.append(int(len(set(np.unique(vab[lk])) - set(np.unique(trb)))))
            unseen_frames.append(float((~seen).mean())); unseen_link.append(float((~seen)[lk].mean()))
            linkm.append(lk); rows.append(tgt[va])
            res = {"persist": beams[tgt[va] - h]}
            sc3 = {}
            feats = {"knn1_cur": (lambda i: pos[cur[i]], 1), "knn15_cur": (lambda i: pos[cur[i]], 15),
                     "knn15_curvel": (lambda i: np.hstack([pos[cur[i]], 8.0 * vel[cur[i]]]), 15)}
            for key, (fe, k) in feats.items():
                sc = vote(cKDTree(fe(tr)), trb, fe(va), k)
                res[key] = sc.argmax(1)
                if key == "knn15_cur":
                    sc3[key] = np.argsort(-sc, 1)[:, :3]
            tree = cKDTree(pos[tgt[tr]])
            sc = vote(tree, trb, pos[tgt[va]], 15)
            res["knn15_tgtpos_oracle"] = sc.argmax(1); sc3["knn15_tgtpos_oracle"] = np.argsort(-sc, 1)[:, :3]
            nb = tree.query_ball_point(pos[tgt[va]], r=1.5)
            rm = np.empty(len(va), int); ag = np.full(len(va), np.nan)
            for j, lst in enumerate(nb):
                if len(lst) == 0:
                    rm[j] = res["knn15_tgtpos_oracle"][j]; continue
                rm[j] = np.bincount(trb[lst], minlength=64).argmax(); ag[j] = (trb[lst] == vab[j]).mean()
            res["radius_mode_tgtpos"] = rm; agree.append(ag)
            for k_ in keys:
                acc[k_].append(res[k_] == vab); dbl[k_].append(frame_db_loss(pw[tgt[va]], res[k_]))
            for k_ in top3:
                top3[k_].append((sc3[k_] == vab[:, None]).any(1))
        lk = np.concatenate(linkm); allrows = np.concatenate(rows)
        H["unseen_beam_classes_in_val_per_fold(link frames)"] = unseen_cls
        H["frac_val_frames_unseen_best_beam(all)"] = float(np.mean(unseen_frames)); H["frac_val_link_frames_unseen"] = float(np.mean(unseen_link))
        H["frac_link_val_frames"] = float(lk.mean())
        H["top1_all"] = {k: float(np.concatenate(v).mean()) for k, v in acc.items()}
        H["top1_link"] = {k: float(np.concatenate(v)[lk].mean()) for k, v in acc.items()}
        H["db_link"] = {k: float(np.concatenate(v)[lk].mean()) for k, v in dbl.items()}
        H["top3_all"] = {k: float(np.concatenate(v).mean()) for k, v in top3.items()}
        ag = np.concatenate(agree)
        H["same_spot_1.5m_other_passes_agreement_link"] = float(np.nanmean(ag[lk]))
        H["frac_link_frames_with_other_pass_neighbour_1.5m"] = float(np.mean(~np.isnan(ag[lk])))
        g = gaps(pw[allrows], lk)
        H["ambig_eval_link"] = {f"gap<={t}dB": float((g <= t).mean()) for t in (0.5, 1, 3)}
        lc = {}
        rng = np.random.default_rng(0)
        for frac in (0.25, 0.5, 1.0):
            t1, db, ll = [], [], []
            for tr, va in folds:
                ps = np.unique(ds.group_ids[tr]); keep = rng.choice(ps, max(2, int(round(frac * len(ps)))), replace=False)
                trs = tr[np.isin(ds.group_ids[tr], keep)]
                sc = vote(cKDTree(pos[cur[trs]]), beams[tgt[trs]], pos[cur[va]], 15)
                pr = sc.argmax(1)
                t1.append(pr == beams[tgt[va]]); db.append(frame_db_loss(pw[tgt[va]], pr)); ll.append(link_all[tgt[va]])
            t1, db, ll = map(np.concatenate, (t1, db, ll))
            lc[str(frac)] = {"top1_all": float(t1.mean()), "top1_link": float(t1[ll].mean()), "db_link": float(db[ll].mean())}
        H["knn15_cur_learning_curve"] = lc
        R[f"h{h}"] = H
    return R


if __name__ == "__main__":
    names = sys.argv[1:] or list(SC)
    for n in names:
        OUT[n] = run(n); print(n, "done", flush=True)
        json.dump(OUT, open("outputs/research/dataset_ceiling/results_%s.json" % ("_".join(names)), "w"), indent=1)
