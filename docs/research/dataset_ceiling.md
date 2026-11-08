# Dataset ceiling: how predictable is the beam task from the raw data? (exploratory, 2026-11-08)

Script: `outputs/research/dataset_ceiling/ceiling.py`; raw numbers: `outputs/research/dataset_ceiling/results_S9_S31_S32_S33_S34.json`.
CPU only, numpy/scipy, no training. No tracked file touched. Reuses `noise_floor`, `frame_db_loss`, link = best-beam SNR >= 3 dB over the noise floor, `kfold_indices(ds, 5, seed=0)` (pass-grouped), `seq_len=8`. Persistence and the model numbers reproduce `docs/CONFIRMATORY_RESULTS.md` (e.g. persistence top-1 22.7/37.5/38.8/39.7/39.4 for S9/S31/S32/S33/S34 at h=1), so the frame sets are the same.

## Definitions (exact)
* Ambiguity: per link frame, gap = 10log10(P_best / P_2nd), unmeasured (0) beams floored at the frame's minimum measured power. "Always 2nd best" loss = `frame_db_loss` of the 2nd-ranked beam, mean over link frames.
* Still frames: consecutive frames in one pass, both link frames, GPS displacement < 0.02 / 0.05 m. "Beam change" = fraction where the argmax beam differs between the two frames (this is a repeat measurement of an almost unchanged state).
* Baselines, trained on each fold's train windows only, scored on that fold's held-out passes, pooled over folds (all frames = every held-out window target, as in the docs; link = link frames only):
  * `persist`: beam at t predicts t+h.
  * `knn15_cur`: 15-NN (inverse-distance weights 1/(d+0.25 m)) vote over GPS position (metres E/N of the BS) at the last observed frame t, label = best beam at t+h. `knn15_curvel` adds the last-step velocity (x8). `knn1_cur`: 1-NN.
  * `knn15_tgtpos_oracle`: same lookup but using the position AT t+h, which no real predictor has at h >= 1. It approximates "how well does position alone determine the beam" (a same-spot-other-passes lookup).
  * Same-spot agreement: over train-pass frames within 1.5 m of a held-out link frame's position, the mean fraction sharing its best beam. `radius_mode`: predict the mode of those neighbours.
* Caveat: GPS here is the raw fix (no causal/interpolation handling, S31 has interpolated fixes). kNN in metres is a simple baseline, NOT a true ceiling (see S34 below, where tf_gps beats it).

## 1. Beam ambiguity (all link frames)
| | S9 | S31 | S32 | S33 | S34 |
|---|---|---|---|---|---|
| gap <= 0.5 dB | 80.0% | 98.7% | 99.6% | 99.6% | 99.7% |
| gap <= 1 dB | 95.0% | 100% | 100% | 100% | 100% |
| gap <= 3 dB | 100% | 100% | 100% | 100% | 100% |
| median gap (dB) | 0.215 | 0.078 | 0.070 | 0.049 | 0.042 |
| link dB loss of always picking 2nd best | 0.315 | 0.110 | 0.101 | 0.075 | 0.064 |
| 2nd best is adjacent beam (+-1) | 88% | 92% | 91% | 86% | 82% |
| 2nd best within +-2 beams | 97% | 99% | 98% | 97% | 96% |

On S31-S34 the 1st and 2nd beams differ by well under 0.1 dB at the median, so top-1 labels are close to a coin flip between adjacent beams. S9 is less ambiguous (median 0.215 dB).

## 2. Label / measurement noise
| | S9 | S31 | S32 | S33 | S34 |
|---|---|---|---|---|---|
| frames, passes (median frames/pass) | 5964, 136 (43) | 7012, 52 (124) | 3235, 15 (184) | 3981, 18 (190) | 4439, 31 (130) |
| no-link frames | 7.8% | 80.6% | 64.2% | 19.0% | 11.0% |
| best beam changes, consecutive link frames | 75% | 58% | 55% | 56% | 59% |
| ...median abs jump in beam index | 1 | 1 | 1 | 1 | 1 |
| median best-power jitter, consecutive link frames (dB) | 0.84 | 0.36 | 0.28 | 0.19 | 0.15 |
| still < 0.02 m: n frame pairs, best beam changes | 2 | 5 | 112, 30% | 392, 30% | 156, 62% |
| still < 0.05 m: n, best beam changes | 3 | 5 | 156, 33% | 456, 30% | 221, 60% |
| still < 0.05 m: median power jitter dB (p90) | n/a | n/a | 0.10 (0.36) | 0.07 (0.50) | 0.06 (0.23) |

Reading: with the vehicle essentially stopped (S32-S34 only; S9/S31 have none), the argmax beam still changes between consecutive frames in 30% (S32, S33) to 60% (S34) of cases, always by about one beam. The power itself jitters by only 0.06-0.10 dB (median). So the top-1 label has a measurement-noise component of this size. If the stopped frames are representative, two repeat measurements of the same state agree on the best beam only ~70% (S32/S33) or ~40% (S34) of the time, which bounds any predictor's top-1 to roughly that level or somewhat above (a Bayes classifier can beat the pairwise agreement rate, so this is an indication, not a strict bound; stopped frames may sit at special positions). Note S34 looks noisier than S32/S33.

## 3. Cross-pass baselines vs our models (pass-grouped 5-fold, h=1)
Top-1 %, all frames (docs convention). Our rows are copied from `docs/CONFIRMATORY_RESULTS.md`.
| | S9 | S31 | S32 | S33 | S34 |
|---|---|---|---|---|---|
| persistence (reproduced) | 22.7 | 37.5 | 38.8 | 39.7 | 39.4 |
| kNN-15 GPS(t) | 30.6 | 48.8 | 44.3 | 44.9 | 39.7 |
| kNN-15 GPS(t)+velocity | 31.6 | 49.0 | 44.5 | 44.5 | 37.9 |
| kNN-15 at position(t+h) (oracle) | 31.1 | 48.5 | 46.8 | 45.9 | 40.8 |
| same-spot mode (<=1.5 m, other passes) | 30.0 | 47.8 | 45.7 | 46.3 | 38.0 |
| **tf_gps** | 34.6 | 51.5 | 48.1 | 48.7 | 47.1 |
| tf_beam | 53.9 | 45.7 | 38.2 | 41.3 | 40.0 |
| tf_all_camprob | 57.2 | 51.3 | 45.0 | 47.0 | 44.4 |

Link frames only, top-1 %: kNN-15 GPS(t) 30.8 / 56.4 / 52.2 / 49.0 / 40.7; oracle-position kNN 31.2 / 56.0 / 54.7 / 49.8 / 42.2 (S9/S31/S32/S33/S34).
Link dB loss h=1: persistence 0.917/0.155/0.136/0.119/0.097; kNN-15 GPS(t) 1.54/0.075/0.095/0.086/0.133; tf_gps 1.381/0.065/0.076/0.083/0.064.
Top-3 %, all frames: kNN-15 GPS(t) 58.3/83.2/81.3/78.8/76.0 vs tf_gps 64.0/86.8/85.8/83.6/86.2.
Same-spot agreement (mean fraction of other-pass frames within 1.5 m with the same best beam, link frames): S9 16%, S31 33%, S32 35%, S33 35%, S34 28%. Almost every frame has such a neighbour (99-100%).
h=5: kNN-15 GPS(t) all-frames top-1 29.2/46.6/35.5/43.1/30.7; velocity variant 31.6/48.7/40.7/42.9/37.0; oracle-position 31.2/48.9/46.8/46.2/40.9; tf_gps 33.4/51.0/42.4/45.9/41.5; persistence 1.9/21.1/28.1/29.4/23.5.

## 4. Data size and coverage
* Held-out passes per fold: S9 27-28 of 136; S31 10-11 of 52; S32 3 of 15; S33 3-4 of 18; S34 6-7 of 31. Train passes per fold: 109 / 41-42 / 12 / 14-15 / 24-25. Fold windows: S32 val folds range 311-783 windows (3 passes each), so per-fold numbers on S32/S33 rest on 3-4 drives.
* Beam-class coverage is not a problem: fraction of held-out frames whose best beam never occurs in that fold's training windows is <= 0.09% in all scenarios (0 to 1 unseen class per fold).
* Learning curve of the kNN-15 baseline (fraction of train passes used, link-frame top-1 / link dB, h=1): S32 44.7/0.217 -> 49.4/0.113 -> 52.2/0.095 (25/50/100%); S33 45.5/0.128 -> 47.5/0.104 -> 49.0/0.086; S34 35.2/0.251 -> 35.7/0.289 -> 40.7/0.133; S31 51.4/0.109 -> 55.3/0.084 -> 56.4/0.075; S9 30.6/1.54 -> 31.7/1.51 -> 30.8/1.54 (flat). Still rising at 100% on S32-S34, saturated on S9.

## Interpretation (separate from the measurements)
1. Top-1 is a weak target on S31-S34. The best beam beats the 2nd by a median 0.04-0.08 dB, the 2nd is almost always an adjacent beam, and with the vehicle stopped the argmax still flips 30-60% of the time. Always picking the 2nd best costs only 0.06-0.11 dB, and our tf_gps link loss is already 0.064-0.083 dB. A large share of the remaining top-1 error (~50%) is therefore not recoverable by any model; it is label noise among near-tied adjacent beams. Link dB loss and top-K are the meaningful metrics.
2. Position alone does not determine the beam. Drives through the same spot (<=1.5 m) agree on the best beam only 28-35% of the time (16% on S9), and a mode lookup of those drives reaches 46-52% top-1 (link). So a GPS-only model near 47-49% top-1 is near what a same-spot lookup gives; tf_gps already matches or exceeds our simple lookup baselines on every scenario (and by a wide margin on S34: 47.1 vs 38-41), so it is likely at or near the GPS-only limit on S31-S33, with the caveat that the kNN is a weak baseline and not a proved ceiling.
3. S9 is different: GPS carries little (kNN 31%, tf_gps 34.6%), the argmax beam moves 1 index per frame (75% change rate, vehicle 0.4 m/frame, only 80% of frames with a < 0.5 dB gap), and beam history (53.9%) and camera (57%) help a lot. Whatever the ceiling there, it is above what GPS can give, and tf_beam/camera models have not been shown to be at one.
4. Data size does matter on S32-S34: the baseline still improves with more passes (S34 link dB 0.25 -> 0.13 from 25% to 100% of train passes) with only 12-25 train passes per fold. So S32-S34 results are data-limited, and model comparisons there carry large pass-level variance. Unseen beams are not an issue.
5. Net: for GPS-only, the dataset (near-tied adjacent beams, label noise, position non-determinism across drives) imposes a top-1 ceiling around 50% (all frames) / ~55% (link) that tf_gps is within a few points of; the headroom is in top-K/dB-loss-aware use, and in non-GPS information (beam history/camera) where it adds something, not in a better GPS model. This is a statement about the simple baselines I computed; I did not compute a Bayes-optimal bound, and the still-frame noise estimate rests on 112-392 frame pairs from 3 scenarios.
