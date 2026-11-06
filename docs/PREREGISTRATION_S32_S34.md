# Pre-registration: confirmatory test on DeepSense 6G scenarios 32, 33, 34

Written 2026-11-07, before any model was trained or scored on S32, S33 or S34. The commit
that adds this file freezes the recipe, the configurations and the analysis
(`scripts/confirmatory_analysis.py`). Results go to `docs/CONFIRMATORY_RESULTS.md`. Any change
made after the first confirmatory model result exists is listed there as a deviation, with
its reason.

## Why

The audit (`docs/AUDIT_20261106.md`) showed that the S31 numbers were tuned on the same folds
they were reported on: recipe, epochs, fusion variants and baselines were all chosen by
looking at S31 cross-validation. S9 and S31 are development data. The claims are tested once
on three scenarios that have not been used for any model choice. Only descriptive statistics
of them have been looked at so far: row counts, pass counts, link fraction, base-station
positions.

| Scenario | CSV | Rows | Drive passes | Note |
|---|---|---|---|---|
| S32 | scenario32_dev.csv | 3235 | 15 | base station next to S33's (about 5 m) |
| S33 | scenario33_dev.csv | 3981 | 18 | about 81% of frames have a link |
| S34 | scenario34.csv | 4439 | 31 | separate site, about 70 m from S32/S33 |

S32 and S33 share a base-station site, so they are two drives in one environment, not two
independent environments.

## Frozen recipe (protocol v2 + budget grid, "v2g")

* 5-fold cross-validation grouped by drive pass (`kfold_indices(ds, 5, seed=0)`) × seeds 0, 1, 2;
  history 8 frames; horizons 1 and 5.
* Causal geometry GPS (`gps_mode="geo"`): interpolated fixes are replaced by constant-velocity
  extrapolation from earlier real fixes. Features are position and range over 50 m, bearing
  harmonics 1–32, displacement and a valid flag (18 dims).
* Pre-LN transformer encoder with a final LayerNorm, token LayerNorm, gradient clipping at 1.0.
* Nested epoch-budget selection: cosine schedules of 5, 10, 20, 40 and 80 epochs, each trained on
  the inner 85% of training passes (seed 0) and scored by cross-entropy on the other 15%
  (`inner_pass_split`, seed 1000 + fold). The lowest-loss budget is refit on all training
  passes for every seed. The outer fold chooses nothing. The grid gains 5 epochs over S31's
  (10/20/40/80), because 10 was the lowest-loss budget in most S31 beam-only folds. Selection
  still happens inside each training fold.
* Camera: ResNet-18 fine-tuned per outer fold with inner cross-fitting
  (`finetune_image_backbone_oof.py --logits-only`, 4 inner folds, 8 epochs). Log-probs over the
  64 beams are the camera token (`_camprob_oof_fold{k}`), so a training pass never sees camera
  outputs from a model trained on it.
* Configurations (`scripts/crossval.py --recipe v2 --budget-grid 5 10 20 40 80`):
  `tf_beam`, `tf_gps`, `lstm_beam` with label suffix `_conf`; `tf_image`, `tf_all`, `lstm_all`
  with `_camprob_conf`. `tf_all` = beam history + GPS + camera.
* BM-Case2 (`scripts/crossval_case2.py`, early-stopping v2 recipe as validated on S31): Set B
  = 8 or 16 uniformly spaced beams; inputs `rsrp`, `rsrp_gps`, `rsrp_gps_cam`; closed loop
  measures Set B + top-M predicted beams per step. Baselines: `setb_now` (fresh Set B sweep
  plus M neighbours of its peak) and `refine_now` (Set B + a ±r window around its peak,
  about 16 beams per step at K = 8). Per-frame files go to `frames_case2/` for pass-level tests.

## Metric, strata, test

* Primary metric: dB loss of the served beam against the best measured beam. Unmeasured beams
  count as the frame's weakest measured beam.
* Primary stratum: link frames, i.e. frames whose strongest beam is at least 3 dB over the
  scenario noise floor. The floor is the median over frames of each frame's 10th-percentile
  measured power.
* Paired test: per-frame difference A − B, seeds averaged per frame. 95% CI from a bootstrap
  over whole drive passes (10,000 resamples). p-value from a two-sided sign-flip permutation
  over passes (10,000 draws).
* The four primary tests per scenario are Holm-corrected together at α = 0.05.

## Primary hypotheses (horizon 1, link frames, dB loss)

| ID | A − B | Prediction from S31 dev (v2g) |
|---|---|---|
| P1 GPS | `tf_gps_conf` − `tf_beam_conf` | < 0 (S31: −0.028 dB, −30%, p = 0.0001) |
| P2 camera | `tf_all_camprob_conf` − `tf_gps_conf` | small; S31: −0.0035 dB (−5%), CI [−0.0069, −0.0007], p = 0.019 |
| P3 overhead, same beams | `c2_rsrp_gps_k8` M=2 − `setb_now_k8` M=2 (10 beams each) | < 0 (S31: −0.289 dB) |
| P4 overhead vs more beams | `c2_rsrp_gps_k8` M=2 (10 beams) − `refine_now_k8` (about 16 beams) | < 0 (S31: −0.031 dB, p = 0.002) |

Camera equivalence: the camera "adds nothing" on a scenario when P2's 95% CI lies inside
±10% of `tf_gps_conf`'s mean link dB loss.

## Decision rule across scenarios

* P1, P3, P4 are **confirmed** when Holm-significant in the predicted direction in at least 2 of
  the 3 scenarios and significant in the opposite direction in none. They are **refuted** when
  significant in the opposite direction in at least 2. Anything else is **inconclusive**.
* P2: **camera helps** when Holm-significant < 0 in at least 2 scenarios. **Camera adds
  nothing** when equivalent in at least 2 and significantly helpful in none. Anything else is
  inconclusive. The relative size, as a share of the GPS model's loss, is reported beside every
  verdict.
* The verdict reports that S32 and S33 share a site. A claim that holds only on S32 + S33 is
  reported as one environment.

## Secondary (reported, not corrected, not used for the verdict)

Horizon 5; the all-frames stratum; top-1 accuracy; `tf_image_camprob_conf` vs `tf_gps_conf`;
LSTM vs transformer; each model vs persistence; BM-Case2 with camera vs without, GPS vs
none, M = 1 and K = 16; per-scenario camera-only probe accuracy.

## Run order and integrity

1. Camera cross-fitting per scenario (`outputs/run_s3234_camera.ps1`, S32 in parallel via
   `outputs/run_s32_camera.ps1`). These steps do not use the beam models.
2. `outputs/run_confirm.ps1`: for each scenario, part a (beam/GPS models, which need no camera),
   then part b and BM-Case2 once that scenario's camera features exist. Then
   `rescore_checkpoints.py` and `confirmatory_analysis.py --scenario n`.
3. `confirmatory_analysis.py --combine 32 33 34` and `docs/CONFIRMATORY_RESULTS.md`.

Whatever the result, all of it is reported, including a refuted or inconclusive camera claim.
A crashed run is resumed with the same code and settings. That is not a deviation.
