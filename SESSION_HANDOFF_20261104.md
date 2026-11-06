# Session Handoff — 2026-11-04 (audit + resume)

Major Project 1: Transformer-Based Predictive Beam Management for 5G-Advanced mmWave MIMO.
Repo `C:\5G-Beam-Management`, branch `deepsense6g-multimodal` (no remote).
**Supersedes `SESSION_HANDOFF_20260930_B.md`** for current state; that file is still the
reference for everything up to 2026-09-30 (data facts, methodology fixes, demo plan).

Nothing from this session is committed yet (the user has not asked for a commit).

---

## 0. TL;DR

- Audited the code, data, results and docs. **All 259 saved cross-validation runs
  reproduce exactly** (reloaded checkpoints give the stored top-1 with 0 samples of
  drift), and the 2026-09-30 results table is correct.
- Added the **3GPP TR 38.843 KPIs** (average L1-RSRP difference in dB, top-1 within
  1 dB) and a **constant-velocity extrapolation baseline**; re-scored every run without
  retraining -> `outputs/crossval/results_v2.jsonl`.
- Added an **overhead evaluation** (measure only the top-K predicted beams): at 5 steps
  ahead the transformer needs 4 of 64 beams (94% less sweep) for 0.06 dB mean loss.
- **Camera question, evidence now in:** a linear probe confirms the stacking
  hypothesis — fine-tuned features of the backbone's own training passes are ~26
  points easier than held-out ones (5/5 folds); frozen features show no gap. Decision
  is still the user's (section 6).
- **Radar** built end to end (range-angle maps per arXiv:2111.09676, conv encoder,
  4th modality in both models); the radar clearly sees the car (peak angle vs best
  beam Spearman 0.92). **Radar cross-validation is RUNNING** (detached, ~3.5-4 h from
  11:16), then **soft-label cross-validation** starts automatically (~1 h).
- 3 report figures in `docs/figures/`. Tests 41 -> 58, all pass.

## 1. Audit findings

| # | Finding | Severity | Status |
|---|---|---|---|
| A1 | 2026-09-30 results reproduce from checkpoints, 0-sample drift on all 259 runs | — (good) | verified |
| A2 | Only "repeat last beam" was a non-learned floor; at 5 steps it is 1.9% top-1, so it said nothing about whether models beat simple kinematics | medium | fixed: `linear` baseline (fit length chosen on training windows per fold). It scores 29.3% / 13.0% top-1; models beat it by +24 / +32 points, 5/5 folds |
| A3 | No 3GPP dB KPIs, though RESEARCH/synopsis promise them | medium | fixed: `rsrp_diff_db`, `within_1db` in every record |
| A4 | Scenario 9 power vectors: median sample has **4 beams within 1 dB** and 7 within 3 dB of the best (16-element array, 4x over-sampled codebook); dynamic range only ~10 dB over a noise floor (~0.008). Top-1 is largely label noise between near-equal beams; "within 1 dB" is lenient on this codebook | high (interpretation) | documented (figure `beam_width`); soft-label experiment queued (section 5) |
| A5 | Fine-tuned camera features: stacking confirmed by linear probe (section 6) | high | evidence gathered; decision open |
| A6 | Published Scenario 9 results (arXiv:2111.09676, 2509.11419) use random splits of overlapping windows and select checkpoints on the test split — not comparable to our grouped CV; ours are at least competitive | info | written into RESEARCH.md section 8 |
| A7 | `requirements.txt` said `DeepMIMO>=3.0` but the code uses the v4 API | low | fixed (`>=4.0`); added `requirements-lock.txt` (pip freeze) |
| A8 | `.gitignore` listed `configs/config.yaml`, which is tracked and required | low | line removed |
| A9 | DeepMIMO codebook called "DFT" but angles are uniform in degrees, not in sin(angle) | low | docstring corrected; labels unchanged so earlier DeepMIMO numbers stay valid |
| A10 | GPS standardisation and radar standardisation use statistics over all samples (no labels) | low | documented; matters only for the unseen-scenario test later — compute stats on the training scenario then |
| A11 | Confidence-adaptive sweeping is not better than fixed top-K at equal mean K (e.g. 5 steps: adaptive K=4.48 -> 0.04 dB vs fixed K=4 0.06 dB / K=5 0.03 dB) | info | honest negative result; keep in report |

## 2. Code added / changed this session

| File | What |
|---|---|
| `src/beammgmt/eval/metrics.py` | `linear_extrapolation_logits`, `rsrp_difference_db`, `within_db_rate` |
| `src/beammgmt/eval/protocol.py` (new) | shared `CONFIGS` (now incl. 6 radar configs), `METRICS`, `build_model`, `score`, `fit_linear_baseline` |
| `src/beammgmt/eval/overhead.py` (new) | `served_loss_db`, `adaptive_sweep_size`, `overhead_curve` |
| `src/beammgmt/data/radar.py` (new) | `range_angle_map`, `range_velocity_map`, `log_compress` |
| `src/beammgmt/data/deepsense6g.py` | `radar` modality (+ `radar_feature_path`), `power_soft_targets`, `WindowBatches(soft_tau_db=...)` |
| `src/beammgmt/models/layers.py` | `RadarEncoder` (2 conv+pool stages, 16 angle-column tokens with the range profile inside) |
| `src/beammgmt/models/multimodal.py`, `lstm.py` | radar modality in both models |
| `scripts/crossval.py` | uses protocol module; `linear` baseline per fold; loads only needed modalities; `--soft-tau-db`; default results file now `results_v2.jsonl`; new pairs |
| `scripts/rescore_crossval.py` (new) | re-score saved checkpoints with current metrics + reproduction check |
| `scripts/extract_radar_features.py` (new) | -> `data/processed/deepsense6g/scenario9_radar_ra64_r128.npy` (5964, 128, 64) fp16, 98 MB, ~6.5 min |
| `scripts/probe_image_features.py` (new) | camera stacking diagnostic |
| `scripts/overhead_curve.py` (new) | -> `outputs/crossval/overhead.json` |
| `scripts/make_figures.py` (new) | -> `docs/figures/{overhead_curve,beam_width,radar_input}.{png,pdf}` |
| tests | `test_radar.py`, `test_overhead.py` (new); radar/soft/metric tests added. **58 pass** |
| docs | `RESEARCH.md` section 8 (sources read today); this handoff |

## 3. Results (DeepSense6G Scenario 9, 5-fold by pass x 3 seeds, last epoch)

`python scripts/crossval.py --summarize` prints the full tables. New columns:

| Input, model | 1 step: top-1 | dB loss | within 1 dB | 5 steps: top-1 | dB loss | within 1 dB |
|---|---|---|---|---|---|---|
| Persistence | 22.7% | 0.89 | 67.8% | 1.9% | 5.83 | 4.6% |
| Constant-velocity extrapolation | 29.3% | 0.65 | 83.3% | 13.0% | 2.59 | 47.8% |
| Beam, LSTM | 53.8% | 0.23 | 94.0% | 44.1% | 0.54 | 83.6% |
| Beam, transformer | 53.6% | 0.22 | 94.0% | 44.9% | 0.48 | 85.2% |
| GPS, transformer | 34.6% | 1.40 | 67.5% | 33.7% | 1.62 | 64.0% |
| Camera, LSTM | 52.8% | 0.24 | 94.2% | 44.1% | 0.61 | 82.8% |
| Camera, transformer | 53.9% | 0.22 | 95.0% | 44.9% | 0.48 | 85.6% |
| Beam + camera, transformer | 54.5% | 0.20 | 95.3% | 44.9% | 0.48 | 85.6% |
| All three, LSTM | 52.9% | 0.24 | 94.2% | 42.2% | 0.67 | 81.3% |
| All three, transformer | 54.5% | 0.20 | 95.4% | 44.0% | 0.51 | 84.9% |

Transformer vs LSTM on the dB KPIs at 5 steps: camera −0.13 dB, all inputs −0.17 dB,
beam −0.06 dB — **better in 5/5 folds in all three**; within-1-dB +2.8 / +3.6 / +1.6
points, 5/5 folds. At 1 step they are close (beam: tied).

**Overhead** (`docs/figures/overhead_curve.png`, `outputs/crossval/overhead.json`),
mean served loss when only the top-K predicted beams are measured:

| K (of 64) | overhead saved | tf_all 1 step | tf_all 5 steps | linear 5 steps | persistence 5 steps |
|---|---|---|---|---|---|
| 1 | 98.4% | 0.20 dB | 0.51 dB | 2.59 dB | 5.83 dB |
| 2 | 96.9% | 0.07 dB | 0.21 dB | 1.22 dB | 5.49 dB |
| 4 | 93.8% | 0.02 dB | 0.06 dB (98.9% within 1 dB) | 0.58 dB | 4.69 dB |
| 8 | 87.5% | 0.00 dB | 0.01 dB | 0.15 dB | 3.60 dB |

## 4. Radar

- Maps: range FFT, clutter removal (mean over chirps), 64-pt angle FFT over the 4 Rx,
  |.| summed over chirps, log, nearest 128 range bins (~32 m at ~0.25 m/bin; the car
  sits at ~9-14 m). Checked on 400 random frames: peak angle bin vs best beam
  Spearman **0.92**; peak range vs GPS distance 0.62. Unit tests use a synthetic point
  target (range/angle/Doppler bins land exactly; clutter removal kills a static one).
- Model input: `RadarEncoder` -> 16 angle-column tokens per frame (transformer: 128
  radar tokens per window; LSTM: concatenated per step like the camera strips).
- First runs (fold 0, 1 step, radar only, transformer): top-1 45.8-46.7%, ~0.45 dB —
  below camera (~54%). Wait for all folds before concluding anything.

### Running now (detached; survives this session)
1. `outputs/run_radar_cv.cmd` -> `scripts/crossval.py --configs tf_radar lstm_radar
   tf_beam_radar tf_all_radar lstm_all_radar` (150 runs, ~80-110 s each, started
   11:16). Log: `outputs/crossval_radar_run.log`, ends with `RADAR_CV_EXIT <code>`.
2. `outputs/run_soft_cv.ps1` waits for that line, then runs `--configs tf_beam
   lstm_beam tf_all lstm_all --soft-tau-db 1.0 --label-suffix _soft1db` (120 runs).
   Log: `outputs/crossval_soft_run.log`, ends with `SOFT_CV_EXIT <code>`.

Both append to `outputs/crossval/results_v2.jsonl` and **resume** (skip finished runs)
if restarted: just rerun the same command. Check progress: `grep -c fold
outputs/crossval_radar_run.log` (150 = done). Then:

```
python scripts/crossval.py --summarize
python scripts/crossval.py --summarize --pairs tf_beam_soft1db:tf_beam lstm_beam_soft1db:lstm_beam tf_all_soft1db:tf_all lstm_all_soft1db:lstm_all
python scripts/overhead_curve.py --configs tf_beam tf_all lstm_all tf_radar tf_all_radar tf_all_soft1db
```
(the GPU is fully used by one job; do not start a second GPU job in parallel.)

## 5. Soft-label experiment (queued)

`power_soft_targets`: q_b = softmax(P_dB(b) / tau), tau = 1 dB fixed in advance (not
tuned on validation folds, to avoid selection bias). Training only; all metrics still
use the measured argmax / measured powers. Hypothesis: better dB loss / top-3, maybe
lower top-1 (the model stops betting on which near-equal beam wins). Own design — no
source found doing exactly this (RESEARCH.md section 8).

## 6. Open decision for the user — camera backbone (now with evidence)

`python scripts/probe_image_features.py`: linear probe fitted on half of each fold's
training passes, scored on the other half (frames the backbone was fine-tuned on but
the probe never saw) vs held-out passes:

| features | backbone-seen half B | held-out | gap |
|---|---|---|---|
| frozen (mean of 5 folds) | ~53% | ~54% | **−0.7 points** |
| fine-tuned | ~81% | ~55% | **+25.5 points, 5/5 folds** |

So the hypothesis is confirmed: the fine-tuned backbone has memorised its training
frames; sequence models trained on those features learn to trust a signal that is not
there at test time. Implication for the options in the old handoff section 9:

- Option 2 (lighter fine-tuning) would shrink the gap but not remove it — any
  fine-tuning on the same frames creates some shift.
- **Option 1 (out-of-fold features, ~7 h)** is the principled fix: every frame's
  feature comes from a backbone that never saw it, train and val alike.
- Option 4 (stay frozen) remains reasonable: frozen camera already matches beam
  history, and radar now offers another sensing input.

My recommendation: option 1 if the camera result is going to be a headline of the
report; otherwise option 4 and spend the time on radar / Scenario 31. **Not decided —
ask the user.**

## 7. Other open items (unchanged unless noted)

- `docs/demo_mockup.html` local file is ahead of published v3; user still to say keep
  or revert (old handoff 8.3). Untouched this session.
- `docs/SYNOPSIS_MASTERPROMPT.md` (untracked, 2026-10-03) — its results section
  predates today's dB metrics/baselines/overhead; update its CONTEXT section 8-9 when
  the user next needs the synopsis.
- Commit: nothing committed; ask the user. Suggested commit grouping: (1) metrics +
  protocol + rescore + linear baseline, (2) radar, (3) soft labels, (4) overhead +
  figures + docs.
- Housekeeping: `scenario9_dev.zip` (3 GB) still deletable on the user's say-so;
  `outputs/crossval/rescore_logs` and `rescore_tmp` are disposable.

## 8. Recommended next steps

1. When the background runs finish: summarize, update README results + figures
   (add radar/soft rows to `overhead_curve`), commit (with the user's go).
2. User decision on the camera backbone (section 6).
3. Scenario 31 (unseen, ITU-challenge-comparable) + DeepVerse Digital Twin 31 —
   needs the user's sign-in download. Compute GPS/radar standardisation on the
   training scenario only (A10).
4. BM-Case1 (spatial: measure a subset Set A, predict best in Set B) — not addressed
   yet; cheap to add on Scenario 9 because the full power vectors are measured.
5. DeepMIMO made harder (larger stride, beam-change windows), then the demo and report.

Completion estimate: was ~40-45%; this session adds the 3GPP evaluation layer, a
fourth modality and report figures — roughly **~50%** (evaluation and results moved
most).

---

## 9. Addendum — same day, afternoon (user granted full autonomy)

User decisions (2026-11-04): camera is a headline -> **option 1 (out-of-fold features)**;
Claude may **commit by itself**; revert the mockup; delete `scenario9_dev.zip` if
redundant; download DeepSense data via Chrome.

Done:
- Commits `0915e5a`, `b88e482`, `998fd4c` (the morning's work), `47b652d` (OOF camera
  features), `06b10b5` (BM-Case1).
- Mockup reverted to published v3 (local radar/LiDAR version backed up in
  `outputs/demo_mockup_local_radar_lidar_backup.html`).
- `scenario9_dev.zip` deleted after a file-by-file check (48,230 files, sizes equal).
- **OOF camera features** `scripts/finetune_image_backbone_oof.py`: per outer fold, 4
  inner fine-tunes (passes of the outer training set split in 4, seed 1000+fold); each
  training frame's feature from the inner backbone that did not see it; validation
  frames keep `_ft_fold<k>` (outer backbone, never saw them). Also OOF beam
  log-probabilities `scenario9_camlogits_oof_fold<k>.npy` (val = mean of inner
  models' probabilities). Assembly checked by a stubbed dry run. Inner checkpoints and
  parts in `outputs/crossval/oof_ckpt/` (resumable).
- **BM-Case1** (`scripts/crossval_spatial.py`, `src/beammgmt/eval/spatial.py`): README
  table. MLP beats best non-AI baseline in 5/5 folds on dB at Set B 4/8/16.
- **DeepVerse DT31** (public Dropbox, no account): wireless (7,012 scenes) + params at
  `data/raw/deepverse/scenarios/DT31/` in the layout `deepverse` expects
  (`param/scenario.yaml`, `param/trajectory.mat`, `wireless/params.mat`,
  `wireless/scene_*`), config at `data/raw/deepverse/config/config.m` (read: plain
  assignments; note `deepverse`'s .m loader uses `eval`, so read any new config first).
  Loads: `Dataset(ParameterManager(cfg)).get_sample('comm-ue', index=t, ue_idx=0, bs_idx=0)`
  -> OFDMChannel; `'loc-ue'` -> position. BS array 16x1 at 60 GHz, matching the real
  testbed. RGB_images.zip and lidar.zip were still downloading to
  `C:\Users\dakks_37ll4de\Downloads` (as "Unconfirmed *.crdownload", >4.5 GB each at
  12:19); when they finish, extract to `scenarios/DT31/RGB_images` and `/lidar`
  (Dropbox zips contain a bare "/" entry: skip it, check paths).

### GPU queue (detached, one job at a time, all resumable)
1. radar CV -> `outputs/crossval_radar_run.log` (`RADAR_CV_EXIT`)
2. soft-label CV -> `outputs/crossval_soft_run.log` (`SOFT_CV_EXIT`)
3. `outputs/run_oof_chain.ps1` -> `outputs/oof_chain.log`: OOF fine-tunes (20 x ~21 min,
   `OOF_FT_EXIT`), probe (`outputs/probe_oof.log`, expect OOF gap ~0 like frozen),
   then CV `--image-suffix-per-fold _oof_fold --label-suffix _oof` on lstm_image tf_image
   tf_beam_image lstm_all tf_all lstm_all_radar tf_all_radar (`OOF_CV_EXIT`, ~04:00 next day).

Then: `python scripts/crossval.py --summarize --pairs tf_image_oof:tf_image tf_all_oof:tf_all
lstm_all_oof:lstm_all ...` and compare `_oof` vs frozen vs `_ft`.

### Blocked on the user
- **DeepSense Scenario 31**: Chrome is NOT signed in to deepsense6g.net (download goes to
  /login). Claude must not sign in; the user signs in, then Claude downloads
  (`/scenarios/Scenarios%2030-39/scenario-31`, 7,012 samples, camera + 64-beam power +
  GPS + 3D LiDAR + radar).

### Next (after the queue)
1. Summaries + README/figures for radar, soft labels, OOF camera; commit.
2. Scenario 31 (once downloaded): loader (3D LiDAR, radar), unseen-scenario test
   (standardisation stats from the training scenario only, A10).
3. DT31 sim-to-real: build 64-beam power vectors from DT31 channels with a codebook
   matching the testbed (16-element ULA, 64 over-sampled beams), compare with S31.
4. BM-Case1 + sensing (Set B + camera/radar), DeepMIMO harder variants, demo, report.

## 10. Addendum — Scenario 31 (afternoon)

- Downloaded after the user signed in (Chrome, `scenario31_new.zip` 8.6 GB, CRC ok),
  extracted to `data/raw/deepsense6g/scenario31/` (22.8 GB, 35,064 files verified vs the
  zip; zip deleted). CSV `scenario31_dev.csv`, 7,012 samples, 52 passes; radar `.npy`
  (4 x 256 x 250 complex64), 3D LiDAR ASCII PLY (~16.5k pts: x y z intensity), camera,
  64-beam power, GPS (440 rows GPS-interpolated, column `unit2_interpolated_position`).
- Loader (`0d0d849`): column aliases (`unit1_beam`, `unit2_loc`); 79 rows (1.1%) have NaN
  powers and their **published label = first NaN position** (argmax-over-NaN artefact)
  -> NaN->0 per the site, labels recomputed; strict check on NaN-free rows kept.
  Scenario 9 verified identical to the previous loader.
- **S31 is low-SNR**: car median 31 m from the BS (S9: 11 m); median power vector spans
  1.6 dB (S9: 10 dB); median sample has 24/64 beams within 1 dB of best (S9: 4);
  noise floor ~0.125 vs 0.008 (different gain/normalisation). Only ~23% of samples
  have peak > 3 dB above the floor. => report S31 metrics on ALL samples AND on
  link-present samples (peak >= floor + X dB, floor = per-scenario robust estimate);
  "within 1 dB" is nearly automatic on S31. Not implemented yet: do it as a rescoring
  step from the S31 checkpoints.
- **Radar range scale differs**: S9 0.249 m/bin (empirical); S31 ~0.51 m/bin empirical,
  0.453 m/bin theoretical from DT31's config (slope 8.014e12, Fs 6.2e6, 256 samples).
  Peak-angle vs beam Spearman: S9 0.93, S31 0.54 (link > 3 dB). Cross-scenario radar
  transfer needs metric resampling, and the scene differs anyway.
- **Mistake + fix**: a S31 smoke test overwrote S9 `tf_beam_h1_f*_s0` checkpoints (run
  names lack the scenario). Retrained; top-1 reproduces exactly. `crossval.py` now has
  `--checkpoint-dir/--log-dir` (`7f8ce06`); ALWAYS pass them for anything but S9.
- Queue addition: `outputs/run_s31_chain.ps1` -> `outputs/s31_chain.log`, waits for
  `OOF_CV_EXIT` and the S31 radar extraction (`outputs/extract_radar_s31.log`, `EXIT 0`),
  then S31 frozen image features (`S31_IMG_EXIT`) and S31 CV of 13 configs x h1/h5 x 5
  folds x 3 seeds into `outputs/crossval_s31/` (`S31_CV_EXIT`, ~8 h, ~noon 2026-11-05).
- Next for S31: SNR-stratified rescoring; unseen-scenario test (train S9 -> test S31,
  standardisation stats from S9 only, A10; radar needs metric resampling); 3D LiDAR
  encoder (31-39); DT31 sim-to-real (DT31 RGB/LiDAR downloads were cancelled for disk
  space; re-download from deepverse6g.net/scenario/DT31 when needed — keep each Dropbox
  tab open until the download starts, use "continue with download only").

## 11. Addendum: demo dashboard target (evening)

The user asked for a multimodal viewer like DeepSense 6G's: camera, map, beam power, LiDAR, range-angle map and range-Doppler map, "or something even better" for the final project.

The agreed plan, including the panels, the extras beyond the reference, the architecture and the sequencing, is in **`docs/DEMO_DASHBOARD_PLAN.md`**. Read it before any demo or visualisation work.

Status: the user has not yet said "go" on starting the raw-data panels.

The evening's results, already in `outputs/crossval/`, are not yet in the README:
- **Radar on Scenario 9:**
  - Radar alone reaches top-1 of 45.7% with the LSTM and 43.9% with the transformer.
  - Adding radar to beam history, or to all inputs, hurts by 1.3 to 2.0 points of top-1, and helps in at most 1 of 5 folds.
- **Soft labels (1 dB):**
  - The RSRP difference and the within-1-dB rate are better in 5 of 5 folds for every model and horizon.
  - For `tf_beam` 1 step ahead: top-1 +1.6 pts, -0.025 dB, within 1 dB +1.2 pts.
  - For `tf_all` 5 steps ahead: -0.10 dB, within 1 dB +3.0 pts.
  - The cost is top-3, which drops by 0.6 to 2 points.

### 11a. Hang at 23:02, and the resume (2026-11-05 00:15)

**What happened.** The OOF fine-tune hung at 23:02 at the end of fold 4, inner run 1.
- A new DataLoader worker could not load CUDA: `WinError 1455`, the paging file is too small. The machine's commit limit was hit.
- Windows' low-memory event names the biggest users: Chrome at 13.1 GB, the fine-tune at 6.7 GB, and a worker at 1.1 GB.
- The CPU-side Python checks for the demo also load torch. They may have overlapped and cannot be ruled out as a contributor.
- The main process waited on the dead worker, so no exit marker was written. About 70 minutes were lost.

**Recovery.**
- Both queue scripts were stopped first, so the Scenario 31 job would not start on the failure.
- The hung processes were then killed.
- `outputs/run_resume_chain.ps1` now runs everything in sequence: the OOF fine-tune (resumes, skipping finished inner runs, with `--num-workers 4` instead of 6) → probe → OOF CV → Scenario 31 image features → Scenario 31 CV. It writes the same markers to `outputs/oof_chain.log` and `outputs/s31_chain.log`.
- The old `run_oof_chain.ps1` and `run_s31_chain.ps1` are superseded.

**Lessons.**
- `predict_logits` and `extract_strip_features` spawn fresh workers on top of the persistent training workers. Each one costs about 1 GB of commit.
- While a long GPU job runs, keep torch-importing side work to a minimum and watch committed memory against the 39.8 GB limit, not physical RAM.

**New estimates:** fine-tunes about 01:45, OOF CV about 07:00, Scenario 31 about 15:00 (±1 h).

## 11b. OOF camera features failed the leakage check (2026-11-05 02:13)

- The OOF fine-tunes finished at 02:10 (OOF_FT_EXIT 0). The probe (`outputs/probe_oof.log`) shows the OOF 512-d features are **not usable**:
  - Mean gap (B minus held-out): frozen -0.007, fine-tuned +0.255, OOF +0.165.
  - OOF held-out probe accuracy is 0.28 to 0.40, well below frozen (about 0.53).
- First OOF cross-validation rows agree: `lstm_image_oof`, fold 0, top-1 0.30 / 0.35 / 0.35, against frozen `lstm_image` 0.55 to 0.57.
- **Cause (design flaw, mine):** training rows get embeddings from 4 different inner backbones (4 unaligned embedding spaces), and validation rows get embeddings from a fifth, the outer `_ft` backbone. The downstream model is trained on one feature distribution and tested on another. Cross-fitting works for **predictions** (logits share one meaning across models), not for raw embeddings.
- **Action:** at 02:13 I stopped the OOF cross-validation (PIDs 5312 and 28512). The chain moved on to Scenario 31 (frozen features, then the 13-config CV). The 3 `lstm_image_oof` rows in `outputs/crossval/results.jsonl` are invalid; exclude them.
- **Fix to build (CPU first, then a short GPU inference once S31 frees the GPU):**
  1. Use the cross-fitted 64-way camera **probabilities** (`camlogits_oof`) as the camera input, not the 512-d embedding. These are already saved, and train and validation are on the same scale.
  2. As a check, also try per-pass inner-backbone validation embeddings (validation pass p gets its embedding from inner backbone p mod 4), so train and validation come from the same mixture. Inner checkpoints are in `outputs/crossval/oof_ckpt/`.
  3. Re-run the probe; it passes only if the gap is about 0 and held-out accuracy is at or above frozen.

## 11c. Camera fix: cross-fitted camera probabilities pass the probe (2026-11-05 10:05)

- `scripts/make_camprob_features.py` (CPU, about 1 minute) turns the saved inner-backbone logits into a (n, 1, 64) camera input per outer fold, in two variants:
  - `_camprob_oof`: validation = mean probability of the 4 inner backbones;
  - `_camprobm_oof`: validation pass = one inner backbone, matched by pass, the same mixture as the training rows.
- `scripts/crossval.py` now sizes the camera encoder from the feature file's shape. The default 16x512 files behave exactly as before.
- Probe (`outputs/probe_camprob.log`), mean B minus held-out:
  - frozen -0.007; camprob -0.013; camprobm +0.007. Both pass.
  - Held-out probe accuracy 0.55 to 0.60 (camprob) and 0.53 to 0.57 (camprobm), against frozen 0.53 to 0.56.
- Camera-only single-frame validation top-1 (argmax of the probabilities): 0.57 to 0.63 (mean of 4), 0.53 to 0.60 (matched).
- Queued and detached: `outputs/run_camprob_chain.ps1`, log `outputs/camprob_chain.log`. It waits for S31_CV_EXIT, then runs:
  - camprob on the 7 camera configs;
  - camprobm on lstm_image, tf_image and tf_all as a check.
- **Headline choice:** camprob (the ensemble is what you would deploy). Report camprobm beside it; if the two disagree by more than the seed spread, say so.

## 11d. Scenario 31 CV done; camera runs split in parallel (2026-11-05 10:30)

- **S31 CV:** S31_CV_EXIT 0 at 10:25:50. 390 runs plus baselines, in `outputs/crossval_s31/results.jsonl`.
  - h1 top-1: tf_gps 0.494, tf_all 0.475, lstm_all 0.458, lstm_beam 0.453, tf_beam_image 0.453, tf_all_radar 0.453, tf_beam 0.448, tf_beam_radar 0.436, tf_image 0.411, lstm_image 0.338 (+/-0.068, unstable), radar-only 0.26.
  - Persistence: 0.375 at h1, 0.209 at h5.
  - At h5, learned models hold up (tf_gps 0.476) while persistence halves.
  - Radar again hurts in every pairing (-0.7 to -1.5 pts top-1, worse in 4-5/5 folds on top-3).
- **rsrp_diff_db is inf** for every learned S31 config. Some S31 power vectors contain exact zeros, so a pick with zero power gives log10(0). The aggregates cannot be repaired: results.jsonl stores means only. **To do:** a rescoring script over `outputs/crossval_s31/checkpoints` that caps each frame's loss (or floors power at the vector's smallest positive value), reports the median, and stratifies by SNR / link-present (section 10). This is the pending "SNR-stratified rescoring". Until then, quote within_1db and power_ratio, which are finite.
- **Camera runs now run as parallel jobs, each with its own results file** (measured: two crossval processes share the GPU with no slowdown):
  - `run_camprobm.ps1`: camprobm on 3 configs, `outputs/crossval/results_camprobm.jsonl`, log `outputs/camprobm_chain.log`, started 10:16.
  - `run_camprob_a.ps1`: camprob lstm_image, tf_image, tf_beam_image, lstm_all, `results_camprob_a.jsonl`, started 10:26.
  - `run_camprob_b.ps1`: camprob tf_all, lstm_all_radar, tf_all_radar, `results_camprob_b.jsonl`; starts when camprobm exits.
  - `run_camprob_chain.ps1` is superseded (killed before it started anything).
  - Concatenate results_camprob_a/b (plus the S9 baseline file) before `--summarize --pairs`.

## 11e. Camera fix results, Scenario 9 (2026-11-05 12:30)

camprob_a (4 configs) and camprobm (3 configs) are done; camprob_b (tf_all, lstm_all_radar, tf_all_radar) is still running. Summary built from results_v2 (the `_oof` rows dropped) plus results_camprob_a and results_camprobm.

| config (h1) | top-1 | dB loss | <=1 dB |
|---|---|---|---|
| tf_beam (no camera) | 0.536 | 0.224 | 0.940 |
| tf_beam_image, frozen camera | 0.545 | 0.200 | 0.953 |
| tf_beam_image_ft (leaky) | 0.509 | 0.259 | 0.934 |
| **tf_image_camprob** | **0.575** | **0.166** | **0.965** |
| **tf_beam_image_camprob** | **0.575** | **0.164** | **0.963** |
| lstm_image_camprob | 0.561 | 0.184 | 0.960 |
| lstm_all_camprob | 0.556 | 0.197 | 0.954 |
| tf_image_camprobm (check) | 0.571 | 0.175 | 0.961 |

- Paired, h1, all 5/5 folds better:
  - camprob vs frozen: +3.0 to +3.6 pts top-1, -0.04 to -0.06 dB.
  - tf_beam_image_camprob vs tf_beam: +3.9 pts (s.e. 0.1).
- h5:
  - tf_image_camprob 0.504 / 0.29 dB; tf_beam 0.449 / 0.48 dB; frozen tf_beam_image 0.449 / 0.48 dB.
  - tf_beam_image_camprob vs tf_beam: +5.0 pts, 5/5 folds.
- camprob vs camprobm: +0.4 pts top-1 (3/5 folds), -0.009 dB (5/5). Small, so the result does not depend on the variant.
- **The camera is now a real contributor**, the headline the user wanted. The leak-free fine-tuned camera beats frozen and beam-only, and helps most at the longer horizon.
- Beam history adds nothing over camera probabilities at h1 (0.575 vs 0.575).
- The `_ft` rows are partial (3 to 6 runs), so only the frozen comparison is full-strength.

## 11f. Scenario 31 rescored per frame (2026-11-05 12:25)

- `scripts/rescore_checkpoints.py` reloads each `_last.pt` and re-predicts. All 390 S31 runs reproduce the reported top-1 exactly at batch 128; batch 512 flipped one near-tie frame once.
- Outputs:
  - `outputs/crossval_s31/rescored.jsonl`: per run and stratum;
  - `rescored_frames.npz`: per-frame top-5 beams and probabilities from the validation fold, for the demo;
  - `rescored.log`: the tables.
- Noise floor 0.137 (median per-frame 10th percentile). Link-present (peak >= floor + 3 dB) = 19.4% of frames.
- dB loss: a pick on an unmeasured (NaN to 0) beam counts as the worst measured beam. All learned configs now have finite means of 0.07 to 0.56 dB.

| config | h1 top-1 all / link | h1 dB mean link | h5 top-1 all / link |
|---|---|---|---|
| tf_all | 0.475 / **0.565** | 0.086 | 0.439 / **0.554** |
| tf_gps | **0.494** / 0.550 | 0.109 | **0.476** / 0.543 |
| tf_beam_image | 0.453 / 0.556 | 0.098 | 0.423 / 0.532 |
| tf_beam | 0.448 / 0.553 | 0.101 | 0.414 / 0.544 |
| tf_all_radar | 0.453 / 0.528 | 0.165 | 0.424 / 0.486 |
| tf_image (frozen) | 0.411 / 0.510 | 0.185 | 0.387 / 0.471 |
| tf_radar | 0.260 / 0.298 | 1.261 | 0.263 / 0.294 |

- Reading:
  - GPS's lead over all frames shrinks on link-present frames, where tf_all leads. Much of GPS's edge is on low-SNR frames, where the "best beam" is close to noise.
  - "Within 1 dB" is about 0.99 on all frames, so it is not informative on S31; quote top-1 and dB on link-present frames.
  - Radar hurts on link frames too (dB mean doubles).
- S31 camera is still the frozen features. The S9 fix (camprob) needs S31 inner fine-tunes (hours of GPU) before it can apply here.

## 11g. Scenario 9 camera comparison complete; Scenario 31 camera fix started (2026-11-05 14:10)

- camprob_b finished at 13:18 (EXIT 0). Full S9, h1 / h5 top-1 and dB:
  - tf_all_camprob 0.574 / 0.497 (dB 0.165 / 0.314), against tf_all 0.545 / 0.440 (0.199 / 0.505).
  - Paired: +2.9 pts h1, +5.7 pts h5, 5/5 folds; dB -0.034 h1, -0.191 h5.
  - tf_all_radar_camprob 0.559 / 0.486. Radar still costs 1.2 to 2.0 pts with the fixed camera (0/5 folds better).
  - tf_all_camprob vs tf_image_camprob: -0.07 pts h1, -0.7 pts h5. Beam and GPS add nothing once the fixed camera is in.
  - camprob vs camprobm: within 0.05 pts.
- The GPU sat idle 13:19 to 14:09 (I had not queued a follow-up job).
- **S31 camera fix running:** `outputs/run_s31_camera_chain.ps1`, log `outputs/s31_camera_chain.log`.
  1. `finetune_image_backbone_oof.py --logits-only` (new flag: no outer `_ft` backbone or 512-d file needed), 20 inner runs, ckpt `outputs/crossval_s31/oof_ckpt` (kept apart from S9's).
  2. `make_camprob_features.py`.
  3. Probe (`probe_image_features.py` now takes `--scenario-dir/--csv-name`), output `outputs/probe_s31_camprob.log`. **Check it before trusting the CV.**
  4. S31 CV of 6 camera configs, into `outputs/crossval_s31/results_camprob.jsonl`.
  - ETA: fine-tunes 13 to 18 h (S9 was about 40 min per inner run), so about 04:00 to 08:00 on 2026-11-06, then about 2 to 3 h of CV.
- Then rescore with `rescore_checkpoints.py --results outputs/crossval_s31/results_camprob.jsonl --image-suffix-per-fold _camprob_oof_fold --label-suffix _camprob` to get link-present numbers.

## 11h. PAUSED at the user's request (2026-11-05 14:16). How to resume

Nothing is running: no GPU job, no chain, no demo server. Stopped:
- `run_s31_camera_chain.ps1` and its fine-tune (fold 0 inner 0, epoch 2 of 8; about 6 minutes lost, no inner run had finished);
- the old download/disk watcher;
- the demo `http.server` on 8791.

**Resume the S31 camera fix** (finished inner runs in `outputs/crossval_s31/oof_ckpt` are skipped, so it is safe to rerun at any time):

```
Start-Process powershell.exe -WindowStyle Hidden -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','C:\5G-Beam-Management\outputs\run_s31_camera_chain.ps1'
```

- Log: `outputs/s31_camera_chain.log`.
- About 32 min per inner run x 20, so about 11 h of fine-tunes, then the probe and about 2 to 3 h of CV.
- Check `outputs/probe_s31_camprob.log` (gap about 0) before trusting the CV, then rescore (section 11g).
- Before launching, check committed memory (`Win32_OperatingSystem`) against 39.8 GB. The fine-tune uses 4 DataLoader workers, about 10 GB in total, and Chrome is the other big user.

**Demo:** `python -m http.server 8791 --bind 127.0.0.1 -d demo` (never 8765).

**State of the work:**
- Done: S9 camera fix (11e, 11g); S31 CV and per-frame rescoring (11d, 11f).
- Remaining:
  - S31 camera fix (above);
  - README and figures with the camera, radar, soft-label and S31 results;
  - demo stage 2: prediction overlays, using `rescored_frames.npz`. S9 still needs the same rescoring of the camprob checkpoints;
  - train on S9, test on S31;
  - 3D LiDAR encoder;
  - DT31 sim-to-real.

## 11i. Resumed (2026-11-05 14:54); correction to 11h

- **Correction:** the pause was at 14:53, not 14:16 (14:16 was my mistake when writing 11h). By then fold 0 inner 0 had **finished** (14:35; held top-1 0.461 against outer-val 0.453, consistent, so no leakage). Inner 1 was about 18 minutes in, and only that was lost.
- Resumed `outputs/run_s31_camera_chain.ps1` at 14:54. Inner 0 is skipped. 19 inner runs left at about 25 to 32 min each, so fine-tunes end about 23:00 to 01:00, then probe plus CV, results about 02:00 to 04:00 on 2026-11-06.

## 11j. README updated; label correction (2026-11-05 15:20)

- README has a new "Status (2026-11-05)" section: camera fix, radar negative, soft labels, S31 with link-present strata, demo.
- **Correction:** `tf_gps` is **GPS only** (`protocol.py`: `("transformer", ("gps",))`). My chat updates on 11-05 called it "GPS + beam history"; that was wrong. On S31, GPS alone (49.4%) beats beam history (44.8%) over all frames.

## 11k. Scenario 9 per-frame predictions for the demo (2026-11-05 15:21)

- Rescored with `rescore_checkpoints.py`; all 360 runs reproduce reported top-1 exactly:
  - camprob_a: 120 runs;
  - camprob_b: 90 runs;
  - base: 150 runs (tf_beam, tf_gps, tf_all, tf_all_radar, tf_image, frozen camera).
- Outputs: `outputs/crossval/rescored_{camprob_a,camprob_b,base}.jsonl` and `_frames.npz`. These are the validation-fold top-5 beams and probabilities for demo stage 2 (prediction overlay, "which input mattered").
- On S9, about 94% of frames are link-present (SNR >= 3 dB), so the strata barely differ there.
- Figures `docs/figures/camera_crossfit.png` and `s31_link_strata.png` are in the README (commit `219b593`).

## 11l. Scenario 31 BM-Case1 on CPU, alongside the GPU fine-tunes (2026-11-05 16:10)

- `scripts/crossval_spatial.py` now:
  - takes `--scenario-dir/--csv-name`;
  - scores with unmeasured (NaN to 0) beams floored at the frame's weakest measured beam (`floor_unmeasured`; S9 is unchanged because it has none);
  - adds `link_*` metrics on link-present frames (`--link-db 3`; noise floor from `rescore_checkpoints.noise_floor`);
  - prints a link-present table in `--summarize`.
- Smoke test on S31 passed; 71 tests pass.
- Running detached: `outputs/run_s31_spatial.ps1`, log `outputs/s31_spatial.log`, results in `outputs/crossval_s31/spatial_results.jsonl`.
  - Full grid: Set B 4/8/16, history 1/4, 3 seeds, 150 epochs.
  - CPU with 4 threads and CUDA hidden, so it does not touch the GPU fine-tunes.
- S31 camera chain: fold 0 inner 0 to 2 done (held top-1 vs outer-val: 0.461/0.453, 0.448/0.473, 0.456/0.450; consistent). Fine-tunes still due about 23:30.

## 11m. S31 BM-Case1 results; my CPU job slowed the camera fine-tunes (2026-11-05 20:20)

**S31 BM-Case1** (EXIT 0 at 18:51, 150 records). Link-present frames: 265 to 272 per fold.

| Set B | model | top-1 all / link | dB all / link | served dB, Set B + 2, link |
|---|---|---|---|---|
| 4 | strongest of B | 1.8% / 1.9% | 0.94 / 2.07 | 1.60 |
| 4 | MLP, 4 snapshots | 31.3% / 41.4% | 0.36 / 0.67 | 0.28 |
| 8 | strongest of B | 14.1% / 14.9% | 0.36 / 0.66 | 0.30 |
| 8 | MLP, 1 snapshot | 38.8% / 58.0% | 0.16 / 0.15 | 0.03 |
| 16 | parabolic | 40.1% / 49.8% | 0.07 / 0.08 | 0.006 |
| 16 | MLP, 1 snapshot | 52.7% / 66.2% | 0.06 / 0.05 | 0.004 |

- The MLP beats parabolic in 5/5 folds on dB at every size (+12.6 to +26.4 pts top-1).
- History helps only at Set B 4 (0.54 to 0.36 dB). This is the same pattern as S9.

**Slowdown:** the S31 camera fine-tune is CPU-bound in its JPEG DataLoader, and the 4-thread BM-Case1 CPU job competed with it.
- Per-inner run times: 1382, 1445, 1578 s before the job; 2822, 2739, **4751** s during it (16:08 to 18:51); 2113 s after, and about 2300 s for the run now in progress.
- No memory pressure (RAM 11 of 24 GB free, 29 of 39.8 GB committed). The machine is on AC. CPU performance is 85% and the GPU is 67 C at 2.6 GHz, so the remaining slowdown is probably laptop heat.
- New ETA: 12 inner runs after fold 1 inner 3, at about 2100 to 2300 s each, so fine-tunes finish about 03:30 to 04:00, and probe plus CV about 06:00 to 07:00 on 2026-11-06.
- **Lesson:** do not run CPU jobs beside the camera fine-tune. Its DataLoader workers need the cores.

## 11n. 2026-11-06 02:10-03:00: extra load, S31 soft labels, LiDAR modality

The user said to use more of the machine. State at 03:00:

- **S31 camera fine-tunes** (critical path): 16 of 20 inner runs done; fold 4 inner 0 running.
  Fold 3 outer-val top-1 (0.39-0.42) sits below its held passes (0.47-0.51); both are unseen
  data, and frozen tf_image is also lowest on fold 3 (0.401), so this reads as harder
  validation passes, not leakage. The probe after the fine-tunes is still the leakage test.
- **S31 soft-label CV** (`outputs/run_s31_soft.ps1`, log `outputs/s31_soft.log`, results
  `outputs/crossval_s31/results_soft.jsonl`): tf_gps, tf_all, tf_beam, lstm_all, lstm_beam with
  `--soft-tau-db 1.0 --label-suffix _soft1db`, 150 runs, ~20 s each. Co-running it did not slow
  the fine-tune (epoch 180 s vs 174 s before). S31 has no all-zero power rows, so soft targets are
  finite (79 rows have some unmeasured beams, which get zero target mass).
- **LiDAR modality** (commit `87ad919`): `scripts/extract_lidar_features.py` ->
  `data/processed/deepsense6g/scenario31_lidar_pa128_r64.npy` (+ .json), 92 s for 7012 scans.
  Full-circle polar BEV (64 x 1 m range, 128 x 2.8 deg azimuth), above-ground points
  (-1.0 < z < 3.0; sensor ~1.4 m up), signed log residual vs per-cell median over all frames,
  seam auto-placed at 59 deg (least temporal activity, label-free). No sector crop, on purpose.
  Sanity: mean residual per beam group moves monotonically 225 -> 177 deg and 11 -> 25 m for
  beams 0-39; beams 40+ are >30 m away, returns sparse, signal weak. Configs tf_lidar,
  lstm_lidar, tf_beam_lidar, tf_image_lidar, tf_all_lidar, lstm_all_lidar; 79 tests pass.
- **LiDAR CV must not co-run with the image fine-tune**: it doubled the fine-tune epoch
  (650 s vs ~300 s) and itself ran ~9 min/run. Stopped after 3 runs; `outputs/run_s31_lidar.ps1`
  now waits for `S31_OOF_FT_EXIT`, then runs (resumes; skips the 3 done runs). Results
  `outputs/crossval_s31/results_lidar.jsonl`, log `outputs/s31_lidar.log`. It will co-run with the
  camprob CV. Later: a camprob + LiDAR config (tf_all_lidar with `--image-suffix-per-fold`).

### 11n addendum (03:00): overnight safety

- **Incident:** the first queued LiDAR waiter had a mangled path (`outputss31_...`). Select-String
  threw a terminating error inside the `while` condition, which in PowerShell leaves the loop, so the
  LiDAR CV started at ~02:49 beside the fine-tune. It was killed at 02:58; `results_lidar.jsonl` still
  holds the 3 finished runs, which the resume will skip. The waiter in `run_s31_lidar.ps1` now reads the log in
  try/catch with an explicit flag, so a read error can't end the wait early.
- **`outputs/supervise_s31_night.ps1`** (log `outputs/supervise_s31_night.log`) runs detached.
  It holds an ES_SYSTEM_REQUIRED power request, so the plan's 3 h idle hibernate (AC and DC
  0x2a30 s) can't fire; sleep on AC is already "never", and no settings were changed. Every 2 min
  it checks camera / soft / lidar. If a job's powershell is gone without its final EXIT line
  (S31_CAMPROB_CV_EXIT, S31_SOFT_CV_EXIT, S31_LIDAR_CV_EXIT), it relaunches that job's script, at
  most 3 times; all three resume. It exits after the last EXIT line.
- **Not covered:**
  - Closing the lid (its action is a hidden setting and couldn't be read).
  - A forced Windows Update restart (none was pending at 03:00).
  - Unplugging: battery at 76%.
- **Process tree:** the chain powershells have no live parent and aren't in a job object, so they don't
  depend on the Claude Code session. The python children sit in the venv launcher's own job, which
  is normal.

## 11o. 2026-11-06 09:50: S31 camera fix and soft-label results

The overnight jobs all finished without a relaunch: the supervisor log shows none. The fine-tunes
ended 04:38, the probe ran 04:38, the camprob CV ended 07:33 and the soft CV ended 03:30. The LiDAR
CV started 04:38 (81 of 180 runs at 09:40, ~2.7 min/run alone, ETA ~14:30).

**Probe passes** (`outputs/probe_s31_camprob.log`):
- camprob: B - held-out -0.005; camprobm +0.009; frozen +0.017.
- Held-out top-1 is 0.42-0.49 for camprob vs 0.25-0.27 frozen.

**CV** (`results_camprob.jsonl`, rescored in `rescored_camprob.jsonl`/`_frames.npz`; soft in
`results_soft.jsonl`/`rescored_soft.*`). Top-1, all frames / link frames (SNR >= 3 dB, ~19%):

| config | h1 all | h1 link | h1 dB link | h5 all | h5 link | h5 dB link |
|---|---|---|---|---|---|---|
| tf_gps (GPS only) | 0.494 | 0.550 | 0.109 | 0.476 | 0.543 | 0.133 |
| tf_all (frozen camera) | 0.475 | 0.565 | 0.086 | 0.439 | 0.554 | 0.111 |
| tf_image_camprob | 0.481 | 0.587 | 0.096 | 0.456 | 0.554 | 0.126 |
| **tf_all_camprob** | 0.490 | **0.598** | **0.067** | 0.461 | **0.569** | **0.083** |
| tf_gps_soft1db | 0.484 | 0.569 | 0.073 | 0.462 | 0.553 | 0.081 |

Paired, fold-level:

- **tf_all_camprob vs tf_gps, link frames:**
  - h1: +4.8 pts top-1 (5/5 folds), -0.043 dB (5/5).
  - h5: +2.6 pts top-1 (4/5), -0.050 dB (5/5).
  - All frames: GPS-only is 0.4 / 1.5 pts higher in top-1 (1/5 folds). About 80% of S31 frames sit on the noise floor, where the argmax label is close to random, and GPS position predicts that noise argmax slightly better. The dB loss on all frames is still lower for camprob (5/5).
  - Report link frames as the headline for S31.
- **tf_all_camprob vs tf_all:** +1.5 / +2.2 pts all frames (4/5); link +3.3 / +1.5 (4/5, 5/5).
- **tf_image_camprob vs tf_image:** +7.0 / +6.9 pts (5/5).
- **Radar** costs 1.7 / 0.9 pts again (0/5, 1/5).
- **Soft 1 dB labels on S31:** top-1 on all frames falls (tf_all -3.0 / -2.4, 0/5). On link frames, tf_gps_soft1db's dB loss falls by 0.036 / 0.052 (5/5).
  - On S9, soft labels won the dB KPIs at a cost in top-3. On S31 they help dB on the link frames and cost top-1.

Next: when the LiDAR CV exits, rescore it (`--results outputs/crossval_s31/results_lidar.jsonl
--out outputs/crossval_s31/rescored_lidar`). Then run a camprob + LiDAR config, then the README,
figures and commit.

## 11p. S31 LiDAR results (2026-11-06 15:20)

- LiDAR CV finished 13:38 (`S31_LIDAR_CV_EXIT 0`); supervisor exited 13:39 with no relaunches. Rescored to `outputs/crossval_s31/rescored_lidar.*` (3 min).
- The `NativeCommandError` in `outputs/s31_lidar.log` is a numpy "invalid value in subtract" warning on stderr, not a failure.
- Raw polar-BEV LiDAR maps (encoded from scratch) do NOT help on S31. Paired by fold (top-1 pts, folds better):
  - tf_all_lidar vs tf_all: all -0.1 / +0.6 (3/5, 3/5); link -0.4 / -2.9 (1/5, 0/5); link dB worse.
  - tf_beam_lidar vs tf_beam: all -1.3 / -1.5; link -2.4 / -2.8; dB worse 0-1/5.
  - lstm_all_lidar vs lstm_all: all -3.8 / -2.7 (0/5); link -1.6 / -3.0 (0/5).
  - tf_image_lidar vs tf_image: about -4.5 pts (0/5).
  - LiDAR alone: tf_lidar 0.236 / 0.230, lstm_lidar 0.144 / 0.141 (GPS alone 0.494 / 0.476).
- Reading: the same failure as the frozen camera. An 8192-value map per frame learned inside the sequence model overfits about 7k frames.
- Running (pid 57064, `outputs/run_s31_camprob_lidar.ps1`, log `outputs/s31_camprob_lidar.log`): tf_all_lidar and tf_image_lidar with camprob camera, 60 runs, then rescoring (`S31_CAMPROB_LIDAR_RESCORE_EXIT`).
- Next: the camera fix applied to LiDAR. A per-fold LiDAR-only beam classifier, cross-fitted, with its out-of-fold 64-way log-probs fed as a feature, checked with the same probe (gap about 0) before it counts. Then the README, figures and commit.

## 11q. camprob + LiDAR maps; cross-fitted LiDAR log-probs (2026-11-06 18:05)

- camprob + raw LiDAR maps (`results_camprob_lidar.jsonl`, rescored `rescored_camprob_lidar.*`; done 17:55): LiDAR maps still do not help.
  - tf_all_lidar_camprob vs tf_all_camprob: all -0.2 / -0.6 pts (1/5); link -0.8 / -1.5 (2/5, 1/5); dB worse 0/5.
  - tf_image_lidar_camprob vs tf_image_camprob: all -0.9 / -2.6 (0/5); link -2.4 / -3.2.
- Cross-fitted LiDAR log-probs, `scripts/make_lidarprob_features.py` (commit 8157da6): a small CNN per inner group, 34 s per run, 20 runs.
  - Single-frame LiDAR top-1: 0.21-0.28 per fold. Inner held 0.218 vs outer-val 0.215, so no overfitting.
  - Probe (`outputs/probe_s31_lidprob.log`): mean B - held-out -0.023. That is negative, not positive. Validation rows average 4 CNNs and so are slightly stronger, the conservative direction. camprob -0.005, frozen +0.017. Passes.
  - Files: `_lidprob_oof_fold<k>` (N, 1, 64) and `_camlidprob_oof_fold<k>` (N, 2, 64; token 0 camera, token 1 LiDAR), under the image stem.
- CV running as two parallel jobs (the light 1x64 runs used only ~32% of the GPU):
  - `outputs/run_s31_lidprob_a.ps1`: tf_image, tf_all with _lidprob -> `results_lidprob.jsonl`, then rescore; EXIT `S31_LIDPROB_A_EXIT`.
  - `outputs/run_s31_lidprob_b.ps1`: tf_all, tf_image, lstm_all with _camlidprob -> `results_camlidprob.jsonl`, then rescore; EXIT `S31_LIDPROB_B_EXIT`.
  - The original sequential `run_s31_lidprob_chain.ps1` was stopped at 3 rows (resumed by job a).
- Deciding comparison: tf_all_camlidprob vs tf_all_camprob, and tf_image_camlidprob vs tf_image_camprob (link frames, dB).

## 11r. LiDAR verdict, S31 overhead curves, README (2026-11-06 18:50)

- Both LiDAR log-prob jobs exited 0 (a 18:25, b 18:29); rescored to `rescored_lidprob.*` and `rescored_camlidprob.*`.
- Verdict: LiDAR does not help on S31 in either form.
  - tf_all_camlidprob vs tf_all_camprob: all -0.7 / -0.6 pts (2/5, 1/5); link -1.3 / -0.0 (0/5, 2/5); dB about equal.
  - tf_image_camlidprob vs tf_image_camprob: -2.3 / -2.4 (0-1/5).
  - lstm_all_camlidprob vs lstm_all_camprob: -1.0 / -0.8.
  - Cross-fitting does improve LiDAR alone: link +3.4 / +4.8 pts over the raw-map tf_lidar (5/5, 4/5), dB -0.25.
- `scripts/overhead_curve.py` now takes `--scenario-dir/--csv-name/--image-suffix-per-fold/--label-suffix/--link-db`. Unmeasured beams are floored as in the rescorer.
  - S31 outputs: `outputs/crossval_s31/overhead_{base,camprob,camlidprob}.json` (log `outputs/s31_overhead.log`, about 30 s each).
  - K=1 link dB matches the rescorer (0.07 vs 0.067).
- The `s31` figure now includes cross-fitted camera and LiDAR. README has a new "Status (2026-11-06)".
- GPU idle from 18:32: the remaining items need new code first. Next, in order:
  1. Demo stage 2 overlays (CPU).
  2. Train S9 -> test S31 (beam-history models; GPS and camera are site-specific).
  3. DT31 sim-to-real (build 64-beam powers from DT31 channels).

## 11s. LiDAR research and late fusion (2026-11-06 evening)

- Literature (research agent; cited):
  - Both confirmed ITU 2022 challenge winners (1st Avatar, 3rd TII) used no LiDAR in their best entry.
  - On S31 itself, LiDAR adds +0.13 pts over camera (Orimogunje et al., arXiv 2603.25799). Their LiDAR-only top-1 is 9.79%; ours is 23.6%.
  - TII found that background filtering *hurt* LiDAR (DBA 0.44 -> 0.28).
  - Ranked ideas: crop to the field of view with finer azimuth bins; GPS-guided target cluster; static background kept as its own channel; late fusion; modality balancing.
- `scripts/late_fusion.py`: log p_A + w log p_B, with w chosen leave-one-fold-out by NLL on the other folds' validation predictions. Outputs `outputs/crossval_s31/late_fusion*.jsonl`.
  - camprob tf_all + LiDAR (lidprob or raw maps): **w = 0 in every fold**, so no gain.
  - Positive control, tf_gps + camera camprob: w 0.10-0.15. All +1.29 / +0.89 pts (5/5); link +3.08 / +2.43 (5/5); dB lower 5/5. This is the best all-frames S31 number so far (about 50.7% at h1).
  - tf_gps + LiDAR lidprob: w 0.05-0.10. All +0.43 / +0.23 (5/5, 4/5); link +0.57 / +0.63.
  - So LiDAR carries a little information beyond GPS and none beyond the camera.

## 11t. Night of 2026-11-06: three jobs running (LiDAR v2, S9->S31, DT31->S31)

- **LiDAR data diagnosis** (`outputs/lidar_diag/`: `summary.json`, `detector_params.json`, PNGs and scripts):
  - The target is invisible past about 42 m. Points on the vehicle: about 13 at 20 m, 0 at 40 m. Cause: 32 channels about 1.3 deg apart, mounted about 0.9 m up.
  - Other vehicles appear in 65% of frames.
  - LiDAR-GPS alignment is fine: median 0.35 deg, lag 0.
  - Ground sits at z about -0.92, so the v1 maps (z > -1.0) included ground returns.
  - Beam sector: beam 0 at -120.5 deg, -1.62 deg per beam, about 102 deg in total.
  - Upper bound for an oracle LiDAR azimuth: 0.45 on the frames where the target is seen, against 0.59 for GPS. The mean of the two is worse than GPS alone.
- **LiDAR v2** (`outputs/run_s31_lidar2.ps1`, log `outputs/s31_lidar2.log`, EXIT `S31_LIDAR2_EXIT`):
  - Map: sector 132-245 deg, 160 azimuth bins (0.71 deg), 64 x 0.75 m range bins (48 m), z > -0.6, two channels (log-count and residual).
  - Then: cross-fitted CNN (`_lid2prob`), probe, CV of tf_image `_lid2prob` and tf_all `_camlid2prob`, rescoring, and late fusion against camprob and against GPS.
- **S9 -> S31** (`scripts/cross_scenario.py`, run `outputs/run_s31_cross_scenario.ps1`, log `outputs/s31_cross_scenario.log`, EXIT `S31_XS_EXIT`):
  - Codebook orientation is the same in both scenarios.
  - Smoke test: zero-shot fails (S9's sweep speed carries over). S9-pretrained then fine-tuned scored 0.573 on link frames against 0.544 from scratch (1 fold, 1 seed only).
- **DT31 -> S31** (`scripts/build_dt31_powers.py`, `src/beammgmt/data/deepverse.py`, `scripts/sim_to_real.py`; run `outputs/run_s31_sim_to_real.ps1`, log `outputs/s31_sim_to_real.log`, EXIT `S31_S2R_EXIT`):
  - Codebook fitted to S31: mirrored, +-45 deg uniform in sin, shift -5.
  - On held-out link frames, DT31's best beam is within +-2 of the measured best beam 87-89% of the time.
  - Arms: dt31all (twin includes the validation passes' geometry), dt31strict (training passes only), each zero-shot and fine-tuned.

## 11u. LiDAR v2 verdict (2026-11-06 20:47)

- `S31_LIDAR2_EXIT 0` at 20:46. CNN held 0.248, outer-val 0.246. Probe gap -0.017, so it passes.
- LiDAR v2 alone vs v1 log-probs: all +5.3 / +4.3 pts (5/5); link +3.6 / +1.4 (4/5); dB lower 4-5/5. tf_image_lid2prob scores 0.283 all, 0.361 link.
- tf_all_camlid2prob vs tf_all_camprob: all -0.8 / -0.2 pts (1/5, 2/5); link -1.1 / -0.3.
- Late fusion: camprob + lid2 gives w = 0 in every fold. GPS + lid2 gives w 0.05-0.10, all +0.35 pts, link +0.97 pts, dB lower 5/5.
- **Final LiDAR verdict for S31:** a better representation improves LiDAR alone by about 5 pts but adds nothing over the cross-fitted camera. The cause is physical (target invisible past about 42 m). README updated.

## 11v. S9 -> S31 results (2026-11-06 20:48)

`S31_XS_EXIT 0` at 20:47. Summary: `python scripts/cross_scenario.py --summarize`. Paired against in-domain S31 from scratch, 5 folds:
- **Zero-shot fails.** Top-1 -42 / -41 pts on all frames and -50 / -54 on link frames (tf_beam_xs, h1 / h5). LSTM is the same. dB +0.8 to +3.4.
  - Training S9 with reversed passes (`_rev`) and checking flipped beams both still fail (-40 pts).
  - The cause is S9's beam dynamics: close range, about 1.3 beams per step, against about 0 on S31. They do not carry across sites.
- **Fine-tuned vs from scratch: no meaningful gain.**
  - tf_beam_xsft: all +0.3 / -0.2 pts, link +1.1 (s.e. 0.7) / +0.3.
  - lstm_beam_xsft: all -0.1 / +0.6, link +1.2 (s.e. 0.4) / +0.8.
  - The `_rev` variants are about 0.
  - The 1-fold smoke-test gains (0.573, 0.614) were noise.
- Reading: beam-history models learn site-specific dynamics. This motivates pretraining on a twin of the same site (DT31) instead of another real site.

## 11w. DT31 -> S31 results and follow-ups (2026-11-06 21:00)

`S31_S2R_EXIT 0` at 20:56. Summary: `python scripts/sim_to_real.py --summarize`. Paired against S31 from scratch, 5 folds, h1 (h5 similar):
- **Zero-shot twin** (`_dt31all` / `_dt31strict`):
  - tf_beam all 33.6% / 33.0% (scratch 44.8%; persistence 37.5%; S9 zero-shot 2.4%); link 38.7% / 36.9%.
  - LSTM is similar.
  - So the twin transfers far better than another real site, but on its own it is below persistence.
- **Twin pretraining then full-data fine-tune:** tf -0.9 / -0.3 pts, link -0.3 / +0.1; LSTM -1.5 to -2.0. No gain when about 5k real windows are available.
- **Follow-ups running** (sim_to_real.py now has `--train-frac` and a tf_gps config):
  - `outputs/run_s31_s2r_gps.ps1` (log `outputs/s31_s2r_gps.log`, EXIT `S31_S2R_GPS_EXIT`; results `sim_to_real_gps.jsonl`): GPS -> beam learned on the twin, zero-shot on real S31, full data then 10/25/50% real.
  - `outputs/run_s31_s2r_lowdata.ps1` (log `outputs/s31_s2r_lowdata.log`, EXIT `S31_S2R_LOWDATA_EXIT`): tf_beam and lstm_beam at 10/25/50% of real training passes. Arms: scratch, dt31all_ft and dt31strict_ft on the same subset.

## 11x. DT31 low-data curve, epoch-matched controls, and the 30-epoch problem (2026-11-06 23:05)

Twin fine-tune = 30 twin + 30 real epochs, so every twin gain was re-checked against a
60-epoch from-scratch control (`--scratch-only --epochs 60`, `sim_to_real_scratch_e60.jsonl`;
`crossval.py --epochs 60 --label-suffix _e60`, `rescored_e60.jsonl`).

* Low data (beam history, twin then fine-tune minus 60-epoch scratch, all / link, h1):
  tf_beam 10% +7.6 / +16.0 pts (5/5), 25% +4.3 / +7.6 (5/5); lstm_beam 10% +6.5 / +15.0,
  25% +2.1 / +5.2. h5 similar. 50%: about 0; 100%: -0.3 to -1.7. **Survives the control.**
  dt31strict (twin of training passes only) = dt31all, so no validation-geometry leak.
* GPS (tf_gps, full data): e30 49.4 / 55.0, **e60 50.7 / 58.3**, twin ft 51.1 / 58.2 (h1);
  h5 e30 47.6, e60 49.8, twin 50.8. Twin minus e60: h1 +0.4 all (5/5), -0.1 link; h5 +1.0 / +1.2
  (5/5). Most of the first-reported +1.7 was extra epochs.
* **The 30-epoch protocol undertrains tf_gps** (+1.3 all, +3.3 link from 30 -> 60). tf_gps e60
  alone equals the old best "GPS + camprob late fusion" (50.7). Camera over tf_gps_e60 (late
  fusion, `late_fusion_twin.jsonl`): +0.24 all / +0.58 link h1 (5/5), +0.13 / +0.38 h5 (3/5).
* Running: epoch-budget reruns `outputs/run_s31_epochs_{A,B}.ps1` (A: tf_all_camprob_e60,
  tf_beam_e60; B: tf_image_camprob_e60, lstm_all_camprob_e60, tf_gps_e120), results
  `results_epochs_{A,B}.jsonl`, rescored `rescored_<cfg><label>.jsonl`. The S31 ranking
  (camera leads on link frames?) is only claimed after these. GPS twin low-data run
  (`sim_to_real_gps.jsonl`) continues. late_fusion.py takes `config:img:label:ckpt_dir`.

## 11y. Audit -> protocol v2 (2026-11-07 ~01:10)

Audit record: `docs/AUDIT_20261106.md` (3 auditors; S31 camera headline, DT31 and overhead claims
undermined; README carries a notice). Fixes committed:
* 44bfa99 outputs/*.ps1, *.jsonl, *.json tracked. Remote backup NOT done: `gh repo create` was
  blocked by the permission classifier; the user must run it (`gh repo create Dakksh-Git/5G-Beam-Management
  --private --source . --remote origin --push`).
* 274c71b protocol v2: `crossval.py --recipe v2` = `gps_mode="geo"` (causal fixes: interpolated
  S31 fixes replaced by constant-velocity extrapolation from past real fixes; fixed-scale
  position/range/bearing Fourier harmonics 1..32/displacement/valid flag), pre-LN + token LayerNorm,
  warmup 3 ep, grad clip 1.0, early stopping on an inner 15% pass split (seed 1000+fold, patience 12,
  reduce-on-plateau, max 150), best weights saved as last.pt. `protocol.model_extras` shared by
  crossval / rescore (`--recipe v2`) / late_fusion (`--recipe v2`).
* fcef765 (agent) DT31 codebook per fold on training passes (`scripts/build_dt31_perfold.py`,
  `sim_to_real.py --per-fold-codebook`). Leak small at full data (32.8 -> 32.5% held-out exact),
  up to 10 pts at 10-25%. Reverse-direction bias (-1.7 beams) is NOT the codebook: a 1-2 frame
  timing offset between measured beams and GPS fits it (lag 1 cuts MAE 0.99 -> 0.91 beams).
* 7e53913 (agent) `sim_to_real.py --recipe v2` (early stopping everywhere, ft lr 3e-4, persistence rows).
* 9361299 (agent) BM-Case2: Set-B L1-RSRP history -> future best of 64, closed-loop K+M beams
  (`scripts/crossval_case2.py`, `src/beammgmt/{data,models,eval}/case2.py`).
* d229213 `scripts/compare_models.py`: pass-bootstrap CI + sign-flip p from *_frames.npz.
  Old camera vs tf_gps_e60: link top1 +1.7 (p 0.20), link dB -0.010 (p 0.03); all top1 -1.6 (p 0.004).

Running (2026-11-07 01:10): `run_s31_v2_{a,b}.ps1` (S31 v2: tf_gps tf_beam lstm_beam / camprob
tf_all tf_image lstm_all tf_beam_image), `run_s31_s2r_v2.ps1` (DT31 v2 per-fold, fracs 1.0..0.1),
`run_s31_case2.ps1` (K 8/16 x rsrp, rsrp+gps, rsrp+gps+camprob). Stopped: e120 GPS (superseded),
step-matched control (superseded). Scenario 32 zip downloading via Chrome (Dropbox, no sign-in)
for the untouched confirmatory test (S32-34 College Ave: 3235 / 3981 / 4439 samples).
Plan: freeze v2 pipeline on S9/S31 dev, pre-register comparisons, run once on S32(-34).
Pending robustness: GPS lag sensitivity (timing offset), missing-modality, latency/params.
