# Session Handoff — 2026-09-30 (B, end of day)

Major Project 1: Transformer-Based Predictive Beam Management for 5G-Advanced mmWave MIMO.
Repo: `C:\5G-Beam-Management`. **This file supersedes `SESSION_HANDOFF_20260930.md` and
`SESSION_HANDOFF_20260928.md`** (both kept for history). Results tables also live in
`README.md`; literature/standards background in `docs/RESEARCH.md`.

Read this whole file before doing anything. Section 9 lists the open decision the user
still has to make; do not pick an option for them.

---

## 0. TL;DR

- DeepSense6G Scenario 9 (real measurements) is downloaded, loaded, and cross-validated
  (5 folds by vehicle pass x 3 seeds) for 8 model/input configurations at 1 and 5 steps
  ahead. That table (section 5) is the trustworthy result of the project so far.
- Headline: the transformer beats a same-input LSTM on sensing inputs by a small,
  fold-consistent margin; camera and beam history are level; fusion adds <= ~1 point;
  top-1 ~54% but received power ~0.96 of the best beam (top-1 misses are mostly
  near-equal neighbouring beams).
- Two methodology bugs found and fixed: the DBA metric was not the ITU formula; no
  trivial ("repeat the last beam") baseline had ever been measured — on DeepMIMO it
  scores 67.7% vs the models' ~73%, so the DeepMIMO task as configured is too easy.
- Fine-tuning the ResNet-18 camera backbone per fold helped single-frame prediction but
  **hurt** the sequence models (18/19 finished runs). Likely train/val feature shift.
  Open decision (section 9).
- Overall completion estimate given to the user: **~40-45%** (section 10).
- A clickable demo mockup exists (section 8). Local file is AHEAD of the published
  version and the user did not want the latest change — see 8.3.

---

## 1. Repo, branch, environment

- Branch: **`deepsense6g-multimodal`** (created this session from `master`; no remote,
  nothing pushed). `master` is still at `88fb00e`.
- Commits this session:
  - `2eb2283` DeepSense6G Scenario 9 pipeline, multimodal fusion transformer, ITU DBA fix
  - `b4ed682` grouped k-fold evaluation, power-ratio metric, recurrent multimodal
    baseline, per-fold backbone fine-tuning
- Uncommitted: `docs/demo_mockup.html` (untracked), and this handoff file.
- Tests: **41 pass** (`.venv/Scripts/python.exe -m pytest -q`, ~20-55 s).
- Env: Windows 11, RTX 4060 Laptop 8 GB, Python 3.13.2 venv at `.venv` (no conda).
  torch 2.6.0+cu124, **torchvision 0.21.0+cu124 (installed this session)**, DeepMIMO
  4.0.5, numpy 2.2.6, pandas 3.0.6, scipy 1.18.1, hydra-core 1.3.7.
  README setup line now installs `torch torchvision` from the cu124 index.
- Windows gotchas:
  - Set `PYTHONUTF8=1` / `PYTHONIOENCODING=utf-8` when piping output: the deepmimo
    package prints a `Δ` that cp1252 cannot encode (crashes with UnicodeEncodeError).
  - tqdm progress bars flood captured logs; the Trainer now has `verbose=False`.
  - Long jobs launched as background shell tasks from Claude Code can be killed at a
    time limit (the fine-tuned cross-validation was killed after ~10 min, while earlier
    2-3 h jobs survived — behaviour was inconsistent). For multi-hour runs, have the
    user run the command in their own terminal (`! <command>`), or rely on the scripts'
    resume support.

## 2. Data on disk (all gitignored)

| Path | What | Size |
|---|---|---|
| `data/raw/deepmimo/o1_60/` | DeepMIMO o1_60 (18 BS, 60 GHz), via `deepmimo` pip package | 20.1 GB, 4161 files |
| `data/raw/deepsense6g/scenario9/` | DeepSense6G Scenario 9, extracted | 7.3 GB, 48,230 files |
| `data/raw/deepsense6g/scenario9_dev.zip` | original download, kept as backup (user can delete) | 3.0 GB |
| `data/processed/deepsense6g/scenario9_arrays.npz` | cached power vectors + GPS | 3 MB |
| `data/processed/deepsense6g/scenario9_resnet18_w16.npy` | frozen ResNet-18 strip features (5964, 16, 512) fp16 | 98 MB |
| `data/processed/deepsense6g/scenario9_resnet18_w16_ft_fold{0..4}.npy` | per-fold fine-tuned features | 5 x 98 MB |
| `outputs/crossval/results.jsonl` | every cross-validation run (269 lines incl. 10 persistence + 19 `_ft`) | |
| `outputs/crossval/finetune.jsonl` | single-frame metrics of the 5 fine-tuned backbones | |
| `outputs/crossval/checkpoints/` | per-run checkpoints | 443 MB |

### How Scenario 9 was obtained
- Login page is `https://www.deepsense6g.net/login` (no link in the site menu; reached
  via "Sign in to Download" on a scenario page). User has an account and signed in
  themselves (Claude must never create accounts or type passwords).
- The Download button is a Dropbox link to `scenario9_dev.zip` (3.19 GB); fetched with
  `curl ... dl=1` straight into the repo, `unzip -t` clean, extracted and renamed
  `scenario9_dev/` -> `scenario9/`.

### Facts about Scenario 9 (checked on disk)
- 5964 samples, **136 vehicle passes** (`seq_index`), 30-65 samples/pass, ~9 Hz
  (median gap 0.111 s, max 0.169 s, no gaps inside a pass).
- `unit1_beam_index` is **1-based** and equals argmax(power)+1 on every row; loader
  converts to 0-based and asserts the match.
- `unit2_direction` is 0 on every row although the site documents 0/1 — unusable.
- Modalities: RGB 960x540 (110° FoV camera), 64-dim power vector (16-element 60 GHz
  array, over-sampled 64-beam codebook), unit1 GPS (fixed), unit2 GPS raw +
  **calibrated** (loader uses calibrated), 2D LiDAR (`lidar_data`, `lidar_SCR_data`,
  each frame a `(460, 2)` float array), FMCW radar 76-81 GHz (each frame a
  **`(4, 256, 128)` complex64 raw cube = 4 Rx antennas x 256 samples x 128 chirps**),
  YOLO bounding boxes in `resources/annotations/bbox` (classes: 0 = Tx, 1 = Distractor),
  and `resources/lidar_no_user_data`.
- UE position relative to BS: east 4.9-12.9 m, north -10.2..9.3 m.
- Scenario 9 is **not** an ITU-challenge scenario (those are 31-34), so its DBA cannot
  be compared with the challenge leaderboard.

## 3. Code map (what exists now)

| File | Purpose |
|---|---|
| `src/beammgmt/data/deepsense6g.py` | `DeepSense6GBeamDataset`: windows inside one pass only; `modalities` (beam/gps/image), `horizon`, `image_width_bins`, `image_suffix`, `load_image_features()`; attributes `beams`, `powers`, `ue_positions`, `bs_position`, `image_paths`, `seq_index`, `window_starts`, `target_index`, `group_ids`. GPS -> metres east/north of BS, standardised. `WindowBatches`: on-GPU batching, tested equal to DataLoader batches. |
| `src/beammgmt/data/splitting.py` | `split_dataset` (grouped on `group_ids` or DeepMIMO `(tx_id,row_id)`), `kfold_indices` (grouped k-fold). |
| `src/beammgmt/data/image_features.py` | `StripBackbone` (ResNet-18 conv stack at native 960x540, pooled over height into 16 left-to-right strips), `FrameDataset`, `frame_transform` (no flips — mirroring changes the beam), `extract_strip_features`. |
| `src/beammgmt/models/multimodal.py` | `MultimodalBeamTransformer`: tokens per step for beam / GPS / 16 image strips, sinusoidal time encoding + modality + strip embeddings, [CLS] pooling; any modality subset. |
| `src/beammgmt/models/lstm.py` | `BeamLSTM` (beam only) and `MultimodalBeamLSTM` (same inputs as the transformer, per-step concatenation -> 2-layer LSTM). |
| `src/beammgmt/eval/metrics.py` | `topk_accuracy`, **`distance_based_accuracy` = ITU definition (K=3, Δ=5)**, `persistence_logits`, `power_ratio`. |
| `src/beammgmt/train/trainer.py` | Trainer accepts dict inputs, `predict()`, `verbose`, `fit()` returns last-epoch metrics. |
| `scripts/train.py` | Hydra entry; prints persistence baseline and a `final |` line. `data=deepsense6g`, `model=multimodal`, `model.modalities=[...]`, `data.horizon=N`. |
| `scripts/crossval.py` | 5-fold x 3-seed runner over `CONFIGS`, resumable (skips finished runs), `--summarize` prints tables + paired fold-level comparisons, `--image-suffix-per-fold`, `--label-suffix`. |
| `scripts/extract_image_features.py` | frozen features (~2 min). |
| `scripts/finetune_image_backbone.py` | per-fold fine-tuning on training passes only, then feature extraction (~30 min/fold, CPU-decode bound). |
| `configs/data/deepsense6g.yaml`, `configs/model/multimodal.yaml` | configs. |
| `tests/test_deepsense6g.py`, `tests/test_crossval_pieces.py` (+ updated metric/model tests) | 41 tests total. |

Common commands:
```
python scripts/train.py data=deepsense6g model=multimodal "model.modalities=[beam,image]" data.horizon=5
python scripts/crossval.py --summarize
python scripts/crossval.py --image-suffix-per-fold _ft_fold --label-suffix _ft --configs lstm_image tf_image tf_beam_image lstm_all tf_all
```

## 4. Methodology fixes this session (do not regress)

1. **DBA metric** was top-1-only with linear decay to 32 beams — far more lenient than
   the ITU challenge. Now: DBA = mean over K=1..3 of Y_K, Y_K = 1 − mean_n
   min_{k≤K} min(|ŷ−y|/Δ, 1), Δ = 5 (arXiv:2209.07519, read via ar5iv). Challenge
   trains on scenarios 32-34 and tests 50/50 on those + unseen 31.
2. **Persistence baseline** now printed before every training run and included in
   cross-validation. Any model result must be read against it.
3. **Leakage**: windows never cross a pass; splits and folds are by pass. Same rule
   as DeepMIMO's `(tx_id,row_id)` grouping.
4. **Model selection**: all reported numbers are last-epoch; no best-epoch picking on
   the validation fold.
5. **Single-split numbers are not reliable**: the early single-split table claimed
   camera beat beam history by ~5 points; cross-validation showed they are level.

## 5. Results

### 5.1 DeepMIMO (earlier, re-read this session)
Transformer 73.2% / LSTM 73.6% top-1 (seq_len 8, 18 BS, 467K sequences). **Persistence
on the same val split: 67.7%** (history constant in 37% of windows; linear
extrapolation 60.5%). At 0.2 m per step the best beam rarely changes — the task needs
to be made harder before it can separate models.

### 5.2 DeepSense6G Scenario 9, cross-validated (frozen ResNet-18 camera features)
5 folds by pass x 3 seeds, 30 epochs, lr 1e-3, wd 1e-4, batch 128, seq_len 8, fold
partition `kfold_indices(..., seed=0)`. "Power" = received power of predicted beam /
power of best beam.

| Input, model | 1 step: top-1 | top-3 | power | 5 steps: top-1 | top-3 | power |
|---|---|---|---|---|---|---|
| Persistence | 22.7% | 48.7% | 0.837 | 1.9% | 3.2% | 0.320 |
| Beam, LSTM | 53.8% | 87.7% | 0.954 | 44.1% | 77.9% | 0.905 |
| Beam, transformer | 53.6% | 87.7% | 0.955 | 44.9% | 78.6% | 0.913 |
| GPS, transformer | 34.6% | 64.1% | 0.804 | 33.7% | 61.5% | 0.781 |
| Camera, LSTM | 52.8% | 87.6% | 0.952 | 44.1% | 76.9% | 0.898 |
| Camera, transformer | 53.9% | 88.8% | 0.956 | 44.9% | 79.5% | 0.914 |
| Beam + camera, transformer | 54.5% | 89.3% | 0.959 | 44.9% | 79.6% | 0.914 |
| All three, LSTM | 52.9% | 87.4% | 0.953 | 42.2% | 75.5% | 0.890 |
| All three, transformer | 54.5% | 89.2% | 0.959 | 44.0% | 78.9% | 0.910 |

Paired fold-level comparisons (from `--summarize`):
- Transformer vs LSTM, camera, 5 steps: +0.8 top-1, **+2.5 top-3, +0.016 power, 5/5 folds**.
- Transformer vs LSTM, all inputs, 5 steps: +1.8 top-1, **+3.5 top-3, +0.021 power, 5/5 folds**.
- Transformer vs LSTM, beam only: tied at 1 step; +0.85 top-1 at 5 steps, 5/5 folds.
- Camera vs beam (transformer): level (1 step +0.2 top-1; 5 steps −0.1).
- All inputs vs camera only: +0.6 at 1 step, −0.9 at 5 steps — fusion adds nothing.
- The vehicle crosses ~1.4 beams per step, so 5-step-ahead is a genuinely hard task.

### 5.3 Fine-tuned camera backbone (per fold, training passes only)
Single-frame "current beam from this frame" on held-out passes:

| Fold | top-1 | top-3 | power |
|---|---|---|---|
| 0 | 56.8% | 90.7% | 0.968 |
| 1 | 59.5% | 91.2% | 0.963 |
| 2 | 58.7% | 90.6% | 0.962 |
| 3 | 55.5% | 89.4% | 0.963 |
| 4 | 55.6% | 88.8% | 0.963 |

8 epochs, AdamW backbone lr 1e-4 / head 1e-3, AMP, colour jitter, batch 16; train
loss fell to ~0.38. **But** sequence models on these features were worse than on
frozen features in 18 of the 19 cross-validation runs that finished (folds 0-1,
1 step): transformer −6 to −9 top-1, LSTM less. The rerun (150 runs planned) was
killed by the background time limit after 19; it resumes with the command in section 3.

Diagnosis (hypothesis, not yet tested): the backbone overfits its training frames, so
training-frame features are "cleaner" than held-out features; the sequence model
learns to trust them (classic stacking problem).

## 6. Research done this session (with sources)

- **3GPP KPIs** for AI/ML beam management (TR 38.843, Rel-18/19): top-K beam
  prediction accuracy, **L1-RSRP difference (dB)** between predicted and best beam,
  and **"top-1 within 1 dB margin"**; link-quality KPIs (throughput, L1-RSRP).
  Use cases: BM-Case1 spatial (predict Set B from measured Set A) and BM-Case2
  temporal (our current task). Standardisation overview reports AI SBP 63.5% vs 10.7%
  non-AI, L1-RSRP diff 0.36 vs 4.22 dB. Sources: arXiv:2309.10575, arXiv:2404.15326.
  → `power_ratio` should also be reported as dB loss and within-1-dB rate.
- **DeepVerse 6G** (the thing the user half-remembered): same lab (Wireless
  Intelligence Lab, ASU); synthetic multi-modal digital-twin generator (wireless, radar,
  LiDAR, camera, position) built on DeepMIMO-style ray tracing; `pip install deepverse`;
  GitHub `wireless-intelligence-lab/DeepVerse6G-python`; site `https://deepverse6g.net`
  (note: `www.` fails TLS). Scenarios include Outdoor 1, Indoor 1, Carla Town 1/5, and
  **Digital Twin 1 and Digital Twin 31, mirroring DeepSense Scenarios 1 and 31**.
  Scenario files are downloaded from the site; whether that needs an account is
  UNCHECKED.
- **Environment-semantic vision** (arXiv:2302.06736, same lab): lightweight semantic
  info (boxes/masks) instead of raw pixels, similar accuracy, much less compute —
  relevant because raw frozen features did not help us.
- Radar-aided beam prediction (arXiv:2111.09676) uses range-angle / range-velocity maps
  from the raw radar cube. Scenario 9's radar files are exactly that raw cube.
- Sionna Visualizer (Angular + Chart.js + FastAPI + Sionna) as a reference for web
  dashboards; NVIDIA Aerial Omniverse Digital Twin for the digital-twin framing.
- User showed DeepVerse site hero images: (1) a spinning 3D LiDAR point cloud (rings on
  ground, stacked scanlines on objects, coloured by height); (2) radar heatmaps
  (likely range-angle on the left, range-vs-time or range-Doppler on the right —
  unlabelled on the site); (3) rendered twin vs real photo of the same corner with a
  64-beam power bar chart. All three are intended for the FINAL demo (section 8.2).

## 7. User preferences learned this session

- Prefers plain chat for decisions (existing memory); asks for status checks often
  ("check shell status") — answer with concrete counts and ETA.
- Wanted the work committed ("commit this and go ahead") — commits go on the feature
  branch; attribution line per system reminder.
- Wants detailed, comprehensive handoffs.
- **Demo visuals are for the final (100%) demonstration**, not necessarily for the
  mockup — user interrupted a mockup edit to say so. Ask before changing the mockup.
- Standing: result quality over training speed; this is an industry-grade project, no
  deadline.

## 8. Demo design

### 8.1 Published mockup
- `https://claude.ai/artifact/FUvtKo9vrW2CzR8Kcz2KW9` (private to the user), source
  `docs/demo_mockup.html`. **All data in it is synthetic**, labelled "Mockup ·
  synthetic data".
- Published version 3 contains: control rail (scenario 9 trained / 31 unseen, pass,
  model, compare-with, Temporal/Spatial task, horizon 1-5, sweep size or
  confidence-adaptive, play/step/scrub/speed, keyboard); **orbitable three.js 3D
  digital twin** (street, facades, BS pole, car, distractor truck, beam cones for
  predicted/best/measured, full codebook rays, LOS + facade-reflection ray paths, 2D
  LiDAR scan, measured power lobe, camera frustum, HTML labels; views Aerial / Behind
  BS / Follow car / Top); 2D camera view with attention strips and Tx/distractor boxes;
  top-down beam fan; power-per-beam bars; beam-over-time timeline with confidence
  strip; overhead-vs-power-loss curve with 1 dB line and clickable operating point;
  readouts (top-1, within 1 dB, top-1 loss, served loss, beams measured, latency);
  rolling monitor with drift pill; events list (blockages, worst misses).
- User feedback: "the 3D one works well".

### 8.2 Final demo plan (agreed direction, not built)
Replay of real held-out passes with real predictions, precomputed to JSON, played in an
offline single-page app (Plotly/three.js), optional live FastAPI inference to prove
latency, plus a recorded video backup. Panels:
1. 3D digital twin (DeepVerse Digital Twin 31 geometry) with predicted beam cone and
   ray paths.
2. Twin-vs-real side by side for the same frame (DeepVerse render vs DeepSense
   photo), each with its 64-beam power bars and the model's pick.
3. Radar panel: real range-angle and range-Doppler maps from the raw radar cube
   (FFT over samples = range, antennas = angle, chirps = Doppler), synced to replay.
4. 3D LiDAR point cloud coloured by height (Scenarios 31-39).
5. Camera with model input (boxes/mask), beam-over-time, overhead-vs-dB-loss curve,
   3GPP readouts (top-1, within 1 dB, L1-RSRP diff dB, beams measured, latency),
   monitoring panel (drift on unseen scenario), failure gallery.

### 8.3 Mockup local-file state — ACTION NEEDED
After v3 was published, radar heatmaps (range-angle / range-Doppler / range-time) and a
3D point-cloud LiDAR mode were patched into the **local** `docs/demo_mockup.html`
(syntax-checked, not viewed, **not published**). The user then said they meant the
final demo, not the mockup. Ask the user whether to keep these local additions
(and republish) or revert the file to published v3 (`Artifact` action `read` on the
URL returns v3).

## 9. Open decision for the user (camera backbone)

Options presented, with costs from this session's timings (fine-tune ~205 s/epoch,
~28 min per fold for 8 epochs; cross-validation ~40 s per image run):
1. **Out-of-fold features** (nested: 4 inner fine-tunes per outer fold, 20 total at
   ~20 min each ≈ 7 h + ~1 h cross-val). Proper fix; keeps rigorous evaluation.
   (An earlier message said ~12 h; ~7 h is the corrected estimate.)
2. **Lighter fine-tuning** (2-3 epochs, or only layer4, lower LR): <1 h + ~1 h
   cross-val; partial fix; tests the hypothesis.
3. **End-to-end** training: ~10 h per full run; single split only in practice.
4. **Stay frozen**, move on (bounding boxes, radar, LiDAR, DeepMIMO fixes).

Recommended sequence given to the user: first a ~10 min **linear-probe check** on the
cached features (train-frame vs held-out accuracy, frozen vs fine-tuned) to confirm the
shift; if confirmed, option 2; if option 2 beats frozen, spend option 1's 7 h for final
numbers; otherwise option 4. **User has not answered yet.**

## 10. Completion estimate (~40-45%) and remaining work

Weighted estimate given to the user: infrastructure ~100% (w10), datasets ~55% (w15),
models ~50% (w20), evaluation ~45% (w20), results supporting the thesis ~30% (w15),
report/write-up ~10% (w20).

Recommended order of remaining work:
1. Resolve the camera question (section 9). Cheap add-ons meanwhile: dB loss and
   "within 1 dB" metrics (needs one pass that saves logits), bounding boxes as an input.
2. **Radar**: compute range-angle / range-Doppler maps from Scenario 9's raw cubes,
   check the car is visible, then a radar encoder as a 4th input.
3. **Scenario 31 + DeepVerse Digital Twin 31**: unseen-scenario test, sim-to-real,
   twin-vs-real demo panel in one step. First check DeepVerse download access. DeepSense
   31-34 needs the manual sign-in download (user does sign-in; Claude can drive the
   download with permission). Then 3D LiDAR (31-39).
4. **Overhead reduction and latency** evaluation (3GPP framing), confidence-adaptive
   sweep curve.
5. **DeepMIMO**: larger snapshot stride / more antennas so persistence drops; report
   beam-change windows; other `rx_set`s for seen/unseen streets.
6. Final demo app (section 8.2), then the report (chapters, figures, presentation).

## 11. Housekeeping

- `scenario9_dev.zip` (3 GB) can be deleted if the user agrees.
- `outputs/crossval/checkpoints/` (443 MB) is only needed to re-score runs.
- Memory file `project_5g_beam_management.md` updated to point here.
- Old handoffs `SESSION_HANDOFF_20260928.md` and `SESSION_HANDOFF_20260930.md` are
  superseded; keep for history.
