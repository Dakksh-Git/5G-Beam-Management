# Transformer-Based Predictive Beam Management for 5G-Advanced mmWave MIMO Networks

Major Project 1. Predicts the next optimal beam index in a mmWave MIMO codebook from
a history of past beam indices / sensing data, using a transformer-encoder architecture,
motivated by 3GPP Release 18/19's standardized AI/ML-for-beam-management use case
(TR 38.843, `NR_AIML_air` work item).

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # match your CUDA driver
pip install -r requirements.txt
pip install -e .
```

Verify GPU is visible: `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`

Run tests: `pytest`

## Project structure

```
configs/            Hydra configs (data/, model/, train/ groups)
src/beammgmt/
  data/              dataset loaders (synthetic smoke-test, DeepMIMO, DeepSense6G)
  models/            LSTM baseline, transformer beam predictor, multimodal fusion transformer
  train/             training loop (Trainer class)
  eval/              metrics: top-k accuracy, DBA score, persistence baseline
  utils/             seeding etc.
scripts/train.py      CLI entry point (Hydra-driven)
tests/                 pytest unit tests
data/raw/              downloaded datasets (gitignored)
outputs/                checkpoints + tensorboard logs (gitignored)
```

## Status (2026-11-04)

Current state, results and open decisions: **`SESSION_HANDOFF_20261104.md`**. In short:
every cross-validated run re-scored with the 3GPP TR 38.843 KPIs (L1-RSRP difference
in dB, top-1 within 1 dB) and against a new constant-velocity baseline
(`outputs/crossval/results_v2.jsonl`, `python scripts/crossval.py --summarize`); a
top-K sweep-overhead evaluation (`scripts/overhead_curve.py`; at 5 steps ahead the
transformer needs 4 of 64 beams for 0.06 dB mean loss); FMCW radar added as a fourth
input (`scripts/extract_radar_features.py`, `src/beammgmt/data/radar.py`); report
figures in `docs/figures/` (`scripts/make_figures.py`). Reproducible environment:
`requirements-lock.txt`.

### BM-Case1 (spatial): measure Set B, predict the best of 64 (Scenario 9, 5 folds by pass)

`python scripts/crossval_spatial.py` (CPU, ~30 min; `--summarize` prints the table).
Set B = uniform subset of the 64 beams (TR 38.843 "Set B subset of Set A"); MLP over
relative-dB Set B profiles, 3 seeds, last epoch. Non-AI baselines: strongest Set B beam,
and parabolic dB interpolation around it.

| Set B | model | top-1 | L1-RSRP diff | within 1 dB | served loss, Set B + 2 extra beams |
|---|---|---|---|---|---|
| 4 | strongest of Set B | 2.3% | 3.76 dB | 21.2% | 2.88 dB |
| 4 | MLP, 1 snapshot | 48.9% | 1.29 dB | 76.6% | 0.44 dB |
| 4 | MLP, 4 snapshots | 56.0% | 0.30 dB | 93.2% | 0.10 dB |
| 8 | strongest of Set B | 9.2% | 1.33 dB | 50.6% | 0.56 dB |
| 8 | parabolic | 7.6% | 1.64 dB | 47.2% | 0.67 dB |
| 8 | MLP, 1 snapshot | 61.4% | 0.25 dB | 93.2% | 0.06 dB |
| 16 | parabolic | 39.0% | 0.28 dB | 93.1% | 0.03 dB |
| 16 | MLP, 1 snapshot | 66.9% | 0.10 dB | 98.7% | 0.01 dB |

MLP beats the best non-AI baseline on dB loss in 5/5 folds at every Set B size.
History (4 snapshots) helps a lot when Set B is sparse (4 beams: 1.29 -> 0.30 dB) and
slightly hurts when it is dense (16 beams: 0.10 -> 0.12 dB). Parabolic interpolation
only helps at 16 beams: with 8 the Set B spacing exceeds the main-lobe width of the
16-element array, so the three points do not lie on one lobe.

## Status (2026-09-30)

Phase 0-3 working end-to-end, on real data:

- LSTM baseline + transformer model implemented (`src/beammgmt/models/`)
- Metrics implemented: top-k accuracy, and the DBA score exactly as the ITU AI/ML 5G
  Challenge paper defines it (arXiv:2209.07519: average over top-1/2/3 prediction
  sets, Delta = 5). Before 2026-09-30 `distance_based_accuracy` was a different,
  much more lenient formula (top-1 only, linear decay out to 32 beams) — any DBA
  number logged before then is not comparable to the literature.
- `scripts/train.py` prints a persistence ("repeat the last beam") baseline on the
  val split before training — the floor every model has to clear.
- Training loop + Hydra config system working (`scripts/train.py`)
- **Real DeepMIMO data pipeline working**: `src/beammgmt/data/deepmimo.py` loads the
  'o1_60' scenario (18-BS outdoor mmWave scenario, downloaded via the `deepmimo` v4
  pip package — no manual registration needed, contrary to what the initial research
  pass assumed; see note below), turns spatially-contiguous rows of the receiver grid
  into UE trajectories, and labels each snapshot with its optimal beam index via a
  DFT codebook + matched-filter gain (`deepmimo.steering_vec`).
- Synthetic dataset (`src/beammgmt/data/synthetic.py`) still kept as a fast pipeline
  smoke-test independent of the real data.

**Scaled result** (all 18 BS/tx_sets, full street rows, 467K sequences, 64-beam
codebook, 32-antenna ULA, seq_len=8, 30 epochs, cosine LR schedule, leakage-free
split — see "Split correctness" below):
- Transformer: top-1 73.2% at epoch 30, val loss still decreasing (not yet overfit)
- LSTM: peaks at top-1 73.6% around epoch 12, then overfits (val loss climbs while
  train loss keeps falling)

**Read these against the persistence baseline, measured 2026-09-30 on the same val
split: 67.7% top-1.** Both models are only ~5.5 points above "repeat the last beam" —
at 0.2 m per step the optimal beam simply doesn't change in two thirds of windows, so
most of the 73% is not learned prediction. The DeepMIMO task as configured is too
easy to separate the models; see "Next".

Essentially tied on best accuracy, but the training dynamics differ meaningfully: LSTM
converges faster but starts memorizing training trajectories after ~12 epochs; the
transformer keeps generalizing cleanly through 30 epochs without overfitting and was
likely still improving. A legitimate, reportable result — worth trying more epochs on
the transformer and/or regularization on the LSTM as a follow-up.

Run it: `python scripts/train.py data=deepmimo model=transformer` (or `model=lstm`).
Swap back to the synthetic smoke test with `data=synthetic`.

### DeepSense6G Scenario 9 (real-world measurements) — beam-history baseline

`src/beammgmt/data/deepsense6g.py` loads Scenario 9 (V2I, 60 GHz, 64-beam codebook,
5964 samples in 136 vehicle passes at ~9 Hz; hand-downloaded from deepsense6g.net,
extracted to `data/raw/deepsense6g/scenario9/`). Windows are cut inside one pass and
train/val splits whole passes (`group_ids` = the CSV's `seq_index`). Labels are the
measured `unit1_beam_index`, converted from the CSV's 1-based to 0-based and checked
against the argmax of every power vector. Power vectors, calibrated UE GPS, BS GPS and
image paths are loaded per sample for the multimodal models; `__getitem__` currently
returns beam history only.

4876 sequences (seq_len=8), 27 of 136 passes held out (942 val sequences), 30 epochs,
single seed:

| | top-1 | top-3 | DBA |
|---|---|---|---|
| Persistence | 21.6% | 48.5% | 0.720 |
| Transformer (epoch 30) | 53.6% | 89.4% | 0.922 |
| LSTM (epoch 30) | 54.5% | 88.0% | 0.919 |

Here the beam changes almost every step, so both models learn real dynamics (+32
points top-1 over persistence). Transformer and LSTM are again indistinguishable:
with 942 val sequences one standard error on top-1 is ~1.6 points, and this is one
seed. Both overfit mildly after ~epoch 17 (val loss flat, train loss falling).

Run it: `python scripts/train.py data=deepsense6g model=transformer`.

Caveats: the `unit2_direction` column is 0 for every row in this download, despite
the site documenting 0/1, so direction is not usable as a label or split key.
Scenario 9 is not one of the ITU challenge scenarios (31-34), so DBA here cannot be
compared to the published challenge leaderboard numbers.

### DeepSense6G Scenario 9 — multimodal fusion (first pass, single seed)

`src/beammgmt/models/multimodal.py` (`model=multimodal`) is one transformer encoder
over tokens from any subset of beam history, UE GPS and camera, chosen with
`model.modalities=[...]`. Camera input is cached frozen ImageNet ResNet-18 features,
pooled into 16 left-to-right strips per frame (`scripts/extract_image_features.py`,
run once; needs `torchvision`). `data.horizon=N` predicts N steps ahead (one step is
~0.11 s).

Same split as above (27 of 136 passes held out), 30 epochs, last-epoch numbers, seed 0:

| Input | 1 step: top-1 | top-3 | DBA | 5 steps: top-1 | top-3 | DBA |
|---|---|---|---|---|---|---|
| Persistence | 21.6% | 48.5% | 0.720 | 1.3% | 2.4% | 0.080 |
| Beam history (LSTM) | 54.5% | 88.0% | 0.919 | 45.2% | 82.0% | 0.881 |
| Beam history | 52.0% | 88.9% | 0.920 | 48.4% | 81.8% | 0.886 |
| GPS | 34.8% | 64.0% | 0.770 | 33.8% | 61.5% | 0.757 |
| Camera | 57.3% | 91.5% | 0.935 | 50.6% | 86.5% | 0.909 |
| Beam + GPS | 53.9% | 88.0% | 0.923 | — | — | — |
| Beam + camera | 57.0% | 91.4% | 0.933 | 48.0% | 85.1% | 0.898 |
| Beam + GPS + camera | 57.3% | 90.6% | 0.932 | 50.0% | 85.9% | 0.902 |

What this does and does not show:

- Camera input is consistently a few points ahead of beam history, and it needs no
  beam sweep at all to produce its prediction. GPS alone is clearly the weakest.
- Fusing modalities does **not** beat camera alone in these runs.
- The gaps between the beam/camera/fused rows (3-5 points) are about two to three
  standard errors on ~900 val sequences from one seed and one split. Treat the
  ordering as provisional until the k-fold, multi-seed runs are done.
- Every input tops out near 55-57% top-1 while top-5 is 94-98%: the measured
  best beam flips between near-equal neighbours, so top-1 is partly label noise.
  A power-based metric (received power of the predicted beam relative to the best
  beam, available from the stored power vectors) would measure what matters.

Run it: `python scripts/train.py data=deepsense6g model=multimodal`
(add `"model.modalities=[image]"`, `data.horizon=5`, etc.).

### Split correctness (important — read before trusting any earlier numbers)

DeepMIMO sequences are overlapping sliding windows (stride 1) over each street
trajectory — consecutive sequences share 7 of 8 beam-history positions. A plain
random train/val split (used in the first scaled run) puts near-duplicate windows on
both sides, leaking train information into val and inflating accuracy. Fixed in
`scripts/train.py::split_dataset` by grouping sequences by `(tx_id, row_id)` and
splitting whole trajectories — verified zero group overlap between train/val. All
numbers above are post-fix. Numbers reported before this session's second DeepMIMO
scaling pass may be optimistically biased.

### Correction to initial research

The original research pass concluded DeepMIMO required manual website registration
with no programmatic download. That's outdated — the `deepmimo` pip package (v4.0.5)
has a full remote API (`deepmimo.search()`, `deepmimo.download()`) that downloads
scenarios directly, no registration step found. Scenario data lands in a
package-managed folder controlled by `deepmimo.config.set('scenarios_folder', ...)`
(set to `data/raw/deepmimo` here), not wherever `output_dir` on `download()` points —
`output_dir` only controls the intermediate zip's location.

### DeepSense6G Scenario 9 — cross-validated (supersedes the single-split table above)

`scripts/crossval.py`: 5-fold over whole passes x 3 seeds, every configuration on the
same folds and seeds, last-epoch metrics, results in `outputs/crossval/results.jsonl`
(`--summarize` prints the tables and paired fold-level comparisons). "power" =
received power of the predicted beam / power of the best beam (`power_ratio`).
Camera = frozen ImageNet ResNet-18 strips. `lstm_*` is `MultimodalBeamLSTM`, the
recurrent model on exactly the same inputs as the transformer.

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

- The single-split "camera beats beam history by 5 points" was split noise: across
  folds they are level.
- Fusion adds at most ~1 point over the best single input.
- Transformer vs LSTM: tied on beam history at 1 step; ahead on every sensing input,
  e.g. camera at 5 steps +2.5 top-3 / +0.016 power, all-inputs at 5 steps +3.5 top-3 /
  +0.021 power, each ahead in 5 of 5 folds. Real but modest.
- Top-1 ~54% while power ~0.96: most top-1 misses are near-equal neighbouring beams.

**Fine-tuned camera backbone — made things worse (partial run).**
`scripts/finetune_image_backbone.py` fine-tunes ResNet-18 per fold on "current beam
from this frame", training passes only, and caches features per fold. As a
single-frame classifier it does well on held-out passes: top-1 55.5-59.5%, top-3
88.8-91.2%, power 0.962-0.968 across the 5 folds
(`outputs/crossval/finetune.jsonl`). But sequence models trained on those features
are *worse* than on frozen ones: 18 of the first 19 cross-validation runs (folds 0-1,
1 step ahead) lost top-1, the transformer by ~6-9 points. The cross-validation rerun
was stopped by the tool's background time limit after those 19 runs.

Likely cause: the backbone reaches train loss ~0.38, so features of the frames it was
fine-tuned on are far cleaner than features of held-out frames; the sequence model
learns to trust them and meets a different distribution at validation (the usual
stacking problem). The standard remedy is out-of-fold features for the training
frames (nested fine-tuning, ~5x the ~2.5 h fine-tuning cost), or end-to-end training.

### Next

- Decide how to use a fine-tuned camera backbone without the train/val feature shift
  (out-of-fold features, lighter fine-tuning, or end-to-end), or stay with frozen.
- Bounding boxes provided with the scenario as a camera input; then LiDAR/radar.
- DeepMIMO: make the task harder than persistence (larger stride between snapshots
  and/or more antennas/beams), report accuracy on beam-change windows separately, and
  scale to the other `rx_set`s for seen/unseen-street evaluation (docs/RESEARCH.md §7).
- For literature-comparable DBA: DeepSense6G scenarios 31-34 (the ITU challenge set).

## Research background

Full literature review, 3GPP standards references (TR 38.843, TR 38.901), dataset
comparison, and tooling survey compiled 2026-09-28 — see conversation history / ask
Claude to regenerate as a reference doc if needed.
