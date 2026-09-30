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

### Next

- k-fold over passes x several seeds on Scenario 9, mean +/- std per row of the fusion
  table — nothing in it is settled on one seed.
- Power-ratio metric from the stored power vectors (top-1 is label-noise limited).
- Stronger vision input: fine-tune the image backbone instead of frozen ImageNet
  features, and/or use the provided bounding boxes; then LiDAR/radar.
- A sensing-only LSTM/GRU baseline on the same image features, so the transformer is
  compared against a recurrent model on the input where it might actually differ.
- DeepMIMO: make the task harder than persistence (larger stride between snapshots
  and/or more antennas/beams), report accuracy on beam-change windows separately, and
  scale to the other `rx_set`s for seen/unseen-street evaluation (docs/RESEARCH.md §7).
- For literature-comparable DBA: DeepSense6G scenarios 31-34 (the ITU challenge set).

## Research background

Full literature review, 3GPP standards references (TR 38.843, TR 38.901), dataset
comparison, and tooling survey compiled 2026-09-28 — see conversation history / ask
Claude to regenerate as a reference doc if needed.
