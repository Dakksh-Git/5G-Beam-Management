# Session Handoff — 2026-09-28

Major Project 1: Transformer-Based Predictive Beam Management for 5G-Advanced mmWave MIMO.
Repo: `C:\5G-Beam-Management`. Full status/results detail is in `README.md` (kept current
each session) and `docs/RESEARCH.md` (literature/standards/tooling survey, written once,
not re-derived). This file is the "what happened, what's next" thread across sessions.

## Where things stand

**Phase 0-3 (synthetic + DeepMIMO single-modality path): done, working, on real data.**

- Scaffolding: Hydra configs, LSTM + transformer models, metrics (top-k accuracy, DBA
  score), training loop, synthetic smoke-test dataset — commit `20afaf4`.
- Real DeepMIMO pipeline: `o1_60` scenario (18 BS, 60GHz, ~20GB, downloaded via the
  `deepmimo` pip package v4.0.5 — no manual registration needed, contrary to the
  original research assumption) — commit `06c7784`.
- Scaled to all 18 BS, fixed a real train/val leakage bug (DeepMIMO sequences are
  overlapping sliding windows per trajectory; grouped split by `(tx_id, row_id)` fixes
  it) — commit `88fb00e`.
- **Trustworthy result** (467K sequences, 64-beam codebook, 30 epochs, leakage-free
  split): transformer 73.2% top-1 at epoch 30 and still improving/not overfit; LSTM
  peaks 73.6% top-1 at epoch 12 then overfits. Tied on peak accuracy, real difference
  in generalization behavior — reportable as-is.
- Any number from before commit `88fb00e`, or from a bare `random_split`, should be
  treated as unreliable (leakage-inflated).

**Phase 4 (DeepSense6G multimodal path): not started, access model now understood.**

Checked today via Claude in Chrome on deepsense6g.net (mirroring the DeepMIMO
access check, since the first assumption about DeepMIMO turned out wrong):

- No pip-installable API for DeepSense6G, unlike DeepMIMO. Each scenario page (e.g.
  `deepsense6g.net/scenarios/Scenarios 1-9/scenario-1`) only offers a **"Sign in to
  Download"** button — real manual account + hand-download of a `scenarioN.zip` per
  scenario, no scripted fetch available.
- After download, loading is plain `pandas.read_csv(scenarioN.csv)` — the CSV lists
  relative paths per sample: RGB `.jpg`, power-vector `.txt`, GPS `.txt`,
  radar/2D-lidar `.mat`, 3D-lidar `.ply`/`.csv`. No dataset-loader package; the site's
  own Python tutorials page (`deepsense6g.net/tutorials`) shows the manual load code
  to copy from (conda env setup, `open3d` for point clouds, etc.).
- **Scenario 9** is the concrete recommended starting point: V2I, day-time, vision +
  GPS + 64-beam mmWave power, 5964 samples — it's the exact scenario used in
  DeepSense6G's own tutorial code, so there's a working reference example to build
  the loader against.
- Scenarios 31-39 add 3D LiDAR + radar on top, for the fuller multimodal
  cross-attention fusion model once the vision+mmWave baseline works.

## Next steps (in order)

1. **DeepSense6G account + download**: register on deepsense6g.net, hand-download
   Scenario 9's zip (budget real time for this — it's manual, not scripted). Extract
   to `data/raw/deepsense6g/scenario9/` (matching the `data/raw/deepmimo/` convention).
2. Write `src/beammgmt/data/deepsense6g.py` loader modeled on the tutorial code
   (RGB + GPS + 64-beam power → same sequence/label shape the transformer/LSTM models
   already expect), reusing `split_dataset`'s grouped-split logic to avoid repeating
   the leakage bug on whatever DeepSense6G's own trajectory/sequence structure turns
   out to be.
3. Get a vision+mmWave-only baseline running on Scenario 9 before adding LiDAR/radar
   fusion — matches the project's own phased approach (single-modality real-data
   first, multimodal fusion second).
4. Separately, on the DeepMIMO side: scale beyond one street/BS (more `tx_set`/`rx_set`
   combos) for a fairer transformer-vs-LSTM comparison and to test spatial
   generalization (seen vs. unseen streets) — currently only `rx_set=0` of 3 is used.
5. Hyperparameter tuning once data diversity is wider on both paths.

## Environment notes (unchanged, for a fresh session)

RTX 4060 Laptop GPU, CUDA-capable, currently only ~35% util / ~11W / ~10% VRAM on
model sizes used so far — plenty of headroom for bigger batches/models later, but
per user's standing preference, prioritize result quality/correctness over training
speed when the two trade off (e.g. don't raise batch size for speed without checking
it doesn't hurt convergence). Python 3.13.2, venv (no conda), git.
