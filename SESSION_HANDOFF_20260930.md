# Session Handoff — 2026-09-30

Major Project 1: Transformer-Based Predictive Beam Management for 5G-Advanced mmWave MIMO.
Repo: `C:\5G-Beam-Management`. Continues `SESSION_HANDOFF_20260928.md`. Full results
are in `README.md`.

## What happened

**DeepSense6G Scenario 9 downloaded and loading.**

- Login is at `deepsense6g.net/login` (no link in the site menu; reached via the
  "Sign in to Download" button on a scenario page). User signed in; the Download
  button is a Dropbox link to `scenario9_dev.zip` (3.19 GB), fetched with `curl`.
- Extracted to `data/raw/deepsense6g/scenario9/` (48,230 files, 7.3 GB). The zip is
  still next to it (`data/raw/deepsense6g/scenario9_dev.zip`) — delete if not wanted.
- Facts about the data, all checked on disk:
  - 5964 samples, 136 vehicle passes (`seq_index`), 30-65 samples per pass, ~9 Hz
    (median gap 0.111 s, max 0.169 s, no gaps inside a pass).
  - `unit1_beam_index` is **1-based** and equals argmax(power)+1 on every row.
  - Also ships 2D LiDAR (raw + SCR), FMCW radar, raw and calibrated UE GPS, YOLO
    bounding boxes (`resources/annotations/bbox`) — more than the 09-28 handoff listed.
  - `unit2_direction` is 0 on every row (site documents 0/1) — unusable.
- New: `src/beammgmt/data/deepsense6g.py`, `configs/data/deepsense6g.yaml`,
  `tests/test_deepsense6g.py`. `split_dataset` now also groups on `group_ids`.
  Per-sample text files are cached to `data/processed/deepsense6g/scenario9_arrays.npz`.

**Track check — two real problems found and fixed/recorded.**

1. **DBA metric was not the ITU formula.** Old code: top-1 only, linear decay out to
   32 beams. ITU paper (arXiv:2209.07519, read via ar5iv): mean over top-1/2/3
   prediction sets, Delta = 5. Replaced; tests updated with hand-computed cases.
2. **No trivial baseline had ever been measured.** Added `persistence_logits` and a
   pre-training print in `scripts/train.py`.
   - DeepMIMO val: persistence **67.7%** top-1 vs models 73.2% / 73.6%. The headline
     DeepMIMO result is mostly "the beam didn't change" (history is constant in 37%
     of windows). Task as configured is too easy.
   - DeepSense6G val: persistence 21.6% top-1 vs transformer 53.6% / LSTM 54.5%
     (top-3 89.4% / 88.0%, DBA 0.922 / 0.919). Real learning, but the two models are
     tied within noise (942 val sequences, one seed).

**Conclusion on direction:** data pipeline, split hygiene and phasing are sound. But
beam-index history alone does not separate transformer from LSTM on either dataset,
so the project's central claim is not yet supported by anything measured. It has to
come from multimodal fusion and/or longer prediction horizons.

**Fusion model built and run (same day, later).**

- `src/beammgmt/models/multimodal.py` + `configs/model/multimodal.yaml`: one encoder
  over beam / GPS / camera tokens, any subset via `model.modalities=[...]`.
- `scripts/extract_image_features.py`: frozen ResNet-18, 16 width strips per frame ->
  `data/processed/deepsense6g/scenario9_resnet18_w16.npy` (already extracted, ~2 min).
  `torchvision 0.21.0+cu124` installed into the venv for this.
- Dataset gained `modalities`, `horizon`, `image_width_bins`; Trainer accepts dict
  inputs and `fit()` returns last-epoch metrics; `train.py` prints a `final |` line.
- Results table is in README ("multimodal fusion"). Short version, seed 0 only:
  camera-only 57.3% top-1 at 1 step / 50.6% at 5 steps; beam-history transformer
  52.0% / 48.4%; LSTM 54.5% / 45.2%; GPS-only ~34%; fusion no better than camera
  alone. Gaps are 2-3 standard errors on one seed — provisional.
- Persistence at 5 steps ahead is 1.3% top-1: the vehicle crosses ~1.4 beams per
  step, so longer horizons are a genuinely hard, non-trivial task here.
- Top-1 saturates ~55-57% for every input while top-5 is 94-98% -> label noise
  between neighbouring beams; need a power-ratio metric.

## Next steps (in order)

0. (New, first) k-fold over passes x 3-5 seeds for the fusion table; add the
   power-ratio metric; sensing-only recurrent baseline; then fine-tuned vision.
   Items 1-2 below are done; 3 onward still stand.


1. Vision (+GPS) + beam-history fusion model on Scenario 9: image encoder (start with
   a frozen pretrained ResNet, features cached to disk), per-modality tokens, the
   existing transformer encoder over them. Extend the dataset's `__getitem__` to
   return the extra modalities behind a flag.
2. Multi-horizon targets (1/3/5 steps ahead), reported per horizon against
   persistence.
3. Evaluation rigour: k-fold over passes + 3-5 seeds, report mean ± std.
4. DeepMIMO: larger snapshot stride and/or more antennas so persistence drops; report
   beam-change windows separately; other `rx_set`s for seen/unseen streets.
5. Scenarios 31-34 if literature-comparable DBA is wanted (ITU challenge set; adds
   3D LiDAR + radar).
6. DeepVerse 6G: user recalled it; nothing about it in the repo. Access model not
   checked yet.

## State

Nothing committed this session. Uncommitted: the files above, `README.md`,
`docs/RESEARCH.md`, `src/beammgmt/eval/metrics.py`, `src/beammgmt/data/splitting.py`,
`scripts/train.py`, `src/beammgmt/train/trainer.py`, `tests/`, `requirements.txt`, the new
multimodal files, and both handoff files. 33 tests pass.

Windows note: piping DeepMIMO output needs `PYTHONIOENCODING=utf-8` (the package
prints a Δ that cp1252 can't encode).

## Update (late 2026-09-30): cross-validation + fine-tuning

- Committed `2eb2283` on new branch `deepsense6g-multimodal` (no remote).
- Added: `scripts/crossval.py` (5-fold by pass x 3 seeds, resumable, results in
  `outputs/crossval/results.jsonl`), `power_ratio` metric, `kfold_indices`,
  `WindowBatches` (on-GPU batching, checked equal to DataLoader batches),
  `MultimodalBeamLSTM`, `scripts/finetune_image_backbone.py`,
  `src/beammgmt/data/image_features.py`. 41 tests pass.
- Cross-validated table is in README and supersedes the single-split one: camera and
  beam history are level; fusion adds <=1 point; transformer beats the same-input LSTM
  on sensing inputs by a small, fold-consistent margin (best: all inputs, 5 steps,
  +3.5 top-3, 5/5 folds).
- Fine-tuned backbones for all 5 folds are cached (`*_ft_fold{0..4}.npy`), single-frame
  top-1 55.5-59.5%. But sequence models on them got worse (18/19 runs) — likely
  train/val feature shift from fine-tuning on the training frames. The fine-tuned
  cross-validation rerun was stopped by the background time limit after 19 of 150
  runs; resume with
  `python scripts/crossval.py --image-suffix-per-fold _ft_fold --label-suffix _ft --configs lstm_image tf_image tf_beam_image lstm_all tf_all`
  (skips finished runs). Open decision: out-of-fold features vs lighter fine-tuning
  vs end-to-end vs stay frozen.
