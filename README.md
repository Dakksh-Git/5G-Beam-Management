# Transformer-Based Predictive Beam Management for 5G-Advanced mmWave MIMO Networks

Major Project 1. Predicts the next optimal beam index in a mmWave MIMO codebook from
a history of past beam indices / sensing data, using a transformer-encoder architecture,
motivated by 3GPP Release 18/19's standardized AI/ML-for-beam-management use case
(TR 38.843, `NR_AIML_air` work item).

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu124   # match your CUDA driver
pip install -r requirements.txt
pip install -e .
```

Verify GPU is visible: `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`

Run tests: `pytest`

## Project structure

```
configs/            Hydra configs (data/, model/, train/ groups)
src/beammgmt/
  data/              dataset loaders (synthetic smoke-test dataset; DeepMIMO/DeepSense6G to follow)
  models/            LSTM baseline, transformer beam predictor
  train/             training loop (Trainer class)
  eval/              metrics: top-k accuracy, DBA score
  utils/             seeding etc.
scripts/train.py      CLI entry point (Hydra-driven)
tests/                 pytest unit tests
data/raw/              downloaded datasets (gitignored)
outputs/                checkpoints + tensorboard logs (gitignored)
```

## Status (2026-09-28)

Phase 0/1 in progress: repo scaffolded, LSTM baseline + transformer model implemented,
metrics implemented (top-k accuracy, DBA score per ITU AI/ML 5G Challenge convention —
verify exact formula against arXiv:2209.07519 before citing in the report), training
loop implemented, synthetic smoke-test dataset in place to validate the pipeline before
real data is wired in.

Smoke test: `python scripts/train.py` trains the transformer on the synthetic dataset
(model.name=transformer data.name=synthetic by default). Swap baseline with
`python scripts/train.py model=lstm`.

### Next: real data

DeepMIMO requires free registration + manual scenario download (no programmatic
download available) — this is a step only the user can do:

1. Register at the official DeepMIMO site and download a ray-tracing scenario (start
   with 'O1_60' or similar mmWave outdoor scenario).
2. Place the extracted scenario under `data/raw/deepmimo/<scenario_name>/`.
3. `pip install DeepMIMO` (already in requirements.txt), then implement
   `src/beammgmt/data/deepmimo.py` against the downloaded scenario — converts per-user
   channel/optimal-beam data into beam-index sequences (needs a mobility/trajectory
   model since DeepMIMO gives static per-location snapshots, not native sequences).

DeepSense6G (multimodal, real-world) is the Phase 4 stretch target — larger download,
requires its own registration; revisit after the DeepMIMO + transformer baseline works.

## Research background

Full literature review, 3GPP standards references (TR 38.843, TR 38.901), dataset
comparison, and tooling survey compiled 2026-09-28 — see conversation history / ask
Claude to regenerate as a reference doc if needed.
