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

Phase 0-3 working end-to-end, on real data:

- LSTM baseline + transformer model implemented (`src/beammgmt/models/`)
- Metrics implemented: top-k accuracy, DBA score per ITU AI/ML 5G Challenge convention
  (verify exact formula against arXiv:2209.07519 before citing in the report)
- Training loop + Hydra config system working (`scripts/train.py`)
- **Real DeepMIMO data pipeline working**: `src/beammgmt/data/deepmimo.py` loads the
  'o1_60' scenario (18-BS outdoor mmWave scenario, downloaded via the `deepmimo` v4
  pip package — no manual registration needed, contrary to what the initial research
  pass assumed; see note below), turns spatially-contiguous rows of the receiver grid
  into UE trajectories, and labels each snapshot with its optimal beam index via a
  DFT codebook + matched-filter gain (`deepmimo.steering_vec`).
- Synthetic dataset (`src/beammgmt/data/synthetic.py`) still kept as a fast pipeline
  smoke-test independent of the real data.

**First real-data result** (single BS/tx_set=3, single street/rx_set=0, 300 rows,
64-beam codebook, 32-antenna ULA, seq_len=8, 15 epochs, untuned):
- Transformer: top-1 ~55%, top-3 ~92%, DBA ~0.87
- LSTM baseline: top-1 ~58%, top-3 ~93%, DBA ~0.87

LSTM slightly ahead here — expected at this stage (single street, short sequences, no
tuning); transformer's real edge shows up with more spatial/scenario diversity, longer
sequences, and eventually multimodal fusion (DeepSense6G phase). Don't read more into
this comparison yet.

Run it: `python scripts/train.py data=deepmimo model=transformer` (or `model=lstm`).
Swap back to the synthetic smoke test with `data=synthetic`.

### Correction to initial research

The original research pass concluded DeepMIMO required manual website registration
with no programmatic download. That's outdated — the `deepmimo` pip package (v4.0.5)
has a full remote API (`deepmimo.search()`, `deepmimo.download()`) that downloads
scenarios directly, no registration step found. Scenario data lands in a
package-managed folder controlled by `deepmimo.config.set('scenarios_folder', ...)`
(set to `data/raw/deepmimo` here), not wherever `output_dir` on `download()` points —
`output_dir` only controls the intermediate zip's location.

### Next

- DeepSense6G (multimodal, real-world) is the Phase 4 target — check whether it has
  a similarly easy `deepmimo`-style package/API before assuming manual download.
- Scale beyond one street/BS (more `tx_set`/`rx_set` combinations) for a fairer
  transformer-vs-LSTM comparison and to test spatial generalization (seen vs. unseen
  streets), matching the field's standard evaluation protocol (see docs/RESEARCH.md §7).
- Hyperparameter tuning once the data pipeline covers more diversity.

## Research background

Full literature review, 3GPP standards references (TR 38.843, TR 38.901), dataset
comparison, and tooling survey compiled 2026-09-28 — see conversation history / ask
Claude to regenerate as a reference doc if needed.
