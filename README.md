# Transformer-Based Predictive Beam Management for 5G-Advanced mmWave MIMO Networks

Major Project 1. Predicts the next optimal beam index in a mmWave MIMO codebook from
a history of past beam indices / sensing data, using a transformer-encoder architecture,
motivated by 3GPP Release 18/19's standardized AI/ML-for-beam-management use case
(TR 38.843, `NR_AIML_air` work item).

## v2 (November 2026): an unseen-site beam-prediction benchmark and deployment recipe

v1 is frozen at tag `v1.0`, and its confirmatory results are in `docs/CONFIRMATORY_RESULTS.md`. v2 rebuilds the
project as a benchmark under the charter `docs/V2_CHARTER.md`. Every experiment was **pre-registered**: its design
was committed before any result existed. The reading of each one applies only those rules. The full reading is in
`docs/v2/experiments/ROUND1_interpretation.md`.

**Task:** predict which of 64 beams to measure next, from the beams served so far and the vehicle's GPS track.
**Data:** DeepSense 6G 60 GHz vehicle-to-infrastructure scenarios S1-S9 and S31-S34, grouped into 8 sites. A site
is one base-station position (`docs/v2/notes/site_clustering.md`).
**Metric:** the loss in dB of serving the best beam among the K beams swept, against the true best beam, on frames
with a usable link (best beam at least 3 dB above the noise floor). The overhead saved is 1 − K/64.
**Statistics:** the pass (one drive past the base station) is the unit. Each result is a paired bootstrap CI with
Holm correction per site, plus a minimum detectable effect. "Ties" needs an MDE of at most 0.01 dB; otherwise a
non-significant result is reported as "unresolved".

| Experiment | Question | Pre-registered answer |
|---|---|---|
| E1 (`E1_protocolA_benchmark.md`) | At a known site, does the transformer (beam history + GPS) beat gradient boosting and hold? | It beats hold in all 16 cells. It beats a GBM (fixed hyperparameters, fewer history features, not tuned) clearly only at S9, the site where beams move fastest. Elsewhere the difference is mostly unresolved. A 4-beam shortlist costs ≤ 0.015 dB at 0.1 s, **open loop**: the input history is the true best beam, which itself needs a full sweep, so this is an upper bound on the saving. Achievable overhead is measured only in E5. |
| E2 / E2b (`E2_leave_one_site_out.md`) | Does a model trained on other sites work at an unseen site? | With 3 training sites, at long horizons only, and it is worse than hold at S32+S33. With 7 training sites (E2b): 85 of 96 cells beat hold, 0 are worse. A gap to a site-trained model remains wherever one exists. |
| E3 (`E3_model_improvements.md`) | Do angle-aware tokens, an expected-dB loss or regularisation help? | None meets the adoption rule. The expected-dB loss helps where beams are flat and hurts at S9. |
| E4 (`E4_site_adaptation.md`) | Does fine-tuning on a few labelled passes of the new site help? | Yes: fine-tuning on 2 passes per scenario (8-91 s of driving) is recommended. 7 of 8 sites benefit and none is hurt. One pass can hurt. |
| E5 (`E5_deployment_replay.md`) | In a closed loop, does that recipe beat hold + local sweep at equal K? | Yes, at all 8 unseen sites (22 of 24 cells better, none worse). At S8S9 with K=3 the loss is 0.05 dB, against 5.4 dB for hold + local. The baseline never re-sweeps; against stronger trackers the margin is much smaller (see the review below). K=1 fails in a closed loop for the beam-history models, so use K ≥ 3. |
| E6 / E6b (`E6_drift_monitor.md`, `E6b_monitor_fault.md`) | Can a monitor catch a model that no longer fits its site, without costing overhead when it does fit? | E6 was invalid: its "broken" models had been trained on the site's own drives. E6b, a simulated 30° calibration error: the loss-window monitor meets the pre-registered rule at 6 of 8 sites, but at one of them (tempe_s3_s4) the fault had lowered the loss, so it rescues 5. It costs 13-19 pp more overhead and had no overhead-matched control. It is an experimental opt-in (`--monitor loss`), off by default. |
| E7 (`E7_baseline_suite.md`) | Does the learned predictor beat strong non-learned baselines in the closed loop, with exact and with realistic measurement (1 dB error + NR L1-RSRP quantisation)? | **Not in general.** Under realistic measurement at K=3 it is practically better than a self-calibrating GPS tracker at 4 sites (S3/S4, S8S9, S32+S33, S34: 0.45-0.65 dB), unresolved at 3, worse at az_s7; the pre-registered rule (not worse at ≥ 6) is not met. It does match or beat a hold that re-sweeps every 10 frames at 7 of 8 sites, at about 40% of its overhead. With noisy reports, `ft_2` at K=5 loses less than a noisy full sweep at 5 sites. |
| E8 / E8b (`E8_hybrid.md`, `E8b_union_confirm.md`) | Does combining the model with the GPS tracker beat both? | The pre-registered fusion hybrid failed (it behaved like the tracker). The parameter-free **union** (tracker's nearest beam + model's top 2), first seen as context, was then confirmed on unused passes (26 drives, pooled, realistic measurement): not worse than the model (−0.12 dB, CI upper +0.05) and better than the tracker (−0.49 dB). It is the recommended default. The tracker alone reaches 64-105% of the model's gain over random at 7 sites: most of the predictor's value is geometry. |
| E9 (`E9_system_replay.md`) | When does prediction pay in 3GPP units, and can the network host the model? | **At scale, not per link.** A full 64-beam sweep every 100 ms is 0.57% of airtime per UE, a K=3 set 0.035%. Measured by net spectral efficiency, the union hybrid beats a per-UE uplink full sweep from 16 UEs per cell at 100 ms (4 UEs at 20 ms); in the downlink one shared sweep is hard to beat. Network-side placement at Rel-17 positioning is "supported with a loss": position delay of 100 ms is tolerated, but independent metre-level fix noise costs 0.45 dB+, so positions must be filtered (a constant 1 m bias costs about 0.1 dB). The delay budgets are a post-hoc corrected analysis (amendment 2). |
| E10 (`E10_exposure_bias.md`) | Is the K=1 closed-loop collapse exposure bias, and can training fix it? | **Diagnosis yes, fix no.** With genie histories the model beats a GPS-only model at all 8 sites, but deployed at K=1 it is never better than the GPS-only model (7 better, 1 unresolved). Neither noise-injected histories nor DAgger met the pre-registered mitigation rule: DAgger helps at K=1 (practically better at 5 sites) but regresses at K=3 at S8S9 (+0.64 dB). |
| E11 (`E11_conformal_shortlist.md`) | Can a beam shortlist come with a coverage guarantee (a beam within 1 dB of the best)? | **Valid but expensive.** Adaptive conformal inference with an audit sweep every 20 frames reached its stated coverage at all 8 sites (90% and 95% targets), where fixed K=3 ranges from 24% to 97%. It costs 1.1-3.9 times the beams of a fixed K with the same coverage, so the efficiency rule failed (3 of 8 sites). Use it as a safety layer that escalates at weak sites, not as a default. |
| E12 (`E12_spatial_session.md`) | Do the results survive when nearby base stations are held out together, and does one session's adaptation carry to another session? | **The deployed policy does; per-site equivalence is unresolved.** With every site within 200 m held out together, the union hybrid stays better than the model alone (−0.11 dB) and the tracker (−0.51 dB), pooled over 5 sites under realistic measurement. Per site the differences to the original are within ±0.16 dB but mostly unresolved, so the per-site robustness rule failed (1 of 5). The LOSO base alone shifts by up to ±1 dB with the training mix (S5 +0.63, S8S9 −1.21 dB); fine-tuning and the tracker absorb it. A hybrid adapted on one session is not worse on other sessions at 3 of 4 sites. |
| E13 (`E13_fixed_setb_case2.md`) | Does 3GPP BM-Case2 (predict from a fixed, always-measured Set B of 8 or 16 beams plus GPS) work, and does it match the hybrid at equal beams? | **It works; it does not beat the hybrid.** It is free of exposure bias by construction: closed-loop inputs equal the training inputs exactly, and closed-loop loss equals open-loop loss. The model adds value over the same Set B without a model at 7 of 8 sites (8 + 3 learned beams vs 8 + 3 beams around the last served beam: practically better by 0.18-0.69 dB at 6). At 11 beams per frame it matches the union hybrid at only 4 of 8 sites (rule needs 6). The hybrid gets most of that loss with 3.6 beams. Set B is the most robust option at the weakest site (S7, unresolved). |

**Internal review (2026-11-09, `docs/v2/REVIEW_20261109.md`).** The review audited the backend and the demo.
The pre-registered verdicts above stand as computed, but their scope is narrower than first written:
* **Overhead.** E1-E4 use the true past best beam as input (open loop), so their overhead figures are upper bounds.
  Only E5 (closed loop) measures what a deployment achieves.
* **Baselines.** E5's hold baseline never re-sweeps. A hold ±2 that re-sweeps every 10 frames (about 17-18% overhead)
  reaches 0.017 dB at S34, 0.094 dB at tempe_s31 and 0.51 dB at S8S9. The fine-tuned model at K=3 (about 6%) still
  wins at most sites, by a much smaller margin. A hierarchical 8+8 search (25%) costs about 0.01 dB everywhere.
* **Physics baseline.** A GPS geometric pointer (the first-pass calibration alone, no learning) beats the fine-tuned
  model at K=1 at 5 of 8 sites (S34: 0.34 against 0.86 dB) and at every K at az_s7 (K=5: 1.16 against 1.71 dB). At
  K=3/5 the model is much better at the other 7 sites (S8S9 K=3: 0.046 against 3.37 dB).
* **Physical scale.** At S31-S34 the link SNR is low (median 4.7-5.7 dB, noise included) and 16-31 beams lie within
  3 dB of the best. Many "better" verdicts are hundredths of a dB, below the 1 dB step of NR L1-RSRP reports.
* **Scope.** Each scenario is one recording session, and some held-out sites have training sites 38-66 m away.

These numbers came from the review's replays. E7 then tested the baselines under a pre-registered design (row E7
above, `docs/v2/experiments/ROUND2_interpretation.md`); the model is recommended per site, not as a general win
over non-learned tracking.

**Deployment** (`docs/v2/DEPLOYMENT.md`):
* ONNX and INT8 export: `tf_beam_gps` has 164k parameters, 754 KB FP32 or 328 KB INT8, and takes about 0.3 ms
  per CPU inference.
* A confidence policy with a guaranteed full-sweep fallback.
* A closed-loop replay simulator.
* A drift monitor.
* A FastAPI service: `scripts/v2_serve.py`.

The model card is `docs/v2/MODEL_CARD.md`.

**Run v2** (needs the raw DeepSense scenarios under `data/raw`; see `docs/v2/data_cards/`):

```powershell
pip install -e ".[serve,dev]"
$env:PYTHONPATH = "src;scripts"; $env:BEAMMGMT_DATA_ROOT = "C:\path\to\data\raw"
python scripts/v2_run_e1.py --device cuda          # E1 (resumable; --analyse-only rebuilds the tables)
python scripts/v2_run_e2.py --design e2b --device cuda
python scripts/v2_run_e4.py --device cuda          # needs the E2b score files
python scripts/v2_run_e5.py --device cuda          # needs the E2b and E4 score files
.\scripts\ci_local.ps1                             # ruff, strict mypy on v2, the full test suite
python scripts/v2_log_mlflow.py                  # E1-E6b results into a local MLflow store (outputs/v2/mlflow.db)
```

Docker (CPU; torch pinned to 2.6.0; details in `docs/v2/DEPLOYMENT.md` section 5):

```
docker build -t beammgmt:v2 .
docker run --rm beammgmt:v2                        # no-data test suite
docker run --rm -p 8000:8000 -v "<repo>/outputs/v2/e5/models:/models:ro" beammgmt:v2 python scripts/v2_serve.py --model /models/S34/ft_2_seed0.int8.onnx --scenario S34 --host 0.0.0.0
```

Engineering notes and the layout of `src/beammgmt/v2` are in `docs/v2/ENGINEERING.md`.

## Licence

The code is licensed under the [Apache License 2.0](LICENSE); see [NOTICE](NOTICE). The licence does not
cover the DeepSense 6G data or anything derived from it (exported demo data, trained model weights, the figures
listed in NOTICE), which stay under the dataset's CC BY-NC-ND 4.0 terms described below.

## Licence and citation of the data

The models are trained and evaluated on the DeepSense 6G dataset, which this repository does not redistribute. The
dataset's licence statement, copied verbatim from https://www.deepsense6g.net/ on 2026-11-09:

> In order to use the DeepSense dataset/scripts or any (modified) part of them, please cite:
>
> A. Alkhateeb, G. Charan, T. Osman, A. Hredzak, J. Morais, U. Demirhan, and N. Srinivas, "DeepSense 6G: A
> Large-Scale Real-World Multi-Modal Sensing and Communication Datasets," IEEE Communications Magazine, 2023.

```bibtex
@Article{DeepSense,
author={Alkhateeb, Ahmed and Charan, Gouranga and Osman, Tawfik and Hredzak, Andrew and Morais, Joao and Demirhan, Umut and Srinivas, Nikhil},
title={DeepSense 6G: A Large-Scale Real-World Multi-Modal Sensing and Communication Dataset},
journal={IEEE Communications Magazine},
year={2023},
publisher={IEEE}}
```

The site's "How to Cite" page (https://www.deepsense6g.net/citations) generates the papers to cite for each
scenario and modality. This project uses the mmWave power and position data of S1-S9 and S31-S34. On 2026-11-09 the
generator returned, for every one of these 13 scenarios with the Position modality, only the DeepSense 6G paper
above. Re-check it before publication, as the site may add papers.

The site's licence badge links to **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0**
(https://creativecommons.org/licenses/by-nc-nd/4.0/). Use of the data and of anything derived from it here is
therefore non-commercial, with attribution. For any use beyond research and teaching, check the terms with the
DeepSense team.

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

## Audit (2026-11-07) and confirmatory test (2026-11-08)

A project audit (`docs/AUDIT_20261106.md`) found that the S31 results were tuned on the folds
they were reported on, and that three headline claims were undermined: the S31 camera lead (GPS
was undertrained), the overhead claim (its input was the true past best beam, which needs a
full sweep), and every DT31 digital-twin number (codebook fitted on validation labels). The
older sections below predate the audit.

**Final recipe "v2g"** (causal geometry GPS, pre-LN transformer, nested epoch-budget selection
on an inner pass split): on S31 it beats both the early-stopping recipe and the 60-epoch recipe
for every model, with pass-bootstrap CIs (`outputs/crossval_s31/compare_v2g.json`).

S31 development results under v2g (1 step, link frames, dB loss of the served beam, 95% CI over
51 drive passes):

| Comparison | Difference | 95% CI | p |
|---|---|---|---|
| GPS model vs beam-history model | -0.028 dB (-30%) | [-0.041, -0.015] | 0.0001 |
| Camera + GPS + beams vs GPS model | -0.0035 dB (-5%) | [-0.0069, -0.0007] | 0.019 |
| BM-Case2: 8 measured + 2 predicted beams vs 8 + 2 neighbours (same 10 beams) | -0.289 dB | [-0.312, -0.267] | <0.001 |
| BM-Case2: 10 beams learned vs Set B + local refinement (about 16 beams) | -0.031 dB | [-0.047, -0.014] | 0.002 |

- **Camera on S31:** a small, significant gain on link frames, not a large one. No significant top-1 gain, and worse than GPS on all frames at 5 steps.
- **BM-Case2 (the honest overhead claim):** the model reads only the measured power of 8 fixed beams, never the full sweep. Measuring those 8 plus its top 2 (10 of 64 beams, 84% fewer than a full sweep) loses 0.011 dB on link frames.

These are development numbers. **The claims were then tested once on the untouched scenarios
S32, S33 and S34.** The recipe, configurations, tests, Holm correction and 2-of-3 decision rule
were frozen beforehand: `docs/PREREGISTRATION_S32_S34.md` (commit c4c4619) and
`scripts/confirmatory_analysis.py`.
Commit hashes changed when the history was rewritten on 2026-12-18; `docs/COMMIT_HASH_MAP.md`
maps the old hashes (as in the results files' `code_commit`) to the new ones.

### Confirmatory result (2026-11-08): `docs/CONFIRMATORY_RESULTS.md`

All rows are at horizon 1, on link frames, using dB loss. S32 and S33 share a site; S34 is a
separate site.

| Claim | Verdict | S32 | S33 | S34 |
|---|---|---|---|---|
| GPS model beats beam-history model | **confirmed** | -0.172 dB (-69%) | -0.066 (-44%) | -0.050 (-44%) |
| Camera + beams on top of GPS | **inconclusive** (direction: worse) | +0.026 (+34%) | +0.010 (+12%, n.s.) | +0.018 (+29%) |
| BM-Case2, 10 beams: learned vs Set B + neighbours | **confirmed** | -0.331 (-96%) | -0.131 (-90%) | -0.181 (-92%) |
| BM-Case2, 10 learned vs ~16-beam refinement | **confirmed** | -0.021 (-59%) | -0.016 (-51%) | -0.030 (-66%) |

- **The S31 camera gain did not transfer.** Adding the camera made both the dB loss and top-1
  worse on all three new scenarios (significant on S32 and S34). The pre-registered rule has no
  "camera hurts" outcome, so the formal label is inconclusive.
- **Best model on the new sites:** the GPS transformer.
  - Top-1 is 47-49% and top-3 is 84-86%, with 0.06-0.08 dB loss on link frames.
  - Measuring its top 4 beams (the Rel-19 maximum) finds the best beam 90-92% of the time at
    about 0.01 dB loss. This figure is exploratory.
- **Beam history alone is no better than "keep the current beam" on the new sites.**

Still holding from before: the Scenario 9 camera fix, the cross-fitted vs frozen camera on
Scenario 31, LiDAR adding nothing over the camera, and the leak-free cross-fitting itself.

## Status (2026-11-06)

Same protocol as below (5 folds by pass x 3 seeds, paired by fold).

### Scenario 31: the cross-fitted camera is the best model where the link is present

The Scenario 9 camera fix carries over. Cross-fitted camera log-probs pass the leakage probe on Scenario 31 (gap -0.5 pts; frozen +1.7).

| Scenario 31, transformer | 1 step: top-1 all / link | dB link | 5 steps: top-1 all / link | dB link |
|---|---|---|---|---|
| GPS only | **49.4%** / 55.0% | 0.109 | **47.6%** / 54.3% | 0.133 |
| All inputs, frozen camera | 47.5% / 56.5% | 0.086 | 43.9% / 55.4% | 0.111 |
| **All inputs, cross-fitted camera** | 49.0% / **59.8%** | **0.067** | 46.1% / **56.9%** | **0.083** |
| Camera only, cross-fitted | 48.1% / 58.7% | 0.096 | 45.6% / 55.4% | 0.126 |
| All inputs, cross-fitted camera + LiDAR | 48.3% / 58.5% | 0.071 | 45.5% / 56.9% | 0.080 |

![Scenario 31 top-1 on all and link-present frames](docs/figures/s31_link_strata.png)

- **Link-present frames (the 19% where there is a signal to steer):**
  - Cross-fitted camera vs GPS only: +4.8 pts at 1 step (5/5 folds) and +2.6 at 5 steps (4/5).
  - dB loss lower in 5/5 folds at both horizons.
- **All frames:** GPS only stays 0.4 / 1.5 pts ahead. About 80% of frames sit on the noise floor, where the best-beam label is close to random. The dB loss over all frames is still lower with the camera (5/5).
- **Soft 1 dB labels:** on Scenario 31 they cost top-1 (all inputs -3.0 / -2.4 pts, 0/5 folds). They lower link-frame dB loss for GPS only (5/5).

### 3D LiDAR: a negative result on Scenario 31, in both forms tried

The LiDAR input is a polar bird's-eye map of each scan, built by `scripts/extract_lidar_features.py`:
- 64 range bins x 128 azimuth bins over the full circle;
- above-ground points only;
- stored as the log residual against the per-cell median scene, so it is label-free.

| Form | Added to | Top-1 change, all / link frames (1 step) | Folds better |
|---|---|---|---|
| Raw map, conv encoder in the sequence model | all inputs, frozen camera | -0.1 / -0.4 pts | 3/5, 1/5 |
| Raw map | all inputs, cross-fitted camera | -0.2 / -0.8 pts | 1/5, 2/5 |
| Cross-fitted LiDAR log-probs (`scripts/make_lidarprob_features.py`) | all inputs, cross-fitted camera | -0.7 / -1.3 pts | 2/5, 0/5 |
| Raw map | camera only (cross-fitted) | -0.9 / -2.4 pts | 0/5, 1/5 |

- **Cross-fitting does what it should.** It is the same stacking as the camera fix: a small CNN per inner fold.
  - Probe gap -2.3 pts, so it is leak-free.
  - LiDAR-only top-1 on link frames rises from 29.1% to 32.5% (5/5 folds), and its dB loss falls by 0.25 dB.
- **LiDAR alone is weak on Scenario 31.** A single scan picks the best beam 21 to 28% of the time.
- **Whatever LiDAR knows, the camera and GPS already carry.** Added to them, it ties or slightly hurts in every pairing.
- **Fixing the representation helps LiDAR alone, but not the fusion** (`outputs/run_s31_lidar2.ps1`). LiDAR v2 crops to the beams' sector, uses 0.71 deg bins (v1: 2.8 deg) and cuts the ground at z > -0.6 (ground sits at -0.92; v1 included it), keeping the static scene as a second channel.
  - LiDAR-only rises to 28.3% top-1 on all frames and 36.1% on link frames (v1: 23.6% / 29.1%); +5.3 pts over the v1 log-probs, 5/5 folds.
  - Added to the cross-fitted camera it still changes nothing. Joint training: -0.8 / -1.1 pts. Late fusion with a leave-one-fold-out weight (`scripts/late_fusion.py`) picks w = 0 in every fold. The same method gives the camera w = 0.10-0.15 over GPS (+1.3 / +3.1 pts, 5/5), so the test can find a useful input.
- **Why: physics, not the pipeline** (`outputs/lidar_diag/`). The 32-channel LiDAR, mounted about 0.9 m up with 1.3 deg channel spacing, puts no points on the target vehicle past about 42 m (median target range 29 m, up to 85 m). Other vehicles appear in 65% of frames. LiDAR-GPS alignment is fine (0.35 deg, no lag). Published work agrees: both 2022 challenge winners I could confirm used no LiDAR, and on Scenario 31 LiDAR adds 0.13 pts over the camera (Orimogunje et al., arXiv 2603.25799).
- **Same pattern as radar:** a sensing input that tracks the beam on its own but adds variance once the camera is in.

### Overhead (BM-Case1 style): measuring the top-K predicted beams on Scenario 31

`scripts/overhead_curve.py` now takes `--scenario-dir`, cross-fitted inputs and `--link-db` (link-frame curves). It writes `outputs/crossval_s31/overhead_*.json`.

On link frames at 1 step, measuring the cross-fitted-camera model's top 2 of 64 beams leaves 0.02 dB loss and 99.7% of frames within 1 dB. That is a 97% cut in sweep overhead.

## Status (2026-11-05)

All numbers are 5-fold cross-validation over whole passes x 3 seeds (15 runs per
configuration), last-epoch weights, and paired comparisons on the same folds and seeds.
"dB" is the 3GPP TR 38.843 L1-RSRP difference of the top-1 predicted beam (lower is better),
computed on measured powers (the TR uses ideal RSRP). Closed-loop BM-Case2 tables report the
dB loss of the *served* beam (best of the beams actually measured) and are labelled so.

### Camera: leak-free fine-tuned camera is now the strongest input (Scenario 9)

A ResNet-18 fine-tuned on the training passes made the sequence models *worse* (see
2026-09-30 below). A linear probe confirmed the cause: features of frames the backbone
was trained on are much easier than features of unseen frames (probe gap +25.5 pts;
frozen backbone -0.7 pts).

- **Fix that failed:** out-of-fold 512-d embeddings from 4 inner backbones per fold.
  - The probe gap stayed at +16.5 pts.
  - Each inner backbone has its own unaligned embedding space, so training and validation features came from different distributions.
- **Fix that works:** cross-fit the backbones' 64-way beam **probabilities** instead.
  - Each training frame gets the probabilities of the inner backbone that never saw its pass.
  - Validation frames get the mean of the 4 inner backbones.
  - Probabilities mean the same thing whichever backbone produced them, so this is classic stacking.
  - Probe gap -1.3 pts (frozen: -0.7).
  - Scripts: `scripts/finetune_image_backbone_oof.py`, then `scripts/make_camprob_features.py`.

| Scenario 9, transformer | 1 step: top-1 | dB | 5 steps: top-1 | dB |
|---|---|---|---|---|
| Beam history only | 53.6% | 0.224 | 44.9% | 0.483 |
| All inputs, frozen camera | 54.5% | 0.199 | 44.0% | 0.505 |
| All inputs, fine-tuned camera (leaky; 3 runs) | 51.1% | 0.246 | n/a | n/a |
| **All inputs, cross-fitted camera** | **57.4%** | **0.165** | **49.7%** | **0.314** |
| Camera only, cross-fitted | 57.5% | 0.166 | 50.4% | 0.294 |

![Scenario 9 camera results](docs/figures/camera_crossfit.png)

- **Cross-fitted vs frozen camera, all inputs:** +2.9 pts top-1 at 1 step and +5.7 pts at 5 steps. Better in 5 of 5 folds both times. At 5 steps the dB loss drops by 0.19.
- **Once the camera is cross-fitted, beam history and GPS add nothing** (57.4% against 57.5%).
- **The variant used for validation features does not matter.** Using one inner backbone per validation pass instead of the mean gives results within 0.5 pts.

### Radar: a consistent negative result

FMCW radar is added as range-angle maps (`src/beammgmt/data/radar.py`). Its peak angle tracks the best beam (Spearman 0.93 on Scenario 9), and radar alone reaches 44 to 46% top-1. But adding radar to the other inputs **hurts**:
- Scenario 9: -1.3 to -2.0 pts top-1, frozen or cross-fitted camera.
- Scenario 31: -0.7 to -1.5 pts.

No fold improves in most pairings. The information radar carries is already in the beam history and camera, and the extra input adds variance.

### Soft labels

Training on a soft target over all beams within 1 dB of the best (`--soft-tau-db 1`):
- improves dB loss and the within-1-dB rate in 5 of 5 folds for every model and horizon (for example, all inputs at 5 steps: -0.10 dB);
- costs 0.6 to 2 pts of top-3.

### Scenario 31: low SNR, so results are reported on all frames and on link-present frames

Scenario 31 has 7,012 samples in 52 passes, with users 11 to 85 m away (Scenario 9: 9 to 15 m). Its power vectors are nearly flat: only 19.4% of frames have a peak at least 3 dB above the noise floor. "Within 1 dB" is about 99% for every model, so it carries no information here.

`scripts/rescore_checkpoints.py` re-predicts every checkpoint frame by frame:
- it checks that it reproduces the reported top-1 exactly;
- it floors picks on unmeasured beams at the worst measured beam, since the published NaN powers would otherwise give an infinite dB loss;
- it stratifies by SNR.

| Scenario 31, transformer | 1 step: top-1 all / link | dB link | 5 steps: top-1 all / link |
|---|---|---|---|
| Persistence | 37.5% / n/a | n/a | 20.9% / n/a |
| Beam history | 44.8% / 55.3% | 0.101 | 41.4% / 54.4% |
| GPS only | **49.4%** / 55.0% | 0.109 | **47.6%** / 54.3% |
| All inputs (frozen camera) | 47.5% / **56.5%** | **0.086** | 43.9% / **55.4%** |
| All inputs + radar | 45.3% / 52.8% | 0.165 | 42.4% / 48.6% |
| Radar only | 26.0% / 29.8% | 1.261 | 26.3% / 29.4% |

![Scenario 31 top-1 on all and link-present frames](docs/figures/s31_link_strata.png)

- **GPS alone beats beam history** over all frames, because the users are far away and position predicts the beam; the beam history is noisy at low SNR. On link-present frames, beam history, GPS and all inputs are close (55.0 to 56.5%), with all inputs ahead.
- The Scenario 31 camera numbers in this table are for the frozen backbone; the cross-fitted camera results are in Status (2026-11-06) above.

### Demo

A multimodal viewer (camera, satellite map, 64-beam power, 2D/3D LiDAR, range-angle and range-Doppler) with the
closed-loop decisions of every strategy on the held-out test drives: `demo/`, plan in `docs/DEMO_DASHBOARD_PLAN.md`.
The default strategy is the union hybrid (`hybu_K3`). Per frame the page shows which beams the GPS tracker and the
model chose and which won; per drive, a cost-versus-loss chart of every strategy. **Guided demo** (G, then Page Down)
walks through the 9-step viva script in `docs/v2/DEMO_RUNBOOK.md`.

* **Viva / one command:** `.\scripts\demo.ps1` starts the viewer and both services (S9 on 8000, S31 on 8001);
  `-Stop` stops them. Step-by-step script and fallbacks: `docs/v2/DEMO_RUNBOOK.md`.
* **Static mode (default):** `python scripts/export_demo_bundle.py`, `python scripts/export_demo_predictions.py`,
  then `python -m http.server 8791 -d demo` and open `http://127.0.0.1:8791`.
* **Live mode:** start the service for the drive's scenario, for example
  `python scripts/v2_lcm_sidecars.py` once, then
  `python scripts/v2_serve.py --model outputs/v2/e5/models/tempe_mcallister_s8s9/ft_2_seed0.int8.onnx --scenario S9`.
  Pick a test drive and press **Stream live**. The page sends each frame to the per-UE API
  (`/ue/{id}/decide`, then `/ue/{id}/report` with the powers of the beams the service chose). It shows the
  service's decisions and the measured round-trip and in-service latency, and counts the frames where the
  service served the same beam as the offline replay. The bundle's positions are rounded to 1 cm, so a few frames
  can differ.

## Status (2026-11-04)

In short: every cross-validated run re-scored with the 3GPP TR 38.843 KPIs (L1-RSRP difference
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
numbers above are post-fix. Numbers reported before the second DeepMIMO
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

- ~~Decide how to use a fine-tuned camera backbone~~: done, cross-fitted camera
  probabilities (Status 2026-11-05).
- Bounding boxes provided with the scenario as a camera input; then LiDAR/radar.
- DeepMIMO: make the task harder than persistence (larger stride between snapshots
  and/or more antennas/beams), report accuracy on beam-change windows separately, and
  scale to the other `rx_set`s for seen/unseen-street evaluation (docs/RESEARCH.md §7).
- For literature-comparable DBA: DeepSense6G scenarios 31-34 (the ITU challenge set).

## Research background

Full literature review, 3GPP standards references (TR 38.843, TR 38.901), dataset
comparison, and tooling survey compiled 2026-09-28 — see `docs/RESEARCH.md`, with the
verified literature notes in `docs/RESEARCH_NOTES.md`.
