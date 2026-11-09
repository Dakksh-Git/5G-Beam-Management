# E4: site adaptation with a few labelled passes (TR 38.843 Case 2A), pre-registered 2026-11-09

Written and committed before any E4 code runs or any E4 result exists. This is v2 work. It follows from
E2b (`ROUND1_interpretation.md`): a model trained on 7 other sites beats sample-and-hold at every held-out
site, but where a site-trained reference exists, a gap remains at almost every cell. The K=1 gap is up to
6.1 dB at S9.

## Question

A model trained on other sites is deployed at a new site, and the first few passes there are labelled
(full sweeps). Does fine-tuning it on those passes beat:

1. the model without fine-tuning, and
2. a model trained on those passes alone?

How many passes are needed?

## Sites, data and splits

* **Sites:** the 8 E2b sites, with the same tables, windows, horizons (Δ ∈ {0.1, 0.5, 1.0, 2.0} s) and
  per-scenario GPS calibration (first pass of each scenario, a = 45.3).
* **Flags:** the E2b flags carry over. GPS calibration is unreliable at tempe_s3_s4 and az_s7, and S6
  timestamps are estimated.
* **Adaptation passes:** for each scenario of the held-out site, the passes in `pass_uid` order (the E2 "first
  pass in time" rule).
  * A_N is the first N passes of every scenario, for N ∈ {1, 2, 4}.
  * A_1 is exactly the E2b calibration pass, so N=1 uses no labels beyond what calibration already used.
  * The fewest passes in any scenario is 12 (S6), so A_4 leaves at least 8 test passes per scenario.
* **Adaptation windows:** the held-out site's windows whose pass is in A_N.
* **Test set:** the held-out site's windows whose pass is **not** in A_4. These are the same windows for every
  predictor and every N, so the comparison between N values is fair.
* **The GPS calibration does not change with N:** it stays the first pass of each scenario, which isolates
  the effect of fine-tuning.

## Predictors

* **`loso`** (N = 0, no adaptation): the E2b calibrated `tf_beam_gps` for that held-out site.
  * It is refit on all windows of the other 7 sites, for the epoch budget E2b chose for that held-out site
    and horizon (read from the E2b score files), with seeds 0-2.
  * Budget selection is not redone.
  * Every E4 arm starts from this refit, so all contrasts share one base model.
  * Its agreement with the E2b score files is reported as a sanity check, not as a gate.
* **`ft_N`** (fine-tuned): each `loso` seed replica is fine-tuned on the adaptation windows of A_N.
  * Fine-tuning updates every weight, with AdamW (lr 1e-4, weight decay 1e-4), gradient clip 1.0, batch 128,
    and cosine decay over the budget with no warm-up.
  * The budget is a fixed 200 optimiser steps: epochs = ceil(200 / ceil(n_adapt / 128)).
  * The shuffle seed equals the replica's seed.
  * Nothing about this recipe is tuned. A null result is a result about this recipe only.
* **`scratch_N`**: a freshly initialised `tf_beam_gps` (seeds 0-2) trained on A_N alone.
  * It uses the E1 learning rate 1e-3 and weight decay 1e-4, with gradient clip 1.0, batch 128 and cosine
    decay.
  * The budget is a fixed 1000 steps: epochs = ceil(1000 / ceil(n_adapt / 128)).
  * Nothing is tuned here either.
* **Baselines:** full sweep, sample-and-hold, hold + local sweep (K = 3, 5) and hierarchical 8 + 8, on the
  test windows.
* **Context reference:** the E1 `tf_beam_gps` on the frames both score. This is the site-trained model, used
  at the four E1 sites only, with the E2b sub-site rule (S31 within tempe_s31, S9 within
  tempe_mcallister_s8s9). The E1 reference was trained by cross-validation on about 80% of the site's passes,
  far more data than A_4.

## Metric

Link-frame mean dB loss of the best beam in the predictor's top K, for K ∈ {1, 3, 5}, as in E2. Learned models
are averaged over the 3 seeds per frame. The pass is the unit of every CI and p-value.

## Pre-specified contrasts (pass-level paired bootstrap, Holm per held-out site)

* **Family F (primary)**, per held-out site, 3 N × 4 Δ × 3 K = 36 tests: `ft_N` − `loso`.
* **Family R (secondary)**, per held-out site, 36 tests: `ft_N` − `scratch_N`. It asks whether pretraining
  on other sites helps.
* **Context** (unadjusted, CIs only, no verdicts):
  * `ft_N` − hold and `scratch_N` − hold at equal K;
  * `ft_4` − E1 reference, on the matched frames.

**Verdicts:**
* **Family F:**
  * "adapts": Holm rejects and the mean is negative;
  * "hurts": Holm rejects and the mean is positive;
  * otherwise "ties" if the MDE is at most 0.01 dB, else "unresolved".
* **Family R:** "pretraining helps", "scratch better", "ties" or "unresolved", by the same rules.

## Reading rules

* **A site benefits at N** if family F has at least 1 "adapts" cell and no "hurts" cell at that N.
* **Recommendation:** fine-tuning with this recipe is recommended at the smallest N where both hold:
  * at least 6 of the 8 sites benefit;
  * no site has a "hurts" cell at that N.

  If no N meets this, the recommendation is "not recommended with this recipe".
* **Flagged sites** (tempe_s3_s4, az_s7) count like any other site, and the summary says so.
* **No pooled cross-site estimate** is made unless all 8 sites agree in sign at that cell. Even then it is
  descriptive only.
* **Overhead:** labelled adaptation passes cost full sweeps. The results report the frames and seconds of
  driving in A_N per site, so the label cost is visible.

## Sanity checks (reported)

* The full sweep scores 0 dB, and hold on the test windows equals hold on the standalone site windows.
* `loso` against the E2b `tf_beam_gps_cal` scores on the E4 test windows: the mean K=1 dB of each and the
  difference.
* No adaptation or test window of the held-out site reaches base training, and adaptation and test windows
  never share a pass (asserted in code).
* `ft_N` and `scratch_N` training loss falls from the first epoch to the last.

## Run

* `scripts/v2_run_e4.py --device cuda`; outputs under `outputs/v2/e4`.
* Draft tables go to `docs/v2/experiments/E4_results_DRAFT.md`, with tables only and no interpretation.
* Bootstrap seed 20261110, 5000 resamples.
