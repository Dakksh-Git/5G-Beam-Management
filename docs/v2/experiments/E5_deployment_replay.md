# E5: closed-loop deployment replay at unseen sites, with the E4 recipe (pre-registered 2026-11-09)

Written and committed before any E5 code runs or any E5 result exists. This is v2 work.
* **Where it comes from:** E4 (`ROUND1_interpretation.md`) recommends a deployment recipe: train on other
  sites, then fine-tune on the first 2 passes of each scenario at the new site (`ft_2`).
* **What exists today:** the deployment stack in `docs/v2/DEPLOYMENT.md` (ONNX/INT8 export, confidence
  policy with fallback, closed-loop replay, drift monitor). It has only been shown on an untuned 8-epoch S34
  model.

## Question

The sweep is chosen by the model, and the model's next input is the beam it actually served. Errors can
therefore compound. In this closed loop, does the E4 recipe beat the charter's required baseline, hold +
local sweep at equal K, at sites never seen in base training?

## Models

* **Training:** the E4 `loso` and `ft_2` models at Δ = 0.1 s, for all 8 E2b sites and seeds 0-2.
  * They are retrained with the E4 code and recipe at that horizon.
  * Their saved weights must reproduce the E4 score files. If any test logit differs by more than 1e-4, that
    is reported, and the E4 files stay the reference.
* **Deployment form:** every model is exported to ONNX and quantised to dynamic INT8, as in DEPLOYMENT.md. The
  replay runs the INT8 models on the CPU, as deployed.
* **GPS input:** positions are rotated by each scenario's first-pass calibration, which is the E2b/E4 feature.
  Calibration and adaptation both use only the first 2 passes, so the deployment never sees a test pass's
  labels.

## Drives and loop

* **Drives:** every pass of each held-out site outside A_4 (the E4 test passes), one drive per pass.
  * Each scenario uses its own noise floor (the outage rule) and link mask.
  * The first frame of every drive is a full sweep for every strategy.
* **Loop:** the `replay.py` loop is unchanged.
  * `lag` = 1 frame, the Δ = 0.1 s case.
  * The beam history is the beams the strategy **served**, never the true best beam.
  * Only swept beams are measured, and the best of them is served.

## Strategies

* **Hold baselines:** full sweep, sample-and-hold (K = 1), and hold + local sweep with n = 1 (K = 3) and n = 2
  (K = 5).
* **Learned, fixed K:** `loso` and `ft_2` each sweep their top K beams.
  * K ∈ {1, 3, 5}, with no confidence fallback (`k_min = k_max = K`, `min_conf = 0`).
  * Input-validation fallbacks (no GPS fix, stale fix) stay. They are counted, and give a full sweep.
* **Learned, adaptive:** `loso` and `ft_2` with operating point A from DEPLOYMENT.md (mass 0.9, k_max 16,
  min_conf 0.15). It is not tuned.
* **Drift monitor:** `ft_2` adaptive A with the drift monitor flagging on `loss_db` only, as shipped.
  `loso` gets the same monitor, to show whether the monitor tells an unadapted model from an adapted one.

## Metrics

Per drive, as in DEPLOYMENT.md:
* overhead = beams swept / 64;
* mean dB loss against the oracle best beam over link frames;
* outage = the fraction of link frames whose served-beam SNR is below 3 dB;
* fallbacks, by reason.

Learned strategies are replayed once per seed, and the per-frame loss is averaged over the 3 seeds.

## Pre-specified contrasts (frame-level losses, pass-level paired bootstrap, Holm per held-out site)

* **Family D (primary)**, per site, 3 tests: `ft_2` fixed K − hold at the same K. That is K=1 against
  sample-and-hold, K=3 against hold + local n=1, and K=5 against hold + local n=2.
* **Family L (secondary)**, per site, 3 tests: `ft_2` fixed K − `loso` fixed K. It asks whether adaptation
  still helps in the closed loop.

**Verdicts:**
* "better": Holm rejects and the mean is negative;
* "worse": Holm rejects and the mean is positive;
* otherwise "ties" if the MDE is at most 0.01 dB, else "unresolved".

**Context, with no tests:**
* adaptive and monitored strategies: overhead, loss, outage and fallbacks;
* closed-loop vs open-loop loss of `ft_2` at the same K, on the same frames, where open-loop means the E4
  offline windows. This shows how much compounding costs.

## Reading rules

* **The recipe beats hold + local in closed loop at a site** if family D has at least one "better" cell and
  no "worse" cell.
* **"Deployable over the baseline":** at least 6 of the 8 sites meet that, and no site has a "worse" cell.
  Otherwise the report says plainly where hold + local is as good or better.
* **Flagged sites** (tempe_s3_s4, az_s7) count like any other site, and the summary says so.
* No pooled cross-site claim is made unless all sites agree in sign at that K.

## Sanity checks (reported)

* **Open-loop parity:** feed the replay the true beams (not served beams) and the same frames. The
  deployment input builder and the PyTorch model must then reproduce the E4 `ft_2` logits. The max |logit
  difference| is reported, and anything above 1e-3 is flagged.
* **INT8 vs FP32:** top-1 agreement and max |logit difference| on the test windows.
* **Full sweep:** it scores 0 dB loss and has no outage beyond frames that are themselves below 3 dB.
* **Hold:** its replay loss at K=1 is at least its open-loop E4 value, because it can never recover.

## Run

* `scripts/v2_run_e5.py`. Models are trained on the GPU and replayed on the CPU, in parallel per site.
* Outputs go under `outputs/v2/e5`, and draft tables to `docs/v2/experiments/E5_results_DRAFT.md`.
* Bootstrap seed 20261111, 5000 resamples.

## Implementation clarification (2026-11-09, found by the smoke run, before any E5 result)

The open-loop parity check, run on smoke models, found that the deployment input builder did not reproduce
the training GPS inputs at 6 of the 8 sites. The beam inputs matched everywhere. S32+S33 and S34 matched
exactly.

There were two causes, both in `deploy/replay.py` and `deploy/inputs.py`:

1. **Displacement of the oldest history step.** Training computes it from the previous frame of the pass,
   even when that frame is more than 1 s older than the newest one. That happens at 5 Hz and across
   recording gaps. The replay dropped that frame, so the displacement became 0.
   * **Fix:** the replay now passes the frame explicitly (`lead` = 1). It feeds the displacement only and is
     never a history step.
2. **Window edge.** Training keeps frames within `window_s` + 1e-9 s. The replay now uses the same tolerance.

**After the fix:**
* The replay inputs equal the training window tensors on 400 random windows at each of the 8 sites: 0
  differ.
* A synthetic regression test covers 5 Hz, gaps and irregular timing:
  `test_replay_inputs_equal_the_training_windows_with_gaps_and_low_rates`.

The design is unchanged. The parity check in the results is now expected to show a difference only at
float precision.
