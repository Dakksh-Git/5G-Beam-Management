# E6b: does the loss-window monitor detect a mis-calibrated array? (pre-registered 2026-11-09)

Written and committed before any E6b code runs or any E6b result exists. This is v2 work.
* **Where it comes from:** E6 (`ROUND1_interpretation.md`) could not test detection. Its stand-in "broken"
  model had been trained on the replayed site's own drives.
* **Why not reuse E6 data:** the E6 "unadapted" condition has already been seen, so it cannot serve as a
  confirmatory test. E6b uses a fault whose replay has never been run.

## Fault

**A rotated array.** The array is re-mounted or knocked after calibration, so the bearing the model sees is
wrong by a fixed angle.

* **Simulation:** every position of every test drive is rotated about the base station by **+30°** before the
  replay. Only the model's GPS input changes. The beams, powers and link mask are untouched, so the oracle and
  the served-beam history are as in E5.
* **Model:** the site's own `ft_2`, the healthy E5 model (INT8, seeds 0-2), with adaptive policy A, Δ = 0.1 s,
  lag 1.
* **Drives:** the E4 test passes of all 8 sites, as in E5/E6.

## Monitors

* **none:** no monitor.
* **M1:** `LossMonitor` exactly as in E6 (window 30, on 1.0 dB, off 0.5 dB).
* **M0:** the shipped PSI `DriftMonitor` as in E6, reported only.

## Contrasts (frame-level losses, pass-level paired bootstrap, per site)

* **Family F (primary)**, 1 test per site: fault + M1 − fault + none (dB loss).
* **Verdicts:** "better" or "worse" when the test rejects at α = 0.05 (one test per site, so no Holm step is
  needed); otherwise "ties" if the MDE is at most 0.01 dB, else "unresolved".

## Reading rule

* **M1 is validated as a drift fallback** if F is "better" at ≥ 6 of 8 sites.
* The healthy-side criteria are those E6 already reported under its own pre-registered thresholds: H is worse
  nowhere, and the healthy overhead rises by ≤ 2 pp at 7 of 8 sites. They are not re-tested.
* If M1 is validated, the documentation may recommend `--monitor loss`. The default stays off, because the E6
  healthy check was not met at tempe_s3_s4 (+4.2 pp).
* Otherwise M1 stays "not validated".

## Sanity checks (reported)

* **Does the fault hurt?** Fault + none against E6's healthy + none, as loss per site. Where the fault does not
  raise the loss, F cannot be "better". That is reported, not excused.
* The fault replay differs from the healthy replay only in the positions fed to the model, which is asserted
  in code.

## Run

* `scripts/v2_run_e6.py --fault-deg 30`, on the CPU. Outputs go under `outputs/v2/e6b`, and draft tables to
  `docs/v2/experiments/E6b_results_DRAFT.md`.
* Bootstrap seed 20261113, 5000 resamples.
