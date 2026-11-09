# E6: a drift monitor that separates a broken model from a healthy one (pre-registered 2026-11-09)

Written and committed before any E6 code runs or any E6 result exists. This is v2 work.
* **Where it comes from:** in E5 (`ROUND1_interpretation.md`), the shipped monitor (`deploy/monitor.py`,
  flagging on `loss_db` only) latched on healthy drives. At tempe_s31 it raised the overhead from 0.065 to
  0.59 for the fine-tuned model.
* **Diagnosis:** the realised-loss stream is mostly exactly 0 dB.
  * PSI on its reference-quantile bins is therefore unstable.
  * The reference is just the first 150 closed-loop samples.
  * The flag clears only when PSI falls below 0.125.

## Question

Can a simple monitor of the observable loss flag a model that does not fit its site, without costing
overhead on a model that does? "Observable" means the dB gap between the model's top-1 beam and the best
**swept** beam, which needs no oracle.

## Conditions (replayed exactly as in E5)

Same drives (the E4 test passes of all 8 sites), INT8 models of seeds 0-2, Δ = 0.1 s, lag 1, and adaptive
policy A (mass 0.9, k_max 16, min_conf 0.15).

* **healthy:** the site's own `ft_2` model (the E5 recipe).
* **broken:** the `ft_2` model of a **different** site, a stand-in for a stale or mis-assigned model. The
  pairing is fixed by the site order of `SITES_E2B`: site i uses the model of site i + 1, wrapping around. The
  drive's own calibrated positions are used.
* **unadapted (context only):** the site's `loso` model.

## Monitors

* **none:** no monitor.
* **M0, shipped:** `DriftMonitor` exactly as in E5 (reference_size 150, window 300, 5 bins, check_every 25,
  flag on `loss_db`: PSI > 0.25 or window mean > reference mean + 2 dB).
* **M1, new, fixed in advance and not tuned:** a windowed mean of the observable loss against a fixed
  threshold.
  * It flags when the mean over the last 30 model decisions exceeds 1.0 dB.
  * It clears when that mean falls below 0.5 dB.
  * It has no learned reference and no PSI.
  * While flagged, the policy sweeps all 64 beams, as with M0. The observable loss is still computed for the
    model's top-1 within that full sweep, so the monitor can see the model recover.

## Metrics (per site, pooled over drives; learned models averaged over the 3 seeds per frame)

Overhead (beams swept / 64), mean dB loss against the oracle best beam over link frames, outage, and the
fraction of frames under a drift fallback.

## Pre-specified contrasts (frame-level losses, pass-level paired bootstrap, Holm per site)

* **Family B (primary)**, per site, 1 test: broken + M1 − broken + none (dB loss). It asks whether the monitor
  rescues a broken model.
* **Family H (primary)**, per site, 1 test: healthy + M1 − healthy + none (dB loss). It asks whether the
  monitor harms a healthy one.
* B and H together form one Holm family of 2 tests per site.

**Verdicts:**
* "better": Holm rejects and the mean is negative;
* "worse": Holm rejects and the mean is positive;
* otherwise "ties" if the MDE is at most 0.01 dB, else "unresolved".

## Reading rule

* **M1 replaces M0 as the shipped monitor** if all of these hold:
  1. B is "better" at ≥ 6 of 8 sites;
  2. H is not "worse" at any site;
  3. on healthy drives, M1 raises the overhead by ≤ 2 percentage points over no monitor at ≥ 7 of 8 sites.
* **Otherwise** the monitor ships disabled by default. Its documented status becomes "not validated".
* **M0** is reported on the same metrics for comparison, with no test.
* The flagged sites (tempe_s3_s4, az_s7) count as any other site.

## Sanity checks (reported)

* The healthy, no-monitor rows reproduce E5's `ft_2:adaptive_A` exactly, for every seed and site.
* On healthy drives, M0 reproduces E5's `ft_2:adaptive_A+monitor`.

## Run

* `scripts/v2_run_e6.py`, on the CPU with one process per site. Outputs go under `outputs/v2/e6`, and draft
  tables to `docs/v2/experiments/E6_results_DRAFT.md`.
* It needs the E5 models (`outputs/v2/e5/models`).
* Bootstrap seed 20261112, 5000 resamples.
