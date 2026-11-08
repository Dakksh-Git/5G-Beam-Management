# E1: known-site benchmark (protocol A), pre-registered 2026-11-08

Written and committed before any E1 result exists. Every result here is v2; v1 is unaffected
(`docs/V2_CHARTER.md`).

## Question

At sites seen in training (new drives only), how does the beam-sweep overhead curve of the learned
predictors compare with the non-learned baselines, at horizons of 0.1-2 s?

## Data and splits

* **Sites (4):** S9, S31, S32+S33 (one base-station site, pooled), S34. Data comes from
  `beammgmt.v2.data`, with windows of at most 1.0 s of causal history.
* **Horizons:** Δ ∈ {0.1, 0.5, 1.0, 2.0} s. Targets are the nearest frame within half a sampling period;
  drop counts are reported (data cards: S9 drops 41% at 2 s because its drives are short).
* **Folds:** pass-grouped 5-fold within each site (`pass_kfold`, seed 0), 3 seeds per fold.
* **Epoch budget:** chosen on an inner pass split of each training fold, as in recipe v2. Grids:
  * S9 and S31: 10 / 20 / 40 / 80;
  * S32+S33 and S34: 5 / 10 / 20 / 40 / 80.

## Predictors

* **Learned:** `BeamTransformer` with the v1 architecture and hyper-parameters, trained with the batched
  engine (`beammgmt.v2.train.batched`; one replica matches the v1 trainer to within 5e-7).
  * `tf_gps`: GPS history.
  * `tf_beam`: beam history.
  * `tf_beam_gps`: new. Both, by early fusion of the two input streams.
* **Baselines** (`beammgmt.v2.eval.baselines`):
  * full sweep;
  * sample-and-hold;
  * hold + local sweep (K = 3, 5, 9);
  * hierarchical 8 + 8 (16 beams; its wide beams are emulated, so it is reported as an approximate
    reference);
  * GPS k-NN fit on training passes;
  * gradient boosting on GPS + last beam.
* All 64 scores are saved per frame, so every K is available.

## Metrics

* **Primary:** link-frame mean dB loss of the best beam among the predictor's top K, for K ∈ {1, 2, 4}.
  Overhead reduction is 1 − K/64.
* **Also reported:** the full overhead curve (K = 1-8), TR 38.843 KPIs (Top-1, Top-K/1, 1 dB margin,
  average L1-RSRP difference), and within 0.25 / 0.5 dB.

## Pre-specified contrasts (pass-level paired, bootstrap CI + sign-flip p; Holm per site)

* **Family P (primary)**, per site, over 4 horizons × 3 K = 12 tests:
  * dB(K) of `tf_beam_gps` minus dB(K) of gradient boosting (the strongest non-neural baseline that
    ranks all beams).
* **Family H**, per site, 4 tests at K = 1:
  * `tf_beam_gps` minus sample-and-hold.
* **Secondary (context, Holm per site):**
  * `tf_beam_gps` − `tf_gps`;
  * `tf_beam_gps` − `tf_beam`.

## Reading rules

* **A win** for the learned model at (site, Δ, K): the Holm-adjusted paired CI excludes 0 in its favour.
* **"Ties":** a CI containing 0 when the MDE for that site (`mde_per_site`) is ≤ 0.01 dB.
* **"Unresolved":** a CI containing 0 when the MDE is larger than 0.01 dB.
* **Cross-site:** no claim is made across sites from protocol A. Unseen-site claims are E2's
  (leave one site out).

## Sanity checks (reported, not hypotheses)

* At Δ = 0.1 s on S34, `tf_gps` link top-1 and dB loss fall within the v1 values ± seed noise
  (48.7%, 0.064 dB). v2 drops ~7% of v1's windows at timing gaps, so exact equality is not expected.
* The full sweep scores 0 dB, and sample-and-hold matches the harness smoke test at 0.1 s.

## Sanity result and a reporting addition (2026-11-08, before the full E1 run)

* **S34, Δ = 0.1 s, `tf_gps`, all windows:** top-1 47.9%, link dB loss 0.072. That is below v1 (48.7%,
  0.064).
* **The same run on full 8-frame windows only, the frames v1 scores:** top-1 48.2%, dB loss 0.0639.
  That is within seed noise of v1. **The sanity check passes.**
* **Where the gap comes from:** 148 pass-start windows (fewer than 8 frames of history, padded) that v1
  never scored. They have top-1 41.7% and dB loss 0.25. v2 keeps them because they are realistic.
* **Reporting addition only (the design is unchanged):** E1 also reports the primary metrics split
  into full-history and pass-start windows.
