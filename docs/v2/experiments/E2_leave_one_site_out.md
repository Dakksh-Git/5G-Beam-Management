# E2: unseen-site benchmark (protocol B, leave one site out), pre-registered 2026-11-08

Written and committed before any E2 result exists, and before E1's results are known. This is v2 work.
Its motivation is in `docs/v2/notes/beam_orientation.md`:
* the codebook direction is the same at all sites;
* the BS boresight is not in the metadata.

## Question

How much of the known-site performance survives at a site never seen in training? Can a model trained
elsewhere beat the non-learned baselines there?

## Sites and splits

* **E2a, now:** S9, S31, S32+S33 (one site), S34. Each site in turn is held out.
  * Training uses all passes of the other 3 sites.
  * Epoch budget is selected on an inner 15% pass split of the training sites, stratified by site.
* **E2b, later:** the same design once S1-S8 and S35 are added, with sites from the data registry.
  The design does not change; only the site list grows.
* **Calibration pass:** the first pass in time of the held-out site. It is excluded from scoring for
  every predictor, so all predictors are scored on the same frames.
* **Horizons:** Δ ∈ {0.1, 0.5, 1.0, 2.0} s. Windows are the same as E1. **Seeds:** 3.

## Predictors

* **`tf_beam` (LOSO):** beam history only. It needs no orientation.
* **`tf_beam_gps` (LOSO, zero-shot):**
  * GPS enters as range and bearing relative to the held-out site's mean traffic direction, computed
    from its GPS alone with no labels.
  * Raw east/north coordinates are not used.
* **`tf_beam_gps` (LOSO, calibrated):** as zero-shot, but bearing is measured from a boresight
  estimate. That estimate is fitted on the calibration pass:
  * best beam = a·sin(bearing − θ) + b, with a = 45.3 fixed, the codebook value;
  * θ and b fitted by least squares.
* **References:**
  * the E1 (protocol A) model of the same type at that site, scored on the same frames: the
    known-site upper reference;
  * gradient boosting trained on the other sites with the same site-agnostic features.
* **Baselines:** full sweep; sample-and-hold; hold + local sweep (K = 3, 5); hierarchical 8 + 8 (an
  approximate reference). GPS k-NN is excluded, because positions do not transfer between sites.

## Metrics

* **Primary:** link-frame mean dB loss of the best beam in the predictor's top K, K ∈ {1, 3, 5}.
  These are the K at which hold + local sweep exists.
* **Also reported:** the full overhead curve, the TR 38.843 KPIs, and the full-history versus
  pass-start split.

## Pre-specified contrasts (pass-level paired, Holm per held-out site)

* **Family T (primary)**, per held-out site, 4 Δ × 3 K = 12 tests: `tf_beam_gps` calibrated minus the
  hold baseline at equal K.
  * K = 1: sample-and-hold.
  * K = 3 and 5: hold ± 1 and hold ± 2.
* **Family G (transfer gap)**, per held-out site, 12 tests: `tf_beam_gps` calibrated (LOSO) minus the
  E1 `tf_beam_gps` at that site.
* **Secondary (context, Holm per site):**
  * calibrated − zero-shot;
  * `tf_beam` (LOSO) − sample-and-hold;
  * calibrated − gradient boosting (LOSO).

## Reading rules

* **Learned model "transfers"** at (site, Δ, K): the Holm-adjusted family-T CI excludes 0 in its favour.
* **Transfer gap:** the family-G difference, reported with its CI. "No measurable gap" needs a CI within
  ±0.01 dB.
* **No pooled cross-site claim** unless all held-out sites agree in sign. With 4 sites, any pooled
  estimate is descriptive only.

## Sanity checks (reported)

* The full sweep scores 0 dB.
* Sample-and-hold on the held-out site matches its E1 value on the same frames.
* Calibrated θ is within about 10° of the label-based estimate in `beam_orientation.md` at every site.
  This is a check on the calibration fit, not a hypothesis.

## Implementation clarifications (2026-11-08, before any E2 result; the design is unchanged)

1. **Calibration reference.** With a fixed and b free, θ and b trade off on a single pass (fitted b ranges
   from 5 to 51). The calibrated bearing is therefore measured from the codebook-centre bearing,
   θ + asin((31.5 − b)/a). That is the boresight definition in `beam_orientation.md`. Raw θ and b are
   also reported.
   * Smoke-run boresights: S9 89°, S31 144°, S32+S33 46°, S34 153.5°.
   * Note estimates: 86° / 143° / 40-49° / 154°.
   * All are within 6°, so the 10° sanity check passes.
2. **Training sites** each use their own mean traffic direction and their own first-pass calibration.
   No held-out information enters any feature.
3. **S32+S33** is calibrated as one site, on its first S32 pass. **"First pass in time"** = the lowest
   `pass_uid` of the site.
4. **The pooled training set** uses the budget grid 5 / 10 / 20 / 40 / 80.
5. **Gradient boosting (LOSO)** uses the calibrated site-agnostic GPS features plus the last beam.
6. **The secondary family** is one Holm family of 36 tests per site: calibrated − zero-shot,
   `tf_beam` − hold, and calibrated − GBM, each at K = 1, 3, 5 and every Δ.
