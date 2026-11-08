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

## E2b site list (fixed 2026-11-08, after ingesting S1-S8 and S35, before any E2 result)

Evidence for the sites: `docs/v2/notes/site_clustering.md` (BS GPS positions) and the addendum to
`docs/v2/notes/beam_orientation.md`.

**Sites** (one site = one BS location within about 15 m):

| Site | Scenarios |
|---|---|
| tempe_s31 | S1, S2, S31 |
| tempe_s3_s4 | S3, S4 |
| tempe_s5 | S5 |
| tempe_s6 | S6 |
| az_s7 | S7 |
| tempe_mcallister_s8s9 | S8, S9 |
| S32+S33 | S32, S33 |
| S34 | S34 |

That is 8 sites. Each is held out in turn, and its scenarios are held out together.

**Excluded:** S35. Its power vectors span less than 2 dB, so no frame passes the 3 dB link rule and the
primary metric is undefined. It is reported only descriptively.

**Calibration** is done **per scenario**, not per site. S1/S2 and S31 share a BS position, but their
boresights differ (about 83-90° vs 143°). The calibration pass is the first pass in time of each held-out
scenario, and it is excluded from scoring.

**Flags fixed in advance:** S3, S4 and S7 have poor or weak beam-vs-bearing fits (R² 0.59 / 0.85 / 0.64).
* Their calibrated-GPS results are reported with this flag.
* A family-T "transfer" at those sites is still counted, but the summary says that GPS calibration there
  is unreliable.

**Other details:**
* S6 timestamps are estimated within each second. Its horizons carry that caveat.
* Rates differ between scenarios (5-10.9 Hz). Horizons are in seconds and windows use the last 8 frames
  within 1.0 s, as before.

**Everything else is unchanged:**
* families T and G and the secondary family;
* Holm per held-out site;
* the reading rules;
* the E1 reference.

E1 covers only the original four sites, so family G exists only for S9 / S31 / S32+S33 / S34. For sites
without an E1 model, family G is reported as "not available".

### E2b implementation clarifications (2026-11-09, before any E2b result; the design is unchanged)

* **Per-scenario units:** each scenario gets its own zero-shot reference (the circular-mean bearing of its own
  GPS fixes) as well as its own calibration. A scenario's array orientation is a property of that recording,
  so the label-free reference is taken at the same level as the calibration.
* **Excluded frames:** the first pass in time of every scenario of the held-out site is excluded from scoring,
  for every predictor (S32+S33 therefore loses two passes in E2b, against one in E2).
* **Family G at merged sites:** the E1 reference exists for S9, S31, S32+S33 and S34. Where an E1 site lies
  inside a larger E2b site (S31 in tempe_s31, S9 in tempe_mcallister_s8s9), family G is computed on that E1
  site's frames only. It is not available at tempe_s3_s4, tempe_s5, tempe_s6 and az_s7.
* **Budget grid:** the E2 union grid (5 / 10 / 20 / 40 / 80) with the same inner 15% pass split, stratified by
  training site.
* **Code check:** with these changes the E2 code path reproduces `outputs/v2/e2/e2_results.json` and the E2
  draft byte for byte.
