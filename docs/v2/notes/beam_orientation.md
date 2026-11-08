# Beam index vs direction across sites (2026-11-08)

This note tells E2 (leave one site out) which inputs can be compared between sites.

## Method

* **Frames:** link frames with a valid GPS fix.
* **Relative bearing:** the bearing of the UE from the BS (`FrameTable.bearing_rad`), measured from the
  circular-mean traffic bearing at that site.
* **Fit:** best beam = a·sin(relative bearing) + b, by least squares.

## Results

| Scenario | a (beams per unit sin) | b | R² | RMSE (beams) | Estimated boresight bearing* |
|---|---|---|---|---|---|
| S9 | +48.2 | 33.2 | 0.979 | 3.0 | ≈ 86° |
| S31 | +41.9 | 26.1 | 0.987 | 1.7 | ≈ 143° |
| S32 | +38.9 | 23.6 | 0.985 | 1.8 | ≈ 49° |
| S33 | +33.7 | 22.8 | 0.960 | 2.4 | ≈ 40° |
| S34 | +39.5 | 31.8 | 0.983 | 1.7 | ≈ 154° |

\* The bearing at which the fit gives beam 31.5, the codebook centre. This estimate uses the labels.

## What it means

* **The beam index runs in the same direction at every site** (a > 0 everywhere). The codebook is not
  mirrored between sites.
* **The slope is roughly the expected 45.** A codebook uniform in spatial frequency over ±45° (64 beams
  across u ∈ [−0.707, 0.707]) gives 64 / 1.414 ≈ 45 beams per unit sin. S9 and S31 fit it; S32-S34 are
  15-25% flatter.
* **S32 and S33 (one site) disagree by about 8° on boresight and 15% on slope.** Possible causes: array
  re-mounting between recording sessions, a GPS offset, or traffic geometry. They should not be assumed
  identical to the degree.
* **Boresight is not in the metadata.** Estimating it from a held-out site's labels would leak.
  Consequences for E2:
  * **Beam history** carries no orientation, so beam-history models transfer between sites with no
    calibration.
  * **GPS** in BS-relative polar coordinates needs the boresight. E2 therefore reports two GPS variants:
    * **zero-shot:** bearing relative to the mean traffic direction, which needs no labels;
    * **calibrated:** boresight estimated from the first labelled pass of the held-out site, which is
      then excluded from scoring (TR 38.843 "Case 2A"-style adaptation).
