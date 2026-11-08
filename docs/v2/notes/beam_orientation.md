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

## Addendum 2026-11-08: S1-S8 and S35

Same method and script (`scripts/v2_beam_orientation.py`, which reproduces the five rows above exactly: S9
+48.2 / 33.2 / 0.979 and so on). Link frames with a valid fix; S35 has no link frames under the 3 dB rule (its
power vectors span less than 2 dB), so its row uses every frame with a fix and a non-zero power vector.

| Scenario | a | b | R² | RMSE (beams) | Estimated boresight bearing | Frames | Note |
|---|---|---|---|---|---|---|---|
| S1 | +39.1 | 31.1 | 0.993 | 1.4 | ≈ 83° | 2270 | good |
| S2 | +37.3 | 27.2 | 0.943 | 4.1 | ≈ 90° | 2792 | |
| S3 | +29.0 | 31.0 | 0.585 | 12.1 | ≈ 280° | 1067 | **poor fit** |
| S4 | +36.3 | 31.5 | 0.847 | 7.1 | ≈ 270° | 1070 | weak fit |
| S5 | +37.4 | 30.3 | 0.941 | 4.4 | ≈ 99° | 2201 | |
| S6 | +40.8 | 31.6 | 0.982 | 2.1 | ≈ 77° | 564 | timestamps are estimated, positions are not |
| S7 | +29.3 | 40.9 | 0.639 | 7.4 | ≈ 235° | 304 | **poor fit**, only 36% link frames, 5 Hz |
| S8 | +49.4 | 32.6 | 0.976 | 3.0 | ≈ 87° | 3136 | calibrated GPS (raw GPS: R² 0.615) |
| S35 | +33.7 | 28.4 | 0.824 | 5.4 | ≈ 46° | 3045 | no link frames; weak-signal labels |

* **No site is mirrored:** a > 0 for all nine, so the codebook runs in the same direction everywhere.
* **Poor fits (R² < 0.7): S3 and S7**, and S4 (0.85) and S35 (0.82) are weak. S3 and S4 are one site and give different fits (0.585, 0.847); the cause is not investigated here
  (S3/S4 frames come as close as 7 m to the BS, where GPS error moves the bearing most). A bearing-based feature should
  not be trusted on S3, S4, S7 until that is looked at.
* **S8 and S9 (same site) agree:** a 49.4 / 48.2, b 32.6 / 33.2, boresight 87° / 86°. This supports calibrated GPS for S8.
* **S1, S2 and S31 (same site by BS fix) do not agree on boresight:** about 83° and 90° versus 143° for S31. The
  recordings are different testbeds and sessions, so a shared site does not imply a shared array orientation. For E2
  this means the per-scenario boresight calibration must be done per scenario, not per site.
* **Slopes** are 29-49 (expected 45); S1, S2, S5 and S35 lie at 33-39, close to S32-S34 (34-39).
