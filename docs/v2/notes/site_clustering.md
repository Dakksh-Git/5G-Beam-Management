# Site assignment from base-station GPS (ingest of S1-S8 and S35, 2026-11-08)

Rule: the BS position of each scenario is read from its own data (`unit1_loc` file, `unit1_gps` for S35; one
distinct file per scenario). Two scenarios are one site if their BS fixes are within 15 m. Distances are flat-earth
metres between the fixes (S1 = S2, S3 = S4 and S8 = S9 are 0.0 m apart, so rows are shown once).

| | S1/S2 | S3/S4 | S5 | S6 | S7 | S8/S9 | S31 | S32 | S33 | S34 | S35 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **S1/S2** | 0 | 370 | 38.5 | 645 | 19111 | 114.8 | **6.2** | 682 | 679 | 720 | 382 |
| **S3/S4** | 370 | 0 | 397 | 941 | 18791 | 297.9 | 364 | 1051 | 1048 | 1089 | **75.2** |
| **S5** | 38.5 | 397 | 0 | 607 | 19148 | 153.2 | 43.5 | 659 | 656 | 694 | 414 |
| **S6** | 645 | 941 | 607 | 0 | 19733 | 759.9 | 650 | 569 | 564 | 538 | 985 |
| **S7** | 19111 | 18791 | 19148 | 19733 | 0 | 18999 | 19101 | 19668 | 19668 | 19730 | 18745 |
| **S8/S9** | 114.8 | 297.9 | 153.2 | 759.9 | 18999 | 0 | 109.9 | 762 | 760 | 806 | 291.9 |
| **S31** | **6.2** | 364 | 43.5 | 650 | 19101 | 109.9 | 0 | 688 | 685 | 726 | 376 |
| **S32** | 682 | 1051 | 659 | 569 | 19668 | 762 | 688 | 0 | **5.3** | 68.3 | 1054 |
| **S33** | 679 | 1048 | 656 | 564 | 19668 | 760 | 685 | **5.3** | 0 | 66.1 | 1052 |
| **S34** | 720 | 1089 | 694 | 538 | 19730 | 806 | 726 | 68.3 | 66.1 | 0 | 1097 |
| **S35** | 382 | **75.2** | 414 | 985 | 18745 | 292 | 376 | 1054 | 1052 | 1097 | 0 |

Closest pairs (bold) are the only ones under 15 m except the identical ones. The next-closest pairs above the
threshold are S34 to S32/S33 (66-68 m), S3/S4 to S35 (75.2 m) and S1/S2 to S5 (38.5 m).

## Sites

| Site id | Scenarios | Status |
|---|---|---|
| `tempe_s31` (existing id) | S31, **S1, S2** | S1/S2 BS fixes are 6.2 m from S31 |
| `tempe_mcallister_s8s9` (existing id) | S9, **S8** | S8 and S9 BS fixes are identical |
| `tempe_s32_s33`, `tempe_s34` (existing ids) | S32+S33 / S34 | unchanged; S32-S33 5.3 m, S34 66-68 m away |
| `tempe_s3_s4` | S3, S4 | new |
| `tempe_s5` | S5 | new |
| `tempe_s6` | S6 | new |
| `az_s7` | S7 | new; about 19 km from every other site |
| `tempe_s35` | S35 | new |

## Findings that touch existing assumptions (existing ids NOT changed)

* **S8 and S9 share a site: confirmed** (0.0 m). S9 keeps `site_assumed: true` in the registry (id and flag untouched);
  its `site_evidence` field now records the check.
* **S31 shares a site with S1/S2** (6.2 m, 3x the 5.3 m S32-S33 gap that is already treated as one site). The
  registry puts S1 and S2 on `tempe_s31`. If the 6.2 m is read as GPS noise between sessions, as for S32/S33, this
  is the same decision; if you prefer S31 on its own, change the S1/S2 `site` fields and nothing else.
  Consequence for E2 (leave one site out): S1, S2 and S31 now form ONE site with three scenarios and two
  testbeds' worth of recordings (S31 is testbed 5, S1/S2 testbed 1), so holding out `tempe_s31` removes all three.
* **S3/S4 versus S35** are 75 m apart, so they are separate sites, not one.
* **S5** is 38.5 m from S1/S2 and 43.5 m from S31, so it is a separate site by the 15 m rule (its orientation fit,
  boresight about 99 deg, differs from S1 about 83 deg and S2 about 90 deg).

## S8: raw versus calibrated UE position

`unit2_loc_cal` is used (registry `ue_loc_column`). Evidence: beam-vs-bearing fit on link frames, calibrated
a = 49.4, b = 32.6, R2 = 0.976, RMSE 3.0 beams; raw `unit2_loc` a = 45.8, b = 32.6, R2 = 0.615, RMSE 12.2 beams.
The calibrated fix is shifted by +7.3 m north and -1.7 m east on average (max 23 m north) relative to the raw one.
The calibrated fit agrees with S9, the other scenario at this site (a = 48.2, b = 33.2, R2 = 0.979).

## Other ingest facts

* Published beam column versus argmax of the power vector: S1, S2, S3, S5, S6, S7, S8 agree on every frame
  with the CSV read as 1-based (0-based agreement 0). S4 has no beam column: beam = argmax of power.
* S35 `best_beam` is also 1-based but agrees with the argmax of `unit1_pwr` on only 92.1% of NaN-free frames
  (237 of 3045 frames relabelled including NaN rows). Its power vectors have almost no dynamic range (the strongest
  beam is 0.2-1.9 dB above the median beam), so no frame passes the 3 dB link rule (link fraction 0.000). It is
  not comparable with the other scenarios' link-frame statistics; S35's `max_power` column does not equal the maximum
  of the power file either. 164 of its power files contain one NaN (loaded as 0, v1 rule).
* S6 timestamps have no sub-second field; times are an even spread inside each second (estimate, flagged in the card).
* S35: 48 consecutive frame pairs inside passes carry the same timestamp (0.1 s resolution); the card reports them as
  non-positive dt.
