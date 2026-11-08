# v2 round 1: E1, E2, E3 read against their pre-registered rules (2026-11-09)

The tables are in `E1_results_DRAFT.md`, `E2_results_DRAFT.md` and `E3_results_DRAFT.md`, with the full numbers
in `outputs/v2/e{1,2,3}/e{1,2,3}_results.json`. Each design was committed before its results existed. This
document only applies those designs' reading rules: "win", "ties" and "unresolved" are the E1 terms, and
"transfers" and "gap" are the E2 terms. dB is the link-frame mean loss of the best beam in the top K
(lower is better).

**Run note:** E1 crashed at 20:59 on 2026-11-08 when the registry changed under the running process. It was
resumed, and finished units were skipped. S9 and S31 were finished before the change, and the existing
scenarios load bit-identically after it, so no unit's inputs differ.

## E1: known sites (protocol A)

**Family P, `tf_beam_gps` vs gradient boosting (12 tests per site, Holm):**

| Site | Win | Ties | Unresolved | Loss |
|---|---|---|---|---|
| S9 | 11 | 0 | 1 | 0 |
| S31 | 1 | 3 | 8 | 0 |
| S32+S33 | 0 | 1 | 11 | 0 |
| S34 | 1 | 2 | 9 | 0 |

* **Reading:** the transformer clearly beats the strongest classical baseline only at S9. S9 is the site
  where beams move most between frames: hold K=1 is 0.85 dB at 0.1 s there, against 0.10-0.14 dB elsewhere.
* **The other sites:** the CIs contain 0. Most MDEs are above 0.01 dB, so the result is "unresolved", not
  "equal". The gap, if there is one, is small.

**Family H, vs sample-and-hold (K=1):** a win at all 16 cells (4 sites × 4 horizons). Hold is acceptable
only at 0.1 s. At 1 s it loses 0.8-7.8 dB, against 0.10-0.83 dB for `tf_beam_gps`.

**Secondary contrasts (context):**
* `tf_beam_gps` − `tf_beam`: a win in all 48 cells. GPS helps beam history at every site.
* `tf_beam_gps` − `tf_gps`:
  * S9: a win in 12 of 12;
  * S31: 7 ties and 5 unresolved;
  * S32+S33: 12 unresolved;
  * **S34: 7 losses.** Adding beam history to GPS made S34 worse from 0.5 s on, for example 0.34 vs
    0.20 dB at 1 s, K=1.
* **Consequence:** the "best model" depends on the site, and the beam + GPS model is not a dominant default.
  This affects E3, whose control is `tf_beam_gps`; see below.

**Overhead:** a 4-beam shortlist from `tf_beam_gps` (94% fewer beams measured) costs 0.006-0.014 dB at 0.1 s
on all sites. The approximate hierarchical 8+8 reference (75% reduction) costs 0.005-0.011 dB at every horizon.
At long horizons the shortlist costs more: for example 0.47 dB at S9 for 2 s, K=4.

**Sanity:**
* The full sweep scores 0 dB.
* S34 `tf_gps` at 0.1 s gives 47.9% / 0.072 dB on all windows and 48.2% / 0.064 dB on full-history windows,
  against v1's 48.7% / 0.064. The difference was already explained in the E1 addendum: the pass-start
  windows.

**Cross-site:** none is claimed (protocol A).

## E2: unseen site, 4 sites (protocol B)

**Family T, calibrated `tf_beam_gps` (trained on the other 3 sites) vs hold at equal K (12 tests):**

| Held-out site | Transfers | Unresolved | Worse |
|---|---|---|---|
| S9 | 9 (every cell from 0.5 s on) | 0 | 3 (0.1 s) |
| S31 | 9 (from 0.5 s on) | 2 | 1 |
| S32+S33 | 0 | 0 | 12 |
| S34 | 5 (1 s and 2 s) | 5 | 2 |

**Family G, transfer gap vs the E1 model at that site:** a gap in all 48 cells. There is no cell with a CI
inside ±0.01 dB. The gap at K=1 grows with the horizon:
* S9: 2.7-4.8 dB;
* S32+S33: 1.1-1.9 dB;
* S31: 0.15-1.2 dB;
* S34: 0.12-0.47 dB.

**Reading:**
* A model trained on 3 other sites is useful at a new site only for longer-horizon prediction (≥ 0.5 s),
  where hold breaks down.
* At 0.1 s, hold is better everywhere.
* At S32+S33 the transferred model is worse than hold at every horizon.
* Training on the site costs far less than the transfer gap.
* The signs disagree between sites (S32+S33 against the rest), so no pooled cross-site claim is made
  (reading rule).

**Calibration sanity:**
* **θ itself:** it misses the label-based estimate by more than 10° at S31 (26°) and S32+S33.
* **Boresight-equivalent** (the quantity the features use, fixed before results): within 4° at every site:
  89 / 144 / 46 / 153.5° against 86 / 143 / 49-40 / 154°.
* **Hold:** hold on the E2 frames equals hold on the standalone site windows exactly.

**Next:** E2b repeats this with 8 sites (S1-S9, S31-S34), with more and more varied training sites. It was
pre-registered on 2026-11-08 and started on 2026-11-09.

## E3: model changes vs the E1 `tf_beam_gps` control

**Adoption rule:** an arm needs ≥ 1 improving cell at ≥ 3 of 4 sites, and must never be significantly worse.

| Arm | Sites improved | Significantly worse cells | Adopted |
|---|---|---|---|
| A1 angle-aware tokens | none | 0 | no |
| A2 expected-dB loss | S9, S32+S33, S34 | 5 (S9, 1 s and 2 s) | no |
| A3 regularisation | S9, S34 | 0 | no |
| A4 all three | S9, S32+S33, S34 | 3 (S9, 2 s) | no |

* **No arm is adopted.** `tf_beam_gps` stays the v2 default.
* **A1 changes nothing measurable:** 20 ties and 28 unresolved over the 48 cells.
* **A2 is the interesting arm:**
  * **Improvements at S32+S33 and S34:** for example −0.13 dB at S34 1 s, K=1. That closes most of the
    S34 gap to `tf_gps` seen in E1.
  * **S9 at long horizons is worse:** +0.19 to +0.34 dB.
  * **A possible explanation (a hypothesis, not tested):** the expected-dB objective favours beams that are
    "close enough" where neighbouring beams are within a fraction of a dB, as at S31-S34. At S9, beams move
    fast and the loss surface is steep.
* **A3** improves S9 at 0.5 s (3 cells) and S34 at 2 s, K=2, and is never worse. It fails the 3-site
  requirement.
* **Context, not primary (unadjusted):** the A4 combination is at most 0.026 dB better than the best single
  arm in any cell, and up to 0.44 dB worse. Combining the changes does not add up.
* **Sanity:**
  * the control path is bit-identical (golden test);
  * A2's training loss falls in all 16 refits;
  * every A2/A4 selection loss is finite (32 files).

## What this round says, overall

1. **Known sites:** learned predictors cut the beam-sweep overhead by 94% at ≤ 0.015 dB loss for 0.1 s. They
   beat hold clearly from 0.5 s on. They beat a well-tuned GBM clearly only where beams are
   volatile (S9).
2. **Unseen sites:** transfer from 3 sites is poor. The models beat hold only at long horizons and not at
   every site, and the gap to a site-trained model is 0.1-4.8 dB. This makes per-site adaptation (TR 38.843
   Case 2A, the E3 site-adaptation curve in the plan) and E2b the most informative next steps.
3. **Model changes:** none passes the bar. The one with real effects (A2) helps where beam neighbourhoods
   are flat and hurts where they are steep. That points to a site-dependent objective, which would need
   its own pre-registered experiment.
