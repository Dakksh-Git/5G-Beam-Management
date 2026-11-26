# v2 round 1: E1, E2, E3 read against their pre-registered rules (2026-11-09)

The tables are in `E1_results_DRAFT.md`, `E2_results_DRAFT.md` and `E3_results_DRAFT.md`, with the full numbers
in `outputs/v2/e{1,2,3}/e{1,2,3}_results.json`. Each design was committed before its results existed. This
document only applies those designs' reading rules: "win", "ties" and "unresolved" are the E1 terms, and
"transfers" and "gap" are the E2 terms. dB is the link-frame mean loss of the best beam in the top K
(lower is better).

**Run note:** E1 crashed at 20:59 on 2026-11-08 when the registry changed under the running process. It was
resumed, and finished units were skipped. S9 and S31 were finished before the change, and the existing
scenarios load bit-identically after it, so no unit's inputs differ.


> **Post-review corrections (2026-11-09).** An internal review (`docs/v2/REVIEW_20261109.md`) found that several
> statements below were broader than the evidence. The pre-registered verdicts stand as computed; the corrections
> narrow their scope: E1-E4 overhead is open loop (genie history); E5's baseline never re-sweeps; a GPS geometric
> pointer beats the learned models at K=1 at 5 of 8 sites and at az_s7 at every K; E6b rescued 5 of 8; the GBM was
> not tuned; many effects are below the 1 dB L1-RSRP step. Corrected sentences are marked "post-review".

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

**Overhead:** a 4-beam shortlist from `tf_beam_gps` (94% fewer beams measured, open loop: the input is the true
past best beam, so this is an upper bound) costs 0.006-0.014 dB at 0.1 s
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

## E2b: unseen site, 8 sites (protocol B, pre-registered 2026-11-08, run 2026-11-09)

Same design as E2, with S1-S8 added. A held-out site's model is trained on the other 7 sites. Calibration is per
scenario. The flags were fixed in advance: tempe_s3_s4 and az_s7 have unreliable GPS calibration.

**Family T, calibrated `tf_beam_gps` vs hold at equal K (12 tests per site, Holm):**

| Held-out site | Transfers | Unresolved | Worse |
|---|---|---|---|
| tempe_s31 (S1, S2, S31) | 11 | 1 (0.1 s, K=1) | 0 |
| tempe_s3_s4 (flagged) | 12 | 0 | 0 |
| tempe_s5 | 12 | 0 | 0 |
| tempe_s6 | 11 | 1 (0.1 s, K=1) | 0 |
| az_s7 (flagged) | 11 | 1 (2 s, K=1) | 0 |
| tempe_mcallister_s8s9 | 12 | 0 | 0 |
| S32+S33 | 7 | 5 (K=1 at 0.5-2 s; 2 s, K=3 and K=5) | 0 |
| S34 | 9 (every cell from 0.5 s on) | 3 (0.1 s) | 0 |

* **No "worse" cell at any of the 8 sites** (85 transfers, 11 unresolved).
* At the two flagged sites, the transfers are counted as the rule says, but GPS calibration there is
  unreliable. The secondary family agrees: at tempe_s3_s4, calibrated is worse than zero-shot in 11 of 12 cells.
* **Pooled claim (reading rule: all sites must agree in sign).** All 8 point estimates favour the model in 7
  of 12 cells: 0.1 s K=5, all of 0.5 s, and K=3 and K=5 at 1 s and 2 s. The sign disagrees at K=1 for 0.1 s
  (S34), 1 s and 2 s (S32+S33), and at 0.1 s K=3 (S34). Nothing is pooled beyond that sign count.

**Family G, gap vs the E1 model, on the E1 site's own frames:**

| E1 site | Gap | Unresolved | K=1 gap across horizons |
|---|---|---|---|
| S31 (in tempe_s31) | 12 | 0 | 0.08-1.00 dB |
| S9 (in tempe_mcallister_s8s9) | 12 | 0 | 0.29-6.11 dB |
| S32+S33 | 9 | 3 (all of 0.1 s) | 0.01-1.29 dB |
| S34 | 5 | 7 (0.1 s K=5, all of 0.5 s and 1 s) | 0.05-0.38 dB |

* No cell shows "no measurable gap", which needs a CI within ±0.01 dB. The 10 unresolved cells have small
  point estimates (0.001-0.05 dB), but their CIs are wider than ±0.01 dB.
* Family G is not available at the four sites without an E1 model, as fixed in advance.

**Context only: E2 (3 training sites) vs E2b (7). Not a pre-registered contrast.** The test frames differ
slightly, because E2b drops each scenario's first pass. The training set also changes in size as well as in
variety, so the two effects cannot be separated.

| Held-out | E2 family T (transfers / unresolved / worse) | E2b family T | E2 K=1 gap | E2b K=1 gap |
|---|---|---|---|---|
| S9 / s8s9 | 9 / 0 / 3 | 12 / 0 / 0 | 2.7-4.8 dB | 0.29-6.11 dB |
| S31 / tempe_s31 | 9 / 2 / 1 | 11 / 1 / 0 | 0.15-1.22 dB | 0.08-1.00 dB |
| S32+S33 | 0 / 0 / 12 | 7 / 5 / 0 | 1.1-1.9 dB | 0.01-1.29 dB |
| S34 | 5 / 5 / 2 | 9 / 3 / 0 | 0.12-0.47 dB | 0.05-0.38 dB |

* All of E2's "worse" cells are gone. The biggest change is at S32+S33, which went from 12 worse to 7
  transfers and 5 unresolved.
* The gap shrank at S31, S32+S33 and S34 at every horizon.
* **S9 is the exception.** Its gap fell at 0.1 s and 0.5 s (0.29 / 2.35 dB against 2.70 / 4.48 dB), but rose
  at 1 s and 2 s (4.68 / 6.11 against 4.82 / 4.68). S9 is the most volatile site (E1), and it stays the hardest
  to transfer to.

**Secondary family (context):**
* **Calibrated vs zero-shot GPS:**
  * better at s8s9 (10 cells), S32+S33 (12) and tempe_s6 (3);
  * worse at tempe_s3_s4 (11, flagged), S34 (3) and S5 and S7 (1 each).
  * Calibration helps where the beam-vs-bearing fit is good and hurts where it is poor, as the flags
    predicted.
* **Calibrated `tf_beam_gps` vs GBM (both LOSO):**
  * the learned model is better at S32+S33 (12), S34 (11), tempe_s6 (12) and tempe_s5 (7);
  * **GBM is better at s8s9 (10 cells worse).**
* **`tf_beam` vs hold at S32+S33:** 12 worse in E2; 1 worse, 1 tie and 10 unresolved in E2b.

**Calibration sanity:** the boresight-equivalent matches the label-based note estimate to within 4° for
S1, S2, S5, S6, S7, S9, S31, S32, S33 and S34. It is off by 7° at S4, 9° at S8 and **24° at S3**
(flagged). Hold on the E2b frames equals hold on the standalone site windows exactly at all 32 site × horizon
cells, and the full sweep scores 0 dB.

**Reading:**
* With 7 diverse training sites, a model never trained on the held-out site beats hold in 85 of 96 cells.
  The other 11 are unresolved, and none is worse.
* From 0.5 s on it beats hold everywhere except at S32+S33 (K=1 at 0.5-2 s, and all of 2 s) and at az_s7
  (2 s, K=1). S32+S33 is the flattest site, where hold is already within 1.5 dB at 2 s.
* At sites with a reference, a site-trained model is still better at almost every horizon; the gap narrowed
  everywhere except S9 at long horizons.
* Per-site adaptation (TR 38.843 Case 2A) remains the obvious next experiment. It is now measured against
  this 8-site baseline.

## E4: fine-tuning on a few labelled passes of the new site (pre-registered 2026-11-09, run the same day)

Design: `E4_site_adaptation.md`. The E2b model of each held-out site is fine-tuned on the first N passes of
every scenario there (`ft_N`, N = 1, 2, 4), using one fixed recipe that was not tuned. It is compared with the
same model without fine-tuning (`loso`, family F), and with a model trained on those passes alone
(`scratch_N`, family R). All arms are scored on the same windows, the passes after the first 4.

**Sanity:**
* The refit base reproduces E2b exactly: a K=1 difference of 0.0000 dB in all 32 site × horizon cells.
* The full sweep scores 0 dB, and hold matches the standalone windows.
* Training loss falls for every arm.

**Pre-registered reading rule:** a site benefits at N if it has at least 1 "adapts" cell and no "hurts" cell.
N is recommended when at least 6 of 8 sites benefit and none is hurt.

| N | Sites that benefit | Site with a "hurts" cell | Rule met |
|---|---|---|---|
| 1 | 6 | tempe_s5 (5 cells, up to +0.45 dB at 2 s) | no |
| 2 | 7 (all except tempe_s6) | none | **yes, the recommended N** |
| 4 | 7 (all except tempe_s6) | none | yes |

**Recommendation (by the rule):** fine-tune on the first 2 passes of each scenario. At these sites that is
8-91 s of labelled driving (16 s at tempe_s3_s4, 30 s at S5, 36 s at S34, 76 s at S32+S33).

**Family F, `ft_N` − `loso` (K=1, examples):**

| Site | N=2, 1 s | N=4, 1 s | N=4, 2 s |
|---|---|---|---|
| tempe_mcallister_s8s9 | −2.50 dB (4.80 → 2.30) | −2.91 dB (→ 1.89) | −3.42 dB (6.68 → 3.27) |
| S32+S33 | −0.73 dB (0.94 → 0.22) | −0.77 dB | −1.33 dB |
| tempe_s3_s4 (flagged) | −0.64 dB | −0.99 dB | −1.09 dB |
| tempe_s31 | −0.54 dB | −0.61 dB | −0.91 dB |
| tempe_s5 | −0.37 dB | −0.62 dB | −1.17 dB |
| S34 | −0.11 dB | −0.20 dB | −0.41 dB |

* **Gains grow with N and with the horizon.** At 0.1 s they are small: 0.02-0.06 dB at S31, S5, S32+S33 and
  S34; 0.2-0.5 dB at S8S9 and S3/S4.
* **tempe_s6 resolves nothing:** 8 test passes and 446-537 windows; the point estimates are mostly negative
  at N=4.
* **az_s7 (flagged):** only the 2 s cells and a few K=3/5 cells adapt.
* **N=1 can hurt:** at tempe_s5, with 1 pass of 105 frames, fine-tuning made the model worse.

**Family R, `ft_N` − `scratch_N`:** pretraining on other sites helps.
* It is better in all 36 cells at tempe_s31, S5, S32+S33 and S34, and in 29 of 36 at S8S9.
* Scratch is better in a few cells at the flagged sites and at S8S9 with N=1: 7 at az_s7 (5 of them at N=1),
  4 at S3/S4, and 5 at S8S9 N=1.
* The scratch models memorise their few passes: their training loss falls to about 0.002-0.06. This
  comparison is about the fixed scratch recipe only.

**Context only: `ft_4` vs the site-trained E1 model, on matched frames (unadjusted CIs).** The E1 model was
trained on about 80% of the site's passes, which is far more than A_4.
* **S32+S33 and S34:** `ft_4` is level with or better than the E1 model.
  * Every CI contains 0 or lies below 0. Examples: S34, 1 s, K=1: −0.18 dB [−0.30, −0.05]; S32+S33, 2 s, K=3:
    −0.07 [−0.14, −0.02].
  * A plausible reason, not tested: `ft_4` starts from 7 other sites, and these sites have flat beam
    neighbourhoods.
* **S31:** a gap remains, 0.03-0.40 dB at K=1.
* **S9:** a gap remains, 0.08-1.59 dB at K=1. This is down from 0.29-6.11 dB without fine-tuning (E2b), but
  the frames differ slightly.

**Reading:**
* A model trained on other sites, then fine-tuned on about 2 passes of the new site, is the recommended
  deployment recipe under the pre-registered rule.
* It closes most of the transfer gap. It reaches the site-trained model at the two flattest sites. At the
  most volatile site (S9) it more than halves the remaining gap at 1-2 s.
* The recipe was fixed in advance and not tuned, so a tuned one may do better. Any tuning would need its
  own design.

## E5: closed-loop deployment replay with the E4 recipe (pre-registered 2026-11-09, run the same day)

Design: `E5_deployment_replay.md`. The E4 `loso` and `ft_2` models (Δ = 0.1 s) are exported to INT8 ONNX and
replayed frame by frame over the E4 test passes of all 8 sites, 555 drives in all.
* The model's input history is the beams it actually **served**.
* Only swept beams are measured.
* Errors can therefore compound.

**Sanity:**
* The saved models reproduce the E4 logits exactly (0.000000).
* The deployment input builder plus PyTorch matches E4 to within about 1e-5 per logit.
  * This holds after the input fix recorded in the design before any result: a missing displacement frame at
    sites below 10 Hz and across recording gaps.
* INT8 picks the same top-1 beam as FP32 in 97.3-98.7% of frames.
* The full sweep scores 0 dB.
* Closed-loop hold K=1 is at least as bad as open-loop hold at every site.

**Family D (primary), `ft_2` with fixed K − hold at the same K:** "better" in 22 of 24 cells, unresolved in 2
(tempe_s6 K=5, S34 K=5), worse in none.
* By the pre-registered rule: **deployable over the baseline (8 of 8 sites).**
* The flagged sites (tempe_s3_s4, az_s7) count as they are, but they have unreliable GPS calibration.

| Site | hold + local n=1 (K=3) | `ft_2` K=3 | hold + local n=2 (K=5) | `ft_2` K=5 |
|---|---|---|---|---|
| tempe_mcallister_s8s9 | 5.44 dB | 0.05 dB | 1.83 dB | 0.01 dB |
| tempe_s3_s4 (flagged) | 3.76 | 0.59 | 2.64 | 0.18 |
| tempe_s31 | 1.59 | 0.27 | 0.60 | 0.10 |
| tempe_s5 | 0.96 | 0.10 | 0.04 | 0.005 |
| tempe_s6 | 0.61 | 0.07 | 0.02 | 0.008 |
| S32+S33 | 0.27 | 0.04 | 0.19 | 0.02 |
| S34 | 0.21 | 0.02 | 0.16 | 0.01 |
| az_s7 (flagged) | 3.26 | 2.18 | 3.09 | 1.71 |

These are the overheads of sweeping 3 and 5 of 64 beams, plus the first frame of each drive. The hold
strategies track the vehicle only as fast as their local sweep reaches. The model jumps ahead to where the beam
is going.

**Family L (secondary), `ft_2` − `loso` at the same K:**
* better in 12 of 24 cells, unresolved in 10, tie in 1;
* **worse in 1** (az_s7, K=1: +0.17 dB).
* Adaptation still pays off in the closed loop. It pays most at S8S9 (K=3: 1.33 → 0.05 dB) and S3/S4 (1.73 →
  0.59 dB).

**Context (no tests):**
* **K=1 does not work in a closed loop for the beam-history strategies.** (Post-review: a memoryless GPS
  geometric pointer does better at K=1 at 5 of 8 sites; see `docs/v2/REVIEW_20261109.md`.)
  * Open-loop `ft_2` K=1 is 0.08-0.49 dB at the 7 sites other than az_s7. In closed loop it becomes
    0.86-4.12 dB, because one wrong beam corrupts the next input and the model rarely recovers.
  * At K=3 the closed-loop loss stays near the open-loop value at most sites. Examples: S8S9 0.041 → 0.047 dB;
    S34 0.017 → 0.023 dB.
  * A deployed predictor therefore needs a shortlist of K ≥ 3, or the adaptive policy.
* **Adaptive policy A** (mass 0.9, k_max 16, untuned), `ft_2`:
  * overhead 5.7-9.6% at loss 0.015-0.47 dB, across all sites except az_s7;
  * az_s7: 1.84 dB, with 58% outage for every non-full strategy.
* **Drift monitor** (flags on realised loss): it is not a clean separator.
  * It fires far more often on the unadapted model at S3/S4, S32+S33 and S34. Overhead: 0.57-0.64 for `loso`
    against 0.10-0.18 for `ft_2`.
  * At tempe_s31 it latches for both models (overhead 0.59), and at S5 it fires only for `ft_2` (overhead 0.22).
  * As shipped, it would cost a lot of extra sweeps.
* **az_s7** (5 Hz, 36% link frames, flagged) is poor for every strategy except the full sweep. The best
  non-full result is `ft_2` K=5 at 1.71 dB with 54% outage. This site is not served well by any predictor
  tested.

**Reading:**
* Under the pre-registered rule, the deployment recipe works end to end: train on other sites, calibrate and
  fine-tune on 2 passes, then sweep the top 3-5 beams of an INT8 model on the CPU.
* It beats hold + local sweep at equal K at every one of 8 unseen sites, measured in a closed loop on held-out
  drives.
* Use K ≥ 3. K = 1 compounds errors.
* The shipped drift monitor needs work before it is useful, since it false-alarms at some sites.

## E6: drift monitor, healthy vs "broken" models (pre-registered 2026-11-09, run the same day)

Design: `E6_drift_monitor.md`. The E5 drives were replayed with adaptive policy A and three monitors:
* none;
* M0, the shipped PSI monitor;
* M1, a windowed mean of the observable loss with fixed 1.0 / 0.5 dB thresholds.

Each monitor ran under three conditions: the site's own `ft_2` (healthy), another site's `ft_2` ("broken"),
and the site's `loso` (unadapted).

**Sanity:** at all 8 sites, healthy + none and healthy + M0 reproduce E5's `ft_2:adaptive_A` and
`ft_2:adaptive_A+monitor` frame by frame, for every seed.

**Pre-registered rule: not met.**
* B, whether M1 rescues a broken model, is "better" at 1 site (tempe_s31) and needs 6.
* H, whether M1 harms a healthy model, is worse nowhere.
* The healthy overhead rises by ≤ 2 pp at 7 sites.
* Per the rule, **the monitor ships disabled by default and its status is "not validated"**. The service now
  starts with no monitor. `scripts/v2_serve.py --monitor loss|psi` turns one on as an explicit, unvalidated
  option.

**The "broken" condition was mis-designed.** The flaw was found in the results; the design is not changed after
the fact.
* The stand-in for a broken model was another site's fine-tuned model. Its E2b base, however, was trained on
  all the other 7 sites, which include **every drive of the site it is replayed on, test drives too.** It is
  therefore an in-distribution model that has seen these drives.
* It is often better than the site's own model:
  * S8S9: 0.019 against 0.120 dB;
  * S3/S4: 0.20 against 0.47 dB;
  * az_s7: 0.58 against 1.84 dB;
  * S32+S33: 0.008 against 0.022 dB.
* E6 therefore cannot tell whether either monitor detects a model that does not fit its site.
* These "broken" numbers are contaminated by training data and must not be read as transfer results.
* A valid test needs a model that has never seen the site, such as the site's own `loso`. That is a new design.

**Context (no tests):**
* **False alarms on healthy drives:**
  * M0 raises the overhead from 0.065 to 0.59 at tempe_s31, and also at S5 (0.22), S34 (0.18) and S32+S33
    (0.10).
  * M1 stays within 2 pp of no monitor everywhere except tempe_s3_s4 (+4.2 pp). M1 is the much quieter of the
    two.
* **Unadapted model** (the one condition that is genuinely weaker): M1 lowers the loss where `loso` is poor,
  at an overhead cost.
  * S8S9: 1.005 → 0.689 dB, overhead 0.080 → 0.220.
  * S3/S4: 0.837 → 0.538 dB, overhead 0.126 → 0.404.
  * az_s7: 1.72 → 1.38 dB.
  * S5: 0.49 → 0.43 dB.
  * Elsewhere it does nothing.

## E6b: does M1 detect a rotated (mis-calibrated) array? (pre-registered 2026-11-09, after E6)

Design: `E6b_monitor_fault.md`. Every test-drive position is rotated by +30° about the base station, which
simulates an array knocked or re-mounted after calibration. The replay uses the site's own `ft_2` with adaptive
policy A, and only the model's GPS input changes.

**Disclosure:** unlike the E4/E5 smoke runs, the E6b smoke run used the real models, on 2 drives per scenario.
That small subset was seen before the full run. Nothing in the design or code changed after it.

**Does the fault hurt?** Yes at 7 of 8 sites. The loss without a monitor rises against E6's healthy run:
* S32+S33: 0.022 → 1.10 dB;
* tempe_s6: 0.039 → 1.64 dB;
* S8S9: 0.12 → 0.75 dB;
* tempe_s31: 0.17 → 0.88 dB;
* S5: 0.17 → 0.72 dB;
* S34: 0.015 → 0.30 dB;
* az_s7: 1.84 → 2.00 dB.

At tempe_s3_s4 (flagged: unreliable calibration) the loss goes down, 0.47 → 0.34 dB.

**Family F, fault + M1 − fault + none:**
* "better" at 6 sites: tempe_s31 −0.33 dB, S5 −0.47, S8S9 −0.27, S32+S33 −0.25, S34 −0.15, S3/S4 −0.11;
* tie at tempe_s6;
* unresolved at az_s7;
* worse at none.

By the pre-registered rule (≥ 6 of 8), **M1 is validated as a drift fallback**. This is exactly at the
threshold.

**Context:**
* **The rescue is partial.** M1 spends 14-21% of frames under a full-sweep fallback at the six sites, and the
  overhead rises to 0.21-0.30. The loss stays well above healthy, for example S32+S33 0.85 dB against 0.02 dB.
* **The old PSI monitor (M0)** rescues more at S32+S33 (0.14 dB), but at 0.82 overhead. It does nothing at S5,
  tempe_s6 and az_s7.
* A real fix for a rotated array is to recalibrate (one labelled pass). The monitor only buys time until that
  happens.

**Consequence:**
* The documentation now recommends `--monitor loss` (M1) where a drift fallback is wanted.
* The default stays off: E6 found its healthy overhead +4.2 pp at tempe_s3_s4, above the 2 pp limit.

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

1. **Known sites:** open loop (true past best beam as input), learned predictors cut the beam-sweep overhead by
   94% at ≤ 0.015 dB loss for 0.1 s. That is an upper bound; E5 measures the closed loop. They beat hold
   clearly from 0.5 s on. They beat an untuned, fixed-hyperparameter GBM clearly only where beams are volatile
   (S9) (post-review).
2. **Unseen sites:** transfer from 3 sites is poor (E2): the models beat hold only at long horizons and not
   at every site. With 7 training sites (E2b), there is no "worse" cell at any of 8 held-out sites, and 85 of
   96 cells transfer. A site-trained model is still better wherever a reference exists. The K=1 gap is up to
   1.3 dB at three sites and up to 6.1 dB at the volatile S9. Per-site adaptation (TR 38.843 Case 2A) is the
   next experiment.
3. **Adaptation (E4):** fine-tuning the cross-site model on the first 2 passes of each new scenario (8-91 s
   of labelled driving) meets the pre-registered rule: 7 of 8 sites benefit and none is hurt. Gains grow with
   the horizon, up to 3.4 dB at S8S9. With 4 passes, it is level with or better than the site-trained model
   at S32+S33 and S34 (context only). One pass can hurt (tempe_s5).
4. **Deployment (E5):** in a closed loop, with served-beam history and INT8 models on the CPU, the fine-tuned
   model beats hold + local sweep at equal K at all 8 unseen sites (22 of 24 cells better, none worse). Use a
   shortlist of K ≥ 3: with K = 1, errors compound for the beam-history strategies. The hold baseline never
   re-sweeps; against re-sweeping trackers the margin is much smaller (post-review).
5. **Drift monitor (E6, E6b):** the E6 test was invalid: its stand-in for a broken model had been trained on
   the site's own drives. A re-test against a simulated 30° array rotation (E6b) validated the new loss-window
   monitor (M1) at 6 of 8 sites, exactly the threshold. At one of them the fault had lowered the loss, so it
   rescued 5 (post-review). It cuts the extra loss partly, at the cost of 13-19 pp more overhead, with no
   overhead-matched control. It is an experimental opt-in (`--monitor loss`), off by default.
6. **Model changes:** none passes the bar. The one with real effects (A2) helps where beam neighbourhoods
   are flat and hurts where they are steep. That points to a site-dependent objective, which would need
   its own pre-registered experiment.
