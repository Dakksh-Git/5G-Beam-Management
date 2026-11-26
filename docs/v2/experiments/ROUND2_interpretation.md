# Round 2 interpretation (v2.1 roadmap experiments)

Interpretation of the pre-registered v2.1 experiments (`docs/v2/ROADMAP_V2_1.md`). Tables:
`E7_results_DRAFT.md`, generated from `outputs/v2/e7/e7_results.json`.

## E7: learned predictor vs strong non-learned baselines (pre-registered 2026-11-09)

Design: `E7_baseline_suite.md`.
* The E5 test drives (555 drives, 8 unseen sites) replayed closed loop.
* `ft_2` (E5 INT8 models, 3 seeds) against these non-learned arms:
  * a GPS pointer;
  * a self-calibrating tracker (gain chosen on the 2 adaptation passes per scenario);
  * hold with a periodic or a triggered re-sweep;
  * the hierarchical 8+8 search at its true 16-beam cost;
  * random and popularity floors.
* Two conditions:
  * C0, exact powers;
  * C1, 1 dB measurement error plus NR L1-RSRP report quantisation. The served beam is the best *observed*; the
    loss is scored on the true powers.
* Smallest effect of interest: δ = 0.1 dB.

**Disclosure:** the review had seen some arms at C0 before this design (`E7_baseline_suite.md` §2). Everything under
C1, the contrasts and the verdicts were unseen.

**Sanity:** all checks pass.
* Under C0 the E5 arms reproduce E5 frame for frame at all 8 sites.
* All 555 drives share one C1 error matrix across strategies.
* The full sweep loses 0 dB at C0.
* The tracker gains chosen on the adaptation passes were 0.1-1.0 (S34 0.1; S3, S8 1.0; most 0.3-0.6).

### Reading rules

* **RR1: is the learned predictor justified over non-learned tracking? No (pre-registered rule not met).**
  * Under C1 at K=3, `ft_2` against the tracker is practically better (CI below −0.1 dB) at 4 sites:

    | Site | Loss difference |
    |---|---|
    | tempe_s3_s4 | −0.47 dB |
    | S8S9 | −0.62 dB |
    | S32+S33 | −0.45 dB |
    | S34 | −0.65 dB |

  * It is unresolved at tempe_s31, S5 and S6 (wide CIs; S6 has 8 test passes).
  * It is worse at az_s7 (+0.61 dB; the adjusted CI reaches down to +0.09 dB, so the rule labels it "worse (< δ)").
  * The rule needs "not worse" at ≥ 6 sites and "practically better" at ≥ 3. The second part holds (4), the first
    does not (4 of 8).
  * As pre-registered, the documentation drops "the model beats non-learned baselines", recommends a per-site
    choice, and the E8 hybrid becomes the recommended path.
* **RR2: does `ft_2` at K=3 match a re-sweeping tracker? Yes.**
  * Under C1, `ft_2:K3` (5-11% overhead) is not worse than hold ±1 with a full sweep every 10 frames (14-17%
    overhead) at 7 of 8 sites.
  * It is practically better at 6: by 0.53-2.95 dB.
  * It is unresolved at S6, where the CI spans ±1-2 dB with 8 passes.
  * The E5 claim therefore survives against a re-sweeping baseline, at about 40% of that baseline's overhead.
* **RR3 (sign flips between C0 and C1):** one.
  * At tempe_s31, `ft_2:K5` against `hier_8x8` goes from "worse (< δ)" at C0 (+0.10 dB) to "better (practical)"
    at C1 (−0.32 dB).
  * The emulated wide beams lose their advantage once each wide report is noisy and quantised.

### What the numbers show (context, not tests)

* **The tracker is a strong baseline where the geometry is clean.** At C0 it is better than `ft_2` at K=3 at:
  * tempe_s31: 0.095 vs 0.265 dB;
  * S5: 0.055 vs 0.098;
  * S6: 0.014 vs 0.067;
  * az_s7: 1.39 vs 2.18.

  It is far worse where beams move fast or the calibration is poor:
  * S8S9: 1.05 vs 0.046;
  * tempe_s3_s4: 0.66 vs 0.59.

  The two make complementary errors, which is the case for the E8 hybrid.
* **Realistic measurement hurts the non-learned arms more than the model.** From C0 to C1 at K=3:

  | Site | `ft_2` | Tracker | Hold ±1 + refresh 10 |
  |---|---|---|---|
  | S34 | 0.02 → 0.23 dB | 0.17 → 0.88 dB | 0.04 → 0.79 dB |
  | S8S9 | 0.05 → 0.65 dB | 1.05 → 1.26 dB | 2.27 → 3.60 dB |

  The tracker's offset update and the hold's re-centring follow the noisy, quantised reports. The model ranks
  beams from the served-beam history and GPS, and depends on the measured powers only through which swept beam
  is served.
* **With noisy reports, a good shortlist beats measuring everything.**
  * Under C1 the full sweep itself loses 0.50-0.67 dB: choosing the strongest of 64 noisy reports often picks a
    near-equal wrong beam (the "winner's curse").
  * `ft_2:K5` (8-14% overhead) loses less than the full sweep at 5 of 8 sites: tempe_s31, S5, S8S9, S32+S33 and
    S34 (e.g. S34 0.18 vs 0.60 dB).
  * This is a descriptive finding, not a test. It matters for the "94% fewer beams" framing: under realistic
    measurement, fewer, well-chosen beams can be *better*, not only cheaper.
* **The hierarchical search is excellent only with exact powers.**
  * C0: 0.003-0.012 dB at 25-30% overhead.
  * C1: 0.75-1.27 dB.
  * Its emulated wide beams are optimistic in both conditions.
* **az_s7 remains unsolved by learning.** Best non-full arms:
  * C1: the hierarchical search (1.27 dB at 30%), then the memoryless GPS pointer (1.58 dB at 11%); every learned
    arm loses at least 2.56 dB;
  * C0: the hierarchical search (0.003 dB), then the tracker (0.93 dB at K=5).
* **Floors:** random-3 and popularity-3 lose 1.3-4.6 dB, so every serious arm is far from trivial.

### Consequences

1. README, MODEL_CARD and ROUND1 change accordingly:
   * the model is **not** claimed to beat non-learned tracking in general;
   * it beats a re-sweeping hold at about 40% of its overhead (RR2);
   * it is practically better than the tracker at 4 sites (fast beams or poor calibration);
   * the tracker is as good or better at the clean-geometry sites.
2. The recommended deployment is per site until E8 tests the hybrid. Use `ft_2` where beams move fast or the GPS
   calibration is poor (S8S9, S3/S4, S32+S33, S34). Elsewhere the tracker is not shown to be worse and
   was better at C0 (tempe_s31, S5, S6), and at az_s7 the tracker or the GPS pointer beats the model in both
   conditions.
3. E8 (physics-anchored hybrid) is next, as pre-registered.
4. The winner's-curse observation should be stated in every overhead claim: under realistic measurement a
   shortlist is not only cheaper but can be more accurate than a noisy full sweep.

## E8: physics-anchored hybrid (pre-registered 2026-11-09)

Design: `E8_hybrid.md`.
* Same drives, conditions, tracker gains and statistics as E7.
* Primary arm `hyb`: fusion of the `ft_2` softmax with a Gaussian prior around the tracker centre, σ = 2 beams,
  fixed a priori.
* Secondary, context only: `hybu` (union: the tracker's nearest beam plus the model's top beams).
* Label-free: `hybl` (fusion with `loso`).

**Sanity:** the reference arms (`ft_2`, `trk`, `loso`) reproduce E7 per drive at 8/8 sites in both conditions.

### Reading rules (C1, K=3): all three fail

* **RR1 (dominance): no.**
  * `hyb:K3` is not worse than both components at 0 sites.
  * It is practically better than one of them at 2 (tempe_s3_s4 against the tracker, −0.34 dB; az_s7 against
    `ft_2`, −0.71 dB).
* **RR2 (no-regret against `ft_2`): no.** It is not worse than `ft_2` only at az_s7. It is practically worse at S8S9
  (+0.55 dB at C1, +0.94 dB at C0) and at tempe_s3_s4 at K=5.
* **RR3 (label-free): no.** `hybl:K3` is practically better than `loso:K3` at 2 sites (az_s7, S8S9); 4 were needed.
* Consequence, as pre-registered: the E7 per-site recommendation stands. The fusion hybrid is not recommended.

**Why the fusion fails (context).** With σ = 2 beams the prior dominates the model's softmax wherever the model is
not very confident, so `hyb` behaves like the tracker. Its losses track the tracker's (S8S9 C0: `hyb` 0.99,
tracker 1.05, `ft_2` 0.046 dB), not the better of the two. The fixed σ was a poor choice; that is the result.

### How much of the predictor's gain is geometry (descriptive, K=3)

The share of `ft_2`'s gain over random-3 that the label-free tracker already achieves,
(loss_random3 − loss_trk) / (loss_random3 − loss_ft_2):
* **C0:** 0.77-1.05 at the 7 sites other than az_s7. At tempe_s31, S5 and S6 it is about 1: the tracker achieves
  all of it.
* **C1:** 0.64-1.01.
* **az_s7:** `ft_2` is barely better than random, so the share is undefined in practice (3.5 at C0, negative at C1).

In other words, on this data most of what the learned predictor achieves at K=3 is reachable from GPS geometry and a
2-parameter self-calibration. The model's distinct value is at the fast-beam and poorly calibrated sites (S8S9,
S3/S4) and under realistic measurement.

### Exploratory: the union hybrid (not a tested arm; not citable as a result)

`hybu:K3` (tracker's nearest beam + the model's top 2) was registered as context only. Its C1 point estimates are
below **both** `ft_2:K3` and `trk:K3` at 7 of 8 sites, and within 0.005 dB of `ft_2` at S34:

| Site | `hybu` | `ft_2` | tracker |
|---|---|---|---|
| tempe_s31 | 0.50 | 0.76 | 0.75 |
| tempe_s3_s4 | 1.35 | 1.53 | 2.00 |
| S5 | 0.49 | 0.67 | 0.90 |
| S6 | 1.24 | 1.35 | 1.64 |
| az_s7 | 1.95 | 2.96 | 2.35 |
| S8S9 | 0.59 | 0.65 | 1.26 |
| S32+S33 | 0.32 | 0.36 | 0.81 |
| S34 | 0.239 | 0.234 | 0.88 |

Because these drives have now been seen, no confirmatory claim can be made on them. A confirmatory test needs data
none of E5-E8 used (see E8b).

## E8b: union hybrid confirmed on unused passes (pre-registered 2026-11-09)

Design: `E8b_union_confirm.md`.
* Data: passes 3-4 of every scenario. No closed-loop experiment had used them.
* Size: 26 drives, 8 sites, 1818 scored frames.
* Arms: the E8 definitions, nothing re-tuned. The tracker gains are E7's, selected on passes 1-2.
* Analysis: pooled over sites, the pass as the unit.
* Code: commit 6b34e9d.

**Reading rule (C1): met. The union hybrid is confirmed as a single default policy.**

| Contrast (C1, pooled) | Mean | Adjusted CI | Verdict |
|---|---|---|---|
| `hybu:K3 − ft_2:K3` | −0.12 dB | [−0.28, +0.05] | not worse (upper bound below δ = 0.1 dB) |
| `hybu:K3 − trk:K3` | −0.49 dB | [−0.96, −0.22] | better (Holm p = 0.0004) |

Pooled C1 loss: union 0.44 dB, `ft_2` 0.57 dB, tracker 0.94 dB. Under C0 the union is also better than the tracker
(−0.20 dB) and unresolved against `ft_2` (−0.025 dB).

**Caveats:**
* **Small, pooled sample.** 2-6 passes per site, so no per-site claim is possible.
* **Frame-weighted pooling.** The sites with more frames carry more weight.
* **Per-site point estimates (C1) are mixed.**
  * The union is lowest at 6 of 8 sites.
  * The tracker alone is lower at S6 (0.16 vs 0.24 dB).
  * `ft_2` alone is lower at S8S9 (0.32 vs 0.53 dB), the fast-beam site where E7 also favoured the model.

**Reading together with E7/E8:**
* On the E5-E8 test drives (exploratory for the union) and on fresh passes (confirmatory, pooled), a sweep of
  "where the geometry says, plus where the model says" beats the tracker and is not worse than the model.
* It needs no per-site choice and no tuned parameter.
* It is the recommended default. Use `ft_2` alone where beams change fastest (S8S9-like sites) if a per-site choice
  is possible.

## E10: exposure bias (pre-registered 2026-11-09)

**Setup**
* Pre-registration: `E10_exposure_bias.md`. Code: commit 180c781. Results: `outputs/v2/e10/e10_results.json`,
  `E10_results_DRAFT.md`.
* Same drives, harness and conditions as E7: 555 test drives, lag 1, C0 exact and C1 realistic.
* Arms: the E5 `ft_2` (control); `gps_2`, a GPS-only model with no beam history, LOSO base plus the `ft_2`
  fine-tune; `noise_2`, trained on histories with closed-loop-like errors; `dagger_2`, 3 rounds of the model's own
  closed-loop histories. 3 seeds each, labels from the same two adaptation passes.

**Checks**
* Re-running the `ft_2` recipe from the saved E5 base reproduces the E4 logits exactly (maximum difference 0.0) at
  all 8 sites.
* The replayed `ft_2` and `hybu` arms equal E5/E7/E8 per drive.

**RR1 (mechanism): exposure bias supported, 8 of 8 sites.**
* With genie histories (open loop), `ft_2` beats the GPS-only model at K=1 at every site. Examples: S31 0.18 vs
  1.28 dB; S32+S33 0.08 vs 0.16 dB.
* Deployed closed loop, `ft_2:K1` is never better than `gps_2:K1`:
  * the GPS-only model is better at 7 sites (C0);
  * it is unresolved at S3/S4.
* So the K=1 collapse comes from the beam-history input: the model trusts a served beam as if it were the true best.
* At K=1 the model serves a beam other than the true best on 21-89% of adaptation-pass frames (median 69%; first
  DAgger rollout). That is how far deployment drifts from training.

**RR2 (mitigation, C1): neither fix meets the rule.**

| Fix | Practically better at K=1 (needs ≥ 5) | Not worse at K=3 (needs ≥ 7) | Mitigates |
|---|---|---|---|
| `dagger_2` | 5 sites: S31, S5, S8S9, S32+S33, S34 | 4 sites | no |
| `noise_2` | 3 sites | 6 sites | no |

DAgger fails on the K=3 condition: it is practically worse at S8S9 (+0.64 dB), and S3/S4, S5 and az_s7 are
unresolved with an adjusted upper bound above δ. Training on its own mistakes makes the model rely less on the history, and at S8S9, where the beam moves
fastest, that history is exactly what K=3 needs.

**C1 losses (dB, seeds averaged; context for the rules above):**

| Site | ft_2 K1 | gps_2 K1 | noise_2 K1 | dagger_2 K1 | ft_2 K3 | gps_2 K3 | noise_2 K3 | dagger_2 K3 |
|---|---|---|---|---|---|---|---|---|
| tempe_s31 | 2.79 | 1.26 | 1.85 | 1.53 | 0.76 | 0.70 | 0.48 | 0.57 |
| tempe_s3_s4 | 2.76 | 2.52 | 2.78 | 2.69 | 1.53 | 1.91 | 1.48 | 1.59 |
| tempe_s5 | 2.65 | 1.01 | 2.13 | 1.79 | 0.67 | 0.75 | 0.46 | 0.67 |
| tempe_s6 | 3.76 | 1.08 | 1.68 | 1.59 | 1.35 | 0.83 | 0.87 | 0.84 |
| az_s7 | 3.20 | 2.87 | 3.21 | 3.18 | 2.96 | 2.58 | 2.98 | 3.00 |
| S8S9 | 4.00 | 3.17 | 3.87 | 3.42 | 0.65 | 1.95 | 1.31 | 1.29 |
| S32+S33 | 1.67 | 0.16 | 0.63 | 0.26 | 0.36 | 0.14 | 0.26 | 0.17 |
| S34 | 1.02 | 0.24 | 0.77 | 0.67 | 0.23 | 0.17 | 0.20 | 0.20 |

**Observations outside the reading rules (exploratory, not citable as results):**
* **The best K=1 policy is the GPS-only model.** At K=1 the memoryless model has the lowest C1 point estimate of
  all four arms at every site. A one-beam deployment should not feed served beams back into a model.
* **The GPS-only model is also competitive at K=3 under C1.** It has the lowest K=3 loss at S6, az_s7, S32+S33 and
  S34. There was no pre-registered `gps_2:K3` contrast, so this is a hypothesis for a later test, not a finding.
* **DAgger inside the union hybrid (`hybud:K3`).** Lower than E8's `hybu:K3` at 5 sites (C1), higher at 3. No
  rule was set because no fix mitigated, and the recommended policy is unchanged.
* **Recovery time is not informative.** The median is 1-3 frames for every arm.

**Consequence.** The roadmap's claim 4 ("first diagnosis and mitigation of exposure bias") holds only in half:
* the diagnosis is supported: a matched memoryless control isolates the history input;
* the tested mitigations do not pass. Within the same label budget, DAgger trades K=1 gains for K=3 regressions at
  fast-beam sites.

The deployed K=3 union hybrid already limits the damage, because the tracker's beam does not depend on the model's
history.

## E9: 3GPP-timed system replay (pre-registered 2026-11-09)

**Setup**
* Pre-registration: `E9_system_replay.md`, with two amendments (§10, §11). Code: commits e97dda4, af022f5 and the
  amendment-2 commit. Results: `outputs/v2/e9/e9_results.json`, `E9_results_DRAFT.md`.
* Same 555 test drives as E7, lag 1.
* Two 3GPP mappings:
  * **NW-UL**, the faithful one (DeepSense measures the uplink): condition C1u, 1 dB measurement error, no report
    quantisation;
  * **UE-DL**, emulated: condition C1, 1 dB error plus NR L1-RSRP.
* GPS grid: delay 0-10 frames × white error 0-5 m per axis, plus two constant-bias cells, pooled over sites.

**Regression.** Grid cell (0, 0) under C1 equals E7/E8 per drive at all 8 sites.

### Reading rules

**RR1, network-side placement: supported with a loss.**
* At the Rel-17 commercial operating point (1 frame = 100 ms delay; 0.5 m white error per axis ≈ 1 m at 90%),
  `hybu:K3` loses +0.41 dB against exact GPS (C1u; not tolerated). It still beats the GPS-free hold ± 1 + refresh 10
  by 0.75 dB (adjusted CI upper bound −0.59 dB; corrected reference −0.71, upper bound −0.55) at lower overhead.
* The verdict is the same under the corrected delay reference (amendment 2).
* The error, not the delay, causes the loss (next point).

**RR2, GPS budget.**

*Error (d = 0, unaffected by the amendments).* Under white error, no GPS-using arm with memory tolerates even 0.5 m:

| Arm | Penalty at 0.5 m white error (C1u) | Tolerates 0.5 m? |
|---|---|---|
| `hybu:K3` | +0.45 dB | no |
| `ft_2:K3` | +1.01 dB | no |
| `trk:K3` | +0.79 dB | no |
| memoryless pointer `geo:K3` | 0.00 dB | yes |

The pointer only degrades from 1 m (+0.07 dB) upward. The models and the tracker use velocity from successive fixes,
and white error of σ at 10 Hz is velocity noise of about 14σ m/s.

A **constant** (correlated) error of 1 m costs:

| Arm | C1u | C1 |
|---|---|---|
| `hybu:K3` | +0.09 dB | +0.10 dB |
| `ft_2:K3` | +0.12 dB | +0.13 dB |
| `trk:K3` | +0.01 dB | +0.03 dB (tolerated under C1) |

Real positioning error is mostly correlated over seconds, so the white grid is a worst case.

*Delay.* The pre-registered contrasts (amendment 1) were confounded in favour of delay (see amendment 2). The
**corrected, post-hoc** budgets:

| Arm | d* (C1u / C1) | Loss at d = 10 frames, 1 s (C1u) |
|---|---|---|
| `hybu:K3` | 1 / 1 frame | +0.55 dB |
| `ft_2:K3` | 0 / 0 | +1.20 dB |
| `trk:K3` | 0 / 1 | +0.18 dB |
| `geo:K3` | 0 / 0 | +1.72 dB |

Under the pre-registered (confounded) contrasts `hybu` had d* = 2 and the tracker d* = 10. Those numbers are not
used.

**RR3, robustness (C1u, `trk:K3` vs `ft_2:K3`): "tracker more robust" by the rule, in both versions.**
* In the corrected version this rests on one tolerated cell (d = 2) against none, so it is a weak ordering.
* The descriptive picture is clearer: at long delays the tracker loses far less than the model (+0.18 vs +1.20 dB at
  1 s), because its online offset absorbs a stale position.
* Under white error the tracker and the model are both fragile.

### Cost in 3GPP units (descriptive; formulas fixed in §8)

**Airtime.**
* At FR2 120 kHz, a full 64-beam sweep every 100 ms costs 0.57% of the OFDM symbols per UE.
* A K=3 set with its fallbacks (3.97 beams per occasion) costs 0.035%.
* The saving is about 0.5% of airtime per UE, as finding F7 estimated.

**Crossover with a shared DL sweep.** A UE-specific predicted set (3.97 symbols) is cheaper than one shared CSI-RS
sweep up to N\* = 16 UEs, and than a shared SSB sweep (4 symbols per beam) up to 64.

**UCI (UE-DL).** A UE-side model needs 27 bits and about 2 report rounds per occasion, against 43 bits and 1 round for
a 4-beam full-sweep report. Prediction does not save uplink control bits.

**Latency.** The model's inference (0.61 ms p95) dominates a K=3 occasion. A full 64-beam sweep spans about 0.75 ms.
Both are below 1 ms against a 100 ms update, so latency does not discriminate, as expected.

**Net relative spectral efficiency** (offset +10 dB, pooled; the full sweep is shared, other arms UE-specific):

| Mapping | Period | Highest net SE |
|---|---|---|
| NW-UL | 100 ms | full sweep at 1-4 UEs; `hybu:K3` from 16 UEs (0.923 vs 0.879) |
| NW-UL | 20 ms | `hybu:K3` from 4 UEs |
| UE-DL | 100 ms | the shared full sweep at every N |
| UE-DL | 20 ms | `hybu:K3` only at 1-4 UEs |

Under realistic measurement the full sweep's own loss is 0.33 dB (C1u) and 0.55 dB (C1), the winner's curse.

**Consequence.** Beam prediction pays, in 3GPP terms, where each UE needs its own sweep: the faithful uplink mapping
with tens of UEs per cell, or short periodicities. In the downlink a shared broadcast sweep is hard to beat. The
network side can host the model at 100 ms position latency. It cannot take position fixes with independent metre-level
noise: positions must be filtered before use, or the error must be correlated (bias-like), which costs about 0.1 dB at
1 m.

**Exploratory, not citable.** A few forced full sweeps at the start of a drive lower the tracker's loss by
0.31-0.73 dB (C1u, amendment-2 references). The tracker's offset initialisation is its weakest part, which is a
candidate improvement to test under a new pre-registration.

## E11: conformal beam shortlist (pre-registered 2026-11-09)

**Setup**
* Pre-registration: `E11_conformal_shortlist.md`, with amendment 1 made after the smoke run: calibrate in the K=1
  closed loop. Code: 8d3b995. Results: `outputs/v2/e11/e11_results.json`, `E11_results_DRAFT.md`.
* Same 555 test drives as E7, C1.
* Calibration on passes 3-4 per site (148-373 scores).
* Coverage event: the swept set holds a beam within 1 dB of the true best.

**Regression.** Hold ± 1 + refresh 10 equals E7 per drive.

**RR1, validity: met.** ACI with an audit sweep every 20 frames reaches ≥ 1 − α − 0.02 at all 8 sites, for
α = 0.10 and for α = 0.05. Realised coverage is 0.95-1.00 for α = 0.10.

**RR2, efficiency: not met (3 of 8 sites; needs 5).** ACI "wins" only at S31, S3/S4 and az_s7, and only because no
fixed K ≤ 8 reaches its coverage there.

| Site | ACI α=0.10, R=20: coverage / overhead | Cheapest fixed K with that coverage | Fixed K=3 (coverage / overhead) |
|---|---|---|---|
| tempe_s31 | 0.990 / 0.285 | none ≤ 8 (K8: 0.988 / 0.133) | 0.871 / 0.056 |
| tempe_s3_s4 | 0.968 / 0.259 | none ≤ 8 (K8: 0.921 / 0.158) | 0.666 / 0.083 |
| tempe_s5 | 0.962 / 0.408 | K6 | 0.935 / 0.059 |
| tempe_s6 | 0.948 / 0.153 | K8 / 0.137 | 0.648 / 0.060 |
| az_s7 | 0.986 / 0.684 | none ≤ 8 (K8: 0.474 / 0.183) | 0.239 / 0.110 |
| S8S9 | 0.979 / 0.139 | K5 / 0.098 | 0.903 / 0.068 |
| S32+S33 | 0.989 / 0.162 | K8 / 0.129 | 0.965 / 0.052 |
| S34 | 0.997 / 0.230 | K7 / 0.134 | 0.957 / 0.057 |

**What the numbers show (context).**
* **Split conformal alone drifts** in both directions:
  * under-covers at S5 (0.76 for a 0.90 target);
  * very conservative at S31 (overhead 0.62).

  Calibration on two passes does not transfer within a site. ACI repairs coverage everywhere.
* **ACI is conservative.** Its audits judge coverage from the noisy, quantised sweep. Under 1 dB error the "within
  1 dB of the observed best" set often misses the beam the model favoured, so ACI over-corrects towards larger sets.
  The audits themselves cost 5% of beams at R = 20.
* **Fixed K gives no guarantee.** K=3 coverage ranges from 0.24 (az_s7) to 0.97 (S32+S33). The conformal shortlist
  adapts to that automatically: at az_s7, where the model is weak, it escalates almost to a full sweep (0.68).

**Consequence.** A stated coverage guarantee is achievable on real drives with audit-only feedback, but it costs
1.1-3.9 times the beams of a fixed K that happens to reach the same coverage. Its practical role is a **safety layer**:
it detects sites where the predictor is weak and pays for coverage there. It is not a cheaper default. The union
hybrid at K=3 (coverage 0.52-0.97) remains the recommended operating point where the per-site loss is acceptable.

## E12: spatially grouped hold-out and session split (pre-registered 2026-11-10)

**Setup**
* Pre-registration: `E12_spatial_session.md` (a18d835). Code: 5bd564e. Results: `outputs/v2/e12/e12_results.json`,
  `E12_results_DRAFT.md`. Δ = 0.1 s, the E7 test drives, C0 and C1, 3 seeds averaged per frame.
* **Spatial groups.** Base stations within 200 m are held out together (single linkage; 200 m is twice the largest
  UE range):
  * Tempe-central: `tempe_s31`, `tempe_s5`, `tempe_mcallister_s8s9`;
  * Tempe-west: `S32+S33`, `S34`.

  The roadmap's groups would have left S8/S9 (110-153 m away) in training; the rule replaced them before any
  result existed. Without its group, a central site's base trains on 14,788 windows, a west site's on 26,674.
* **Session split.** The E5 `loso` base is fine-tuned on the A_2 passes of the site's first scenario only (S1, S3, S8,
  S32). It is scored on the drives of the other scenarios (S2/S31, S4, S9, S33), recorded in other sessions at other
  times of day.

**Checks.**
* The reference arms reproduce E7/E8 per drive, under both conditions.
* The `ft_2` recipe reproduces the E4 logits exactly (difference 0.0) at all 4 session sites.
* The selected budgets equal E2b's except at S34 (10 against 20 epochs).

**RR1, spatial robustness: not met (both arms not worse at 1 of 5; needs 4).** The rule failed on precision, not on
harm. Under C1 almost every grouped-vs-original contrast is *unresolved*: per site there are 25-210 drives, and the
adjusted intervals are ±0.1-0.3 dB.

| Site (C1) | `hybug − hybu` | `ft2g − ft_2` | `losog − loso` |
|---|---|---|---|
| tempe_s31 | −0.04, equivalent | −0.11, unresolved | −0.16, unresolved |
| tempe_s5 | +0.16, unresolved | −0.03, unresolved | **+0.63, worse (practical)** |
| S8S9 | −0.02, unresolved | +0.11, worse (< δ) | **−1.21, better (practical)** |
| S32+S33 | +0.03, unresolved | −0.05, unresolved | −0.05, unresolved |
| S34 | +0.04, unresolved | +0.07, unresolved | +0.09, unresolved |

Under exact measurement (C0) the grouped union hybrid is within ±0.02 dB of the original at every site (equivalent at 3).

**RR2, the default without neighbours: met.** Pooled over the 5 grouped sites (389 drives, C1):
* the grouped union hybrid (0.47 dB) is better than the grouped model alone (0.58 dB): −0.11 dB, Holm p = 0.0004,
  better (< δ);
* it is better than the tracker (0.98 dB): −0.51 dB, better (practical).

This is the E8b result reproduced with models that never saw a neighbouring site.

**RR3, session transfer: not met (2 of 4; needs 3).** One-session adaptation beats no adaptation (`ft2s` vs `loso`)
strongly where the base is weak:
* S3/S4: −1.11 dB;
* S8S9: −2.06 dB.

It is unresolved at S31 (−0.07) and S32+S33 (−0.03), where the base is already close. Against in-session adaptation
(`ft2s` vs `ft_2`) it costs +0.26 dB at S8S9 (practical) and is unresolved elsewhere.

**RR4, one session suffices for the deployed policy: met (3 of 4).** `hybus − hybu` on the other sessions' drives:
* S31: −0.04, unresolved but CI below δ;
* S3/S4: −0.19, better (< δ);
* S8S9: −0.04, unresolved but CI below δ;
* S32+S33: +0.04, CI upper +0.11, just above δ.

**What the numbers show (context).**
* **The LOSO base is sensitive to what it trains on, in both directions.** Without its neighbours the base got worse
  at S5 (+0.63 dB) but better at S8S9 (−1.21 dB). So "spatial leakage" did not inflate E2b uniformly: the base's
  quality depends on the mix of training sites, and that mix shifts when a group leaves.
* **Fine-tuning and the tracker absorb the shift.** After the 2-pass fine-tune the model differs by at most
  ±0.11 dB. The union hybrid differs by at most +0.16 dB (S5, unresolved) and is the most stable arm in both splits.
  The tracker anchors it to geometry, which does not depend on the training sites.
* **Adaptation done once carries across sessions for the hybrid, less so for the model alone.** At S8S9 the model
  adapted on S8 is 0.26 dB worse on S9 than one adapted on S9 itself. The hybrid adapted on S8 is no worse than the
  in-session hybrid.

**Consequence.** No E2b-era claim is overturned. The union hybrid's advantage holds without neighbouring sites
(RR2) and with adaptation from a single session (RR4). What fails is the stronger claim that each grouped arm is
provably equivalent at each site (RR1): the per-site data cannot resolve differences of 0.1 dB under realistic
measurement. Per-site LOSO base numbers (E2b) should be read as depending on the training mix, by up to ±1 dB at
the base stage. The deployed recipe (fine-tune + hybrid) is not that sensitive.

## E13: BM-Case2 with a fixed Set B (pre-registered 2026-11-10)

**Setup**
* Pre-registration: `E13_fixed_setb_case2.md` (118930c). Code: bd80518. Results: `outputs/v2/e13/e13_results.json`,
  `E13_results_DRAFT.md`.
* Every frame sweeps a fixed Set B (B8 = every 8th beam, B16 = every 4th) plus K more beams. The model (`sb8`,
  `sb16`) sees GPS and the **observed** Set-B powers of the last 8 frames, never its served beams.
* Same LOSO + 2-pass fine-tune recipe as `ft_2`. Selected budget: 40 epochs at every site for both sizes.

**Checks.**
* **No exposure bias by construction, verified.** In the closed loop the run-time Set-B features equal the training
  features exactly (max difference 0.000000) at all 16 model × site checks. The closed-loop K=1 loss equals the
  open-loop one at every site; for example S8S9: 0.258 open, 0.256 closed. The beam-history `ft_2:K1` goes from
  0.26 to 4.20 dB there.
* INT8 top-1 agreement is 0.87-0.99.
* The reference arms reproduce E7/E8 per drive.

**RR1, model value over the same Set B: met (7 of 8; needs 5).** Under C1, `sb8:K3` (B8 + 3 learned beams) is
better than `sb8:hold3` (B8 + the 3 beams nearest the last served beam):
* practically better at 6 sites, by 0.18-0.69 dB;
* better (< δ) at S7;
* unresolved at S6, which has 8 drives.

The model also beats the no-model arm at K=1 and with B16 (practical at 6-7 sites).

**RR2, parity with the union hybrid at equal beams: not met (4 of 8; needs 6).** `sb8:K3 − hybu:K11`:
* equivalent at S31, S5 and S34;
* better (< δ) at S32+S33;
* worse (< δ) at S3/S4 (+0.11) and S8S9 (+0.08);
* unresolved at S6 and S7.

**The loss-overhead frontier (C1, mean loss in dB; beams per frame in brackets).**

| Site | B8 only (8.4) | B8 + hold 3 (11.4) | `sb8:K1` (9.6) | `sb8:K3` (11.5) | `sb16:K3` (19.5) | `hybu:K3` (3.6) | `hybu:K11` (11.5) | `ft_2:K11` (11.5) | hier 8+8 (16.4) |
|---|---|---|---|---|---|---|---|---|---|
| S1/S2/S31 | 1.33 | 0.67 | 0.30 | 0.25 | 0.24 | 0.50 | 0.27 | 0.25 | 0.77 |
| S3/S4 | 1.34 | 1.04 | 0.68 | 0.55 | 0.40 | 1.35 | 0.44 | 0.45 | 1.07 |
| S5 | 1.41 | 0.71 | 0.35 | 0.29 | 0.27 | 0.49 | 0.31 | 0.26 | 0.75 |
| S6 | 1.64 | 0.69 | 0.49 | 0.37 | 0.30 | 1.23 | 0.34 | 0.31 | 1.05 |
| S7 | 1.35 | 1.26 | 1.12 | 1.06 | 0.90 | 1.95 | 1.17 | 1.78 | 1.27 |
| S8/S9 | 1.47 | 1.05 | 0.47 | 0.36 | 0.30 | 0.59 | 0.28 | 0.24 | 0.77 |
| S32/S33 | 0.92 | 0.41 | 0.21 | 0.14 | 0.17 | 0.32 | 0.20 | 0.18 | 0.90 |
| S34 | 0.92 | 0.33 | 0.22 | 0.15 | 0.16 | 0.24 | 0.16 | 0.15 | 0.93 |

**What the numbers show (context, not tests).**
* **At about 11 beams per frame the three learned approaches converge.** Set-B prediction, the union hybrid and the
  beam-history model are within 0.12 dB of each other at 7 of 8 sites (all but S7). With 11 beams swept, the served-beam
  history is nearly the true one, so exposure bias no longer separates them.
* **Set B is robust where beam history is weak.**
  * At S7, the site where every beam-history model is worst, `sb8:K3` (1.06 dB) and `sb16:K3` (0.90 dB) have the
    lowest losses of all arms; `ft_2:K11` is at 1.78 dB.
  * The S7 contrast with the hybrid is unresolved (39 drives).
* **The hierarchical 8+8 search loses to learned Set-B prediction.** Under C1 the two-stage search (16.4 beams)
  loses 0.75-1.27 dB. That is more than `sb8:K1` with fewer beams at every site: measurement error on the wide-beam
  stage misdirects the narrow stage.
* **The price of Case 2 is its fixed Set B.** The union hybrid sweeps 3.6 beams per frame. B8 + 3 sweeps 11.5,
  about three times as many, for 0.1-0.9 dB less loss. E9's cost model puts both well under 1% of airtime per UE
  at a 100 ms period.

**Consequence.** BM-Case2 with a learned Set-B predictor works as 3GPP intends:
* the model adds clear value over the same measurements (RR1);
* it is immune to exposure bias by construction.

It does not replace the union hybrid at equal beams (RR2 not met). Against the hybrid it is equivalent at 3 sites,
slightly worse (< δ) at 2 and slightly better (< δ) at 1, with 2 unresolved. The hybrid also reaches most of that loss with a third of the beams.

**Recommendations.**
* Deployments that can afford about 11 beams per frame, or that must avoid feeding a model its own decisions:
  B8 + learned prediction is a sound, simpler-to-validate choice, and the most robust at the weakest site.
* Overhead-limited deployments: the union hybrid at K=3 stays the default.
