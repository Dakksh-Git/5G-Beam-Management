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

**Disclosure:** reviewers had seen some arms at C0 before this design (`E7_baseline_suite.md` §2). Everything under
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
| `hybu:K3 − trk:K3` | −0.50 dB | [−0.96, −0.22] | better (Holm p = 0.0004) |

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
