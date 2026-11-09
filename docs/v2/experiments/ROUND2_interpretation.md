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
