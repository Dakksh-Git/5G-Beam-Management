# E7: baseline suite and measurement robustness (pre-registration)

Registered 2026-11-09, before any E7 code ran on test drives. Roadmap: `docs/v2/ROADMAP_V2_1.md`. Review that
motivated it: `docs/v2/REVIEW_20261109.md`.

## 1. Question

On the E5 test drives, in the same closed loop (served-beam history, lag 1 frame, per-scenario noise floor), is the
fine-tuned learned predictor `ft_2` (the E5 INT8 models, unchanged) better than strong **non-learned** closed-loop
baselines at equal or lower overhead, under exact and under realistic measurement?

3GPP mapping: network-side model on the uplink receive-beam sweeps that DeepSense measures (roadmap F6). Condition C1
adds the UE-side report quantisation as a realistic upper bound on measurement degradation.

## 2. What was already seen (disclosure)

Before this design, the review's replays on the E5 test drives under exact powers (C0) showed:
* hold ±1/±2 with a full sweep every 10/20/40 frames (F2);
* the memoryless GPS pointer (F3);
* the self-calibrating tracker with gain 0.3, including a gain sweep over {0.1, 0.3, 0.6, 1.0} on the test drives
  (F4). A quantised (1 dB, 0.5 dB noise) tracker variant was also seen.

E7 therefore cannot be a blind test of those arms at C0. It fixes the tracker gain by a rule that uses the adaptation
passes only (§4.3), adds the realistic condition C1 with a different noise model (1 dB, and NR differential
quantisation), and pre-declares margins and reading rules. The `ft_2` C1 results, the hierarchical, triggered,
random and popularity arms, and all contrasts and verdicts are unseen.

## 3. Data

* Sites: the 8 E2b/E5 held-out sites.
* Drives: exactly the E5 test drives (every pass outside the first 4 passes of each scenario, `runner_e4.make_split`
  test passes), 555 drives.
* Frames scored: link frames (best beam ≥ 3 dB above the scenario noise floor), as E5.
* Adaptation passes used for selection (§4.3) and the popularity arm: the first 2 passes of each scenario (A_2), the
  passes `ft_2` was fine-tuned on. No test drive is used for any selection.

## 4. Arms

All arms run in `deploy.replay.replay_drive` (closed loop). Every drive starts with a full sweep (no history), as in
E5; fallbacks to a full sweep count as overhead.

### 4.1 Learned (E5 models, 3 seeds averaged per frame as in E5)

`ft_2:K3`, `ft_2:K5`, `ft_2:adaptive_A` (mass 0.9, k_max 16, min_conf 0.15), and `loso:K3` (context).

### 4.2 Non-learned

| Arm | Definition | K (beams swept) |
|---|---|---|
| `geo:K{1,3,5}` | Memoryless GPS pointer: centre c = a·sin(β − θ) + b at the newest causal fix (bearing β from the BS, raw east/north), with the scenario's first-pass calibration (θ, b; a = 45.3), as used by the models. Sweep the K beams nearest c (stable order by distance). Newest fix invalid or older than 0.5 s: full sweep, reason `no_gps`. | 1, 3, 5 |
| `trk:K{3,5}` | Self-calibrating tracker. Position extrapolated at constant velocity to the served frame's time from the two newest valid fixes (if both lie in the history window), else the newest fix. Centre c = pointer + offset o. After a full sweep: o ← served − pointer. After a K-sweep: estimate the peak e (parabola in dB through the served beam and both neighbours if both were swept and the parabola is concave; the outward neighbour if the served beam is at an edge of the swept set; else the served beam), then o ← o + α (e − c). Offset reset at drive start. Uses only observed (C0 exact / C1 noisy, quantised) powers of swept beams. | 3, 5 |
| `hold_local_n{1,2}+refresh{10,20}` | Hold ±n around the last served beam, with a full sweep every 10 or 20 frames (existing `Hold(n, refresh_every)`). | 3/5 + refreshes |
| `hold_local_n{1,2}+trig3` | Hold ±n; a full sweep at the next frame when the observed served power falls more than 3 dB below the best power observed at the last full sweep. | 3/5 + triggers |
| `hier_8x8` | Hierarchical: 8 wide beams (groups of 8 consecutive narrow beams; a wide beam's power is the mean of its 8 narrow linear powers, an optimistic emulation), then the 8 narrow beams of the best wide beam. Memoryless. | 16 |
| `random3` | 3 beams drawn uniformly per frame (seeded per drive). Floor. | 3 |
| `pop3` | The 3 most frequent best beams on link frames of the scenario's A_2 passes. Floor. | 3 |
| `full_sweep`, `hold_local_n1`, `hold_local_n2` | As E5 (reference and E5 baselines). | 64, 3, 5 |

### 4.3 Tracker gain (fixed rule)

For each scenario, α ∈ {0.1, 0.3, 0.6, 1.0} is chosen by the lowest mean link-frame loss of `trk:K3` under C0, replayed
on that scenario's A_2 passes. Ties go to the smaller α. The same α is used for K=5 and for C1. The chosen α per
scenario is reported.

## 5. Measurement conditions

* **C0 (exact).** The E5 harness: the strategy observes the true linear power of every swept beam.
* **C1 (realistic).**
  * Each beam measurement gets independent Gaussian error of 1 dB standard deviation in the dB domain.
  * The set of swept beams is then reported as NR L1-RSRP: the strongest at 1 dB resolution, the others as a
    differential to the strongest in 2 dB steps, floored at 30 dB below it.
  * The served beam is the best **observed** (ties: the strategy's order). The loss is scored on the **true** powers.
  * Common random numbers: the error of beam b at frame j of a drive is the same for every strategy (one matrix per
    drive, seed 20261114 and the drive name). Wide beams of `hier_8x8` get their own seeded errors.
  * Strategies, including the tracker's offset update and the trigger, see only observed powers.

## 6. Metrics

* **Primary:** mean dB loss of the served beam against the true best, over link frames.
* **Reported with it:** overhead (beams swept / 64, refreshes and fallbacks included), outage (served beam < 3 dB
  above the noise floor).
* **Secondary (descriptive):**
  * noise-subtracted loss: powers minus the noise floor, clipped at 1 % of the floor;
  * relative spectral-efficiency loss, from log2(1 + S/N) at the noise-subtracted S/N.

## 7. Contrasts and statistics

Per site, per condition c ∈ {C0, C1}, two families (negative = `ft_2` better):

* **T_c (equal K against the tracker):** `ft_2:K3 − trk:K3`, `ft_2:K5 − trk:K5`.
* **R_c (against re-sweeping baselines at higher overhead):** `ft_2:K3 − hold_local_n1+refresh10`,
  `ft_2:K5 − hold_local_n2+refresh10`, `ft_2:K5 − hier_8x8`.

Statistics as E5: the pass is the unit; frame-weighted mean difference; pass-bootstrap CI (5000 resamples); pass
sign-flip p, reported as (b+1)/(B+1); Holm within each family at α = 0.05; a Bonferroni-adjusted CI at α / family
size. Bootstrap seed 20261115.

**Smallest effect of interest δ = 0.1 dB.** Verdict per contrast (adjusted CI):

| Verdict | Condition |
|---|---|
| better (practical) | Holm-significant, mean < 0, CI upper bound < −δ |
| better (< δ) | Holm-significant, mean < 0, CI upper bound ≥ −δ |
| equivalent | CI inside (−δ, +δ) (TOST at the adjusted level) |
| worse (< δ) / worse (practical) | mirror images of the "better" rows |
| unresolved | otherwise |

"Not worse" = better (either kind), equivalent, or unresolved with CI upper bound < +δ.

## 8. Reading rules (fixed now)

* **RR1 (headline: learned vs non-learned tracking, C1, K=3).** The learned predictor is *justified over non-learned
  tracking* if `ft_2:K3 − trk:K3` under C1 is not worse at ≥ 6 of 8 sites **and** better (practical) at ≥ 3 sites.
  Otherwise the documentation must drop "the model beats non-learned baselines", recommend a per-site choice, and E8
  (hybrid) becomes the recommended path.
* **RR2 (E5 restated, C1).** If `ft_2:K3 − hold_local_n1+refresh10` under C1 is not worse at ≥ 6 of 8 sites, the
  docs may say "`ft_2` at K=3 matches or beats a re-sweeping tracker at about 40% of its overhead". Otherwise the E5
  claim is limited to the non-refreshing baseline.
* **RR3 (robustness).** Any T or R verdict whose sign flips between C0 and C1 is flagged in the results. Headline
  statements use C1.
* The hierarchical contrast is context: its wide beams are emulated optimistically, so a loss to `hier_8x8` is
  reported, not used as a rule.

## 9. Sanity checks (must pass before analysis)

1. Under C0, `hold_local_n1`, `hold_local_n2`, `ft_2:K3` and `ft_2:K5` reproduce the E5 per-drive results exactly
   (same scored frames, same losses).
2. Under C0, `full_sweep` has zero loss. Under C1 its loss is the pure measurement-error loss (reported).
3. The C1 error matrix of a drive is identical across strategies (hash check).
4. Unit tests: the tracker with α = 0 and no extrapolation equals `geo`; `hier_8x8` overhead is exactly 16/64 per
   frame after the first; the NR quantiser round-trips its grid; the C0 path of `replay_drive` is bit-identical to
   the pre-E7 code (E5 regression test).

### Implementation clarification (2026-11-09, before any run)

Sanity check 4 said "the tracker with α = 0 and no extrapolation equals `geo`". Under §4.2 the tracker also re-anchors
its offset at every full sweep, so α = 0 alone does not reduce it to the pointer. The unit test therefore disables
extrapolation, the gain **and** the re-anchoring (`Tracker(..., anchor=False)`). The E7 arm is unchanged (§4.2, with
re-anchoring).

## 10. Smoke run

On the A_2 adaptation passes only (not test drives), 2 drives per scenario, both conditions, to check wiring. It is
disclosed and never analysed.

## 11. Outputs

`outputs/v2/e7/replay/<site>.json`, `outputs/v2/e7/e7_results.json`, `docs/v2/experiments/E7_results_DRAFT.md`
(tables only), then an E7 section in `ROUND1_interpretation.md` (or a ROUND2 file).
