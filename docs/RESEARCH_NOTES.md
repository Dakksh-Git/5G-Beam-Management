# Research notes: outside work relevant to this project (verified 2026-11-07)

This file collects literature and standards findings that bear on the project's results. It
was produced by four research agents (DeepSense benchmarks, 3GPP beam management,
multimodal fusion and generalization, labels and evaluation). Two independent verifier
agents then re-opened the primary sources: arXiv PDFs, the official 3GPP zips and the ITU
pages. Of 126 claims checked:

| Verdict | Count |
|---|---|
| Verified | 103 |
| Partly verified (corrected below) | 16 |
| Mismatch (corrected or dropped) | 4 |
| Not found / not checked / unreachable | 3 |

The two most-cited preprints (arXiv 2608.25433 and 2601.01033) were also spot-checked by
hand. Only verified material is stated as fact below. Partly verified items carry their
caveat, and anything else is listed under "Do not cite".

None of this changes the pre-registered confirmatory analysis (`docs/PREREGISTRATION_S32_S34.md`,
frozen at 1f06795). It is context for the report and a list of post-verdict follow-ups.

Agent notes and verification tables were kept outside the repo, in the session scratchpad
(`research/A..D_*.md`, `V1_verification_A_C.md`, `V2_verification_B_D.md`).

## 1. Published results on DeepSense 6G scenarios 31-34 and 9

### The 2022 ITU AI/ML in 5G Challenge (multi-modal beam prediction)
Source: Charan et al., arXiv 2209.07519.

* **Task.** A sample is a sequence of 5 camera / LiDAR / radar frames, with GPS only for
  the first two. The target is the optimal beam at the **current** time t. This is
  single-instant identification from a short window, not multi-step-ahead prediction.
* **Hardware.** Testbed 5: a 16-element 60 GHz phased array and an over-sampled codebook
  of 64 beams.
* **Split.** Train on S32-S34. The hidden test set is 50% S32-S34 and 50% from the unseen
  S31. A small adaptation set (tens of samples from S31-S33) was also provided.
* **Metric: DBA score.** It is the mean over k = 1..3 of
  1 - mean_n min(min_{k'<=k} |ŷ - y| / Δ, 1), with K = 3 and Δ = 5. The project's
  `distance_based_accuracy` implements this definition (fixed 2026-09-30). The paper
  shows that DBA correlates better with the received-power ratio than top-K does.
* **Organisers' GPS baseline (the paper's own Table I, "Test" row).**
  * Top-1/2/3 accuracy is 0.267 / 0.444 / 0.534, and the DBA scores are
    0.561 / 0.612 / 0.651.
  * The paper describes a 70/20/10 split of the training data, so this is **not** a
    hidden-test or leaderboard score.
* **Leaderboard.**

  | Team | Place | Overall DBA | S31 DBA | Source |
  |---|---|---|---|---|
  | Avatar (Nokia, BeamBench report): camera autoencoder + radar + GPS | 1st | 0.716 | 0.654 | BeamBench report Table III; matches the "best on the leaderboard" row in arXiv 2309.11811 |
  | Avatar, camera + GPS only | not entered | 0.713 | not given | BeamBench report Table III |
  | TII | 3rd | 0.667 | 0.533 | TII GitHub README |
  | TII, later paper (image + GPS with flip augmentation) | after the challenge | 0.784 | 0.730 | arXiv 2309.11811 |

  * In TII's paper, image + GPS beats its GPS-only model by about 9 DBA points on S31
    but only 2.4-4.2 points overall. The paper's "10%" refers to S31 DBA, not accuracy.
  * BeamBench notes that temporal modelling gave little benefit there, and that S31's car,
    colour and mobility pattern differ from S32-S34.

### Other papers on these scenarios

| Paper | Data / split | Result | Comparable to ours? |
|---|---|---|---|
| BeamGuard, arXiv 2608.25433 (Orimogunje et al., Aug 2026) | S32 + S33 joint, history H = 8, forecast T = 5, **segment-level** split | Full hybrid top-1/3/5 0.393 / 0.778 / 0.897 (one checkpoint). Soft-Gaussian persistence 0.268 / 0.579 / 0.745 | Closest protocol. It forecasts 5 future samples and uses a soft persistence, so it is not a ranking against our 47-48% top-1 at 1 step |
| BeamGuard, cross-scenario test | Train S32 + S33, test S31 / S34 | Top-1 **0.7-6%** | Shows the collapse on unseen sites |
| arXiv 2601.01033 (Orimogunje et al., Jan 2026) | S33, contiguous 70/15/15 split | mmWave-power only top-1 0.60, rate loss 0.0044. mmWave + camera 0.51, rate loss 0.0091. mmWave + GPS 0.61. GPS-only 0.31, camera-only 0.25 | **Adding the camera hurt on S33**, the same direction as our P2 result on S32 / S34 |
| arXiv 2603.25799 (Orimogunje, S31) | Split by sequence, about 70/15/15 | Multimodal top-1/3 50.9 / 86.5, camera 50.8 / 86.0, single-snapshot GPS only 20.5 / 44.7 | Sequence-split. Its multimodal input includes the previous power vector |
| AMBER, arXiv 2512.11331 | Random 80/20 | DBA 0.929 | Not comparable (random split) |
| BEV-Fusion, arXiv 2604.05668 | 80/10/10 stratified | S32-34 DBA 0.865; S31 56.5% from 50 samples | Not comparable (random split) |
| Morais et al., arXiv 2205.09054 | S9, random 60/20/20 split, single position | GPS-only top-1 38.7% | Our S9 GPS-only model (34.6%) is similar |
| arXiv 2607.00936 (Ma, Alkhateeb et al., Jul 2026) | Merged S9 + S31, 80/20 per scenario | ResNet-GRU top-1 about 0.38-0.42 | The paper's "cross-environment" means merged training, not zero-shot transfer |

**For the report:** quote these as context, not as a ranking. Most high published DBA and
top-k figures (0.86-0.93) use random or stratified frame splits. The splits closest to our
pass-grouped CV (segment, sequence, contiguous) report top-1 of about 0.39-0.60, the same
range as ours (47-61%).

## 2. 3GPP alignment (TR 38.843, Rel-19 specs)

Sources read from the official 3GPP archive:
* TR 38.843 V18.0.0 (2023-12) and V19.0.0 (2025-09)
* TS 38.214 V19.5.0 (2026-09)
* TS 38.331 V19.4.0 (2026-09)

### Definitions and KPIs

| 3GPP term (TR 38.843) | This project | Match |
|---|---|---|
| BM-Case1: predict Set A from Set B measured at the same time | BM-Case1 on S9 (measure Set B, predict best of 64) | yes |
| BM-Case2: predict Set A from **historic** Set B measurements, K past instances, F >= 1 future | `crossval_case2.py`: K = 8 or 16 beams, history 8, horizons 1 and 5 | yes; our "K" is Set B size, the TR's K is the number of past instances |
| Set B may be a subset of Set A (Alt. ii) | uniformly spaced subset of the 64 beams | yes |
| Top-1, Top-K/1, accuracy within a 1 dB margin, average L1-RSRP difference | top-1/3/5, within-1-dB, dB loss | yes. The TR's dB metric is on **ideal** RSRP of the top-1 predicted beam; ours uses measured power (disclosed in README) |
| Top-K/1 with additional measurement (measure K predicted beams, pick the best) | closed loop: Set B + top-M, serve the strongest measured | yes; the TR describes this scheme |
| Overhead reduction 1 - N/M, extra measurements counted in N | 10 of 64 beams measured = 84% | yes |
| Non-AI baselines: Option 1 (sweep Set A, sample-and-hold), Option 2 (Set B) | `setb_now`, `refine_now`, `oracle_persist` | close. Our K = 16 refinement is a local Set A sweep, not Option 1 |
| Baseline UE speed 30 km/h, periodicity 20-160 ms | S9 at about 9 Hz (0.11 s per step), slow vehicles | gap: our mobility is much lower |
| Quantisation (1 dB best, 2 dB differential) and measurement-error studies | none | gap: no quantised-input test yet |
| Generalization Cases 1/2/2A/3 (train on one scenario or config, test on another) | pre-registered unseen-scenario test (S32-34) | ours is close to Case 2 |

### What the TR's results say (ideal measurements)
* **The AI gain over sample-and-hold is similar or negative at 80-160 ms prediction time**,
  and grows with the horizon (up to +28.5 points at 640 ms in one source). This matches
  our finding that beam history alone barely beats "keep the current beam" at 1 step.
* **The one 64-beam, Set B = 16 source (Huawei/HiSi)** reaches AI top-1 56.4 / 52.7% at
  80 / 160 ms with 87.5% overhead reduction.
  * Option 1 sample-and-hold, which measures all of Set A, gets 63.3 / 58.5%.
  * Option 1 uses much more overhead, so this is not an equal-overhead loss.
* **Generalization.** Training on one UE speed and testing on another costs more than
  30 points of top-1 in three sources. An unseen Set B pattern costs 15-70%. Mixed
  training recovers to within 10% (all 7 sources). This is consistent with our camera
  result failing to transfer.

### Rel-19 normative features
These are in TS 38.214 cl. 5.2.1.4.3a/b and TS 38.331:
* **UE-side beam prediction reports:**
  * report fields P-CRI / P-SSBRI / P-L1-RSRP
  * up to 4 predicted beams per report (`nrofReportedPredictedRS`)
  * up to 8 time instances, with time gaps up to 160 ms
  * P-L1-RSRP coded in 7 bits (absolute) or 4 bits (differential)
* **Prediction resources:** up to 64, in a resource setting separate from the measured
  one. Set B lies inside Set A only when just `associatedIdForChannelPrediction` is
  configured.
* **Monitoring:** RS-PAI counts accurate prediction instances.
* **Data collection:** a `noneBM` report mode.

Where network-side prediction landed was not established.

## 3. Camera fusion and cross-site generalization

* **The camera hurting on a new site has precedent.**
  * On S33, adding the camera to mmWave power lowered top-1 from 0.60 to 0.51 and
    doubled rate loss (arXiv 2601.01033).
  * Models trained on S32 + S33 collapse to 0.7-6% top-1 on S31 / S34 (BeamGuard).
* **Vision beats position in some scenarios.** In arXiv 2111.07574 (Charan, Alkhateeb
  et al.; DeepSense scenarios **5 and 6**, not S9), vision-only reaches 71.3% top-1 against
  61.6% for position-only in daytime. The authors say practical GPS is not accurate enough
  for narrow beams.
  * The testbed GPS is an RTK kit in all scenarios (arXiv 2211.09769). Whether an RTK-fixed
    solution was achieved per scenario is not reported anywhere, so "GPS quality differs
    by scenario" is a hypothesis to test, not a finding.
* **Counter-example.** In TII's paper, image + GPS beats GPS-only on unseen S31 by about
  9 DBA points. That model is larger, trained on S32-34 jointly, and uses the current
  frame, not prediction ahead.
* **Mechanisms from the multimodal-learning literature (all peer-reviewed):**
  * Wang, Tran & Feiszli (CVPR 2020): the best single-modality network can beat the
    multimodal one, because modalities overfit at different rates.
  * Huang et al. (ICML 2022): modality competition.
  * Wu et al. (ICML 2022): greedy reliance on one modality.
  * Du et al. (ICML 2023): uni-modal ensembles and teachers as a fix.
  * Kumar et al. (ICLR 2022): full fine-tuning gives higher in-distribution but lower
    out-of-distribution accuracy than linear probing. This is relevant because our camera
    backbone is fully fine-tuned per fold.
* **Position in line of sight.** González-Prelcic et al. (arXiv 1703.10638): with a fixed
  BS and LOS, position determines the pointing direction, limited by position error
  relative to beamwidth.

## 4. Near-tie labels, metrics and training targets

* **Hardware.** S31-34 use a 16-element ULA with 64 beams that uniformly scan a 90°
  field of view (arXiv 2211.09769, 2209.07519), so the codebook is about 4× oversampled.
  This explains our measurement that the 2nd-best beam is within 0.5 dB of the best in
  about 99% of link frames. The exact codebook construction was not found.
* **Soft labels have a close precedent.** arXiv 2607.00936 trains with
  (1-λ)·focal(hard) + λ·CE(soft), where the soft target is p^(1/T) normalised and T = 2.
  * On ResNet-GRU, top-1 goes from 38.1% to 40.4% with label smoothing alone, and to
    41.7% with augmentation added.
  * The split is random 80/20, so the size of the gain under our protocol is unknown.
  * Our earlier soft-label test (README: S31 −3.0 / −2.4 points top-1) used pure soft CE
    at τ = 1 dB, a much sharper and different variant. It does not refute the mixed form.
* **Metrics in use elsewhere.** DBA (above); the power ratio with noise-floor subtraction
  (arXiv 2209.07519); 3GPP's 1 dB margin and L1-RSRP difference; normalized received
  power (arXiv 2111.14803, 97.66% on S8); rate loss (arXiv 2601.01033).
* **Persistence baselines.** Few DeepSense papers report a plain repeat-last-beam
  baseline. Reporting it, as we do, is above the norm. BeamGuard's 0.268 is a
  soft-Gaussian persistence, not directly comparable to our hard persistence.

## 5. Evaluation practice

* **Random splits are common in beam papers.** Examples: arXiv 2602.13606 (6:2:2),
  2604.05668 (stratified 80/10/10), 2610.14593 (sample-level 80/20), 2607.00936 (80/20),
  AMBER (80/20).
* **Leak-free splits.** Pass-, episode- or segment-level splits are used in arXiv
  2111.14803, 2511.02260 and 2608.25433.
* **How large the inflation can be in wireless ML outside beam prediction:**
  * WiFi-CSI activity recognition drops 25-32 points from a random to a person-separated
    split (Varga, Sensors 2024).
  * 5G SRS authentication shows about a third of its apparent random-split improvement
    to come from channel autocorrelation (arXiv 2604.10327).
* **We did not find** a beam-prediction paper that measures random-split inflation on the
  same data, or wireless-ML beam papers using pass-level bootstrap CIs, permutation tests
  and multiple-comparison correction. These are statements of what our search did not
  find, not proof of absence.

## Do not cite (from the verification)

* The 0.716 BeamBench / Avatar row as "camera + GPS". It is camera + radar + GPS.
* 0.651 (or 0.561 / 0.612 / 0.651) as hidden-test or leaderboard scores, or as accuracy.
  They are DBA values on the organisers' own split.
* "+10% over GPS-only" from TII without saying it is S31 DBA points.
* "Only S33 has RTK GPS", and linking 2111.07574 to S9.
* τ = 8.7 dB as 2607.00936's own number. It is our derivation, assuming linear power.
* BeamGuard persistence 0.268 as horizon-averaged or as hard persistence.
* "Rel-19 requires Set B inside Set A" (it is conditional).
* The Huawei 64-beam row as proof that AI loses at equal overhead.
* Roberts 2017 / Kapoor 2023 quotes, the 2509.11419 soft-label grid, and TR BM-Case1
  ranges ("17 sources", the 25% non-AI figure) until read in the primary text.

## Follow-ups for after the confirmatory verdict

Ranked by value for the report. None of these touch the frozen analysis.

1. **DBA and normalized received power on our held-out predictions.** This needs no
   training and makes our numbers comparable with the challenge literature.
2. **Random-frame vs pass-grouped split control.** One configuration, same data.
   Measuring the inflation would be a contribution nobody has published for beam
   prediction.
3. **Camera post-mortem with cheap checks.**
   * Subsample S9 to 15 and 31 passes, to see whether the camera advantage disappears at
     the new scenarios' size.
   * Fusion variants known to avoid modality competition: a late-fusion ensemble of the
     GPS and camera models, gated fusion, a linear-probe (frozen) backbone.
4. **Soft labels in the 2607.00936 form.** Hard + soft mix with T around 2 (τ ≈ 3-9 dB on
   our dB scale), with a plain label-smoothing control, under our pass-grouped protocol.
5. **3GPP-style robustness.** Quantised RSRP inputs (1 dB / 2 dB differential), a Set B
   pattern mismatch between training and test, and top-K/1 reporting for K = 1..4.
