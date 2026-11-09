# Learned mmWave beam prediction in a closed loop: geometry, exposure bias and coverage

*Workshop-paper draft, 2026-11-10. Every number is taken from a committed results file
(`outputs/v2/<exp>/<exp>_results.json`); the experiment documents in `docs/v2/experiments/` hold the
pre-registrations, and `tests/v2/test_claims.py` checks the headline numbers against the results. Bracketed items
are for the author to complete.*

**Authors:** [Name], [Guide] — [Department, Institute]

## Abstract

Learned beam prediction promises to replace most of a 64-beam sweep at 60 GHz by a short list of K beams. Most
published evaluations are **open loop**: the model sees the true past best beams, which only a full sweep would
provide.

We evaluate a transformer that predicts the next beam from the served-beam history and GPS. The data are the
DeepSense 6G vehicle-to-infrastructure drives (13 scenarios, 8 base-station sites), and every experiment is
pre-registered. Testing is **closed loop** (the model's own served beams are its history) on unseen sites, under
exact and realistic measurement (1 dB error and NR L1-RSRP report quantisation).

**Findings.**
1. A leave-one-site-out model fine-tuned on two drives per scenario beats hold-and-local-sweep at all 8 unseen
   sites.
2. It does not beat a self-calibrating GPS tracker in general. A parameter-free **union** of the tracker's beam and
   the model's top two is better than both, confirmed on unused drives (−0.12 dB vs the model, not worse; −0.49 dB
   vs the tracker).
3. The model's K=1 collapse in closed loop is **exposure bias**. Neither noise injection nor DAgger fixed it under
   our pre-registered rule.
4. Adaptive conformal inference gives a shortlist with a coverage guarantee at all 8 sites, at 1.1-3.9 times the
   beams of a fixed K.
5. In 3GPP units, prediction pays at scale (from 16 UEs per cell for a 100 ms uplink sweep), not per link.
6. The union policy is robust to holding out all neighbouring sites and to adapting on a single recording session.
7. 3GPP BM-Case2 with a fixed, always-measured Set B is free of exposure bias by construction. Its model adds value
   over the same Set B at 7 of 8 sites, but at equal beams it matches the union hybrid at only 4 of 8.

## 1. Introduction

Beam management at FR2 sweeps a codebook of narrow beams to find the strongest one. 3GPP TR 38.843 studies AI/ML
beam prediction, including temporal prediction (BM-Case2) that would sweep fewer beams per occasion. Learned
predictors typically report top-k accuracy on held-out frames whose input history contains the *true* best beams.
A deployed predictor sees only the beams it served itself, from its own (smaller) sweeps, measured with error. We
ask what remains of the gain when it is evaluated that way, and against strong non-learned baselines.

**Contributions.**
* A pre-registered, closed-loop evaluation protocol on real drives at unseen sites: realistic measurement, drive
  bootstrap with Holm correction, and a 0.1 dB smallest effect of interest.
* Evidence that a calibrated GPS tracker captures most of a learned predictor's value (64-105% of the gain over
  random at 7 of 8 sites), and a simple union policy that beats both.
* A diagnosis of the K=1 failure as exposure bias, with two negative mitigation results.
* A coverage-guaranteed shortlist (audit-only ACI), and a cost model in 3GPP units.
* A robustness check against spatial leakage and session shift.
* A service that runs exactly the evaluated policy: per-UE sessions reproduce the replay's beams on all 13
  scenarios.

## 2. Data and protocol

**Data.**
* DeepSense 6G scenarios S1-S9 and S31-S34 (60 GHz, 64-beam receive codebook at the base station, an uplink power
  measurement), grouped into 8 sites by base-station location.
* Each frame holds the 64 beam powers and the vehicle's GPS fix.
* A frame is scored when its best beam is at least 3 dB above the scenario's noise floor.
* The metric is the dB loss of the served beam against the true best beam.

**Splits.**
* A site's model is trained on the other 7 sites (leave one site out, LOSO) with an inner pass split for the
  epoch budget.
* It is fine-tuned on A_2, the first two passes of each scenario of the site (8-91 s of driving per site; lr 1e-4,
  200 steps).
* Test drives are every later pass (555 drives). Passes 3-4 were kept unused for a confirmation (E8b).

**Model.** A transformer over the last 8 frames within 1 s. Tokens are the served beam (learned embedding) and the
GPS position, rotated to the scenario's calibrated boresight. The target is the best beam 0.1 s ahead. It runs as
dynamic-INT8 ONNX, about 0.3 ms per inference on a laptop CPU.

**Closed-loop replay.**
* At frame j the strategy chooses K beams using only fixes and served beams up to j − 1.
* The served beam is the best **observed** swept beam; the loss is scored on true powers.
* C0 = exact measurement. C1 = 1 dB Gaussian error per beam plus NR L1-RSRP report quantisation (1 dB absolute,
  2 dB differential, 30 dB range).
* Learned arms average three seeds per frame.

**Statistics.**
* Paired contrasts over scored frames with the drive (pass) as the bootstrap unit (5000 resamples).
* Sign-flip p-values; Holm correction within each pre-registered family; Bonferroni-adjusted intervals.
* Verdicts against δ = 0.1 dB ("better (practical)", "better (< δ)", "equivalent", "unresolved", "worse").
* Every experiment was pre-registered, with its reading rule, before it ran. Amendments after smoke runs are
  disclosed.

## 3. Strategies

* **Hold ±n:** sweep the last served beam and its n neighbours.
* **+refresh R:** also do a full sweep every R frames.
* **GPS tracker:**
  * the beam pointing at the vehicle's extrapolated position, from a first-pass calibration
    beam = a·sin(β − θ) + b;
  * plus an offset learned from the sub-beam peak of each sweep (gain chosen on A_2).
* **ft_2:K:** the fine-tuned model's top K.
* **Union hybrid (hybu:K):** the tracker's nearest ⌈K/3⌉ beams, then the model's ranking (K=3: one tracker beam +
  the model's top 2).
* **ACI shortlist:**
  * split-conformal threshold on the score 1 − max p over beams within 1 dB of the best;
  * calibrated on passes 3-4 in the K=1 loop;
  * updated by adaptive conformal inference (γ = 0.05) only on audit frames (a full sweep every R frames).

## 4. Results

### 4.1 Recipe and closed loop

* **Transfer to unseen sites (open loop).** With 7 training sites the LOSO model beats "keep the last beam" in 85 of
  96 site × horizon cells and is worse in none (E2b).
* **Adaptation.** Fine-tuning on two passes helps 7 of 8 sites and hurts none (E4).
* **Closed loop.** In the closed loop under exact measurement it beats hold-and-local-sweep at equal K at all 8 sites
  (22 of 24 cells better, none worse; E5). At S8/S9 with K=3 the loss is 0.05 dB against 5.4 dB.
* **K=1.** At K=1 the beam-history model collapses (Section 4.3).

### 4.2 Against strong baselines

Table 1. Mean loss (dB) on scored frames, C1, test drives, K=3 unless stated. Overhead of the K=3 arms 5-11%.

| Site | Full sweep (noisy) | Hold ±1 + refresh 10 | GPS tracker | ft_2 | Union hybrid |
|---|---|---|---|---|---|
| S1/S2/S31 | 0.51 | 1.46 | 0.75 | 0.76 | 0.50 |
| S3/S4 | 0.59 | 3.20 | 2.00 | 1.53 | 1.35 |
| S5 | 0.50 | 1.53 | 0.90 | 0.67 | 0.49 |
| S6 | 0.62 | 1.99 | 1.64 | 1.35 | 1.23 |
| S7 | 0.67 | 3.23 | 2.35 | 2.96 | 1.95 |
| S8/S9 | 0.51 | 3.60 | 1.26 | 0.65 | 0.59 |
| S32/S33 | 0.62 | 0.90 | 0.81 | 0.36 | 0.32 |
| S34 | 0.60 | 0.79 | 0.88 | 0.23 | 0.24 |

* **Model vs tracker.** Under C1 at K=3 the model is practically better than the tracker at 4 sites (by
  0.45-0.65 dB), unresolved at 3 and worse at S7. The pre-registered rule (not worse at ≥ 6) is not met (E7).
* **Geometry.** The tracker reaches 64-105% of the model's gain over random at 7 sites: **most of the value is
  geometry**.
* **The union hybrid** (Fig. 1) was seen first as context. It was then confirmed on 26 unused drives (1,818 frames,
  pooled, C1). Against the model it is −0.12 dB (adjusted CI upper bound +0.05 dB, not worse). Against the tracker
  it is −0.49 dB (Holm p = 0.0004). The pre-registered weighted fusion failed: it behaved like the tracker (E8).
* **Noise floor of the reference.** A *noisy* full sweep loses 0.5-0.67 dB: with 1 dB error, the argmax over 64
  near-tied beams often picks the wrong one. The union hybrid at 3 beams matches it at S5 and S31 (within 0.01 dB) and is below it at S32/S33 and S34 (0.32 and
  0.24 against 0.62 and 0.60 dB; descriptive, not tested).

![Fig. 1](../figures/closed_loop_c1_per_site.png)
*Fig. 1. Closed-loop loss per site under realistic measurement (C1).*

### 4.3 Exposure bias

* **Open vs closed loop.** With genie histories (open loop) the model's K=1 loss is below 0.3 dB at 6 sites (S3/S4
  0.49, S7 1.66 dB). In the closed loop it is 0.86-4.2 dB (Fig. 2).
* **Control.** A GPS-only model trained with the same recipe has no beam input; its open- and closed-loop losses
  coincide.
* **Diagnosis.** Pre-registered rule (C0, K=1): the model is better open loop but not better closed loop than the
  GPS-only model. This held at all 8 sites (E10).
* **Mitigations failed.** Two were trained with the same label budget and compute:
  * histories perturbed with the empirical served-beam error distribution;
  * DAgger over 3 rounds of closed-loop rollouts on A_2.

  Neither met the rule. DAgger was practically better at K=1 at 5 sites but regressed at K=3 at S8/S9 (+0.64 dB).
* **Practical rule.** Never run a beam-history predictor at K=1. Sweep K ≥ 3, or use a memoryless model.

![Fig. 2](../figures/exposure_bias_k1.png)
*Fig. 2. K=1 loss per site with true past beams (hollow) and with the model's own served beams (filled).*

### 4.4 A shortlist with a coverage guarantee

**Coverage.** Coverage means the swept set contains a beam within 1 dB of the best.
* Fixed K=3 covers between 24% (S7) and 97% (S32/S33) of frames.
* ACI with an audit sweep every 20 frames reached its target minus 2 pp at all 8 sites, for 90% and 95% targets
  (Fig. 3).
* It costs 1.1-3.9 times the beams of the cheapest fixed K with the same coverage, so the pre-registered efficiency
  rule failed (3 of 8 sites).
* Split conformal without updates drifted (S5: 0.76 for a 0.90 target).

**Amendment.** Calibrating in the K=3 loop under-covered, so calibration was moved to the K=1 loop after the smoke
run (disclosed amendment).

![Fig. 3](../figures/conformal_coverage.png)
*Fig. 3. Coverage per site: fixed K=3 vs the conformal shortlist (target 90%), with the ACI beam cost.*

### 4.5 Cost in 3GPP units

These numbers assume the FR2 μ=3 numerology and one symbol per receive beam.
* **Airtime.** A full 64-beam sweep every 100 ms costs 0.57% of airtime per UE; a K=3 set costs 0.035%.
* **Uplink (network-side SRS).** Judged by net spectral efficiency, the union hybrid beats a per-UE full sweep from
  16 UEs per cell at a 100 ms period (4 UEs at 20 ms).
* **Downlink.** One shared SSB/CSI-RS sweep serves every UE and is hard to beat.
* **Model placement.** Running the model in the network with Rel-17 positioning is "supported with a loss":
  * a 100 ms position delay is tolerated;
  * independent 0.5 m (per axis) fix noise costs the hybrid 0.45 dB, because velocity is taken from successive
    fixes;
  * a constant 1 m bias costs about 0.1 dB.
* **Disclosure.** The delay budgets come from a post-hoc corrected analysis (E9 amendment 2). The first amendment
  had created a confound in favour of delay.

### 4.6 Robustness: spatial grouping and session shift

**Spatial grouping.** Base stations within 200 m (twice the largest UE range) were held out together. This also
holds out S8/S9, which a naive grouping would have left in training.
* **Pooled over the 5 grouped sites (C1, 389 drives):**
  * the grouped union hybrid is better than the grouped model (−0.11 dB, Holm p = 0.0004) and than the tracker
    (−0.51 dB);
  * this is the confirmation result reproduced without neighbours.
* **Per site:**
  * the grouped hybrid is within ±0.16 dB of the original, mostly unresolved, so the per-site equivalence rule
    failed (1 of 5);
  * the LOSO base alone shifts by up to ±1 dB with the training mix (S5 +0.63, S8/S9 −1.21 dB);
  * the 2-pass fine-tune and the tracker absorb this.

**Session shift.** Adapting on one recording session and testing on another:
* the hybrid is not worse than in-session adaptation at 3 of 4 sites;
* the model alone loses up to 0.26 dB (S8/S9).

### 4.7 BM-Case2 with a fixed Set B

**Design.**
* Every frame sweeps a fixed Set B (every 8th or every 4th beam) plus K beams chosen by a model.
* The model sees GPS and the *observed* Set-B powers of the last 8 frames, never its own served beams. It uses the
  same architecture and recipe as the beam-history model.

**No exposure bias, verified.** In the closed loop its inputs equal the training inputs exactly, and its closed-loop
K=1 loss equals its open-loop loss at every site. At S8/S9 that is 0.26 dB, against 4.2 dB for the beam-history
model at K=1.

**Model value over Set B (pre-registered rule met).** The model adds value over the same Set B: B8 plus 3 learned
beams is better than B8 plus the 3 beams around the last served beam at 7 of 8 sites (practically, by 0.18-0.69 dB,
at 6).

**Parity with the hybrid (rule not met).** At 11.5 beams per frame it matches the union hybrid at the same beam
count at only 4 of 8 sites.

**Context.**
* At about 11 beams all learned policies converge (within 0.12 dB at 7 of 8 sites).
* At the weakest site (S7) Set-B prediction has the lowest loss of all arms (unresolved).
* A hierarchical 8+8 search under noisy measurement is worse than Set-B prediction with fewer beams at every site.

**Verdict.** Case 2 is the robust choice when about 11 beams per frame are affordable. The union hybrid reaches
most of its loss with 3.6.

## 5. Deployment

The evaluated policies are served by a FastAPI service with per-UE sessions that run the replay's own strategy
objects.
* **Parity.** With the deployed INT8 models, the session reproduces the replay's served beams exactly on the first
  test drive of all 13 scenarios under C1.
* **Life-cycle management.** A JSON sidecar per model records:
  * its hash, scope (site, scenarios, calibration, tracker gain) and provenance;
  * its parity and its evaluated losses.

  At start the service refuses a model whose site does not contain the requested scenario and steps down a ladder:
  model + tracker → model → tracker → hold + refresh.
* **Latency.** In a Docker container on a laptop CPU, a decision takes 1.07 ms (median) and 1.83 ms (p95).
* **Tests.** The headline numbers of the README and model card are recomputed from the results files by the test
  suite.

## 6. Limitations

* **One testbed.** DeepSense 6G, Arizona, vehicles only. Cross-dataset validation was not possible without paid
  data access.
* **Small margins.** Each scenario is one recording session. At the low-SNR sites, differences are often hundredths
  of a dB, below the 1 dB resolution of NR reports.
* **Replay, not radio.** Recorded powers with a measurement model. There is no over-the-air test, beam-switch cost
  or interference.
* **Amendments.** Two experiments changed after their smoke runs (E9, E11). Both changes are disclosed with the
  original and corrected analyses.

## 7. Conclusion

* A learned beam predictor's open-loop accuracy says little about its closed-loop value.
* Under realistic measurement, a calibrated GPS tracker captures most of that value. The model earns its place as a
  partner to geometry: one tracker beam plus the model's top two is better than either alone, and robust to site
  grouping and session shift.
* At K=1, feeding a model its own past beams fails, and standard fixes do not help.
* Coverage can be guaranteed, at a price.
* Prediction pays at scale in the network-side uplink, provided positions are filtered.

## References

1. A. Alkhateeb et al., "DeepSense 6G: A large-scale real-world multi-modal sensing and communication dataset,"
   *IEEE Communications Magazine*, 2023.
2. 3GPP TR 38.843, "Study on Artificial Intelligence (AI)/Machine Learning (ML) for NR air interface," Release 18.
3. I. Gibbs and E. Candès, "Adaptive conformal inference under distribution shift," *NeurIPS*, 2021.
4. S. Ross, G. Gordon and D. Bagnell, "A reduction of imitation learning and structured prediction to no-regret
   online learning," *AISTATS*, 2011.
5. S. Bengio, O. Vinyals, N. Jaitly and N. Shazeer, "Scheduled sampling for sequence prediction with recurrent
   neural networks," *NeurIPS*, 2015.
6. [Beam-prediction literature on DeepSense 6G and NR beam management: to be added by the author.]
