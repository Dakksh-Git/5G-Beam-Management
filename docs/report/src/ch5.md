# CHAPTER 5: RESULTS AND DISCUSSION

Every number in this chapter is taken from a committed results file. Results are reported as computed, including the negative and inconclusive ones. Unless stated otherwise, losses are mean dB losses of the served beam on link frames, and "K" is the number of beams measured per decision.

## 5.1 Result Analysis

### 5.1.1 Phase 1–2: Learned Prediction on a Known Site

{fig:s9cv} shows the first cross-validated results on Scenario 9 (5 folds grouped by drive × 3 seeds). The numbers are in {tab:s9cv}.

FIG s9cv | figs/fig_s9_cv.png | Scenario 9, top-1 accuracy at 1 and 5 steps ahead for each input and model (5 drive-grouped folds × 3 seeds). | 6.0

TAB s9cv | Scenario 9 cross-validation (power = received power of the predicted beam relative to the best).
| Input, model | 1 step: top-1 | top-3 | power | 5 steps: top-1 | top-3 | power |
| Persistence (repeat last beam) | 22.7% | 48.7% | 0.837 | 1.9% | 3.2% | 0.320 |
| Beam history, LSTM | 53.8% | 87.7% | 0.954 | 44.1% | 77.9% | 0.905 |
| Beam history, transformer | 53.6% | 87.7% | 0.955 | 44.9% | 78.6% | 0.913 |
| GPS, transformer | 34.6% | 64.1% | 0.804 | 33.7% | 61.5% | 0.781 |
| Camera (frozen), transformer | 53.9% | 88.8% | 0.956 | 44.9% | 79.5% | 0.914 |
| Beam + camera, transformer | 54.5% | 89.3% | 0.959 | 44.9% | 79.6% | 0.914 |
| All three, transformer | 54.5% | 89.2% | 0.959 | 44.0% | 78.9% | 0.910 |

**Reading.**

- Every learned model beats persistence by about 31 points of top-1 at one step (0.11 s). At five steps (0.55 s) persistence collapses to 1.9%, while the models keep about 44% top-1 and 0.91 of the optimal power.
- On beam history alone, the transformer and the LSTM are tied at one step. With sensing inputs at five steps, the transformer is ahead in 5 of 5 folds: camera +2.5 points top-3, all inputs +3.5 points.
- Top-1 near 54% coexists with 96% of the optimal power, because most misses are near-tied neighbouring beams ({fig:beamwidth}).

**Camera after the leak fix.** With cross-fitted camera probabilities (Section 4.1.2), the camera became the strongest single input on Scenario 9. All inputs reached 57.4% top-1 and 0.165 dB at one step (beam history: 53.6%, 0.224 dB). At five steps they reached 49.7% and 0.314 dB (beam history: 44.9%, 0.483 dB). Once the camera was cross-fitted, beam history and GPS added nothing on this scenario (57.4% against 57.5% for camera alone).

**Scenario 31, the low-SNR site.** Only 19% of Scenario 31's frames have a usable link. Over all frames, GPS alone was best (49.4% top-1, against 44.8% for beam history), because far-away users make position informative while noisy beam histories are not. On link frames, the cross-fitted camera with all inputs reached 59.8% top-1 and 0.067 dB, against 55.0% and 0.109 dB for GPS alone.

**Spatial prediction (BM-Case1, Scenario 9).** A small MLP predicting the best of 64 beams from a uniform Set B beat the non-AI baselines on dB loss in 5 of 5 folds at every Set B size ({tab:case1}).

TAB case1 | BM-Case1 on Scenario 9: predict the best of 64 beams from a measured Set B (the 4-snapshot variant also uses the three previous Set-B measurements, so it adds temporal history).
| Set B | Method | Top-1 | L1-RSRP diff. | Within 1 dB |
| 4 beams | Strongest of Set B (non-AI) | 2.3% | 3.76 dB | 21.2% |
| 4 beams | MLP, 4 snapshots (with history) | 56.0% | 0.30 dB | 93.2% |
| 8 beams | Strongest of Set B (non-AI) | 9.2% | 1.33 dB | 50.6% |
| 8 beams | MLP, 1 snapshot | 61.4% | 0.25 dB | 93.2% |
| 16 beams | Parabolic interpolation (non-AI) | 39.0% | 0.28 dB | 93.1% |
| 16 beams | MLP, 1 snapshot | 66.9% | 0.10 dB | 98.7% |

**Negative results.** Two sensors gave consistent negative results:

- **Radar.** Radar alone tracked the beam (44–46% top-1 on Scenario 9), but adding it to the other inputs lowered top-1 by 1.3–2.0 points on Scenario 9 and 0.7–1.5 points on Scenario 31.
- **3D LiDAR (Scenario 31).** Added to camera and GPS, it tied or hurt in every pairing. A diagnosis found the cause in the physics rather than the pipeline: the 32-channel sensor, mounted about 0.9 m high, puts no points on the target vehicle beyond about 42 m. Target ranges reach 85 m (median 29 m), so for the farther part of each drive the sensor cannot see the target at all, and other vehicles appear in 65% of frames.

### 5.1.2 Pre-Registered Confirmatory Test (Scenarios 32–34)

The four hypotheses (H1–H4) frozen on 7 November were tested once on three scenarios never used for any choice. {fig:confirm} and {tab:confirm} show the result. Every entry except H2 on S33 is Holm-significant.

FIG confirm | figs/fig_confirm.png | Confirmatory test: difference in mean dB loss (A − B) with 95% drive-bootstrap intervals, horizon 1, link frames. | 6.3

TAB confirm | Confirmatory verdicts (A − B in dB, 95% CI over drives; negative = A better).
| Hypothesis | Verdict | S32 | S33 | S34 |
| H1: GPS model vs beam-history model | Confirmed | −0.172 [−0.314, −0.102] | −0.066 [−0.122, −0.027] | −0.050 [−0.064, −0.037] |
| H2: camera + beam on top of GPS | Inconclusive (by rule) | +0.026 [+0.010, +0.049] | +0.010 [−0.001, +0.022] | +0.018 [+0.009, +0.028] |
| H3: BM-Case2 (8 fixed + 2 predicted) vs Set B (8) + 2 neighbours of its peak | Confirmed | −0.331 [−0.372, −0.271] | −0.131 [−0.156, −0.111] | −0.181 [−0.204, −0.161] |
| H4: BM-Case2 (10 beams) vs local refinement (about 16 beams) | Confirmed | −0.021 [−0.035, −0.008] | −0.016 [−0.026, −0.008] | −0.030 [−0.041, −0.020] |

**Reading.**

- **H1.** The GPS model cut the beam-history model's loss by 44–69% and was the best model at every new scenario.
- **H3 and H4.** BM-Case2 with 10 of 64 beams (84% fewer than a full sweep) removed 90–96% of the loss of the same 10 beams spent on Set B plus the 2 neighbours of its strongest beam, and 51–66% of the loss of a local refinement of about 16 beams.
- **H2.** The camera did *not* transfer: adding it made the loss worse at all three scenarios, significantly at S32 (+34%) and S34 (+29%). The pre-registered rule had no "camera hurts" outcome, so the formal verdict is "inconclusive". It is reported as written and was not relabelled after the fact.

This result moved the project away from camera fusion and towards geometry and closed-loop behaviour.

### 5.1.3 v2: Known Sites, Unseen Sites and Adaptation (E1–E4)

- **E1, known site.** The transformer (beam history + GPS) beat sample-and-hold at every site and horizon (16 of 16 cells). It beat a gradient-boosting baseline clearly only at S9, the site where beams move fastest; the boosting baseline was not tuned. Open loop, a 4-beam shortlist lost only 0.006–0.014 dB at 0.1 s, but that history needs a full sweep, so the 94% saving is an upper bound.
- **E2/E2b, unseen site without adaptation.** With 7 training sites, the leave-one-site-out model beat hold in 85 of 96 site × horizon × K cells and was worse in none. A gap to a site-trained model remained, largest at S9 (up to 6.1 dB at K = 1, 2 s).
- **E3, model changes.** Angle-aware tokens, an expected-dB loss and stronger regularisation each failed the adoption rule. The expected-dB loss helped where beams are flat and hurt at S9.
- **E4, adaptation.** Fine-tuning on two drives per scenario (8–91 s of driving per site) helped at 7 of 8 sites and hurt none, closing 0.1–2.5 dB of loss at K = 1, 1 s. Fine-tuning on a single drive could hurt (up to 0.45 dB at S5), so two drives are recommended.

### 5.1.4 Closed-Loop Deployment Replay (E5)

With INT8 models on the CPU, a served-beam history and 555 held-out drives, the fine-tuned model sweeping its top 3 or 5 beams beat hold + local sweep at the same K at **all 8 unseen sites** (22 of 24 cells better, none worse). At K = 3 the loss was 0.05 dB against 5.44 dB at S8/S9, and 0.02 dB against 0.21 dB at S34 (E5 uses exact measurement, C0; the C1 losses of the same model are in {tab:c1}).

Two caveats apply. First, that baseline never re-sweeps; a hold ±2 with a full sweep every 10 frames (17–18% overhead) reaches 0.017 dB at S34 and 0.51 dB at S8/S9 in a replay. Second, at K = 1 the beam-history model collapses in the closed loop (E5: 0.86–4.1 dB, against 0.08–0.49 dB open loop). Both caveats were then tested by pre-registered experiments (E7, E10).

### 5.1.5 Against Strong Baselines, and the Union Hybrid (E7, E8, E8b)

E7 asked whether the learned model is justified over strong non-learned tracking under realistic measurement (C1). {tab:c1} and {fig:c1} give the per-site losses at K = 3.

TAB c1 | Closed-loop mean loss (dB), realistic measurement C1, test drives, K = 3 unless stated (overhead of the K = 3 arms 5–11%).
| Site | Full sweep (noisy, 64) | Hold ±1 + refresh 10 | GPS tracker | Fine-tuned model | Union hybrid |
| S1/S2/S31 | 0.51 | 1.46 | 0.75 | 0.76 | **0.50** |
| S3/S4 | 0.59 | 3.20 | 2.00 | 1.53 | 1.35 |
| S5 | 0.50 | 1.53 | 0.90 | 0.67 | **0.49** |
| S6 | 0.62 | 1.99 | 1.64 | 1.35 | 1.23 |
| S7 | 0.67 | 3.23 | 2.35 | 2.96 | 1.95 |
| S8/S9 | 0.51 | 3.60 | 1.26 | 0.65 | 0.59 |
| S32/S33 | 0.62 | 0.90 | 0.81 | 0.36 | **0.32** |
| S34 | 0.60 | 0.79 | 0.88 | **0.23** | 0.24 |

FIG c1 | figs/fig_c1_bars.png | Closed-loop loss per site under realistic measurement (C1), K = 3, against the noisy full sweep. | 6.3

**Model vs tracker: pre-registered rule not met.** At K = 3 under C1, the model was practically better than the self-calibrating GPS tracker at 4 sites (S3/S4, S8/S9, S32/S33, S34) by 0.45–0.65 dB. It was unresolved at 3 sites and worse at S7 (+0.61 dB). The rule "not worse at ≥ 6 of 8 sites" was therefore not met. Measured as gain over random beams (the tracker's loss reduction relative to sweeping 3 random beams, as a share of the model's reduction), the label-free tracker reached 64–105% of the model's gain at 7 of 8 sites: **most of the predictor's value is geometry**. By the pre-registered rule, the model was not worse than a hold that re-sweeps every 10 frames at 7 of 8 sites (one site unresolved; its point estimate is lower at all 8 in {tab:c1}), at about 40% of that hold's overhead.

**The union hybrid.** The pre-registered *fused* hybrid failed (E8): its prior was too strong, so it behaved like the tracker. The parameter-free *union* (the tracker's beam plus the model's top two) was first seen as context in E8. It was then confirmed in E8b on 26 unused drives (1,818 frames, pooled, C1):

- against the model: −0.12 dB, adjusted CI upper bound +0.05 dB (not worse);
- against the tracker: −0.49 dB (Holm p = 0.0004, better).

It is the recommended default policy.

**The reference itself is noisy.** With 1 dB measurement error, a full 64-beam sweep loses 0.50–0.67 dB, because the argmax over many near-tied beams often picks the wrong one. With 3 beams the union hybrid matches it at S5 and S1/S2/S31 (within 0.01 dB) and is below it at S32/S33 and S34 (0.32 and 0.24 against 0.62 and 0.60 dB). This comparison is descriptive and was not tested.

### 5.1.6 Exposure Bias (E10)

{fig:expbias} compares each site's K = 1 loss with true past beams (open loop) and with the model's own served beams (closed loop).

- With genie histories the model's K = 1 loss is below 0.3 dB at 6 sites. In the closed loop it is 0.86–4.2 dB (E10; E5 measured 0.86–4.1 dB on its own replay).
- A GPS-only model trained with the same recipe has no beam input, and its open- and closed-loop losses coincide.
- The pre-registered diagnosis held at all 8 sites: better than the GPS-only model open loop, not better closed loop.
- Neither remedy met the mitigation rule. Histories perturbed with the empirical error distribution did not. DAgger [@ross] (3 rounds) was practically better at K = 1 at 5 sites but regressed at K = 3 at S8/S9 (+0.64 dB).

The practical rule that follows: **never run a beam-history predictor at K = 1**. Sweep K ≥ 3, or use a memoryless model.

FIG expbias | ../v2/figures/exposure_bias_k1.png | Exposure bias (E10, C0): K = 1 loss with true past beams (hollow) and with the model's own served beams (filled). Left: the fine-tuned model (ft_2, beam history + GPS); right: the GPS-only model trained with the same recipe (gps_2). | 6.3

### 5.1.7 A Shortlist with a Coverage Guarantee (E11)

Coverage means the swept set contains a beam within 1 dB of the best ({fig:conformal}).

- Fixed K = 3 covers between 24% (S7) and 97% (S32/S33) of frames.
- Adaptive conformal inference with an audit sweep every 20 frames reached its target minus 2 points at all 8 sites, for both 90% and 95% targets, so the validity rule was met.
- It used 1.1–3.9 times the beams of the cheapest fixed K with the same coverage, so the efficiency rule failed (3 of 8 sites).
- Split conformal without updates drifted (S5: 0.76 for a 0.90 target).

One amendment is disclosed: calibrating in the K = 3 loop under-covered, so calibration was moved to the K = 1 loop after the smoke run. The conformal shortlist is therefore a safety layer that escalates at weak sites, not a default.

FIG conformal | ../v2/figures/conformal_coverage.png | Coverage per site: fixed K = 3 against the adaptive conformal shortlist (target 90%), with the share of beams the shortlist measures. | 6.3

### 5.1.8 Cost in 3GPP Units (E9)

E9 assumed FR2 μ = 3 and one symbol per receive beam ({eq:airtime}).

- **Airtime.** A full 64-beam sweep every 100 ms costs 0.57% of airtime per UE; the union hybrid at K = 3 costs 0.035%.
- **Uplink.** Judged by net spectral efficiency with network-side SRS sweeps, the union hybrid beats a per-UE full sweep from 16 UEs per cell at a 100 ms period, and from 4 UEs at 20 ms.
- **Downlink.** In the downlink, one shared SSB/CSI-RS sweep serves every UE and is hard to beat.
- **Network-side model, position quality.** Running the model in the network with Release 17 positioning is "supported with a loss". A 100 ms position delay is tolerated. Independent noise of 0.5 m per axis per fix costs the hybrid 0.45 dB (the model alone 1.0 dB), because velocity is taken from successive fixes, so positions must be filtered. A constant 1 m bias costs about 0.1 dB.

The delay budgets come from a post-hoc corrected analysis (amendment 2), disclosed with the original.

### 5.1.9 Robustness and Alternatives (E6b, E12, E13)

**Spatial grouping and session shift (E12).** With every base station within 200 m held out together (5 grouped sites, 389 drives, C1), the union hybrid stayed better than the model alone (−0.11 dB, Holm p = 0.0004) and than the tracker (−0.51 dB). Per site, the differences to the original were within ±0.16 dB but mostly unresolved, so the per-site equivalence rule failed (1 of 5). The leave-one-site-out base model alone moved by up to ±1 dB with the training mix; fine-tuning and the tracker absorbed this. A hybrid adapted on one recording session was not worse on another session at 3 of 4 sites.

**BM-Case2 with a fixed Set B (E13).** A model that sees GPS and the observed powers of a fixed, always-measured Set B (every 8th beam) never reads its own served beams, so it is free of exposure bias by construction. Its closed-loop loss equals its open-loop loss at every site; at S8/S9 at K = 1 it is 0.26 dB, against 4.2 dB for the beam-history model. It added value over the same Set B at 7 of 8 sites (pre-registered rule met), by 0.18–0.69 dB at 6. At 11.5 beams per frame it matched the union hybrid at only 4 of 8 sites (rule not met). At about 11 beams, all learned policies converge (within 0.12 dB at 7 of 8 sites). The union hybrid reaches most of that loss with 3.6 beams.

**Drift monitor (E6b).** An earlier version, E6, was invalid because its stand-in degraded models had been trained on the site's own drives. In E6b, a loss-window monitor caught a simulated 30° calibration fault at 6 of 8 sites, exactly the threshold. At one of them the fault had lowered the loss, so it genuinely rescued 5, at 13–19 points of extra overhead. It ships as an opt-in, off by default.

## 5.2 Comparison with the Objectives

{tab:objectives} compares the results with the objectives set in Section 1.4.

TAB objectives | Results against the objectives of Chapter 1.
| Objective | Criterion | Result | Status |
| O1 Learned predictor | Beat persistence; match or beat LSTM on identical inputs | +31 points top-1 over persistence (S9, 1 step); tied with LSTM on beam history, ahead on sensing inputs at 5 steps (5/5 folds); on S32–S34 the LSTM was worse than the transformer on beam history at 1 step at all three scenarios (secondary, uncorrected tests) | Met |
| O2 Unseen sites | Adapted model beats hold + local sweep at equal K at ≥ 6 of 8 sites | 8 of 8 sites (22 of 24 cells better, none worse); 2-drive adaptation helps 7 of 8 sites, hurts none | Met |
| O3 Honest closed-loop evaluation | Closed loop under C0 and C1 against strong baselines, pre-registered | 13 pre-registered experiments; the learned model alone is **not** better than the GPS tracker in general (rule not met); the union hybrid is confirmed better than both | Met as an evaluation; it changed the recommended design |
| O4 Overhead in 3GPP units | K ≤ 5 (≥ 92% of beams not measured); airtime quantified | K = 3: 95.3% of beams not measured; 0.035% vs 0.57% airtime per UE; prediction pays from 16 UEs per cell (uplink, 100 ms) | Met, with the finding that it pays at scale, not per link |
| O5 Deployability | < 1 MB model, < 5 ms decision, exact parity, tests, container | 328 KB; 1.07 ms median; parity 13 of 13; 374 tests; Docker image | Met |

The most important difference from the plan is in O3. The project set out to show that a learned transformer is the right beam predictor. The evidence shows that geometry captures most of the value, and that the learned model earns its place as a partner to geometry, not as a replacement for it.

## 5.3 Economic Analysis

This section costs the predictor as it would be deployed in a mobile network (Sections 5.3.1–5.3.3). The cost of building the prototype is given separately in Section 5.3.4.

### 5.3.1 Bill of Materials

The predictor is a software policy: it chooses which of the base station's existing beams to measure. A deployment therefore adds no radio hardware, and its bill of materials is what an operator adds to an existing mmWave cell ({tab:bom}).

TAB bom | Bill of materials for deploying the predictor at one base-station site.
| Item | Quantity | Cost | Note |
| mmWave base station with a 64-beam codebook | 1 per site | Already in place | Only the choice of beams to measure changes |
| UE position at the network (NR positioning or GPS reports) | Per UE, every decision | Existing NR positioning | E9: a 100 ms position delay is tolerated; noisy fixes must be filtered. Its signalling load was not costed |
| Site model (INT8 ONNX) with its LCM sidecar | 1 per site | 328 KB of storage | Refused outside its scope |
| Calibration and adaptation drives | 2 per scenario | 8–91 s of driving per site | Drives recorded with full sweeps and GPS; used for the calibration and a 200-step fine-tune |
| Inference compute | About 1 ms of CPU per decision per UE | About 1 CPU-second per second for 100 UEs decided every 100 ms | Median 1.07 ms, 95th percentile 1.83 ms on the laptop CPU, one request at a time; no GPU |
| Beam-prediction service (Docker image) | 1 | Open-source software | A network deployment must add authentication and encrypted transport |

### 5.3.2 Cost–Benefit Analysis

**Costs of deployment.**

- **One-off, per site:** two drives per scenario recorded with full sweeps and GPS (8–91 s of driving), a calibration on the first drive and a 200-step fine-tune; one 328 KB model with its sidecar.
- **Running, per UE:** about 1 ms of CPU per decision; position reports; and full-sweep fallbacks when the history or inputs are missing. The fallbacks are already included in the union hybrid's 3.97 beams per decision on average and in its 0.035% airtime.
- **Optional layers:** the drift monitor adds 13–19 points of overhead while it is active, and the conformal shortlist adds an audit sweep every 20 frames. Both are opt-in and not part of the default.
- **Beam loss:** under realistic measurement, the union hybrid at 3 beams loses 0.24–1.95 dB ({tab:c1}). It matches or beats the noisy full sweep's loss at 4 of 8 sites and is above it at the other 4, most at S7 (1.95 against 0.67 dB).

**Benefits of deployment.** The benefit is the airtime freed for data.

- Per UE, a full sweep every 100 ms costs 0.57% of the airtime, the union hybrid 0.035%: a 16-fold reduction.
- At 16 UEs per cell, that is about 9.1% of the airtime for exhaustive sweeps against about 0.57% with the hybrid.
- E9 shows that, after charging the hybrid for its extra beam loss, net spectral efficiency favours the hybrid from 16 UEs at 100 ms and from 4 UEs at 20 ms in the uplink.
- In the downlink, a shared broadcast sweep already amortises the cost across UEs, so the benefit there is small.

**Balance.** For a single link, the saving (0.57% of airtime per UE at 100 ms) is small and is bought with some beam loss, so prediction does not pay per link. It pays where sweeps are per UE and numerous: in the uplink, from 16 UEs per cell at a 100 ms period and from 4 UEs at 20 ms. Against this, the one-off cost per site is two short drives per scenario and the running cost is about 1 ms of CPU per decision, with no hardware cost. A cost in rupees would need operator prices for drive tests, compute and spectrum, which were not available, so the analysis is stated in airtime, compute and driving time.

### 5.3.3 Resource Utilisation

TAB resources | Resource utilisation in deployment and during the build.
| Resource | In deployment (per site) | During the build |
| Compute | About 1 ms of CPU per decision per UE (INT8); no GPU | Laptop RTX 4060 GPU, at most 3 concurrent training jobs (never 2 image fine-tunes at once); batched multi-seed engine, 8.3× per replica; about 80% CPU load cap during long runs |
| Memory and storage | 328 KB model per site; process memory not measured | Runs sized against the Windows commit limit (about 39.8 GB); Docker's WSL VM holds about 2 GB while running; raw data kept outside the repository |
| Radio resources | 0.035% of airtime per UE for beam measurement (K = 3, 100 ms), against 0.57% for a full sweep | None: recorded data were replayed |
| Site data | Two drives per scenario | 13 DeepSense 6G scenarios, 626 drives |
| Effort | A calibration and a 200-step fine-tune per new site | 194 commits; about 25,800 lines of Python; 296 test functions |

### 5.3.4 Cost of Building the Prototype

Building the prototype cost about ₹310 of electricity ({tab:buildcost}); otherwise it was the student's time. The software approach avoided buying 60 GHz hardware and sensors and running field drives. The price of that choice is that results are replayed, not measured over the air (Section 6.3).

TAB buildcost | Cost of building the prototype (indicative; INR).
| Item | Quantity | Cost to the project | Note |
| Laptop (Core i5-12450HX, RTX 4060 8 GB, 24 GB RAM) | 1 | ₹0 | Already owned; no cost to the project |
| DeepSense 6G dataset | 13 scenarios | ₹0 | Free for research, CC BY-NC-ND 4.0 |
| DeepMIMO dataset | 1 scenario | ₹0 | Free |
| Software (Python, PyTorch, ONNX Runtime, FastAPI, Docker Desktop, git, MLflow) | — | ₹0 | Open source or free for personal and educational use |
| Code hosting (GitHub repository) | 1 | ₹0 | Free tier |
| Electricity for compute | ≤ 39 kWh | ≤ about ₹310 | Upper bound for the heaviest week: 7 days (4–10 Nov) at full load × 230 W (assumed adapter rating) × ₹8/kWh (assumed tariff). The short Phase 1 runs (28–30 Sep) are not included |
| Paid cross-dataset access (IEEE DataPort subscription) | — | Not purchased | Would have enabled external validation |
| Radio hardware (60 GHz phased arrays, sensors) | — | Not needed | Replay of public measurements replaces a field testbed |
| **Total cost to the project** | | **About ₹310** | Electricity only |

## 5.4 Comparison with Existing Solutions and Standards

### 5.4.1 Alignment with 3GPP

TAB std | Mapping of the 3GPP AI/ML beam-management framework (TR 38.843) to this project.
| 3GPP element | Implemented as |
| BM-Case1 (spatial, Set B → Set A) | MLP over Set-B profiles, Scenario 9 ({tab:case1}) |
| BM-Case2 (temporal) | Beam-history + GPS predictor in closed loop (E5, E7, E8); fixed-Set-B form (E13) |
| KPIs: top-K, L1-RSRP difference, 1 dB margin | Primary dB loss, top-K and within-1 dB on link frames |
| Overhead / reference-signal resources | Beams per decision; RS symbols and airtime in μ = 3 numerology (E9) |
| Measurement and reporting | C1: 1 dB error and L1-RSRP quantisation (1 dB absolute, 2 dB differential, 30 dB range) |
| Data collection | Registry and data cards with hashes |
| Model training and generalisation | Leave one site out + 2-drive adaptation; spatial grouping (E12) |
| Inference location (UE- vs network-side) | Network-side with Release 17 positioning: supported with a loss (E9) |
| Performance monitoring | Loss-window monitor (E6b), opt-in |
| Life-cycle management, fallback | LCM sidecar, applicability check, fallback ladder to non-AI operation |

### 5.4.2 Comparison with Published Results

Direct numerical comparison is limited because splits, metrics and loop conditions differ. Within those limits:

- **3GPP simulation studies.** For temporal prediction, the case studied here, the company evaluations summarised in [@xue_std] show small or negative AI gains in simulation (one company: 81.6% against 78.3% top-1; another: 56.35% against 63.25%); the large gains (one company: 0.36 dB against 4.22 dB L1-RSRP difference) are for spatial prediction. Under realistic measurement in a closed loop on real drives, this project's union hybrid loses 0.24–1.95 dB at 3 beams, against 0.79–3.60 dB for hold with periodic refresh and 0.50–0.67 dB for a noisy full sweep of all 64 beams. The real-world gap between AI and a good non-AI method is therefore smaller than the simulated one, but it is present.
- **Top-1 accuracy.** The GPS model's 47–49% top-1 on Scenarios 32–34 lies within the loose 0.39–0.65 range of published results with sequence- or segment-grouped splits, on related but different tasks [@beamguard; @orimo_vtc; @jiang_cv]. Higher published numbers come from random or sample-level splits [@amber; @bev].
- **Geometry.** The finding that geometry carries most of the value agrees with the strong GPS-only results of [@tian] (42 k parameters, DBA 0.743 against 0.784 for 55 M) and with [@arnold_dt], where a GPS line-of-sight baseline reached 77.1% against 86.3% top-1 for the coarse (L1) beam and an untrained digital twin beat the learned model (DBA 0.90 against 0.87). This project quantifies it in the closed loop (64–105% of the gain at 7 of 8 sites).
- **Camera.** The harm from adding the camera at new scenarios agrees with [@orimo_icaiic], where adding the camera lowered top-1 on Scenario 33 (with the same frame's full sweep as an input, an easier task).
- **New measurements.** In the search described in Section 2.1, no prior study measured exposure bias in closed-loop beam prediction, a coverage guarantee with audit sweeps, or the break-even in UEs per cell. These are this project's own measurements.

POBOX PO4 Investigation of complex problems: results of a confirmatory test and 13 pre-registered experiments are analysed with drive-level statistics, compared with the objectives, costed and compared with the standard and the literature (Sections 5.1–5.4).
