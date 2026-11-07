# Confirmatory results: DeepSense 6G scenarios 32, 33, 34

The test was pre-registered in `docs/PREREGISTRATION_S32_S34.md` (commit 1f06795) before any model
was trained or scored on these scenarios. The runs finished on 2026-11-08 at 00:30
(`CONFIRM_EXIT 0` in `outputs/confirm.log`).

* Raw results: `outputs/confirm/s{32,33,34}_confirmatory.json` and
  `outputs/confirm/confirmatory_verdicts.json`.
* S31 development check: `outputs/confirm/s31_devcheck.json`.
* Recipe, configurations, metric, tests, Holm correction and decision rule are as frozen.
  The run-order changes are listed under [Deviations](#deviations-and-notes); none changes a
  computed number.

**Models.** All are transformers unless named `lstm_`, with 8 frames of history:

| Name | Input |
|---|---|
| `tf_beam` | beam history only |
| `tf_gps` | GPS only |
| `tf_image_camprob` | camera only, as cross-fitted ResNet-18 log-probs |
| `tf_all_camprob` | beam history + GPS + camera |

**Conventions.**
* dB loss is the loss of the served beam against the best measured beam.
* "Link frames" are frames whose strongest beam is at least 3 dB over the noise floor.
* CIs are 95% bootstraps over whole drive passes. p is a pass-level sign-flip permutation.

| Scenario | Passes | Note |
|---|---|---|
| S32 | 15 | Shares a base-station site with S33 (about 5 m apart) |
| S33 | 18 | |
| S34 | 31 | A separate site, about 70 m away |

## Verdict

| Hypothesis | Verdict | S32 | S33 | S34 |
|---|---|---|---|---|
| P1 GPS vs beam history | **CONFIRMED** | -0.172 dB (-69%) [-0.314, -0.102], p 0.0000 | -0.066 dB (-44%) [-0.122, -0.027], p 0.0007 | -0.050 dB (-44%) [-0.064, -0.037], p 0.0000 |
| P2 camera (+ beam history) on top of GPS | **INCONCLUSIVE** | +0.026 dB (+34%) [+0.010, +0.049], p 0.0020 | +0.010 dB (+12%) [-0.001, +0.022], p 0.1340, n.s. | +0.018 dB (+29%) [+0.009, +0.028], p 0.0002 |
| P3 BM-Case2 vs Set B sweep (10 beams each) | **CONFIRMED** | -0.331 dB (-96%) [-0.372, -0.271], p 0.0000 | -0.131 dB (-90%) [-0.156, -0.111], p 0.0000 | -0.181 dB (-92%) [-0.204, -0.161], p 0.0000 |
| P4 BM-Case2 (10 beams) vs refinement (~16 beams) | **CONFIRMED** | -0.021 dB (-59%) [-0.035, -0.008], p 0.0274 | -0.016 dB (-51%) [-0.026, -0.008], p 0.0003 | -0.030 dB (-66%) [-0.041, -0.020], p 0.0000 |

Horizon 1, link frames, dB loss, A − B. Negative means A is better. The percentage is relative to
B's mean loss. Holm-corrected over the four primaries per scenario. Every entry without "n.s." is
Holm-significant.

### What the verdict says

* **P1, GPS beats beam history: confirmed.** It holds in all three scenarios, including S34, the
  separate site, so it is not a single-environment result.
  * The GPS model cuts the beam-history model's loss by 44-69%.
  * It gains 7.5-13.4 points of top-1 at 1 step and 12-17 points at 5 steps.
  * It is the best model in every new scenario.
* **P3 and P4, BM-Case2 overhead: confirmed in all three.**
  * The model measures 8 fixed beams and adds its top 2 predictions (10 of 64 beams, 84% fewer
    than a full sweep).
  * This beats the same 10-beam budget spent on Set B plus neighbours of its peak, removing
    90-96% of that baseline's loss.
  * It also beats a local refinement that measures about 16 beams per step, removing 51-66% of
    its loss.
  * At 1 step the learned 10-beam scheme loses only 0.015-0.016 dB on link frames.
* **P2, the camera: formally inconclusive. The data point to the camera hurting.**
  * Adding beam history and the camera to the GPS model made the loss **worse** in all three
    scenarios. It was Holm-significant on S32 (+34%) and S34 (+29%), and not significant on S33
    (+12%, p = 0.13).
  * "Camera helps" needs a significant gain in 2 scenarios, and there is none.
  * "Adds nothing" needs P2's CI inside ±10% of the GPS loss in 2 scenarios. That fails
    everywhere: S33's CI [-0.001, +0.022] exceeds its ±0.008 band.
  * **The pre-registered rule has no "camera hurts" outcome**, so the formal label is
    inconclusive. This is reported as written and not relabelled after the fact. On the evidence,
    the S31 camera gain (-5%, p = 0.019) did **not** transfer, and the direction is harmful on
    both sites.
  * The secondaries agree:
    * Top-1 is significantly worse with the camera in all three scenarios at 1 step (-1.8 to
      -3.5 points) and at 5 steps (-2.7 to -8.4).
    * The dB loss is significantly worse in all three at 5 steps.
    * Late fusion, which is camera + GPS without beam history (exploratory, see below), is also
      worse than GPS alone in all three. So the harm is not only from the beam history that
      `tf_all` adds.
* **Site structure.** P1, P3 and P4 hold on S34 by itself, so none of the confirmed claims rests
  on the shared S32/S33 site alone. The camera's significant harm appears on S32 and on S34, one
  scenario from each site.

### S31 development check

`confirmatory_analysis.py --dev-check` reproduces the pre-registered S31 numbers:
* P1: -0.0277 dB, p 0.0001.
* P2: -0.0035 dB, CI [-0.0069, -0.0007].
* P3: -0.289 dB.
* P4: -0.031 dB, p 0.0017.

The analysis code therefore scores the development data exactly as before.

## Secondary results (pre-registered as secondary: reported, not corrected, not used for the verdict)

**dB loss, horizon 1, link frames** (A − B; 95% pass-bootstrap CI; n.s. = p ≥ 0.05, uncorrected)

| A − B | S32 | S33 | S34 |
|---|---|---|---|
| `tf_gps_conf` − `tf_beam_conf` | -0.172 [-0.304, -0.101] | -0.066 [-0.123, -0.028] | -0.050 [-0.064, -0.037] |
| `tf_all_camprob_conf` − `tf_gps_conf` | +0.026 [+0.011, +0.048] | +0.010 [-0.001, +0.022] (n.s.) | +0.018 [+0.009, +0.028] |
| `tf_image_camprob_conf` − `tf_gps_conf` | +0.183 [+0.100, +0.328] | +0.560 [+0.422, +0.699] | +0.162 [+0.106, +0.226] |
| `lstm_beam_conf` − `tf_beam_conf` | +0.093 [+0.041, +0.190] | +0.032 [+0.012, +0.056] | +0.021 [+0.012, +0.034] |
| `lstm_all_camprob_conf` − `tf_all_camprob_conf` | +0.068 [+0.032, +0.131] | +0.033 [-0.004, +0.084] (n.s.) | +0.023 [+0.009, +0.038] |
| `tf_gps_conf` − `persistence` | -0.060 [-0.088, -0.044] | -0.036 [-0.060, -0.011] | -0.034 [-0.043, -0.024] |
| `tf_beam_conf` − `persistence` | +0.112 [+0.048, +0.227] | +0.030 [-0.012, +0.095] (n.s.) | +0.017 [+0.005, +0.030] |
| `c2_rsrp_gps_k8@m2` − `setb_now_k8@m2` | -0.331 [-0.372, -0.273] | -0.131 [-0.156, -0.111] | -0.181 [-0.204, -0.160] |
| `c2_rsrp_gps_k8@m2` − `refine_now_k8@refine` | -0.021 [-0.035, -0.008] | -0.016 [-0.026, -0.008] | -0.030 [-0.041, -0.020] |
| `c2_rsrp_gps_cam_k8@m2` − `c2_rsrp_gps_k8@m2` | +0.004 [+0.002, +0.008] | +0.002 [-0.000, +0.004] (n.s.) | +0.002 [+0.001, +0.004] |
| `c2_rsrp_gps_k8@m2` − `c2_rsrp_k8@m2` | -0.035 [-0.058, -0.022] | -0.009 [-0.015, -0.005] | -0.003 [-0.006, -0.001] |
| `c2_rsrp_gps_k8@m1` − `oracle_persist_k8@m1` | -0.035 [-0.057, -0.023] | -0.023 [-0.032, -0.016] | -0.019 [-0.024, -0.014] |
| `c2_rsrp_gps_k16@m2` − `refine_now_k16@refine` | +0.006 [+0.003, +0.012] | +0.006 [+0.004, +0.008] | +0.003 [+0.002, +0.005] |

**dB loss, horizon 5, link frames**

| A − B | S32 | S33 | S34 |
|---|---|---|---|
| `tf_gps_conf` − `tf_beam_conf` | -0.469 [-0.730, -0.323] | -0.254 [-0.338, -0.186] | -0.257 [-0.303, -0.214] |
| `tf_all_camprob_conf` − `tf_gps_conf` | +0.138 [+0.080, +0.244] | +0.062 [+0.014, +0.127] | +0.058 [+0.038, +0.080] |
| `tf_image_camprob_conf` − `tf_gps_conf` | +0.458 [+0.273, +0.765] | +0.788 [+0.624, +0.960] | +0.294 [+0.222, +0.374] |
| `lstm_beam_conf` − `tf_beam_conf` | +0.033 [-0.039, +0.141] (n.s.) | +0.012 [-0.023, +0.044] (n.s.) | +0.034 [+0.001, +0.066] |
| `lstm_all_camprob_conf` − `tf_all_camprob_conf` | +0.012 [-0.018, +0.044] (n.s.) | +0.010 [-0.024, +0.035] (n.s.) | +0.072 [+0.045, +0.103] |
| `tf_gps_conf` − `persistence` | -0.490 [-0.898, -0.257] | -0.204 [-0.317, -0.085] | -0.250 [-0.335, -0.175] |
| `tf_beam_conf` − `persistence` | -0.022 [-0.182, +0.120] (n.s.) | +0.050 [-0.075, +0.234] (n.s.) | +0.007 [-0.058, +0.068] (n.s.) |
| `c2_rsrp_gps_k8@m2` − `setb_now_k8@m2` | -0.308 [-0.360, -0.225] | -0.116 [-0.135, -0.100] | -0.174 [-0.197, -0.153] |
| `c2_rsrp_gps_k8@m2` − `refine_now_k8@refine` | +0.007 [-0.018, +0.054] (n.s.) | -0.002 [-0.019, +0.020] (n.s.) | -0.023 [-0.036, -0.011] |
| `c2_rsrp_gps_cam_k8@m2` − `c2_rsrp_gps_k8@m2` | +0.013 [+0.004, +0.028] | +0.005 [-0.001, +0.011] (n.s.) | +0.006 [+0.003, +0.010] |
| `c2_rsrp_gps_k8@m2` − `c2_rsrp_k8@m2` | -0.083 [-0.129, -0.055] | -0.021 [-0.031, -0.013] | -0.009 [-0.012, -0.006] |
| `c2_rsrp_gps_k8@m1` − `oracle_persist_k8@m1` | -0.114 [-0.194, -0.065] | -0.058 [-0.085, -0.031] | -0.063 [-0.080, -0.047] |
| `c2_rsrp_gps_k16@m2` − `refine_now_k16@refine` | +0.020 [+0.008, +0.049] | +0.012 [+0.007, +0.018] | +0.009 [+0.007, +0.011] |

**Top-1 (points), horizon 1, link frames**

| A − B | S32 | S33 | S34 |
|---|---|---|---|
| `tf_gps_conf` − `tf_beam_conf` | +13.4 [+10.5, +18.0] | +8.7 [+6.3, +12.0] | +7.5 [+5.6, +9.5] |
| `tf_all_camprob_conf` − `tf_gps_conf` | -3.5 [-5.4, -1.9] | -1.8 [-2.7, -0.9] | -3.0 [-4.6, -1.6] |
| `tf_image_camprob_conf` − `tf_gps_conf` | -13.9 [-17.5, -10.6] | -20.3 [-25.1, -16.0] | -11.9 [-14.1, -9.4] |
| `lstm_beam_conf` − `tf_beam_conf` | -0.1 [-1.5, +1.3] (n.s.) | +0.3 [-1.2, +1.9] (n.s.) | -1.3 [-2.4, -0.2] |
| `lstm_all_camprob_conf` − `tf_all_camprob_conf` | -5.6 [-9.0, -3.7] | -3.3 [-5.9, -1.4] | -2.9 [-4.2, -1.7] |
| `tf_gps_conf` − `persistence` | +11.2 [+7.8, +13.3] | +9.7 [+7.5, +12.4] | +7.8 [+6.1, +9.6] |
| `tf_beam_conf` − `persistence` | -2.2 [-8.5, +1.5] (n.s.) | +1.1 [-3.2, +4.2] (n.s.) | +0.2 [-2.1, +2.8] (n.s.) |

**Top-1 (points), horizon 5, link frames**

| A − B | S32 | S33 | S34 |
|---|---|---|---|
| `tf_gps_conf` − `tf_beam_conf` | +16.8 [+13.4, +22.6] | +12.0 [+10.3, +14.1] | +14.5 [+11.7, +17.2] |
| `tf_all_camprob_conf` − `tf_gps_conf` | -8.4 [-13.8, -5.1] | -2.7 [-4.0, -1.5] | -4.4 [-6.1, -2.8] |
| `tf_image_camprob_conf` − `tf_gps_conf` | -16.1 [-21.6, -12.6] | -21.7 [-26.8, -17.3] | -12.5 [-15.4, -9.7] |
| `lstm_beam_conf` − `tf_beam_conf` | +1.2 [-1.9, +3.2] (n.s.) | +0.9 [-0.3, +2.2] (n.s.) | -0.7 [-1.8, +0.2] (n.s.) |
| `lstm_all_camprob_conf` − `tf_all_camprob_conf` | -0.1 [-0.9, +1.1] (n.s.) | -1.5 [-2.6, -0.5] | -3.4 [-4.7, -2.3] |
| `tf_gps_conf` − `persistence` | +20.3 [+16.2, +24.8] | +19.0 [+14.9, +23.9] | +19.0 [+12.2, +24.9] |
| `tf_beam_conf` − `persistence` | +3.5 [-2.1, +7.5] (n.s.) | +7.0 [+3.1, +10.6] | +4.5 [-0.7, +9.4] (n.s.) |

**Camera features.**

| | S32 | S33 | S34 |
|---|---|---|---|
| Leakage probe, half B − held-out top-1 (`_camprob_oof_fold`, mean over 5 folds) | -0.9 points | -2.8 points | -0.1 points |
| Single-frame camera classifier, held-out top-1 per outer fold | 0.29-0.43 | 0.30-0.42 | 0.29-0.46 |

The probe gaps are about zero, so there is no leakage from cross-fitting.

### Reading the secondaries

* **Beam history alone does not beat "keep the current beam".**
  * In top-1, `tf_beam` is not significantly different from persistence in any scenario at
    1 step.
  * In dB loss at 1 step it is worse on S32 (+0.112) and S34 (+0.017), and not significant on
    S33.
  * At 5 steps it is not significant in dB loss anywhere. This matches the TR 38.843 finding that AI gains over
  sample-and-hold are small at short horizons (`docs/RESEARCH_NOTES.md` §2).
* **GPS beats persistence everywhere.** The margin is 7.8-11.2 points of top-1 at 1 step and
  19-20 points at 5 steps.
* **Camera only is far weaker than GPS on the new sites.** Its loss is 3× (S32, S34) to 8× (S33)
  the GPS model's. On S9 the camera was the best single input. On S31 it was close to GPS.
* **The LSTM is worse than the transformer**, or not distinguishable from it, in every comparison.
* **BM-Case2 details.**
  * Adding GPS to the 8 measured beams helps in all three scenarios.
  * Adding the camera to it hurts slightly: +0.002 to +0.004 dB at 1 step, significant on S32
    and S34.
  * The learned M = 1 scheme beats the oracle-persistence M = 1 baseline everywhere.
  * At K = 16, local refinement beats the learned scheme by 0.003-0.006 dB at 1 step. With 16
    measured beams the refinement window already finds the peak.
  * At 5 steps, the learned 10-beam scheme is level with the 16-beam refinement on S32 and S33,
    and better on S34.

## Accuracy tables (pooled over all held-out frames, seeds averaged per frame)

Generated by `scripts/post_hoc_metrics.py` from the saved predictions. Top-1 matches the
confirmatory files. S9 and S31 are development scenarios under the same v2g recipe, shown for
context. Their models were selected with knowledge of those results.

**Horizon 1, all frames: top-1 / top-3 (%), link dB loss**

| Model | S9 | S31 | S32 | S33 | S34 |
|---|---|---|---|---|---|
| persistence | 22.7 / 48.7, 0.917 | 37.5 / 74.5, 0.155 | 38.8 / 75.3, 0.136 | 39.7 / 75.3, 0.119 | 39.4 / 77.7, 0.097 |
| tf_beam | 53.9 / 87.8, 0.217 | 45.7 / 83.6, 0.093 | 38.2 / 74.5, 0.248 | 41.3 / 75.0, 0.149 | 40.0 / 77.2, 0.114 |
| lstm_beam | 53.5 / 87.7, 0.233 | 46.0 / 83.8, 0.092 | 38.1 / 72.2, 0.341 | 41.8 / 73.9, 0.181 | 38.7 / 76.7, 0.135 |
| tf_gps | 34.6 / 64.0, 1.381 | 51.5 / 86.8, 0.065 | 48.1 / 85.8, 0.076 | 48.7 / 83.6, 0.083 | 47.1 / 86.2, 0.064 |
| tf_image_camprob | 57.4 / 90.8, 0.159 | 48.5 / 84.6, 0.085 | 36.6 / 72.2, 0.259 | 30.8 / 57.4, 0.643 | 35.4 / 73.9, 0.225 |
| tf_all_camprob | 57.2 / 90.9, 0.159 | 51.3 / 87.2, 0.061 | 45.0 / 82.9, 0.102 | 47.0 / 82.5, 0.093 | 44.4 / 84.1, 0.082 |
| lstm_all_camprob | 56.1 / 90.2, 0.172 | 50.5 / 86.7, 0.066 | 41.7 / 80.3, 0.170 | 44.7 / 78.8, 0.126 | 41.6 / 79.9, 0.105 |

**Horizon 5, all frames: top-1 / top-3 (%), link dB loss**

| Model | S9 | S31 | S32 | S33 | S34 |
|---|---|---|---|---|---|
| persistence | 1.9 / 3.2, 6.133 | 21.1 / 49.6, 1.648 | 28.1 / 56.7, 0.653 | 29.4 / 59.3, 0.349 | 23.5 / 52.7, 0.357 |
| tf_beam | 44.2 / 78.2, 0.537 | 42.0 / 78.9, 0.139 | 28.3 / 58.8, 0.631 | 35.3 / 65.5, 0.400 | 27.7 / 60.8, 0.364 |
| lstm_beam | 43.4 / 77.3, 0.593 | 41.9 / 79.4, 0.153 | 29.6 / 58.9, 0.664 | 36.1 / 66.8, 0.411 | 26.9 / 60.3, 0.398 |
| tf_gps | 33.4 / 61.4, 1.650 | 51.0 / 86.9, 0.069 | 42.4 / 78.9, 0.163 | 45.9 / 79.5, 0.145 | 41.5 / 80.4, 0.107 |
| tf_image_camprob | 50.2 / 86.0, 0.286 | 45.2 / 82.8, 0.116 | 28.7 / 57.1, 0.620 | 26.8 / 50.2, 0.934 | 29.3 / 61.7, 0.401 |
| tf_all_camprob | 50.4 / 85.6, 0.289 | 49.9 / 86.5, 0.066 | 36.3 / 72.8, 0.301 | 43.7 / 75.8, 0.207 | 37.5 / 74.5, 0.165 |
| lstm_all_camprob | 48.8 / 83.9, 0.332 | 48.9 / 85.7, 0.073 | 35.6 / 70.5, 0.312 | 42.3 / 75.5, 0.217 | 34.2 / 70.1, 0.237 |

**Why top-1 is only about 47-49% on the new sites, and why that is less bad than it sounds:**
* The codebook has 64 beams over 90° from a 16-element array, about 4× oversampled.
* In about 99% of link frames the 2nd-best beam is within 0.5 dB of the best.
* The GPS model's served-beam loss is 0.06-0.08 dB at 1 step.
* Misses more than 2 beams away are rare.

## Exploratory, not pre-registered (added after the results)

These come from `scripts/post_hoc_metrics.py` (commit 2342f06). It reads only the saved top-5
predictions, with no training, and does not alter any confirmatory number. The p-values are
uncorrected and no claim rests on them.

**3GPP Top-K/1 with additional measurement** (TR 38.843). The network measures the K predicted
beams and serves the strongest. GPS model, horizon 1. Each cell gives the share of frames where
the best beam is among the K measured (%), then the served-beam link dB loss.

| K | S9 | S31 | S32 | S33 | S34 |
|---|---|---|---|---|---|
| 1 | 34.6, 1.381 | 51.5, 0.065 | 48.1, 0.076 | 48.7, 0.083 | 47.1, 0.064 |
| 2 | 51.9, 0.671 | 76.5, 0.021 | 75.4, 0.028 | 72.2, 0.039 | 73.3, 0.025 |
| 3 | 64.0, 0.418 | 86.8, 0.010 | 85.8, 0.016 | 83.6, 0.016 | 86.2, 0.013 |
| 4 | 73.3, 0.295 | 92.4, 0.005 | 90.7, 0.011 | 89.9, 0.008 | 92.4, 0.008 |

Rel-19 reports up to 4 predicted beams. With K = 4, the new sites reach the best beam 90-92% of
the time at about 0.01 dB loss. This uses no full sweep: the model's input is GPS only.

**DBA score** (ITU 2022 challenge, K = 3, Δ = 5), horizon 1, all frames

| Model | S9 | S31 | S32 | S33 | S34 |
|---|---|---|---|---|---|
| persistence | 0.723 | 0.827 | 0.830 | 0.837 | 0.863 |
| tf_gps | 0.763 | 0.900 | 0.888 | 0.882 | 0.903 |
| tf_all_camprob | 0.930 | 0.901 | 0.874 | 0.879 | 0.889 |

**Not comparable to the challenge leaderboard** (best 0.716; 0.784 in TII's later paper). There,
the task is to identify the current beam from sensors with no beam history. Here, persistence
alone scores 0.83-0.86 on S31-S34. The numbers are shown so that nobody reads them as a ranking.

**Late fusion.** The camera-only and GPS-only models' probabilities are averaged with equal
weights, fixed before looking. Only the top 5 probabilities were saved, so the remaining mass is
spread uniformly (an approximation). Link frames.

| Comparison | h | S9 | S31 | S32 | S33 | S34 |
|---|---|---|---|---|---|---|
| late − tf_gps (dB) | 1 | -1.177 [-1.427, -0.947] | -0.004 [-0.011, +0.005] (n.s.) | +0.023 [+0.009, +0.040] | +0.043 [+0.024, +0.063] | +0.017 [+0.007, +0.029] |
| late − tf_gps (top-1 pts) | 1 | +22.3 [+19.9, +24.7] | +1.2 [-0.5, +2.9] (n.s.) | -2.8 [-4.5, -0.8] | -2.1 [-3.1, -1.2] | -1.9 [-3.2, -0.6] |
| late − tf_all_camprob (dB) | 1 | +0.046 [+0.030, +0.065] | -0.000 [-0.006, +0.008] (n.s.) | -0.004 [-0.022, +0.010] (n.s.) | +0.033 [+0.012, +0.056] | -0.002 [-0.010, +0.009] (n.s.) |
| late − tf_all_camprob (top-1 pts) | 1 | -1.3 [-2.2, -0.3] | +0.5 [-0.6, +1.5] (n.s.) | +0.7 [-0.9, +3.4] (n.s.) | -0.3 [-1.4, +0.7] (n.s.) | +1.1 [-0.0, +2.4] (n.s.) |
| late − tf_gps (dB) | 5 | -1.291 [-1.555, -1.043] | +0.001 [-0.006, +0.007] (n.s.) | +0.058 [+0.029, +0.116] | +0.098 [+0.040, +0.173] | +0.038 [+0.022, +0.057] |
| late − tf_gps (top-1 pts) | 5 | +16.7 [+14.4, +19.1] | +0.3 [-1.3, +2.1] (n.s.) | -3.9 [-6.3, -2.0] | -2.0 [-3.5, -0.6] | -1.0 [-2.0, -0.1] (n.s.) |
| late − tf_all_camprob (dB) | 5 | +0.070 [+0.036, +0.108] | +0.003 [-0.002, +0.009] (n.s.) | -0.080 [-0.159, -0.029] | +0.037 [+0.002, +0.075] (n.s.) | -0.020 [-0.038, -0.004] |
| late − tf_all_camprob (top-1 pts) | 5 | -0.9 [-2.0, +0.2] (n.s.) | -0.2 [-1.5, +1.2] (n.s.) | +4.6 [+1.7, +8.8] | +0.7 [-0.9, +3.4] (n.s.) | +3.3 [+2.3, +4.6] |

* **Camera + GPS is worse than GPS alone on all three new sites, with no beam history
  involved.** So P2's harm is not just an artefact of `tf_all` also adding beam history.
* **Late vs early fusion is mixed.** Late fusion is better than `tf_all` at 5 steps on S32 and
  S34. It is worse on S33 (significant at 1 step), where the camera-only model is weakest (8×
  the GPS loss), and on S9,
  where GPS is the weak input. An equal-weight average is the wrong rule when one input is much
  weaker. This argues for testing a learned gate, not for any fixed fusion rule.

## Deviations and notes

1. **Camera cross-fitting run order** (commits 6a952e0, be607a0).
   * *Plan:* S32's camera features in parallel with S33/S34's.
   * *Problem:* two image fine-tunes at once overflowed the 8 GB VRAM. The GPU paged over PCIe
     at 31 W while showing 100% utilisation, and S32 got about 16% of the GPU.
   * *Change:* the S32 chain was stopped and the fine-tunes were run one at a time, in the order
     S34, S32, S33. The camera half of the confirmatory chain (`outputs/run_confirm_camera.ps1`)
     ran each scenario as soon as its features existed.
   * *Effect on results:* none. The code and settings were unchanged, and S32's interrupted
     fine-tune was resumed with the same code, which the pre-registration does not count as a
     deviation.
   * *Integrity check: the planned check did not work.* `run_confirm_camera.ps1` was meant to
     hash each scenario's camera features before using them and to compare S32's against a
     later re-derivation. The hash files were never written, so the logged
     `S32_CAMPROB_REWRITE_IDENTICAL True` compares nothing and is not evidence. The cause was
     not established, because the script's own console output was not logged.
   * *What the record does show:* the re-derivation it guarded against never happened. The
     original chain was stopped before reaching S32. Each scenario's feature files were written
     once and never modified, and were written before that scenario's part b started:

     | Scenario | Feature files written | Part b started |
     |---|---|---|
     | S34 | 15:52:55 | 15:53:57 |
     | S32 | 18:26:34 | 18:26:38 |
     | S33 | 23:36:04 | 23:37:34 |

     The fine-tunes finished at the same times (`S{n}_OOF_FT_EXIT`). The SHA-256 hashes as they
     stand now are recorded in `outputs/confirm/camprob_hashes_after.txt`.
   * *Harmless warning:* S33 part b logged a numpy "invalid value encountered in subtract"
     warning while summarising (it shows up as `NativeCommandError` in `confirm.log`). Its exit
     code is 0, and the verdict reads the per-frame rescored files, not that summary.
2. **`probe_image_features.py`** (commit a5f17ee). The secondary leakage probe crashed on S32/S34
   because no frozen-ImageNet feature file exists for those scenarios. The frozen baseline
   (S9/S31 only) became optional. This changes no primary or secondary number other than letting
   the probe run.
3. **The P2 rule has no "camera hurts" outcome.** This was an omission in the pre-registration.
   The formal verdict stays "inconclusive". The harmful direction is stated beside it and is not
   used to relabel the verdict.
4. **The exploratory metrics** (Top-K/1, DBA, late fusion) were added after the results were
   known (commit 2342f06), following the literature review in `docs/RESEARCH_NOTES.md`. They are
   labelled exploratory and kept out of the verdict.
5. **Naming.** P2 is pre-registered as `tf_all_camprob` − `tf_gps`, so it adds beam history *and*
   the camera to GPS. "The camera" in P2 means that combination. The late-fusion comparison above
   is the cleaner camera-only contrast.

## Next (post-verdict, exploratory)

See `docs/RESEARCH_NOTES.md`, "Follow-ups". In order:
1. A random-frame vs pass-grouped split control. No beam-prediction paper measures this inflation.
2. A camera post-mortem: S9 subsampled to 15 and 31 passes, and gated fusion.
3. Soft labels in the 2607.00936 form, against a label-smoothing control.
4. Quantised RSRP inputs and a Set B mismatch.
