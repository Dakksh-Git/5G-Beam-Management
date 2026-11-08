# Exploratory results after the confirmatory test (2026-11-08)

None of this is pre-registered. Every experiment here was designed after the confirmatory verdict
(`docs/CONFIRMATORY_RESULTS.md`), and none of it changes that verdict.
* p-values are pass-level sign-flip tests, uncorrected.
* CIs are 95% bootstraps over whole drive passes.
* The queue is run by `outputs/supervisor.ps1`.

## 1. Random-split control: how much a leaky split inflates beam-prediction scores

**Question.** Most published DeepSense results split frames at random (`docs/RESEARCH_NOTES.md`
§5). With overlapping 8-frame windows, a random split puts neighbouring windows of the same drive
on both sides. How much does that inflate scores, compared with our pass-grouped split?

**Design.**
* `tf_gps` and `tf_beam` are retrained with `crossval.py --split random`: window-level 5-fold,
  and a random inner selection split.
* Everything else matches each scenario's reference run: the same recipe and the same
  epoch-budget grid.
* Every window is held out exactly once under both schemes, so each frame has one prediction per
  scheme. The table reports the per-frame difference, random minus grouped, with seeds averaged.
* Script: `scripts/split_inflation.py`. Runs: `outputs/run_split_control.ps1`. Results:
  `outputs/split_control/split_inflation.json`.

**Inflation, random − grouped.** Top-1 is in points on all frames. dB loss is on link frames, where
negative means the random split looks better.

| Scenario (drives) | h | GPS top-1 (pts) | Beam top-1 (pts) | GPS link dB | Beam link dB |
|---|---|---|---|---|---|
| S9 (136) | 1 | +0.4 [-0.2, +1.0] (n.s.) | +0.2 [-0.4, +0.8] (n.s.) | -0.027 [-0.057, +0.004] (n.s.) | -0.005 [-0.012, +0.002] (n.s.) |
| S9 (136) | 5 | +0.9 [+0.1, +1.6] | +0.4 [-0.3, +1.1] (n.s.) | -0.088 [-0.152, -0.024] | -0.043 [-0.063, -0.024] |
| S31 (52) | 1 | +0.2 [-0.3, +0.6] (n.s.) | +0.4 [-0.4, +1.1] (n.s.) | +0.001 [-0.002, +0.004] (n.s.) | -0.013 [-0.022, -0.004] |
| S31 (52) | 5 | +0.4 [-0.1, +0.9] (n.s.) | +2.4 [+1.6, +3.4] | -0.003 [-0.007, -0.000] (n.s.) | -0.041 [-0.065, -0.019] |
| S34 (31) | 1 | +1.5 [+0.3, +3.0] | +2.5 [+0.6, +4.3] | -0.008 [-0.014, -0.003] | -0.025 [-0.033, -0.016] |
| S34 (31) | 5 | +5.7 [+2.4, +10.3] | +9.8 [+6.7, +13.1] | -0.043 [-0.070, -0.021] | -0.207 [-0.251, -0.165] |
| S33 (18) | 1 | +1.0 [-0.2, +2.3] (n.s.) | +2.7 [+0.7, +5.7] | -0.020 [-0.039, -0.005] | -0.046 [-0.105, -0.013] |
| S33 (18) | 5 | +3.9 [+1.5, +7.0] | +7.4 [+5.9, +9.4] | -0.067 [-0.177, -0.006] | -0.239 [-0.399, -0.138] |
| S32 (15) | 1 | +0.7 [-0.7, +2.4] (n.s.) | +4.1 [+2.0, +6.5] | -0.007 [-0.018, -0.001] | -0.089 [-0.174, -0.047] |
| S32 (15) | 5 | +4.7 [+2.0, +7.6] | +10.2 [+6.2, +15.2] | -0.079 [-0.221, -0.018] | -0.341 [-0.536, -0.235] |

**The random split also distorts the comparison between models** (GPS − beam, link dB loss):

| Scenario | h | Grouped split | Random split | GPS advantage hidden |
|---|---|---|---|---|
| S31 | 1 | -0.028 [-0.041, -0.015] | -0.014 [-0.026, -0.003] | 50% |
| S31 | 5 | -0.071 [-0.101, -0.042] | -0.033 [-0.049, -0.016] | 54% |
| S34 | 1 | -0.050 [-0.064, -0.037] | -0.033 [-0.043, -0.025] | 34% |
| S34 | 5 | -0.257 [-0.304, -0.215] | -0.093 [-0.109, -0.079] | 64% |
| S33 | 1 | -0.066 [-0.122, -0.027] | -0.039 [-0.050, -0.030] | 41% |
| S33 | 5 | -0.254 [-0.337, -0.186] | -0.083 [-0.111, -0.061] | 67% |
| S32 | 1 | -0.172 [-0.305, -0.100] | -0.091 [-0.168, -0.051] | 47% |
| S32 | 5 | -0.469 [-0.737, -0.325] | -0.206 [-0.352, -0.125] | 56% |

On S9, beam history beats GPS under both splits (+1.16 vs +1.14 dB), and the split barely matters.

### What it shows

1. **Inflation grows as the number of drives shrinks.**
   * S9 has 136 drives and shows almost none.
   * S31 has 52 and shows little.
   * S34 (31), S33 (18) and S32 (15) show significant inflation, up to +10 points of top-1 at
     5 steps.
   * With few drives, a random split lets the model memorise drive-specific trajectories that
     reappear on the test side.
2. **The beam-history model profits most.**
   * At 5 steps, a random split roughly halves its dB loss on S32-S34 (0.36-0.63 → 0.16-0.29 dB).
   * Its windows overlap the test target's own history, so neighbouring windows almost give away
     the answer.
   * GPS gains much less.
3. **So a random split hides 34-67% of GPS's real advantage over beam history.** The sign
   never flips here, but the ranking of models, which is what a paper concludes from, is
   distorted along with the absolute scores.
4. **Implication for the literature comparison** (`docs/RESEARCH_NOTES.md` §1):
   * Published random-split numbers on the small DeepSense scenarios are optimistic.
   * The optimism is largest for history-based models and long horizons.
   * It is not a constant offset, so it cannot be corrected after the fact.

To our knowledge (search of 2026-11-07, §5 of the notes), this has not been measured for beam
prediction before.

## 2. S9 small-data camera test: is the camera's failure on S32-S34 a data-size effect?

First result: the single-frame camera classifier, trained with the full cross-fitting pipeline on
only **12** S9 training drives, still reaches **56.3%** held-out top-1. It reached **59.5%** with
all 109 drives. On S32-S34, with 12-25 training drives, it reaches about 29-46%. Cutting S9 to
S32's size costs the camera only about 3 points, so the camera's failure on the new scenarios is
mainly about the scenes, not the amount of data. The sequence-model results at 12, 25 and 50
drives follow.

**Sequence models at 12, 25, 50 and all 109 drives** (`scripts/s9_small_data.py`, output
`outputs/s9_small/s9_small_data.json`). Validation folds are the same at every size, so the
frames pair across sizes. Link-frame dB loss, camera-only (`tf_image_camprob`) minus beam history
(`tf_beam`):

| Drives | h = 1 | h = 5 |
|---|---|---|
| 12 | -0.349 [-0.398, -0.304] | -0.664 [-0.760, -0.575] |
| 25 | -0.184 [-0.214, -0.156] | -0.545 [-0.631, -0.461] |
| 50 | -0.097 [-0.115, -0.079] | -0.360 [-0.451, -0.279] |
| full (109) | -0.059 [-0.073, -0.045] | -0.252 [-0.307, -0.201] |

Top-1 (h = 1) for each model at each size:

| Drives | GPS | Beam history | Camera | All (incl. camera) |
|---|---|---|---|---|
| 12 | 30.3% | 43.9% | 50.3% | 45.6% |
| 25 | 32.7% | 47.9% | 55.3% | 52.2% |
| 50 | 34.2% | 51.7% | 56.6% | 55.4% |
| full | 34.6% | 53.9% | 57.4% | 57.2% |

### What it shows

1. **On S9, the camera beats beam history and GPS at every training size and both horizons**
   (all p < 0.001).
2. **Its lead is largest with the least data.** It shrinks steadily from 12 to 109 drives,
   because beam history improves more with data than the camera does.
3. **So the small training sets of S32-S34 do not explain the camera's failure there.** At S32's
   size (about 12 drives) the camera is still S9's best input. The cause must lie in the new
   scenes themselves, for example the camera view, the lighting or the traffic. This test does
   not identify which.
4. GPS is the weakest input on S9 at every size, the reverse of S31-S34, where it is the best.
   The two site families differ in more than size.

## 3. Quantised L1-RSRP reports: P3/P4 under 3GPP-style reporting

**Question.** The confirmatory BM-Case2 result (P3, P4) used exact measured powers. A real UE
reports quantised L1-RSRP. Does the overhead result survive quantised reports?

**Design.**
* `crossval_case2.py --rsrp-quant` feeds every model input and every serving decision with
  quantised powers. The dB loss is still scored on the true power.
* Two schemes: `abs1` (1 dB absolute steps) and `diff2` (strongest beam absolute, the others as
  2 dB differential steps).
* The confirmatory contrasts are re-run under each scheme:
  * P3: `c2_rsrp_gps_k8@m2` vs `setb_now_k8@m2`, at the same 10 beams per step.
  * P4: `c2_rsrp_gps_k8@m2` vs `refine_now_k8@refine`, at 10 vs about 16 beams per step.
* The cost of quantisation is also measured per arm, quantised minus exact, on the same frames.
* S31-S34, h = 1 and 5.
* Script: `scripts/rsrp_quant_analysis.py`. Runs: `quant_s*` units in `outputs/run_unit.ps1`.
  Results: `outputs/rsrp_quant/rsrp_quant_analysis.json`.

**Contrasts.** Link-frame dB loss, learned minus baseline. Negative means the learned predictor
loses less.

| Scenario | Scheme | h | P3 quantised | P3 exact | P4 quantised | P4 exact |
|---|---|---|---|---|---|---|
| S31 | abs1 | 1 | -0.397 [-0.424, -0.371] | -0.289 [-0.312, -0.266] | -0.186 [-0.204, -0.165] | -0.031 [-0.047, -0.014] |
| S31 | abs1 | 5 | -0.402 [-0.429, -0.375] | -0.292 [-0.315, -0.270] | -0.189 [-0.209, -0.168] | -0.033 [-0.051, -0.015] |
| S31 | diff2 | 1 | -0.397 [-0.423, -0.369] | -0.289 [-0.311, -0.267] | -0.185 [-0.205, -0.165] | -0.031 [-0.047, -0.014] |
| S31 | diff2 | 5 | -0.402 [-0.429, -0.375] | -0.292 [-0.316, -0.270] | -0.190 [-0.209, -0.169] | -0.033 [-0.051, -0.014] |
| S32 | abs1 | 1 | -0.468 [-0.527, -0.376] | -0.331 [-0.372, -0.273] | -0.212 [-0.243, -0.170] | -0.021 [-0.035, -0.008] |
| S32 | abs1 | 5 | -0.433 [-0.505, -0.317] | -0.308 [-0.360, -0.222] | -0.172 [-0.213, -0.101] | +0.007 [-0.017, +0.051] (n.s.) |
| S32 | diff2 | 1 | -0.466 [-0.527, -0.372] | -0.331 [-0.372, -0.273] | -0.209 [-0.241, -0.168] | -0.021 [-0.035, -0.008] |
| S32 | diff2 | 5 | -0.427 [-0.502, -0.306] | -0.308 [-0.360, -0.227] | -0.166 [-0.208, -0.089] | +0.007 [-0.017, +0.053] (n.s.) |
| S33 | abs1 | 1 | -0.234 [-0.258, -0.214] | -0.131 [-0.155, -0.111] | -0.152 [-0.164, -0.141] | -0.016 [-0.026, -0.008] |
| S33 | abs1 | 5 | -0.213 [-0.236, -0.195] | -0.116 [-0.136, -0.101] | -0.132 [-0.147, -0.115] | -0.002 [-0.019, +0.020] (n.s.) |
| S33 | diff2 | 1 | -0.233 [-0.258, -0.213] | -0.131 [-0.155, -0.111] | -0.151 [-0.164, -0.140] | -0.016 [-0.026, -0.008] |
| S33 | diff2 | 5 | -0.212 [-0.232, -0.194] | -0.116 [-0.135, -0.100] | -0.131 [-0.146, -0.114] | -0.002 [-0.019, +0.020] (n.s.) |
| S34 | abs1 | 1 | -0.300 [-0.326, -0.275] | -0.181 [-0.204, -0.161] | -0.193 [-0.209, -0.180] | -0.030 [-0.042, -0.020] |
| S34 | abs1 | 5 | -0.284 [-0.313, -0.258] | -0.174 [-0.196, -0.153] | -0.178 [-0.196, -0.161] | -0.023 [-0.035, -0.011] |
| S34 | diff2 | 1 | -0.297 [-0.323, -0.272] | -0.181 [-0.204, -0.160] | -0.191 [-0.207, -0.176] | -0.030 [-0.041, -0.020] |
| S34 | diff2 | 5 | -0.284 [-0.313, -0.255] | -0.174 [-0.197, -0.153] | -0.177 [-0.197, -0.159] | -0.023 [-0.036, -0.011] |

**Cost of quantisation per arm.** Quantised minus exact link dB loss, range over the 16
scenario × scheme × horizon cells. Every cell is significant (p < 0.05).

| Arm | Exact loss (dB) | Quantised loss (dB) | Cost (dB) |
|---|---|---|---|
| `c2_rsrp_gps_k8@m2` (learned, GPS + RSRP) | 0.011-0.044 | 0.046-0.097 | +0.032 to +0.054 |
| `c2_rsrp_gps_k16@m2` | 0.006-0.024 | 0.041-0.083 | +0.034 to +0.059 |
| `c2_rsrp_k8@m2` (learned, RSRP only) | 0.016-0.127 | 0.051-0.262 | +0.033 to +0.136 |
| `setb_now_k8@m2` (Set B baseline) | 0.145-0.351 | 0.279-0.525 | +0.134 to +0.173 |
| `setb_now_k16@m2` | 0.024-0.054 | 0.156-0.205 | +0.128 to +0.151 |
| `refine_now_k8@refine` (refinement baseline) | 0.031-0.047 | 0.198-0.263 | +0.167 to +0.227 |

### What it shows

1. **P3 and P4 hold under both quantisation schemes in all 16 cells** (every CI excludes 0).
2. **The learned predictor's lead grows under quantisation.**
   * Quantisation costs the GPS + RSRP predictor only 0.03-0.05 dB.
   * It costs the non-learned baselines 0.13-0.23 dB. They choose the serving beam by comparing
     reported powers. A likely reason, not tested here: quantisation turns near-ties into exact
     ties.
3. **P4 gets stronger.** With exact powers, P4 was not significant at h = 5 on S32 and S33. With
   quantised reports it is significant in every cell (about -0.13 to -0.21 dB). So the extra
   beams refinement measures (about 16 instead of 10) buy much less once the reports are
   quantised.
4. **GPS matters more under quantisation.** GPS + RSRP vs RSRP-only grows from -0.003 to -0.083 dB
   (exact) to -0.004 to -0.165 dB (quantised), and is significant in every cell. When the
   power reports get coarser, the position input carries more of the decision.
5. **Caveat.** This is exploratory, two schemes only, and the noise-free quantiser has no
   measurement error. A Set B pattern mismatch between training and test (RESEARCH_NOTES
   follow-up 5) is not tested here.

## 4. Gated GPS + camera fusion: does a learned gate avoid the camera's harm?

**Question.** Early fusion with the camera (`tf_all_camprob`) was significantly worse than GPS alone
on S32 and S34 (confirmatory P2). Does late fusion with a learned per-sample gate keep the camera's
gain where it exists (S9) without that harm?

**Design.**
* `gate_gps_cam` has a GPS branch and a camera branch, each with its own auxiliary loss, plus a
  gate that weights them per sample.
* It uses the same folds, recipe, epoch-budget grid and camera features (`_camprob_oof_fold`) as
  the reference runs it is compared with:
  * S32-S34: the confirmatory runs.
  * S31 and S9: the v2g runs.
* Script: `scripts/gate_analysis.py`. Runs: `gate_s*` units in `outputs/run_unit.ps1`. Results:
  `outputs/gate/gate_analysis.json`.

**Gate minus the other models.** Link-frame dB loss (negative = the gate is better); top-1 in
points on all frames in brackets.

| Scenario | h | gate − GPS | gate − early fusion | gate − camera only |
|---|---|---|---|---|
| S34 | 1 | +0.010 [+0.005, +0.016] (−1.4 pts) | −0.008 (n.s.) (+1.3 pts) | −0.151 (+10.3 pts) |
| S34 | 5 | +0.028 [+0.007, +0.053] (−0.6 n.s.) | −0.030 [−0.052, −0.009] (+3.5) | −0.267 (+11.6) |
| S33 | 1 | +0.001 (n.s.) (+0.1 n.s.) | −0.009 [−0.016, −0.003] (+1.8) | −0.559 (+18.0) |
| S33 | 5 | +0.027 [+0.005, +0.057] (−0.2 n.s.) | −0.035 [−0.070, −0.007] (+2.0) | −0.762 (+18.9) |
| S32 | 1 | +0.008 (n.s.) (−0.3 n.s.) | −0.018 [−0.038, −0.008] (+2.8) | −0.175 (+11.2) |
| S32 | 5 | +0.061 [+0.028, +0.119] (−1.6) | −0.077 [−0.136, −0.041] (+4.5) | −0.397 (+12.1) |
| S31 | 1 | −0.005 [−0.009, −0.002] (+0.5 n.s.) | −0.002 (n.s.) (+0.7) | −0.025 (n.s.) (+3.4) |
| S31 | 5 | +0.001 (n.s.) (−0.1 n.s.) | +0.003 (n.s.) (+0.9) | −0.046 (+5.7) |
| S9 | 1 | −1.222 [−1.477, −0.979] (+22.8) | +0.000 (n.s.) (+0.2 n.s.) | +0.001 (n.s.) (+0.1 n.s.) |
| S9 | 5 | −1.368 [−1.649, −1.097] (+17.2) | −0.007 (n.s.) (+0.2 n.s.) | −0.004 (n.s.) (+0.5) |

### What it shows

1. **The gate follows the better branch at each site.**
   * On S9 it matches the camera models (57.4% top-1 at h = 1) and beats GPS by about 1.2-1.4 dB.
   * On S31-S34 it stays close to GPS, and beats camera-only by 3-19 points.
2. **It removes most of the early-fusion harm.** On S32-S34 it beats early fusion in every cell
   on top-1, and in 5 of 6 cells on dB loss.
3. **It does not fully match GPS alone on the new sites.**
   * It is significantly worse in dB loss in 4 of 6 cells: S34 at h = 1 and 5, S33 and S32 at
     h = 5 (+0.01 to +0.06 dB).
   * It is worse on top-1 in 2 cells (up to −1.6 points).
   * So on S32-S34 the camera still costs a little, even behind a gate.
4. **Reading.** The gate is the most robust single model across both site families. It is never
   far from the best model at any site. At a site like S32-S34, though, plain GPS is still best.
   This was designed after the confirmatory verdict, so it is a candidate for a future
   pre-registered test, not a claim.

## 5. Soft labels in the arXiv 2607.00936 form, with a label-smoothing control

**Design, fixed 2026-11-08 before any soft-label result** (RESEARCH_NOTES follow-up 4).

* **Question.** Does a power-informed soft target help beyond generic label smoothing, under our
  pass-grouped protocol?
* **Arms.** All arms use cross-entropy and the same models, folds, seeds and v2 recipe.
  * `hard`: one-hot targets (the reference).
  * `mix`: (1−λ)·one-hot + λ·softmax(P_dB / τ). CE on this target equals the paper's
    (1−λ)·L_hard + λ·L_soft (Eq. 9).
    * τ = 20/ln 10 = 8.686 dB, exactly the paper's T = 2 on linear power: the normalised square
      root of the power vector.
    * λ = 0.3. The paper only gives λ ∈ [0, 0.5) chosen by grid search, and does not report the
      value. We fix one value rather than search on the test folds.
  * `ls`: (1−ε)·one-hot + ε/64 with ε = 0.3. This is label smoothing with the same probability
    mass moved off the label as `mix`. It is the control: mix − ls isolates the power
    information.
* **Deviation from the paper.** The hard term is plain CE, not focal loss (α = 1, γ = 2).
  Changing it as well would confound the contrast.
* **Selection.** Epoch-budget selection uses hard CE in every arm, so only the training target
  differs. The existing `--soft-tau-db`-only mode keeps its old soft selection and is not used
  here.
* **Runs.**
  * `tf_gps` and `tf_beam`, h = 1 and 5, 5 folds × 3 seeds, on S31-S34.
  * Each scenario uses its reference epoch-budget grid.
  * Code: `--soft-mix` and `--label-smoothing` in `scripts/crossval.py`, implemented in
    `WindowBatches`. Tests are in `tests/test_crossval_pieces.py`, and a mutation check confirmed
    the mix test catches swapped weights.
  * Queue: `outputs/run_soft_labels.ps1`, with units in `outputs/run_soft_unit.ps1`. Results go
    to `outputs/soft_labels/s{n}/`.
* **Devices.** Each scenario's three arms share one device, so every contrast is within a
  device.
  * S31 runs on the GPU (3 units, the 3-GPU-job limit).
  * S32-S34 run on the CPU.
  * The `hard` arm is retrained on that device rather than reused from the reference runs.
* **Primary contrasts.** mix − ls and mix − hard, per scenario and horizon, on link-frame dB loss
  and top-1. Statistics are pass-level sign-flip tests and bootstrap CIs, as in the sections
  above. ls − hard is reported as context.
* **Reading rule.** A soft-label benefit is claimed only where mix beats *ls*, not merely hard.
* **Addition, 2026-11-08 ~15:40: S9.** S9 (the large-data site) was added after the design above
  but before any soft-label result had been analysed. No S31-S34 contrast had been computed; only
  run completion had been checked.
  * Same arms, λ, ε, τ, configs, horizons, folds, seeds and reading rule; S9's reference grid
    (10 20 40 80).
  * All three arms run on the GPU (3 units, the GPU-job limit) because the GPU was idle.
  * Launched by a second runner: `run_soft_labels.ps1 -Only s9_mix,s9_ls,s9_hard -NoCpuHold`.
    It holds only on commit headroom, because the CPU queue keeps CPU near 90%.
  * Results go to `outputs/soft_labels/s9/`. S9 is reported as its own scenario, not pooled with
    S31-S34.

### Results (2026-11-08, all 15 units finished; `scripts/soft_label_analysis.py`)

Outputs: `outputs/soft_labels/analysis_s9_31.json`, `outputs/soft_labels/analysis_s32_33_34.json`. Pass-level
bootstrap CIs and sign-flip p-values; dB is link-frame loss (lower is better), top-1 is over all frames.

* **Control check.** The retrained `hard` arm reproduces the reference runs bit-exactly on the GPU (S9, S31:
  difference 0.000 in all 16 cells). On the CPU (S32-S34) it differs from the GPU reference by up to
  ±0.57 top-1 points and ±0.011 dB (one cell at p < 0.05 of 24). That device and run noise is about the
  same size as every soft-label effect below.
* **Primary: mix − ls (40 cells: 5 scenarios × 2 horizons × 2 models × 2 metrics).**
  * 2 of 40 cells reach p < 0.05, about the 2 expected by chance.
  * S9 h5 `tf_beam` dB is −0.017 [−0.035, −0.002].
  * S33 h1 `tf_gps` dB is −0.0004.
  * Every mix − ls difference is within ±0.02 dB and ±0.4 top-1 points.
* **mix − hard and ls − hard.**
  * Small effects of mixed sign. Both smoothing variants move together, so the soft target adds nothing
    that plain label smoothing does not.
  * S9 h5: smoothing slightly hurts dB. ls − hard is +0.024 (`tf_gps`) and +0.011 (`tf_beam`).
  * S33 h5 `tf_beam`: smoothing slightly helps dB. mix − hard is −0.020 [−0.037, −0.008], ls − hard −0.017.
  * S33 h5 `tf_gps`: smoothing slightly hurts dB. mix − hard is +0.023.

### What it shows

* **Under the pre-registered reading rule, no soft-label benefit.** The power-informed target never beats
  label smoothing by more than chance, at any site, horizon or model.
* **Soft targets are not a lever here, with or without the power information.** Any effect of either
  smoothing form is ≤ 0.024 dB and inconsistent in sign. That is consistent with the dataset analysis
  (`outputs/research/dataset_ceiling.md`). On S31-S34 the second-best beam is within 0.5 dB of the best on
  ~99% of link frames, so the hard target is already effectively "soft" in dB terms.
* **Not reproduced: the paper's gain.** This does not reproduce the gain reported in arXiv 2607.00936 under
  our pass-grouped protocol. Our arm keeps plain CE rather than focal loss and fixes λ = 0.3 instead of
  grid-searching it (see Deviations), so this tests the soft-target idea, not the paper's exact recipe.
