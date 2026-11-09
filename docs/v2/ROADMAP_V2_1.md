# v2.1 roadmap: from a working predictor to a defensible closed-loop study

Status: agreed 2026-11-09. Supersedes nothing in `docs/V2_CHARTER.md`; it extends phases 5-6 after the external
review. Every experiment below is pre-registered in `docs/v2/experiments/` before it runs, under the charter's rules
(matched controls, pass-level statistics, no claim before its control exists, exploratory numbers never cited as
results).

## 1. Why this roadmap exists

Two external-examiner reviews (`docs/v2/REVIEW_20261109.md`) found that the v2 engineering and statistics are
strong, but that the headline claims ran ahead of the evidence. Two follow-up reviews proposed enhancements: one
research-focused and one systems/standards-focused. This document turns all four into an ordered plan.

### 1.1 Findings that drive the plan (all reproduced by the lead unless marked)

| # | Finding | Evidence | Consequence |
|---|---|---|---|
| F1 | E1-E4 overhead is **open loop**: the model's input is the true past best beam, which needs a full sweep. | `pipeline/features.py:68` | Only closed-loop (E5-style) figures are achievable. Fixed in wording (77d5567). |
| F2 | E5's hold baseline **never re-sweeps**. Hold ±2 with a full sweep every 10 frames: S34 0.017 dB at 17.3%, S8S9 0.511 dB at 18.0%, tempe_s31 0.094 dB at 17.4%. | reviewer replay, reproduced exactly | E5's 8/8 win is against a weak bar. E7 adds re-sweeping baselines. |
| F3 | A memoryless **GPS geometric pointer** (first-pass calibration only) beats `ft_2` at K=1 at 5 of 8 sites and at az_s7 at every K. | reproduced (`geom.py`) | "K=1 fails for every strategy" was wrong (fixed). Geometry is a required baseline. |
| F4 | A label-free **self-calibrating tracker** beats `ft_2` at K=3 at 4 of 8 sites (exploratory). It uses the first-pass calibration, constant-velocity extrapolation and an online offset learned from the served sweeps. tempe_s31 0.098 vs 0.265 dB; S5 0.056 vs 0.098; S6 0.014 vs 0.067; az_s7 1.74 vs 2.18. It loses at S8S9 (1.10 vs 0.046), S34, S32+S33 and S3/S4. | reproduced (`physics_tracker.py`); gain explored after the fact | The strongest threat to the E5 story and the best research opportunity: errors are complementary across sites. |
| F5 | Many effects are below physical significance. At S31-S34 link SNR is low (median 4.7-5.7 dB including noise), 16-31 beams lie within 3 dB of the best, and NR L1-RSRP reports in 1 dB steps. | reviewer analysis (`snr.py`, `oversamp.py`) | Every new test declares a smallest effect of interest and runs under realistic measurement. |
| F6 | **DeepSense measures the uplink.** The BS phased array is the receiver and the car transmits quasi-omni. | DeepSense paper (arXiv 2209.07519); systems review | The faithful 3GPP mapping is a network-side model on SRS-like uplink sweeps (no UCI, no report quantisation). A UE-side Rel-19 mapping is a second, emulated case. |
| F7 | "94% fewer beams" is worth about 0.5% of airtime per UE at 10 Hz. Prediction pays with many UEs, short periodicities or per-UE uplink sweeps. | systems review (numerology arithmetic, TS 38.211) | Overhead must be reported in TR 38.843 units (E9). |
| F8 | K=1 collapses closed loop (open 0.08-0.49 dB, closed 0.86-4.1 dB): train-on-genie, deploy-on-served (exposure bias). | E5 `open_vs_closed` | Test the mechanism and a fix (E10). |

### 1.2 What the project will claim if the plan succeeds

1. **(E7)** Where, and by how much, a learned beam predictor beats strong non-learned closed-loop baselines on real
   60 GHz data, under exact and realistic (noisy, quantised) measurement, with practical-significance margins.
2. **(E8)** A physics-anchored hybrid (label-free geometric tracker + learned predictor) that is never worse than
   either component at the 8 unseen sites, and an estimate of how much of 60 GHz beam prediction is geometry.
3. **(E9)** When prediction pays in 3GPP terms: RS symbols, report bits, latency and spectral efficiency, under the
   network-side uplink mapping and a UE-side Rel-19 mapping, including the GPS latency and error it tolerates.
4. **(E10)** The first diagnosis and mitigation of exposure bias in predictive beam management.
5. **(E11)** A beam shortlist with a stated coverage guarantee that survives drift (online conformal prediction).

## 2. Work packages

Order: E7 → E8 → E9 → E10 → E11, then optional items. E7 is mandatory and blocks E8 (E8's comparator set is E7's).
E9 can run in parallel with E8 (both CPU only). Resource budget: one laptop, RTX 4060 8 GB (at most 2 GPU jobs),
CPU replays at about 80% load.

### E7: baseline suite and measurement robustness (CPU, ~4-5 days) — pre-registration `E7_baseline_suite.md`

**Done 2026-11-09** (`ROUND2_interpretation.md`). RR1 not met (`ft_2` practically better than the tracker at 4 of 8
sites under C1, worse at az_s7), RR2 met (matches a re-sweeping hold at 7 of 8 at about 40% of its overhead), one
C0→C1 sign flip. E8 is now the recommended path.

* **Question.** On the E5 test drives (same drives, lag 1, same noise floors), is the fine-tuned predictor `ft_2`
  (E5 INT8 models, unchanged) better than strong non-learned closed-loop baselines at equal or lower overhead?
* **Arms.** `ft_2` K=3/K=5/adaptive A, `loso` K=3 (context); GPS pointer (memoryless); self-calibrating tracker;
  hold ±n with periodic re-sweep and with a power-drop trigger; hierarchical 8+8 at its true cost (16 beams);
  random-K and popularity-K floors.
* **Measurement conditions.** C0 exact powers (the E5 harness); C1 realistic: 1 dB Gaussian measurement error per
  beam plus NR L1-RSRP report quantisation (strongest 1 dB, others 2 dB differential, 30 dB range). The served beam
  is the best *observed*, the loss is scored on the true powers, and every strategy sees the same noise draw.
* **Statistics.** Pass bootstrap and sign-flip p (as E5), Holm per site within family; a smallest effect of
  interest of 0.1 dB with two one-sided tests (TOST) for equivalence; Monte-Carlo p reported as (b+1)/(B+1).
* **Deliverables.** `pipeline/runner_e7.py`, `deploy/tracking.py` (the non-learned strategies), a measurement model
  in `deploy/replay.py` that leaves the E5 path bit-identical, `scripts/v2_run_e7.py`, tests, `E7_results_DRAFT.md`,
  per-site overhead-vs-loss tables.

### E8: physics-anchored hybrid (CPU, ~5 days) — pre-registered after E7

**Done 2026-11-09.** The pre-registered fusion hybrid failed RR1-RR3. The context-only union hybrid was then
confirmed on unused passes 3-4 (E8b, pooled): not worse than `ft_2`, better than the tracker. The union hybrid is
the recommended default (`ROUND2_interpretation.md`).

* **Question.** Does fusing the learned scores with the tracker's geometric prior give a closed-loop policy that is
  better than or equivalent to both components at every site, and strictly better than at least one at ≥ 6 of 8?
* **Arms.** Tracker, `ft_2`, `loso`; H-fuse (log p_model + λ·log N(beam; tracker centre, σ²)); H-union (tracker centre
  plus the model's top K-1); a label-free H-fuse-loso. λ, σ and the tracker gain are selected on the adaptation passes
  only, by a rule fixed in the pre-registration.
* **Conditions.** C0 and C1 (from E7). Same statistics.
* **Also.** A "how much is geometry" decomposition of the loss by site and horizon (descriptive).

### E9: 3GPP-timed system replay (CPU, ~6 days) — pre-registered after E7

**Done 2026-11-09** (`ROUND2_interpretation.md`). RR1 "supported with a loss" (network-side placement at Rel-17
positioning; white fix noise, not delay, causes the loss). Delay budgets come from a post-hoc corrected analysis
(amendment 2: the amendment-1 contrasts favoured delay). Prediction pays in airtime only with per-UE uplink sweeps at
≥ 16 UEs (100 ms) or short periods.

* **What.** `deploy/nr_system.py` wraps `replay_drive` and re-scores every E5/E7/E8 strategy in TR 38.843 KPI units:
  * RS overhead in OFDM symbols (FR2, 120 kHz SCS, 1 symbol per analog beam);
  * UCI report bits (UE-side mode only);
  * beam-acquisition latency (inference, beam indication);
  * relative UE spectral efficiency (attenuated Shannon over SNR above the noise floor, with link-budget offsets
    0/+10/+20 dB, because the absolute budget is unknown).
* **Two mappings.** Network-side uplink (faithful, F6) and UE-side Rel-19 (≤ 4 predicted beams reported).
* **Two resource models.** A shared periodic sweep and UE-specific predicted sets. A cell-scaling crossover N* (UEs
  per cell) where prediction becomes cheaper than a shared sweep, per periodicity.
* **GPS realism grid.** Delay d ∈ {0, 1, 2, 5, 10} frames × error σ ∈ {0, 0.5, 1, 3, 5} m. This decides network-side
  (LMF) versus UE-side placement.
* **Rule.** Each data frame is one measurement occasion. Faster periodicities enter the cost model only, never the
  loss model (no interpolation of the channel).
* **Regression.** No quantisation, no delay, network mode must reproduce E5 losses exactly.

### E10: exposure bias (light GPU, ~4 days) — pre-registered after E7

**Done 2026-11-09.** RR1 met (exposure bias supported at 8/8 sites against a memoryless GPS-only control). RR2 not
met for noise injection or DAgger (DAgger: K=1 better at 5 sites, but K=3 regressions, practically worse at S8S9).

* **Question.** Is the K=1 collapse exposure bias, and do noise-injected histories or DAgger fix it?
* **Arms (same adaptation passes, same label budget).** `ft_2` (control); `tf_gps` (memoryless) LOSO + fine-tune,
  replayed closed loop; `ft_2`-noise (history beams perturbed at the closed-loop miss rate); `ft_2`-DAgger (3 rounds
  of closed-loop rollouts on the adaptation passes, relabelled with the true best beam).
* **Metrics.** Closed-loop K=1/3 loss, the open-closed gap, recovery time (frames from a > 1 dB miss back to within
  1 dB), outage.

### E11: coverage-guaranteed shortlist (CPU, ~4 days) — pre-registered after E8

**Done 2026-11-10.** Calibrated on passes 3-4 in the K=1 loop (amendment 1, after the smoke run). RR1 validity met
(ACI R=20 at 8/8 sites, both targets); RR2 efficiency not met (3/8). Safety layer, not a default.

* **What.** Split conformal calibration on the adaptation passes plus adaptive conformal inference (ACI) updated
  only on audit frames (a full sweep every R ∈ {10, 20, 50} frames, counted as overhead). Coverage event: the swept
  set contains a beam within 1 dB of the best.
* **Compare.** Overhead at matched realised coverage against policy A (untuned), fixed K and hold + refresh.

### Optional (only if time remains, in this order)

1. **Spatially grouped leave-one-region-out** *Done 2026-11-10 as E12* (groups by a 200 m rule, which also holds out
   S8/S9; RR2 and RR4 met, RR1 and RR3 not; ROUND2_interpretation.md). ({S32, S33, S34} and {S1, S2, S5, S31} held out together) and a
   day/night session split. About 8-10 GPU-hours.
2. **Faithful BM-Case2 with a fixed Set B** *Done 2026-11-10 as E13* (RR1 met 7/8, RR2 not met 4/8;
   ROUND2_interpretation.md). (8 or 16 uniformly spaced beams measured every occasion as input).
   Inputs are always measured, so there is no exposure bias by construction. About 1 GPU-day.
3. **Life-cycle management layer.** *Done 2026-11-10* (`deploy/lcm.py`, `deploy/session.py`,
   `scripts/v2_lcm_sidecars.py`; DEPLOYMENT.md section 5). A JSON sidecar per ONNX model (model ID, site, calibration, codebook, Δ,
   training-data hash, parity), per-UE contexts, an applicability check at load, and a fallback ladder model →
   tracker → hold + refresh → full sweep.
4. **Live demo mode.** *Done 2026-11-10* (README, Demo). A client streams a drive frame by frame to the Docker service and shows measured latency;
   static mode stays the default.
5. **Claims as tests.** *Done 2026-11-10* (`tests/v2/test_claims.py`; it caught a rounding error: E8b's
   union-vs-tracker contrast is −0.49 dB, not −0.50). Tests that read `outputs/v2/*.json` and assert the README/MODEL_CARD headline numbers.

## 3. Rules for this phase

* **Pre-register first.** Each design is committed before its runs, with its reading rule, smallest effect of
  interest and arms. A smoke run uses at most 2 drives per scenario and is disclosed.
* **Disclose what was seen.** F2-F4 were seen at C0 before E7 was designed (reviewers' replays). The E7
  pre-registration says so. The tracker gain is selected on adaptation passes by a fixed rule, never on test drives.
* **Leave committed results as computed.** E1-E6b files are not rerun or edited; corrections live in prose marked
  "post-review".
* **Realistic measurement is mandatory.** No new headline claim from C0 alone.
* **Name the 3GPP mapping.** Every new result states whether it is the network-side uplink mapping or the UE-side
  emulation.
* **Effects below 0.1 dB are reported as practically equivalent, whatever their p-value.**

## 4. Schedule (single laptop)

| Week | Work |
|---|---|
| 1 | E7: pre-register, implement, smoke, run, analyse. Start E9's cost model in parallel. |
| 2 | E8 (pre-register, run); E9 (run); E10 pre-registration and its GPU fine-tunes in the background. |
| 3 | E10 analysis; E11; docs, model card, demo update; workshop-paper draft and viva slides. |
| 4 (buffer) | Optional items in the order above. |

## 5. Considered and rejected

| Idea | Why not |
|---|---|
| Sensing-based blockage prediction (radar/LiDAR/camera) | Outages here are SNR-threshold flicker, not blockage events; v1 found the sensors non-transferable; no blockage-labelled scenarios. |
| Digital-twin / DeepMIMO pre-training | v1's DT31 twin was invalid; scene building does not fit the timeline. |
| LLM or foundation-model backbones | E3 adopted no model change; the label-noise ceiling, not capacity, limits top-1. |
| Reinforcement-learning beam tracking | DAgger (E10) addresses the same closed-loop problem at a fraction of the cost. |
| Interpolating the data to a 20 ms SSB grid | Fabricates the channel. Faster periodicities belong in the cost model only. |
| Full 3GPP system-level simulation, real O-RAN RIC | Weeks of work, dilutes the real-data strength, no per-UE beam E2 service model verified. |
| Absolute throughput in Mbps | The link budget is uncalibrated; only relative spectral efficiency with an offset sweep. |
| FLASH / 5G Beams cross-dataset | Blocked by the DataPort subscription wall (`docs/research/datasets_real_other.md` §5). |

## 6. Literature this phase positions against

* 3GPP TR 38.843 V18 (BM-Case1/2, KPIs: RS, UCI, latency, throughput); Rel-19 UE-side predicted reports (≤ 4 beams).
* Morais et al., *Position Aided Beam Prediction in the Real World*, arXiv 2205.09054 (GPS lookups on DeepSense).
* Vladimirov & Laskov, *Challenges of Predictive Beamforming Using Geographical Positioning*, IFIP WMNC 2025 (GPS
  plateau, non-stationarity on DeepSense).
* Burghal, Abbasi, Molisch, arXiv 2001.01574; Anooz et al., IEEE Access 2024: learning vs Kalman tracking, simulation
  only. E7/E8 test this on real data.
* Bengio et al., scheduled sampling, arXiv 1506.03099; Ross et al., DAgger, arXiv 1011.0686 (E10 methods).
* Gibbs & Candès, adaptive conformal inference, arXiv 2106.00170; Simeone, Park, Zecchin, arXiv 2504.09310 (online
  conformal beam selection, simulated); Deng et al., SCAN-BEST, arXiv 2503.13801 (E11).
* Wu et al., *AI/ML for Mobile Networks: Release 19 Status and Future Challenges*, arXiv 2603.14317 (baseline
  selection under joint performance-cost KPIs as an open problem).
* Jiang & Alkhateeb, digital-twin beam prediction, arXiv 2301.07682 (comparator for E4's 2-pass recipe; not
  reproduced).

Standards details not yet verified against the spec text (check before quoting in E9): TS 38.212 Table 6.3.1.1.2-6
CRI width; TS 38.213 §4.1 SSB Case D, Lmax = 64; `ssb-periodicityServingCell` values; the 0.6 attenuated-Shannon
factor (TR 36.942 A.2); TS 38.214 Table 5.1.3.1-2 maximum SE 7.4063; TS 38.101-2 beam correspondence.
