# Research Background

Compiled 2026-09-28 from three parallel literature/standards/tooling research passes.
This is the source material for the report's Background, Related Work, and
Methodology chapters — pull citations from here rather than re-researching.

## 1. Problem framing

5G NR mmWave (FR2, 24-100 GHz) beam management works in three phases:
- **P1 (initial acquisition):** gNB sweeps wide beams via SSB/CSI-RS; UE measures
  RSRP/SINR per beam and reports the best candidates.
- **P2 (Tx refinement):** UE Rx beam fixed; gNB narrows its Tx beam within a smaller
  sector.
- **P3 (Rx refinement):** gNB Tx beam fixed; UE sweeps its own Rx beam candidates.
- Ongoing **beam tracking** + a 4-step **beam failure recovery** procedure maintain
  the link once established.

**Why it's expensive:** sweep overhead scales with codebook size x array size.
Larger arrays -> narrower/higher-gain beams (needed for mmWave path loss) but need
proportionally more beams to cover the same angular space -> UE battery cost,
throughput loss, latency. Mobility/blockage make beams stale fast, forcing re-sweeps.
This is exactly the cost a predictive model shortcuts.

**5G-Advanced framing:** 3GPP **Release 18** Study Item `FS_NR_AIML_air`, documented
in **TR 38.843** ("AI/ML for NR Air Interface"), names beam management as one of
three standardized AI/ML use cases (with CSI compression and positioning), and
defines the functional framework (Data Collection -> Training -> Inference ->
Monitoring). **Release 19** converts the beam-management part into the normative
`NR_AIML_air` work item: UE-side beam prediction reports (P-CRI / P-SSBRI / P-L1-RSRP,
up to 4 predicted beams, up to 64 prediction resources) and RS-PAI performance
monitoring in TS 38.214 V19.5.0 cl. 5.2.1.4.3a/b and TS 38.331 V19.4.0 (see
docs/RESEARCH_NOTES.md). The larger CSI-port codebooks and UE-initiated CSI reporting
are separate Rel-19 MIMO/CSI features, not part of the AI/ML work item.

Anchor citations:
- Xue et al., "AI/ML for Beam Management in 5G-Advanced: A Standardization
  Perspective", IEEE Vehicular Technology Magazine — arXiv:2309.10575
- Xue et al., "A Survey of Beam Management for mmWave and THz Communications Towards
  6G", IEEE Communications Surveys & Tutorials — arXiv:2308.02135

## 2. Channel/system models

- **3GPP TR 38.901** — standard stochastic channel model (0.5-100 GHz): blockage,
  oxygen absorption, LOS/NLOS probability per scenario (UMa/UMi/InH). Primary source:
  ETSI TR 138 901.
- **Codebooks:** NR CSI feedback uses Type I (DFT grid-of-beams, coarser — what the
  ML literature typically simplifies mmWave beam prediction to) and Type II
  (high-precision, mostly FR1). Literature convention: discrete DFT beam codebook,
  commonly 32 or 64 beams.
- Typical simulated arrays: ULA/UPA at the BS, e.g. 32x1 or 8x8, hybrid beamforming
  (few RF chains, many antennas).

## 3. Pre-transformer baselines

| Approach | Paper |
|---|---|
| RNN/LSTM on beam-index history | "Recurrent Neural Network Based Beam Prediction for mmWave 5G" (IEEE, doc 9417509) |
| LSTM on sub-6GHz CSI -> mmWave beam | "LSTM-Based Predictive mmWave Beam Tracking via Sub-6GHz Channels for V2I" |
| ODE-LSTM (irregular sampling) | "Continuous-Time mmWave Beam Prediction With ODE-LSTM" (IEEE) |
| Vision-only CNN | "Vision-Aided Beam and Blockage Prediction", arXiv:1911.06255 (Alkhateeb group) |
| CNN-BiLSTM hybrid | "Oversampled CNN-BiLSTM for Beam Training/Tracking" (Wiley IJCS, 2025) |

## 4. Transformer-specific literature

| Paper | Year | Architecture | Input | Key result |
|---|---|---|---|---|
| Multimodal Transformers for Wireless Comms (arXiv:2309.11811) | 2023 | ResNet + 4 stacked cross-modal transformer-encoder blocks | Camera+LiDAR+radar+GPS | 78.4% DBA, +7% over ITU challenge leaderboard |
| Attention-Enhanced Learning for Sensing-Assisted Long-Term Beam Tracking (arXiv:2509.11725) | 2025/26 | CNN->GRU->residual 8-head MHA | Camera | >90% top-5 acc out to 6 future slots, 1.8M params |
| AMBER: Adaptive Multimodal Mask Transformer (arXiv:2512.11331) | 2025 | Masked transformer + learnable fusion token | Multi-sensor, robust to dropout | Handles missing modalities |
| Transformer-based Predictive Channel Estimation for mmWave Massive MIMO (IEEE VTC 2024) | 2024 | Transformer over multipath sequences | CSI sequences | Lower NMSE than LSTM extrapolation |
| LinFormer (arXiv:2410.21351) | 2024 | Linear-attention transformer | CSI time series | Comparable accuracy, lower complexity |
| BeamLLM (arXiv:2503.10432) / M2BeamLLM (arXiv:2506.14532) | 2025 | Vision/multimodal encoder + LLM backbone | Camera(+LiDAR+radar+GPS) | LLM-as-sequence-predictor |
| Team TII ITU-challenge solution | 2022 | Multimodal transformer fusion | DeepSense6G | github.com/ITU-AI-ML-in-5G-Challenge/DeepSense6G_TII |

Nearly all trace back to **ITU AI/ML in 5G Grand Challenge 2022 — "Multi-Modal Beam
Prediction: Towards Generalization"** (arXiv:2209.07519), which set the field's DBA
metric and seen/unseen, day/night generalization splits.

**Design patterns to reuse:**
- Beam index as a discrete token with a learnable embedding; sinusoidal positional
  encoding over the time axis (implemented in `src/beammgmt/models/transformer.py`).
- Each sensing modality through its own encoder first, fused via cross-attention
  across modality streams, stacked encoder blocks, pooled into an MLP head.
- Fixed-length history windows (L=5-8 typical) unless using an LLM backbone.
- Model size explicitly tracked (42K params GPS-only up to 55M full multimodal) —
  inference must fit inside a beam-sweep interval.

## 5. Datasets

- **DeepMIMO** (Alkhateeb, ASU) — standard benchmark, ray-traced (Remcom Wireless
  InSite output, but no license needed to use DeepMIMO's pre-generated scenario
  files) channel data + optimal beam index per user location. arXiv:1902.06435.
  Free for research use, requires registration on the official site.
- **ViWi / ViWi-BT** — synthetic, adds co-located camera images for vision-aided
  sequential beam tracking. arXiv:1911.06257.
- **DeepSense6G** — real-world measured multimodal data (camera+LiDAR+77GHz
  radar+GPS+actual beam-training measurements) from a live testbed. What the ITU
  challenge and most transformer papers above train on.
- **QuaDRiGa** (Fraunhofer HHI), **NYUSIM** (NYU Wireless) — open channel simulators
  for generating synthetic training data beyond fixed dataset scenarios.

## 6. Build stack

- **NVIDIA Sionna** — open-source, free, GPU-accelerated, differentiable ray tracer
  (Sionna RT) + 5G/6G PHY blocks.
- **MATLAB 5G Toolbox + Phased Array System Toolbox** (license required) — reference
  examples for SSB beam sweeping / CSI-RS refinement mirroring real 3GPP procedure.
- **PyTorch** — dominant framework across nearly every paper/repo in this space.
- Reference code: github.com/DeepMIMO/DeepMIMO-python,
  github.com/wireless-intelligence-lab/DeepLearning-CoordinatedBeamforming,
  github.com/ITU-AI-ML-in-5G-Challenge/DeepSense6G_TII.

## 7. Evaluation protocol

- **Top-1/Top-3/Top-5 beam prediction accuracy**, plus the field-standard **DBA
  (Distance-Based Accuracy)** score from the ITU challenge — partial credit for
  angularly-close beams (implemented in `src/beammgmt/eval/metrics.py` as the paper
  defines it: mean over top-1/2/3 prediction sets, Delta = 5; checked 2026-09-30).
  The challenge trains on scenarios 32-34 and tests on those plus unseen scenario 31.
- **Spectral efficiency vs. genie/exhaustive-search upper bound** — literature
  reaches ~94% of optimal capacity with top-1 prediction in some setups.
- **Overhead reduction (%)** — TR 38.843 counts overhead as 1 - N/M with extra
  measurements included in N. Its BM-Case2 summary (ideal measurements) gives 55.6-59.5%
  top-1 at 87.5% reduction (160-960 ms), and >90% top-1 only for single-source rows
  at smaller reductions; quote rows, not a combined "87.5% at >90%".
- Critically: evaluate **seen vs. unseen scenarios / day vs. night**, not just a
  random split — this is the hard part of the problem and the credibility marker in
  this field.

## Flags / verify before citing

- Some accuracy/overhead numbers above come from different papers with different
  setups (dataset, array size, modality) — cite each figure to its own paper, don't
  present as one consistent benchmark.
- TR 38.901 full text and the MathWorks beam-management overhead white paper didn't
  extract cleanly via automated fetch during research — pull and read directly since
  they're likely primary citations.
- ITU AI/ML 5G Challenge's current-year status/deadline unconfirmed — check
  aiforgood.itu.int directly if considering entering.

## 8. Added 2026-11-04 (audit session)

Read from the primary text this time (PDFs fetched from arXiv, text extracted with
pdftotext):

- **Radar aided beam prediction on Scenario 9 itself** — Demirhan & Alkhateeb,
  arXiv:2111.09676. Uses our exact data (TI AWR2243, 1 Tx / 4 Rx, B = 750 MHz,
  slope 15 MHz/us, 256 samples x 128 chirps; max range 45 m, max speed 56 km/h).
  Preprocessing (eqs. 12-14): range FFT over samples; optional clutter removal =
  subtract the mean over chirps; angle FFT over antennas zero-padded to 64; |.| summed
  over chirps (range-angle). Range-velocity: range + Doppler FFT, summed over
  antennas. Standardised, into a ~175k-parameter 5-conv + 3-FC CNN, cross-entropy on
  the one-hot best beam, Adam 1e-3, 40 epochs. **Protocol caveats**: single frame,
  current beam (not prediction); 70/30 split of 6319 samples (no mention of grouping
  by pass, so neighbouring frames of one pass sit on both sides); checkpoint chosen on
  best validation top-1 and reported on that same split. Reported: range-angle-64
  top-3 79.7%, top-5 93.5%; lookup-table baseline top-1 33%, DL at least 8 points
  more (~41%+). Implemented here as `src/beammgmt/data/radar.py`.
- **Knowledge distillation for sensing-assisted long-term beam tracking**, Ma et al.,
  arXiv:2509.11419. Also Scenario 9 (camera, L = 8 past frames, current + 6 future
  slots). Focal loss for the task, KL to a teacher's temperature-softened outputs for
  distillation. Teacher averages over 7 slots: top-1 42.9-44.9%, top-5 93.4-94.6%;
  a YOLO-aided reference reaches 50.2% / 96.8%. **Protocol caveats**: random 80/20
  split of windows (overlapping windows of one pass on both sides), best-validation-
  loss checkpoint, and "the validation dataset is also used at the inference stage".
  Our grouped 5-fold numbers (camera transformer 53.9% at 1 step, 44.9% at 5 steps,
  no leakage, last epoch) are therefore not directly comparable but are at least
  competitive; say so in the report, don't claim a ranking.
- **3GPP TR 38.843 BM-Case2 evaluation** (via the itecspec.com mirror of sections
  6.3.1 and 6.3.2.x — unofficial copy, confirm against the 3GPP document before
  citing): inputs considered are L1-RSRP of Set B alone, plus assistance information,
  or plus beam IDs; Set B may differ from, be a subset of, or equal Set A; BM-Case2
  results with Set B = Set A assume ideal measurements (no measurement error, no
  quantisation). KPIs: top-1 accuracy, top-1 with 1 dB margin, average L1-RSRP
  difference vs the genie beam. Example single-source results: 86.4% / 83.5% at
  40 / 160 ms with 32 Tx beams (Set B = 1/2). The TR's 80% RS-overhead row (Case B+)
  is for 160-960 ms prediction time at 200-1000 ms measurement periodicity, not 80 ms.
  Now checked against the official TR 38.843 V18.0.0 text (docs/RESEARCH_NOTES.md).
  Our `rsrp_difference_db` / `within_db_rate` / `beammgmt.eval.overhead` follow these
  definitions (measured powers, so the noise floor is included as in a real report).
- **Soft (power-derived) training targets**: arXiv 2607.00936 (Ma, Alkhateeb et al.,
  Jul 2026, DeepSense S9 + S31) mixes a focal hard loss with CE to a power-based soft
  target, (1-lambda) L_hard + lambda L_soft, T = 2, ResNet-GRU top-1 38.1% -> 40.4%
  (random 80/20 split). Our earlier test was pure soft CE at 1 dB, a sharper and
  different variant (see docs/RESEARCH_NOTES.md). Earlier note: the nearest is the KD paper's
  temperature-softened teacher outputs, and a MILCOM 2024 paper (lcwnlab.eecs.ucf.edu)
  that motivates power-aware metrics because near-equal beams make top-1 misleading.
  `power_soft_targets` (softmax of power in dB / tau) is therefore this project's own
  design; describe it as such.
