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
Monitoring). **Release 19** converts this into the normative `NR_AIML_air` work item
(UE-initiated beam reporting, CSI port expansion 32->128 for larger arrays).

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
- **Overhead reduction (%)** — TR 38.843 discussions cite up to 87.5% measurement
  overhead reduction while keeping >90% accuracy.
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
