# MASTERPROMPT — Project Synopsis: Transformer-Based Predictive Beam Management for 5G-Advanced mmWave MIMO Networks

> Paste everything below the line into an LLM (Claude, ChatGPT, etc.). Fill in the
> `[[PLACEHOLDERS]]` first. Every fact and number in the CONTEXT section was taken from
> the project repo (`C:\5G-Beam-Management`, README.md, SESSION_HANDOFF_20260930_B.md,
> docs/RESEARCH.md, source code) as of 2026-10-03.

---

## ROLE

You are a senior academic writer with a strong background in wireless communications
(5G NR, mmWave, MIMO beamforming, 3GPP standardisation) and deep learning (sequence
models, transformers, multimodal fusion). You are writing the formal **project
synopsis** for a B.Tech final-year Major Project. The synopsis will be read by a
project guide, a department review committee, and possibly external examiners. It must
be technically correct, honest about what is done versus planned, and written in formal
academic English.

## STUDENT / INSTITUTE DETAILS (fill these in)

- Student name(s) and roll number(s): [[NAMES / ROLL NOS]]
- Branch / semester: [[e.g. B.Tech ECE, 7th semester]]
- College / university: [[INSTITUTE]]
- Project guide (name, designation): [[GUIDE]]
- Academic year: [[2026-27]]
- Submission date: [[DATE]]
- Required page limit / word limit: [[e.g. 10-15 pages, or "none given"]]
- Institute's mandated synopsis format, if any: [[paste headings here, or "use the default structure below"]]
- Project duration / final submission date: [[e.g. Aug 2026 - Apr 2027]]

If any placeholder is still in brackets when you read this, keep it as a visible
`[[...]]` in the output rather than inventing a value.

---

## CONTEXT — THE PROJECT (verified facts; use these, do not invent others)

### 1. Title
**Transformer-Based Predictive Beam Management for 5G-Advanced mmWave MIMO Networks**

### 2. One-paragraph summary
The project predicts the next optimal beam index (out of a 64-beam codebook) for a
mmWave base station serving a moving user, from a short history of past beam indices
and/or sensing data (camera, GPS; radar and LiDAR planned). The core model is a
transformer encoder; a same-input LSTM is the main baseline, and a "repeat the last
beam" persistence predictor is the trivial floor every model must beat. The work is
motivated by 3GPP Release 18/19, which standardises AI/ML for beam management as one of
three AI/ML air-interface use cases (TR 38.843, work item `NR_AIML_air`). The model is
evaluated on both ray-traced simulation data (DeepMIMO) and real-world measurements
(DeepSense 6G), with leakage-free cross-validation and both classification and
received-power metrics.

### 3. Problem background (for Introduction / Problem Statement)
- 5G NR mmWave (FR2, 24-100 GHz) needs narrow, high-gain beams to overcome path loss.
  Beam management runs in three phases: **P1** initial acquisition (gNB sweeps wide
  beams via SSB/CSI-RS, UE reports best RSRP/SINR), **P2** Tx refinement, **P3** Rx
  refinement, plus continuous beam tracking and a 4-step beam failure recovery.
- **Cost:** sweep overhead scales with codebook size × array size. Larger arrays give
  narrower beams but need more beams to cover the same angle, so sweeping costs time,
  throughput, latency and UE battery. User mobility and blockage make beams go stale
  quickly, forcing repeated sweeps.
- **The opportunity:** a model that predicts the right beam (or a short list of
  candidates) from history/sensing lets the network measure only a few beams instead of
  sweeping the full codebook.
- **Standards framing:** 3GPP Rel-18 Study Item `FS_NR_AIML_air` (TR 38.843) defines
  the AI/ML functional framework (data collection → training → inference → monitoring)
  and two beam-management sub-use-cases: **BM-Case1** spatial prediction (predict the
  best beam of the full Set A from measurements of a smaller Set B) and **BM-Case2**
  temporal prediction (predict future best beams of Set A from historic Set B
  measurements; TR 38.843 V18.0.0 cl. 5.2). **This project addresses both** (README:
  BM-Case1 on Scenario 9, BM-Case2 closed loop). Rel-19 makes it normative (`NR_AIML_air`).
- 3GPP KPIs for AI/ML beam management: top-K beam prediction accuracy, **L1-RSRP
  difference (dB)** between predicted and best beam, **top-1 within 1 dB margin**,
  plus link-level KPIs (throughput, L1-RSRP). A standardisation overview
  (arXiv:2309.10575) reports AI-based spatial beam prediction at 63.5% vs 10.7%
  non-AI, and L1-RSRP difference 0.36 dB vs 4.22 dB — cite to that paper only.

### 4. Literature (for Literature Survey — cite each number to its own paper)
Pre-transformer baselines:
- RNN/LSTM on beam-index history — "Recurrent Neural Network Based Beam Prediction for mmWave 5G" (IEEE doc 9417509)
- LSTM on sub-6 GHz CSI → mmWave beam, V2I — "LSTM-Based Predictive mmWave Beam Tracking via Sub-6GHz Channels for V2I"
- ODE-LSTM for irregular sampling — "Continuous-Time mmWave Beam Prediction With ODE-LSTM" (IEEE)
- Vision-only CNN — "Vision-Aided Beam and Blockage Prediction", arXiv:1911.06255
- CNN-BiLSTM — "Oversampled CNN-BiLSTM for Beam Training/Tracking" (Wiley IJCS, 2025)

Transformer and multimodal work:
| Paper | Year | Approach | Key reported result |
|---|---|---|---|
| Multimodal Transformers for Wireless Communications, arXiv:2309.11811 (Tian et al.) | 2023 | ResNet + 4 cross-modal transformer blocks; camera+LiDAR+radar+GPS | 78.4% DBA, +7% over ITU challenge leaderboard |
| Attention-Enhanced Learning for Sensing-Assisted Long-Term Beam Tracking, arXiv:2509.11725 | 2025 | CNN→GRU→residual 8-head MHA; camera | >90% top-5 up to 6 future slots, 1.8M params |
| AMBER: Adaptive Multimodal Mask Transformer, arXiv:2512.11331 | 2025 | Masked transformer + learnable fusion token | Robust to missing modalities |
| Transformer-based Predictive Channel Estimation for mmWave Massive MIMO (IEEE VTC) | 2024 | Transformer over CSI sequences | Lower NMSE than LSTM |
| LinFormer, arXiv:2410.21351 | 2024 | Linear-attention transformer | Similar accuracy, lower complexity |
| BeamLLM arXiv:2503.10432 / M2BeamLLM arXiv:2506.14532 | 2025 | LLM backbone as sequence predictor | — |
| Environment-semantic vision, arXiv:2302.06736 | 2023 | Boxes/masks instead of raw pixels | Similar accuracy, much less compute |
| Radar-aided beam prediction, arXiv:2111.09676 | 2021 | Range-angle / range-velocity maps from raw radar | — |

Benchmark origin: **ITU AI/ML in 5G Grand Challenge 2022, "Multi-Modal Beam
Prediction: Towards Generalization"** (arXiv:2209.07519) — defined the DBA metric and
seen/unseen scenario generalisation splits (train on DeepSense scenarios 32-34, test on
those + unseen 31).

Surveys: Xue et al., "AI/ML for Beam Management in 5G-Advanced: A Standardization
Perspective", IEEE VT Magazine, arXiv:2309.10575; Xue et al., "A Survey of Beam
Management for mmWave and THz Communications Towards 6G", IEEE COMST, arXiv:2308.02135.
Channel model: 3GPP TR 38.901.

### 5. Research gap this project addresses (derive the synopsis's gap statement from these)
1. Many published results use random train/test splits on overlapping sliding windows,
   which leak near-duplicate samples across the split and inflate accuracy. This project
   enforces **grouped splits by trajectory / vehicle pass** and reports
   **cross-validated, multi-seed** results.
2. Papers rarely report a **trivial persistence baseline**; without it, high accuracy
   can be mostly "the beam didn't change". This project reports it for every setting.
3. Transformer vs LSTM comparisons are often confounded by different inputs. This
   project compares them on **identical inputs** (same modalities, same folds, seeds).
4. Top-1 accuracy alone overstates errors when neighbouring beams are near-equal in
   power. This project adds **received-power ratio** and plans 3GPP-style **dB loss /
   within-1-dB** metrics.
5. Bridging ML results to the 3GPP framing (BM-Case2 temporal prediction, overhead
   reduction, latency, monitoring) is often missing in academic work.

### 6. Objectives (use as the Objectives section, reworded formally)
1. Build a transformer-encoder model that predicts the future optimal mmWave beam from
   beam history, and extend it to multimodal input (beam, GPS, camera; then radar, LiDAR).
2. Compare it rigorously against an LSTM on identical inputs and against a persistence baseline.
3. Evaluate on both simulated (DeepMIMO) and real measured (DeepSense 6G) data, with
   leakage-free, cross-validated protocols.
4. Report 3GPP-aligned KPIs (top-K, received-power ratio, L1-RSRP difference in dB,
   within-1-dB rate) and the field-standard ITU DBA score.
5. Quantify beam-sweep overhead reduction and inference latency for a
   confidence-adaptive measurement scheme.
6. Test generalisation to an unseen real-world scenario (DeepSense Scenario 31) and
   sim-to-real transfer using a matching digital twin (DeepVerse 6G Digital Twin 31).
7. Build an interactive demonstration (3D digital-twin replay of real held-out passes
   with live predictions).

### 7. Methodology (what is actually implemented — describe precisely)

**Datasets**
- **DeepMIMO `o1_60`** (ray-traced, 60 GHz, outdoor, 18 base stations), downloaded via
  the `deepmimo` v4 Python package. Spatially contiguous rows of the receiver grid are
  turned into UE trajectories (0.2 m per step). Each snapshot is labelled with its
  optimal beam via a **64-beam DFT codebook** on a **32-antenna ULA** and matched-filter
  gain. 467K sequences across all 18 BS. Split grouped by `(tx_id, row_id)` trajectory.
- **DeepSense 6G Scenario 9** (real measurements, V2I, 60 GHz, 16-element array with
  over-sampled 64-beam codebook): 5,964 samples in **136 vehicle passes**, ~9 Hz
  (~0.11 s per step). Modalities on disk: RGB camera 960×540 (110° FoV), 64-dim
  received power vector, BS GPS (fixed) + calibrated UE GPS, 2D LiDAR (460×2 per
  frame), raw FMCW radar 76-81 GHz (4 Rx × 256 samples × 128 chirps complex cube),
  YOLO bounding boxes (Tx vs distractor). Labels = measured best beam (verified equal to
  argmax of the power vector on every row). Windows never cross a pass; splits/folds
  are by whole pass.
- A synthetic random-walk dataset is kept only as a pipeline smoke test.

**Models (PyTorch)**
- `BeamTransformer`: beam indices as discrete tokens (learned embedding, dim 64),
  sinusoidal positional encoding, learned [CLS] pooling token, 3-layer transformer
  encoder (4 heads, FF 256, GELU, dropout 0.1), linear head over 64 beams.
- `MultimodalBeamTransformer`: per history step, one beam token (embedding), one GPS
  token (MLP on BS-relative east/north metres, standardised), and **16 camera tokens**
  — frozen ImageNet ResNet-18 features pooled into 16 left-to-right vertical strips of
  the frame. Each token gets time encoding + learned modality embedding (+ strip
  embedding for image tokens); a single self-attention stack attends across time and
  modality; [CLS] pooled to the head. Any subset of modalities can be selected, giving
  ablations and fusion from one class.
- Baselines: `BeamLSTM` (beam-only, 2-layer), `MultimodalBeamLSTM` (exactly the same
  inputs as the multimodal transformer, concatenated per step), and the **persistence**
  predictor (repeat the last beam).
- Prediction horizon configurable: 1 step (~0.11 s) and 5 steps (~0.55 s) ahead.
  History length 8.

**Training**: AdamW-style setup, lr 1e-3, weight decay 1e-4, cosine LR schedule
(DeepMIMO), batch 128, 30 epochs, Hydra configs, fixed seeds. All reported numbers
are **last-epoch** (no best-epoch selection on the validation fold).

**Evaluation protocol**
- DeepSense 6G: **5-fold cross-validation grouped by vehicle pass × 3 seeds**; every
  configuration uses the same folds and seeds; paired fold-level comparisons.
- Metrics: top-1/3/5 accuracy; **ITU DBA** exactly as arXiv:2209.07519 defines it
  (mean over top-1..3 sets, Δ = 5); **power ratio** = received power of predicted beam
  ÷ power of best beam; persistence baseline in every table.

**Tooling**: Python 3.13, PyTorch 2.6 (CUDA 12.4), torchvision, Hydra/OmegaConf,
NumPy/SciPy/pandas, scikit-learn, TensorBoard, pytest (41 unit tests), DeepMIMO 4.0.5.
Hardware: NVIDIA RTX 4060 Laptop GPU (8 GB), Windows 11. Git-versioned. Planned: NVIDIA
Sionna (ray tracing), DeepVerse 6G, FastAPI + three.js/Plotly for the demo.

### 8. Results obtained so far (use exactly; label as preliminary)

**8a. DeepMIMO** (all 18 BS, seq_len 8, 30 epochs, leakage-free split):
Transformer 73.2% top-1, LSTM 73.6% (peaks ~epoch 12 then overfits; transformer still
improving at epoch 30). **Persistence baseline: 67.7%.** Interpretation: at 0.2 m/step
the best beam rarely changes, so this configuration is too easy to separate models —
it must be made harder (larger stride, more antennas/beams, beam-change-only scoring).

**8b. DeepSense 6G Scenario 9 — 5-fold × 3-seed cross-validation (headline result)**
("power" = received-power ratio; camera = frozen ResNet-18 strips)

| Input, model | 1 step: top-1 | top-3 | power | 5 steps: top-1 | top-3 | power |
|---|---|---|---|---|---|---|
| Persistence | 22.7% | 48.7% | 0.837 | 1.9% | 3.2% | 0.320 |
| Beam, LSTM | 53.8% | 87.7% | 0.954 | 44.1% | 77.9% | 0.905 |
| Beam, transformer | 53.6% | 87.7% | 0.955 | 44.9% | 78.6% | 0.913 |
| GPS, transformer | 34.6% | 64.1% | 0.804 | 33.7% | 61.5% | 0.781 |
| Camera, LSTM | 52.8% | 87.6% | 0.952 | 44.1% | 76.9% | 0.898 |
| Camera, transformer | 53.9% | 88.8% | 0.956 | 44.9% | 79.5% | 0.914 |
| Beam + camera, transformer | 54.5% | 89.3% | 0.959 | 44.9% | 79.6% | 0.914 |
| All three, LSTM | 52.9% | 87.4% | 0.953 | 42.2% | 75.5% | 0.890 |
| All three, transformer | 54.5% | 89.2% | 0.959 | 44.0% | 78.9% | 0.910 |

Findings (state them this cautiously, no stronger):
- Every learned model beats persistence by ~31 points top-1 at 1 step; at 5 steps
  persistence collapses (1.9%) while models keep ~44% top-1 / ~0.91 power.
- **Transformer vs LSTM:** tied on beam history at 1 step; ahead on sensing inputs at
  5 steps — camera +2.5 top-3 / +0.016 power, all inputs +3.5 top-3 / +0.021 power,
  ahead in **5 of 5 folds** each. Real but modest.
- Camera alone matches beam history **without needing any beam sweep** — relevant to
  overhead reduction.
- Fusion adds at most ~1 point over the best single input so far.
- Top-1 ≈ 54% but power ratio ≈ 0.96: most top-1 misses are near-equal neighbouring
  beams, so top-1 understates link quality.
- An earlier single-split result suggesting camera beat beam history by ~5 points was
  **split noise**; cross-validation removed it. (Good example of why the protocol matters.)

**8c. Negative result — fine-tuned camera backbone.** Fine-tuning ResNet-18 per fold
on training passes improved single-frame beam classification (top-1 55.5-59.5%, power
0.962-0.968 on held-out passes) but made the **sequence models worse** in 18 of 19
completed runs (transformer −6 to −9 top-1). Hypothesis (not yet confirmed): train/val
feature-distribution shift (stacking problem). Remedies under consideration:
out-of-fold features, lighter fine-tuning, end-to-end training, or staying frozen.

**8d. Methodology corrections made during the project** (worth a short paragraph —
it shows rigour): DBA metric re-implemented to the exact ITU definition (earlier
version was far more lenient); persistence baseline added everywhere; data leakage from
overlapping windows removed via grouped splits; last-epoch reporting only.

### 9. Work remaining (for "Proposed Work / Future Scope / Work Plan")
Overall progress estimate: **~40-45%** (infrastructure ~100%, datasets ~55%, models
~50%, evaluation ~45%, thesis-supporting results ~30%, write-up ~10%).
1. Resolve the camera-backbone question (linear-probe check → lighter fine-tuning →
   out-of-fold features if it helps).
2. Add 3GPP metrics: L1-RSRP difference in dB, top-1 within 1 dB. Bounding boxes as an
   input (environment-semantic, lightweight).
3. **Radar** input: range-angle and range-Doppler maps via FFTs over the raw cube
   (samples → range, antennas → angle, chirps → Doppler), then a radar encoder token.
4. **Generalisation**: DeepSense Scenario 31 (unseen; ITU challenge set 31-34, for
   literature-comparable DBA) and **DeepVerse 6G Digital Twin 31** for sim-to-real;
   then 3D LiDAR (scenarios 31-39).
5. **Overhead and latency**: confidence-adaptive sweep (measure top-K only when
   uncertain), overhead-vs-dB-loss curve, inference latency vs beam-sweep interval.
6. **DeepMIMO** made harder: larger snapshot stride / more antennas; beam-change
   windows reported separately; other receiver sets for seen/unseen streets.
7. **Demo application**: replay of real held-out passes with precomputed predictions —
   3D digital twin with predicted beam cone and ray paths, twin-vs-real view, radar
   heatmaps, LiDAR point cloud, camera with model input, beam-over-time,
   overhead-vs-loss curve, 3GPP readouts, drift monitoring on the unseen scenario;
   optional live FastAPI inference. (A clickable mockup with synthetic data exists.)
8. Final report, figures, presentation.

### 10. Expected outcomes / deliverables
- A reproducible, tested codebase (data pipelines for DeepMIMO and DeepSense 6G,
  transformer and LSTM models, cross-validation runner).
- A rigorously evaluated comparison of transformer vs LSTM for temporal beam prediction
  on real data, single- and multi-modal, 1-step and 5-step horizons.
- Quantified overhead reduction and latency in the 3GPP Rel-18/19 framing.
- Generalisation and sim-to-real results on an unseen scenario.
- Interactive demo and final thesis.

### 11. Applications
Vehicle-to-infrastructure (V2I) mmWave links, high-mobility users, fixed wireless
access with blockage, 5G-Advanced/6G gNB beam management, integrated sensing and
communication (ISAC), reduced UE power consumption from fewer beam measurements.

### 12. Limitations to state honestly
- Scenario 9 is a single site; it is not an ITU challenge scenario, so its DBA is not
  comparable to the challenge leaderboard.
- Transformer advantage over LSTM is modest and appears mainly on sensing inputs at the
  longer horizon.
- DeepMIMO as currently configured is dominated by the persistence baseline.
- Scenario 9's `unit2_direction` field is constant in the download, so travel direction
  cannot be used.
- BM-Case1 (spatial) and BM-Case2 (temporal) are both implemented; see README.

---

## TASK

Write the complete project synopsis using the CONTEXT above.

### Required structure (use the institute's format instead if one was pasted above)
1. **Title page** — title, student(s), roll no(s), guide, department, institute, year.
2. **Abstract** (200-250 words) — problem, approach, data, key preliminary result (with
   numbers vs persistence), remaining work.
3. **Keywords** (6-8).
4. **Introduction** — mmWave beam management, P1/P2/P3, why sweeping is costly, 5G-Advanced AI/ML.
5. **Problem Statement** — one crisp paragraph.
6. **Motivation and Significance** — 3GPP Rel-18/19, overhead, mobility, ISAC.
7. **Literature Survey** — organised thematically (classical/RNN → vision/multimodal →
   transformers → benchmarks/challenge), ending in a **summary table** (paper, method,
   data, result, limitation).
8. **Research Gaps Identified** — from CONTEXT §5.
9. **Objectives** — numbered, from CONTEXT §6.
10. **Proposed Methodology** —
    - 10.1 System model (BS with 64-beam codebook, moving UE, sensing at BS)
    - 10.2 Problem formulation — write it mathematically: given history
      X_{t-L+1..t} (beam indices and/or sensor features), predict
      b*_{t+h} = argmax_b P_rx(b, t+h); model outputs a distribution over 64 beams;
      cross-entropy loss; L = 8, h ∈ {1, 5}.
    - 10.3 Datasets and preprocessing (both datasets, leakage-free windowing)
    - 10.4 Model architecture (transformer + multimodal tokenisation; describe a block
      diagram in words and provide it as a Mermaid or ASCII diagram)
    - 10.5 Baselines (persistence, LSTM, multimodal LSTM)
    - 10.6 Training setup
    - 10.7 Evaluation protocol and metrics — give formulas for top-K accuracy, DBA
      (ITU definition: DBA = (1/3) Σ_{K=1..3} Y_K, Y_K = 1 − (1/N) Σ_n min_{k≤K}
      min(|ŷ_{n,k} − y_n| / Δ, 1), Δ = 5), power ratio, and dB loss = 10·log10(power ratio).
11. **Work Completed and Preliminary Results** — the tables from CONTEXT §8 with
    interpretation, the negative fine-tuning result, and the methodology corrections.
12. **Remaining Work / Work Plan** — from CONTEXT §9, as a phase table and a Gantt-style
    timeline mapped onto [[PROJECT DURATION]]. Do not invent dates if duration is unknown;
    use relative months ("Month 1-2") instead.
13. **Tools and Technologies** — hardware and software.
14. **Expected Outcomes / Deliverables**.
15. **Applications**.
16. **Limitations and Risks** (with mitigations).
17. **Conclusion**.
18. **References** — IEEE style, numbered, cited in text as [n]. Use only the papers,
    standards, and datasets listed in CONTEXT. Include arXiv IDs where given.

### Writing rules (follow strictly)
- **Never invent numbers, papers, authors, venues or results.** Use only what is in
  CONTEXT. Where an author list or venue is not given, cite by title + arXiv ID only.
- **Mark status clearly:** "has been implemented / achieved" for §7-8 content; "will be
  / is planned" for §9 content. Never present planned work as done.
- Cite each literature number to its own paper; do not merge numbers from different
  papers into one benchmark comparison.
- Do not overclaim: the transformer's advantage is "modest but fold-consistent", fusion
  "has not yet shown a significant gain", DeepMIMO results are "dominated by the
  persistence baseline". Say so plainly — honest framing is a strength here.
- Always present model accuracy alongside the persistence baseline.
- Formal third-person academic tone ("This project proposes..."), no marketing language.
- Define every acronym at first use (mmWave, MIMO, gNB, UE, SSB, CSI-RS, RSRP, ULA, DFT,
  DBA, ISAC, V2I, FMCW, LiDAR, 3GPP, NR, FR2).
- Figures: where a figure would help (system model, architecture, beam sweep vs
  prediction, results bar chart, timeline), insert a placeholder
  `[Figure n: caption — what it should show]` and, where possible, a Mermaid diagram.
- Target length: [[PAGE/WORD LIMIT]]; if none, aim for ~4,000-5,000 words excluding references.

### Output format
- Markdown with numbered headings, tables in Markdown, equations in LaTeX (`$...$`).
- After the synopsis, add a short **"Items to verify before submission"** list: any
  citation whose authors/venue you could not confirm, the TR 38.901 and MathWorks
  overhead-whitepaper references (flagged in project notes as not yet read in full),
  the ITU challenge's current status, and every `[[PLACEHOLDER]]` still unfilled.

### Optional follow-ups you may be asked for next
- A 1-page condensed version for a review form.
- A 10-12 slide synopsis presentation outline with speaker notes.
- Conversion to the institute's Word/LaTeX template.
