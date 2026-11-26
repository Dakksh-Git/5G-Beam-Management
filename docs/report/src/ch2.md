# CHAPTER 2: LITERATURE SURVEY

This chapter reviews the work this project builds on. It is organised by the question each line of work answers, not by date, and it compares the methods' assumptions, especially how their data were split and whether they were tested in a closed loop. Section 2.2 summarises the comparison in a table, and Section 2.3 states the gaps this project addresses.

## 2.1 Critical Review

### 2.1.1 Beam Management and Its Standardisation

Giordani *et al.* [@giordani] give the reference tutorial on NR beam management at mmWave. They describe the initial-access and tracking procedures and show by simulation that the choice of sweep design and reporting period trades directly against access delay and overhead. Xue *et al.* [@xue_survey] extend the survey towards 6G and THz bands, where arrays and codebooks grow further and the sweep cost becomes the dominant problem. Both surveys treat beam management as a measurement-scheduling problem, which is also the view taken in this report: the decision is *which beams to measure*.

The 3GPP Release 18 study [@tr38843] formalises AI/ML beam management. It defines the two sub-cases (BM-Case1 spatial, BM-Case2 temporal), the functional framework (data collection, training, inference, monitoring and life-cycle management) and the KPIs: top-K accuracy, L1-RSRP difference and the 1 dB margin. Xue *et al.* [@xue_std] summarise the evaluations submitted by companies to the study. These evaluations use system-level simulators with idealised measurements and report large gains over non-AI baselines. Jayaweera *et al.* [@jayaweera] evaluate integrated ML models for 5G-Advanced beam management with a calibrated simulator and also find a clear overhead reduction.

**Comparison.** The standard-oriented studies have the right KPIs and system view but use simulated channels and mostly non-learned baselines that never use position. The dataset-oriented studies reviewed next use real measurements but rarely the 3GPP KPIs or a closed loop. This project takes the KPIs and the closed-loop view from the first group and the real data from the second.

### 2.1.2 Datasets and Benchmarks

**DeepMIMO** [@deepmimo] generates ray-traced mmWave channels for fixed scenes and is widely used to train beam predictors. Its labels are noise-free, and the UE grid moves in small steps, so consecutive best beams are highly correlated. In this project's early phase, a "repeat the last beam" baseline already reached 67.7% top-1 on DeepMIMO, against 73.2% for the transformer, which showed that the configuration was too easy to separate models.

**DeepSense 6G** [@deepsense] is a large real-world multimodal dataset recorded with a 60 GHz phased array, using a 16-element array with an over-sampled 64-beam codebook. Each frame holds the measured received power of all 64 beams together with GPS, RGB camera, radar and LiDAR from a roadside base station and a test vehicle. The over-sampling matters: neighbouring beams differ by only a fraction of a dB, so top-1 accuracy understates link quality (Chapter 3).

The **ITU AI/ML in 5G Challenge 2022** [@challenge] built a multimodal beam-prediction benchmark on DeepSense scenarios 31–34. It introduced the Distance-Based Accuracy (DBA) score and a hidden test set that includes a scenario unseen in development. The best-known follow-up, Tian *et al.* [@tian], used a multimodal transformer (camera, LiDAR, radar and GPS, 55.0 M parameters) and reached a DBA of 0.7844, against 0.7162 for the best leaderboard entry. The same paper reports that a 42 k-parameter GPS-only angle model reached 0.7425, within about 4 points of the 55 M model. **This is early evidence that geometry carries most of the information**, a theme this project later measures directly in the closed loop.

### 2.1.3 Sensing-Aided Beam Prediction

**Vision.** Alrabeiah *et al.* [@alrabeiah] first showed that a camera at the base station can predict beams and blockage. Charan *et al.* [@charan_vp] fused vision and position on DeepSense scenarios 5 and 6 (32 beams). Their top-1 accuracy was 71.3% / 72.3% (day / night) for vision, 61.6% / 53.3% for position and 75.9% / 73.7% fused, but on a 70/30 random split within each location with no separate test set. Imran *et al.* [@imran] replaced raw images with semantic masks and boxes at similar accuracy and far lower compute. Jiang and Alkhateeb [@jiang_cv] tracked beams 1–5 steps ahead from 8 past frames of detected bounding boxes with a small GRU (hidden size 64) on Scenario 8. They reported 64.47% top-1 but 97.66% of the optimal received power, which illustrates the near-tie effect of the over-sampled codebook. Their split is by drive sequence, so it is one of the few leak-free results in this group.

**Position.** Morais *et al.* [@morais] asked directly how useful GPS is for beam prediction on Scenario 9. With a random 60/20/20 split they report about 38.7% top-1 from position alone; this project's pass-grouped GPS-only model reached 34.6% on the same scenario.

**Radar.** Demirhan and Alkhateeb [@demirhan] predicted beams from range-angle and range-velocity radar maps. In this project, radar alone tracked the beam (Spearman correlation 0.93 between radar peak angle and best beam on Scenario 9), but adding it to the other inputs lowered top-1 by 1.3–2.0 points.

**Multimodal transformers and fusion.** AMBER [@amber] masks missing modalities in a transformer and reports a DBA of 0.929, and BEV-Fusion [@bev] fuses sensors in a bird's-eye view and reports 0.865 on scenarios 32–34. Both scores come from random or stratified frame-level splits, so they are not comparable with a pass-grouped or unseen-site evaluation. BeamLLM [@beamllm] uses a large language model as the sequence predictor. LinFormer [@linformer] shows for MIMO channel prediction that a linear-attention transformer can match full attention at much lower complexity. This supports keeping beam predictors small.

**Long-term tracking.** Ma *et al.* [@ma_attn; @ma_kd] predict the current and 6 future beams from 8 past camera frames on Scenario 9. Their attention model has 1.79 M parameters; a distilled student with 0.107 M parameters loses only about 1.6 points of top-1 (43.4% against 44.9%). Their validation set is also their test set. A later paper by the same group [@ma_lw] trains on Scenarios 9 and 31 merged (80/20 per scenario) and reports top-1 of about 0.38–0.42; its "cross-environment" setting is merged training, not transfer to an unseen site.

**Comparison of the sensing results.** Three patterns appear across this group.

1) Small models match large ones: 0.107 M against 1.79 M parameters [@ma_kd], and 42 k against 55 M [@tian].
2) Gains from extra modalities are small and inconsistent. The camera helped on unseen Scenario 31 in [@tian], but Orimogunje *et al.* found that adding the camera *lowered* top-1 on Scenario 33 from 0.60 to 0.51 [@orimo_icaiic]. This project's pre-registered test found the same harm at two of three new scenarios (Chapter 5).
3) The highest numbers come from frame-level splits. Leak-free splits (by sequence or segment) give top-1 of roughly 0.39–0.65: 0.393 for BeamGuard on a 5-step forecast [@beamguard], 50.9% on Scenario 31 [@orimo_vtc] and 64.5% on the easier Scenario 8 [@jiang_cv].

### 2.1.4 Temporal Prediction from Beam History

Oliveira *et al.* [@oliveira] exploit the temporal correlation of beams in vehicular networks with deep learning. As in the camera-based trackers above, the history such temporal predictors are trained on is a history of measured best beams. Vaswani *et al.* [@vaswani] introduced the transformer, whose self-attention suits short, irregular sequences of mixed tokens (beam indices and position features). The LSTM [@lstm] is the usual recurrent baseline. Earlier comparisons between the two were often confounded by different inputs. This project compares them on identical inputs and folds.

### 2.1.5 Generalisation to New Sites and Digital Twins

BeamGuard [@beamguard] trained on Scenarios 32 and 33 and tested on Scenarios 31 and 34: top-1 fell to 0.7–6%, which shows how strongly learned predictors absorb site-specific structure. Jiang and Alkhateeb [@jiang_dt] asked whether a model trained on a digital twin can be deployed in reality. On DeepSense Scenario 1, a network trained on the twin reached 91.4% top-2 on real data, and fine-tuning on fewer than 20 real points was near-optimal; the paper does not state an explicit train/test split. Arnold *et al.* [@arnold_dt] built vision-assisted digital twins of Scenarios 31–34. They report a GPS line-of-sight baseline at 77.1% top-1 against 86.3% for a learned end-to-end model. Their baseline is a strong geometric reference, and it is consistent with this project's finding that geometry explains most, but not all, of the learned gain.

**Comparison.** Generalisation is usually tested either not at all (random splits) or as one train/test pair of scenarios. No study found here used leave-one-site-out evaluation over many sites with a fixed, small adaptation budget, as this project does (8 sites, 2 adaptation drives).

### 2.1.6 Reliability: Adaptive Beam Sets, Conformal Prediction and Filtering

A fixed K wastes beams when the model is confident and is too small when it is not. Hiam *et al.* [@hiam] select a variable number of beams from temperature-calibrated probabilities until a cumulative threshold is reached (on Scenario 8), so adaptive K is not new. Conformal prediction [@angelopoulos] gives prediction sets with a distribution-free coverage guarantee. Adaptive conformal inference (ACI) [@gibbs] keeps that guarantee under distribution shift by updating the threshold online. Simeone *et al.* [@simeone_cc] argue for conformal calibration of black-box AI in wireless systems, and SCAN-BEST [@scanbest] gives near-field beam selection formal reliability guarantees. None of these was found applied to closed-loop beam tracking with audit sweeps, which this project tests in experiment E11. KalmanNet [@kalmannet] learns the gain of a Kalman filter with partially known dynamics; a classical Kalman filter on position is the natural next baseline for this work (Section 6.4).

### 2.1.7 Exposure Bias and Closed-Loop Effects

A sequence model trained on true histories but run on its own past outputs suffers **exposure bias**: an early mistake corrupts its next input. Scheduled sampling [@bengio] and DAgger [@ross] are the standard remedies, and Yuan *et al.* [@yuan_eb] review further fixes for recurrent predictors. In beam prediction this effect is direct: if the model serves a wrong beam, the next input history contains that wrong beam. Bernadas i Busquets *et al.* [@bernadas] model beam misalignment in 3GPP NR analytically, but no learned-predictor study found here measured the open-loop to closed-loop gap on real drives. This project does so in E5 and E10 and tests both remedies.

### 2.1.8 Evaluation Methodology

Random frame-level splits are common in the beam-prediction papers reviewed above [@amber; @bev; @ma_lw]. Because consecutive frames of one drive are near-duplicates, such splits leak information. This project measured the inflation directly: up to +10 points top-1 at a 5-step horizon on Scenarios 32–34, and near zero on Scenario 9 with its 136 drives. Varoquaux [@varoquaux] shows that cross-validation error bars from small samples are much wider than fold standard errors suggest. Here, the drive (pass) is used as the resampling unit for every confidence interval.

## 2.2 Summary Table

{tab:lit} compares the most relevant prior works on data, method, split, headline result and cost. "Cost" is the model size or compute where the paper states it. Numbers from different papers are not directly comparable unless the split and metric match. The split column shows why.

TAB lit | Comparison of prior work (DS = DeepSense 6G scenario; top-1 unless stated).
| Work | Data | Inputs / method | Split | Headline result | Cost / efficiency | Main limitation |
| Tian et al. 2023 [@tian] | DS 31–34 | Camera + GPS (+ LiDAR, radar), multimodal transformer | Random dev split; hidden challenge test | DBA 0.784 (best leaderboard 0.716) | 55.0 M params; GPS-angle model 42 k params, DBA 0.743 | Open loop; random development split |
| Charan et al. 2022 [@charan_vp] | DS 5, 6 | Vision, position, fused; ResNet-50 / MLP | 70/30 per location | Fused 75.9% / 73.7% (day/night) | ResNet-50 backbone | No held-out test set |
| Morais et al. 2023 [@morais] | DS 9 | GPS only | Random 60/20/20 | About 38.7% top-1 | Very small | Random split |
| Jiang, Alkhateeb 2022 [@jiang_cv] | DS 8 | 8 past frames of boxes, GRU | By sequence | 64.5% top-1, 97.7% of optimal power | GRU hidden 64 | One site; open loop |
| Demirhan, Alkhateeb 2022 [@demirhan] | DeepSense radar | Range-angle / range-velocity maps, deep learning | Not compared here | Radar alone predicts beams in a real deployment | Not compared here | Radar only; no fusion with position |
| Ma et al. 2026 [@ma_kd] | DS 9 | 8 past camera frames, attention + distillation | 80/20, validation = test | Teacher 44.9%, student 43.4% | 1.79 M vs 0.107 M params | No held-out test |
| BeamGuard 2026 [@beamguard] | DS 32+33 | Multimodal, 5-step forecast | Segment level | 0.393 / 0.778 / 0.897 (top-1/3/5) | Not stated | Cross-site collapse to 0.7–6% |
| Orimogunje et al. 2026 [@orimo_icaiic] | DS 33 | mmWave power, GPS, camera | Contiguous 70/15/15 | Power 0.60; + camera 0.51; GPS only 0.31 | Not stated | One scenario |
| AMBER 2025 [@amber] | DS 31–34 | Masked multimodal transformer | Random 80/20 | DBA 0.929 | Transformer | Random split |
| BEV-Fusion 2026 [@bev] | DS 31–34 | Bird's-eye-view sensor fusion | Stratified 80/10/10 | DBA 0.865 (S32–34) | Multi-sensor BEV | Frame-level split |
| Arnold et al. 2024 [@arnold_dt] | DS 31–34 | Vision-built digital twin | Not compared here | GPS-LoS 77.1% vs learned 86.3% | Twin construction | No closed loop |
| Hiam et al. 2026 [@hiam] | DS 8 | Confidence-guided adaptive beam set (temperature-calibrated) | Not compared here | Variable K from cumulative confidence | Calibration only | No coverage guarantee under shift |
| Xue et al. 2024 [@xue_std] | 3GPP simulations | AI/ML BM-Case1/Case2 | Simulator | 63.5% vs 10.7% non-AI; 0.36 vs 4.22 dB | Varies by company | Simulated channels, ideal measurement |
| **This project** | **DS 1–9, 31–34 (13 scenarios, 8 sites)** | **Served beams + GPS transformer; GPS tracker; union hybrid** | **Leave one site out + 2-pass adaptation; closed loop, C0/C1** | **Union hybrid K = 3: 0.24–1.95 dB under C1; confirmed −0.12 dB vs model, −0.49 dB vs tracker** | **164 k params, 328 KB INT8, about 0.3 ms inference** | **One testbed; replay, not over the air** |

## 2.3 Identification of Research Gaps

The review leads to six gaps, each of which shaped a design choice in Chapter 3.

1) **Open loop versus closed loop.** Temporal predictors are trained and scored with true past best beams. No study found measured how much of the gain survives when the model sees only its own served beams under NR measurement error and report quantisation.
2) **Weak baselines.** Learned predictors are usually compared with "repeat the last beam" or random selection, rarely with a calibrated geometric (GPS) tracker or a hold strategy that re-sweeps periodically. Without strong baselines, it is unclear whether a model learns anything beyond geometry.
3) **Leaky splits and post-hoc selection.** Frame-level splits leak between near-duplicate frames, and models, epochs and fusion variants are chosen on the same data on which they are reported. Pre-registered, drive-grouped evaluation is absent from this literature.
4) **Generalisation with a small adaptation budget.** Cross-site tests are single pairs and show collapse. No study measured leave-one-site-out transfer over many sites with a fixed, small amount of site data, or checked robustness when neighbouring base stations are also held out.
5) **Reliability and cost in system units.** Adaptive beam sets exist, but there is no coverage guarantee under drift in a closed loop. Overhead is reported as a fraction of beams, not as airtime per UE, so it is unclear when prediction actually pays.
6) **From model to deployment.** There is little evidence that a served model reproduces exactly the policy that was evaluated, and life-cycle management (applicability checks, fallback) is discussed in the standard but rarely implemented.

POBOX PO2 Problem analysis: published results are compared by split, metric and loop condition, and six gaps are derived (Sections 2.1–2.3). ;; PO11 Life-long learning: the review covers work up to 2026, including the 3GPP Release 18 study, conformal inference and exposure-bias literature from outside the wireless field, all verified against the primary sources. ;; PO10 Project management and finance: data-access costs were weighed against scope. The paid DataPort subscription for cross-dataset validation was not taken, and free public data (DeepSense 6G, DeepMIMO) and open-source tools were used instead (Section 5.3).
