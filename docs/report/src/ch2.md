# CHAPTER 2: LITERATURE SURVEY

This chapter reviews the work this project builds on. It is organised by the question each line of work answers, and it compares the methods' assumptions, especially how their data were split and whether they were tested in a closed loop. Section 2.2 summarises the comparison in a table, and Section 2.3 states the gaps this project addresses.

**Search scope.** Sources were found through arXiv, IEEE Xplore and Crossref searches up to November 2026, limited to learned or geometric beam prediction on DeepSense 6G or in the 3GPP beam-management studies, plus the methods literature the project uses (conformal prediction, exposure bias). Statements such as "no study found" below refer to this search, not to the whole literature.

## 2.1 Critical Review

### 2.1.1 Beam Management and Its Standardisation

Giordani *et al.* [@giordani] give the reference tutorial on NR beam management at mmWave and show by simulation that the choice of sweep design and reporting period trades directly against access delay and overhead. Xue *et al.* [@xue_survey] extend the survey towards 6G and THz bands, where arrays and codebooks grow further and the sweep cost becomes the dominant problem. Both treat beam management as a measurement-scheduling problem, which is also the view taken here: the decision is *which beams to measure*.

The 3GPP Release 18 study [@tr38843] formalises AI/ML beam management. It defines the two sub-cases (BM-Case1 spatial, BM-Case2 temporal), the functional framework (data collection, training, inference, monitoring and life-cycle management) and the KPIs: top-K accuracy, L1-RSRP difference and the 1 dB margin. Xue *et al.* [@xue_std] summarise example evaluations from companies submitted to the study. The spatial-prediction gains are large (one company: 63.5% against 10.7% top-1), while the temporal-prediction gains are small or negative: in one evaluation the AI top-1 accuracy (56.35%) was below the non-AI baseline (63.25%). Li *et al.* [@li_jsac] design ML-based time-domain (BM-Case2) beam prediction and evaluate it both in simulation and over the air with 3GPP-compliant equipment.

**Comparison.** The standard-oriented studies have the right KPIs and system view, but they mostly use simulated channels and non-learned baselines that do not use position. The dataset-oriented studies reviewed next use real measurements but rarely the 3GPP KPIs or a closed loop. This project takes the KPIs and the closed-loop view from the first group and the real data from the second.

### 2.1.2 Datasets and Benchmarks

**DeepMIMO** [@deepmimo] generates ray-traced mmWave channels for fixed scenes. Its labels are noise-free and its UE grid moves in small steps, so consecutive best beams are highly correlated. In this project's early phase, a "repeat the last beam" baseline already reached 67.7% top-1 on DeepMIMO, against 73.2% for the transformer, which showed that the configuration was too easy to separate models.

**DeepSense 6G** [@deepsense] is a large real-world multimodal dataset recorded at 60 GHz. For Scenarios 31–34 the dataset paper describes a 16-element phased array with 64 beams that scan 90°, i.e. about 4× over-sampled. Each frame holds the measured received power of all 64 beams together with GPS and an RGB camera; radar and LiDAR are present in some scenarios. The over-sampling matters: neighbouring beams differ by only a fraction of a dB, so top-1 accuracy understates link quality (Chapter 3).

The **ITU AI/ML in 5G Challenge 2022** [@challenge] built a multimodal beam-prediction benchmark on DeepSense Scenarios 31–34, with the Distance-Based Accuracy (DBA) score and a hidden test set that includes an unseen scenario. Tian *et al.* [@tian] used a multimodal transformer; their best model used camera and GPS (55.0 M parameters) and reached a DBA of 0.7844, against 0.7162 for the best leaderboard entry, with the candidate schemes compared on the challenge test set itself. The same paper reports that a 42 k-parameter GPS-only angle model reached 0.7425, within about 4 points of the 55 M model. **This is early evidence that geometry carries most of the information**, a theme this project later measures directly in the closed loop.

### 2.1.3 Sensing-Aided Beam Prediction

**Vision.** Jiang and Alkhateeb [@jiang_cv] tracked beams 1–5 steps ahead from 8 past frames of detected bounding boxes with a small GRU on Scenario 8. They reported 64.47% top-1 but 97.66% of the optimal received power, which illustrates the near-tie effect of the over-sampled codebook. Their split is by drive sequence, so it is one of the few leak-free results in this group.

**Position.** Morais *et al.* [@morais] asked directly how useful GPS is for beam prediction, on DeepSense Scenarios 1–9 with a 60/20/20 split (method not stated). On Scenario 9 their network reached 38.7% top-1 from position alone; this project's drive-grouped GPS-only model reached 38.2% with the final training recipe. In a follow-up, Morais and Alkhateeb [@morais_track] compare position- and beam-based tracking on real data: the beam-based approach wins most of the time, but position wins for predictions at least half a second ahead.

**Radar.** Demirhan and Alkhateeb [@demirhan_tcom] predict and track beams from radar on DeepSense data, comparing a classical radar tracker with an extended Kalman filter against end-to-end learned models. In this project, radar alone tracked the beam, but adding it to the other inputs lowered top-1 by 1.3–2.0 points.

**Fusion and model size.** BEV-Fusion [@bev] fuses sensors in a bird's-eye view and reports a DBA of 0.865 on Scenarios 32–34, but on a stratified 80/10/10 split, so it is not comparable with a drive-grouped or unseen-site evaluation. Ma *et al.* [@ma_kd] predict the current and 6 future beams from 8 past camera frames on Scenario 9; a distilled student with 0.107 M parameters loses only about 1.6 points of top-1 against a 1.79 M-parameter teacher (43.4% against 44.9%), although their validation set is also their test set.

**Comparison of the sensing results.** Three patterns appear across this group.

1) Small models match large ones: 0.107 M against 1.79 M parameters [@ma_kd], and 42 k against 55 M [@tian].
2) Gains from extra modalities are small and inconsistent. Orimogunje *et al.* found that adding the camera *lowered* top-1 on Scenario 33 from 0.60 to 0.51 [@orimo_icaiic], with the same frame's full sweep as an input, an easier task than prediction. This project's pre-registered test found camera harm at two of three new scenarios (Chapter 5).
3) The highest numbers come from random or sample-level splits. Splits by sequence or segment give top-1 of roughly 0.39–0.65 across related tasks: 0.393 for BeamGuard on a 5-step forecast [@beamguard] and 64.5% one step ahead on the easier Scenario 8 [@jiang_cv].

### 2.1.4 Temporal Prediction from Beam History

Oliveira *et al.* [@oliveira] exploit the temporal correlation of beams in vehicular networks with deep learning on ray-traced data. Their input history mixes measured values with the model's own predictions in between, and they criticise earlier trackers for assuming "perfect knowledge of previous beam selections". This is the closest prior work to this project's closed-loop question; it differs in using simulated channels and in not modelling NR report quantisation. Vaswani *et al.* [@vaswani] introduced the transformer; this project uses its self-attention because it handles short sequences of mixed tokens (beam indices and position features) with one shared stack. The LSTM [@lstm] is the usual recurrent baseline. Earlier comparisons between the two were often confounded by different inputs; this project compares them on identical inputs and folds.

### 2.1.5 Generalisation to New Sites and Digital Twins

BeamGuard [@beamguard] trained on Scenarios 32 and 33 and tested on Scenarios 31 and 34: top-1 fell to 0.7–6%, which shows how strongly learned predictors absorb site-specific structure. Alkhateeb *et al.* [@alkhateeb_dt] report that a network trained only on a digital replica of DeepSense Scenario 1 reached 91.4% top-2 accuracy on unseen real data, and that fine-tuning on fewer than 20 real points brought it near-optimal. Arnold *et al.* [@arnold_dt] built vision-assisted digital twins of Scenarios 31–34. For the coarse first-stage beam of a two-level codebook, a GPS line-of-sight baseline reached 77.1% top-1 against 86.3% for a learned model, and an untrained digital twin reached a DBA of 0.90 against 0.87 for the learned model. Both findings are consistent with this project's result that geometry explains most, but not all, of the learned gain.

**Comparison.** Generalisation is usually tested either not at all (random splits) or as one train/test pair of scenarios, and small adaptation budgets appear for single target scenarios. No study found here used leave-one-site-out evaluation over many sites with a fixed, small adaptation budget, as this project does (8 sites, 2 adaptation drives per scenario).

### 2.1.6 Reliability: Adaptive Beam Sets and Conformal Prediction

A fixed K wastes beams when the model is confident and is too small when it is not. Hiam *et al.* [@hiam] select a variable number of beams from temperature-calibrated probabilities until a cumulative threshold is reached, so adaptive K is not new. Conformal prediction [@angelopoulos] gives prediction sets with a distribution-free coverage guarantee, and adaptive conformal inference (ACI) [@gibbs] keeps that guarantee under distribution shift by updating the threshold online. Zarei and Kang [@zarei] add a beam-transition penalty to the conformal score for GPS-aided UAV beam tracking and report 0.945 empirical coverage with 3.61 beams on average in closed-loop operation, with the split-conformal guarantee. None of these updates its threshold online from audit sweeps while tracking a V2I link, which this project tests in experiment E11.

### 2.1.7 Exposure Bias and Closed-Loop Effects

A sequence model trained on true histories but run on its own past outputs suffers **exposure bias**: an early mistake corrupts its next input. DAgger [@ross] is a standard remedy. In beam prediction the effect is direct: if the model serves a wrong beam, the next input history contains that wrong beam. Jiang *et al.* [@jiang_lidar] come closest on real data: on DeepSense Scenario 8, a GRU that predicts future beams from the previous 8 optimal beams loses accuracy when it is run on its own predicted beams, while a LiDAR-input model needs no past beams. No study found here measured this loss in dB with served-beam-only histories under NR measurement error and report quantisation, across many sites. This project does so in E5 and E10, and tests DAgger and noise-injected training.

### 2.1.8 Evaluation Methodology

Random or sample-level splits are common in the beam-prediction papers reviewed above [@bev]. When samples from one drive fall on both sides of a split, near-duplicate frames leak information; Kapoor and Narayanan [@kapoor] list such non-independence among the main causes of leakage in machine-learning-based science. This project measured the inflation directly: up to +10 points top-1 at a 5-step horizon on Scenarios 32–34. Here, the drive is the resampling unit for every confidence interval.

## 2.2 Summary Table

{tab:lit} compares the most relevant prior works on data, method, split, headline result and cost. Numbers from different papers are not directly comparable unless the split and metric match; the split column shows why.

TAB lit | Comparison of prior work (DS = DeepSense 6G scenario; top-1 unless stated).
| Work | Data | Inputs / method | Split | Headline result | Cost / efficiency | Main limitation |
| Tian et al. 2023 [@tian] | DS 31–34 | Multimodal transformer; best model camera + GPS | Random dev split; hidden challenge test | DBA 0.784 (best leaderboard 0.716) | 55.0 M params; GPS-angle model 42 k params, DBA 0.743 | Open loop; schemes compared on the test set |
| Morais et al. 2023 [@morais] | DS 1–9 | GPS only | 60/20/20 (method not stated) | 38.7% top-1 on Scenario 9 | Very small | Position only |
| Jiang, Alkhateeb 2022 [@jiang_cv] | DS 8 | 8 past frames of boxes, GRU | By sequence | 64.5% top-1, 97.7% of optimal power | GRU hidden 64 | One site; open loop |
| Demirhan, Alkhateeb 2026 [@demirhan_tcom] | DeepSense radar | EKF tracker + classifier; CNN / LSTM / transformer | Not compared here | Radar-aided prediction and tracking on real data | Not compared here | Radar only |
| Jiang et al. 2023 [@jiang_lidar] | DS 8 | LiDAR, or past 8 beams; GRU | By drive sequence | Beam-history model degrades when fed its own predictions | Not compared here | One site; no dB loss |
| Ma et al. 2026 [@ma_kd] | DS 9 | 8 past camera frames, attention + distillation | 80/20, validation = test | Teacher 44.9%, student 43.4% | 1.79 M vs 0.107 M params | No held-out test |
| BeamGuard 2026 [@beamguard] | DS 32+33 | Multimodal, 5-step forecast | Segment level | 0.393 / 0.778 / 0.897 (top-1/3/5) | 39.6 M params | Cross-site collapse to 0.7–6% |
| Orimogunje et al. 2026 [@orimo_icaiic] | DS 33 | Same-frame mmWave power, GPS, camera | Contiguous 70/15/15 | Power 0.60; + camera 0.51; GPS only 0.31 | Not stated | Input contains the current sweep |
| BEV-Fusion 2026 [@bev] | DS 31–34 | Bird's-eye-view sensor fusion | Stratified 80/10/10 | DBA 0.865 (S32–34) | Multi-sensor | Sample-level split |
| Arnold et al. 2024 [@arnold_dt] | DS 31–34 | Vision-built digital twin | Challenge test set | GPS-LoS 77.1% vs learned 86.3% (coarse beam); twin DBA 0.90 vs 0.87 | Twin construction | No closed loop |
| Hiam et al. 2026 [@hiam] | DS 8 | Confidence-guided adaptive beam set | Not compared here | Variable K from cumulative confidence | Calibration only | No coverage guarantee under shift |
| Xue et al. 2024 [@xue_std] | 3GPP company simulations | AI/ML BM-Case1/Case2 | Simulator | Spatial: 63.5% vs 10.7% non-AI; temporal: small or negative gains | Varies | Simulated channels |

## 2.3 Identification of Research Gaps

The review leads to six gaps, each of which shaped a design choice in Chapter 3.

1) **Open loop versus closed loop.** Most temporal predictors are trained and scored with true past best beams. Oliveira *et al.* feed predictions back on simulated channels, and Jiang *et al.* [@jiang_lidar] show the accuracy decay on one real site. No study found measured, in dB and across many sites, how much of the gain survives on real drives when the model sees only its own served beams under NR measurement error and report quantisation.
2) **Geometric baselines in the same task.** Strong baselines do appear: GPS-only models [@tian; @morais], position-based tracking [@morais_track], a classical radar tracker [@demirhan_tcom] and a GPS line-of-sight baseline [@arnold_dt]. Few compare a temporal predictor against a self-calibrating GPS tracker and a periodically re-sweeping hold in the same closed-loop task, so it is unclear how much a model learns beyond geometry.
3) **Leaky splits and post-hoc selection.** Random or sample-level splits can leak between near-duplicate frames, and models are often chosen on the data on which they are reported (schemes compared on the test set [@tian], a validation set reused as the test set [@ma_kd]), a recognised form of leakage [@kapoor]. No pre-registered evaluation was found.
4) **Generalisation with a small adaptation budget.** Cross-site tests are single pairs and show collapse, and few-sample adaptation has been studied for single target scenarios. No study found measured leave-one-site-out transfer over many sites with a fixed, small amount of site data.
5) **Reliability and cost in system units.** Adaptive beam sets [@hiam] and conformal beam tracking with empirical coverage in closed loop [@zarei] exist, but no conformal shortlist that updates online from audit sweeps was found for V2I tracking. Overhead is usually reported as a fraction of beams, not as airtime per UE on real drives, so it is unclear when prediction actually pays.
6) **From model to deployment.** TR 38.843 defines life-cycle management (applicability checks, monitoring, fallback to non-AI operation) [@tr38843], but none of the learned-predictor papers reviewed here describes a served implementation of it or checks that a served model reproduces the evaluated policy.

POBOX PO2 Problem analysis: published results are compared by split, metric and loop condition, and six gaps are derived (Sections 2.1–2.3). ;; PO11 Life-long learning: the review covers work up to 2026, including the 3GPP Release 18 study and conformal inference and exposure-bias literature from outside the wireless field. ;; PO10 Project management and finance: data-access costs were weighed against scope; the paid DataPort subscription was not taken, and free public data and open-source tools were used instead (Section 5.3.4).
