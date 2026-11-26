# CHAPTER 1: INTRODUCTION

## 1.1 Background of the Problem

The fifth generation of mobile networks (5G New Radio, NR) opened the millimetre-wave (mmWave) bands of Frequency Range 2 (FR2, 24.25–71 GHz) to cellular service. These bands offer hundreds of megahertz of contiguous spectrum, but a mmWave signal loses far more power over distance than a sub-6 GHz signal and is blocked by people, vehicles and foliage [@rappaport]. The loss is recovered with large antenna arrays at the base station (gNB) and often at the user equipment (UE), which concentrate energy into narrow, high-gain beams [@xue_survey]. A narrow beam is useful only while it points at the user. Choosing, maintaining and recovering the beam pair is called **beam management**.

In 3GPP NR, beam management works in three procedures [@giordani; @xue_survey]. In **P1** (initial acquisition) the gNB sweeps a codebook of wide beams using synchronisation signal blocks (SSB) and the UE reports the strongest one. In **P2** the gNB refines its transmit beam with channel state information reference signals (CSI-RS), and in **P3** the UE refines its receive beam. The UE reports layer-1 reference signal received power (L1-RSRP) for the measured beams [@ts38214; @ts38215]. When the link degrades, a beam-failure recovery procedure sweeps again. Every measured beam occupies time-frequency resources, reference-signal power and UE processing, so the cost of beam management grows with the codebook size. Larger arrays give narrower beams, but they need more beams to cover the same sector, so the sweep becomes longer exactly when the link becomes more directional [@heng_cm].

Mobility makes the problem worse. A vehicle passing a roadside base station at 10–15 m crosses many beams per second, so the best beam must be re-found frequently, and each re-sweep costs airtime that could carry data. This is the setting studied in this project: a 60 GHz vehicle-to-infrastructure (V2I) link with a 64-beam codebook at the base station, recorded on real streets in the DeepSense 6G dataset [@deepsense].

## 1.2 Motivation and Need

If the network could **predict** the best beam, it would need to measure only a short list of K candidate beams instead of all 64. The overhead saved per decision is 1 − K/64: about 95% for K = 3. Prediction can use the history of beams served so far and side information such as the vehicle's GPS position, camera images, radar or LiDAR, which mmWave base stations may carry for other reasons.

This idea has moved from research into standardisation. The 3GPP Release 18 study on artificial intelligence and machine learning for the NR air interface (TR 38.843) selected beam management as one of its three use cases [@tr38843; @lin_rel18]. It defines two sub-cases:

- **BM-Case1, spatial prediction:** predict the best beam of a full set (Set A) from measurements of a smaller set (Set B) taken at the same time.
- **BM-Case2, temporal prediction:** predict the best beam at a future time from past measurements.

The study also defines the key performance indicators (KPIs) used in this report: top-K beam prediction accuracy, the L1-RSRP difference in dB between the predicted and the best beam, and the share of predictions within a 1 dB margin. A standardisation overview summarises example company evaluations submitted to the study [@xue_std]. In one company's spatial-prediction evaluation, AI reached 63.5% top-1 accuracy against 10.7% for a non-AI baseline, with an L1-RSRP difference of 0.36 dB against 4.22 dB. For temporal prediction, the case studied in this report, the reported gains are small or negative: in one evaluation the AI top-1 accuracy (56.35%) was below the non-AI baseline (63.25%). Release 19 continues the work as a normative item.

The need for this project comes from a gap between such headline numbers and deployment. Most published learned predictors are evaluated **open loop**: the model's input history contains the true past best beams, which only an exhaustive sweep could provide. A deployed predictor sees only the beams it served itself, measured with error and reported in quantised steps. Whether learned prediction keeps its advantage under those conditions, against strong non-learned baselines such as GPS geometry, is the question that motivates the second half of this work.

## 1.3 Problem Statement

Given a mmWave base station with a fixed 64-beam codebook and a moving vehicle, choose at every frame (about every 0.1 s) a short list of K beams to measure. The aim is that the strongest measured beam is as close as possible in received power to the true best beam, using only information available at decision time: the beams served so far and the vehicle's GPS fixes. The solution must work at a base-station site that was not used for training, after at most a small amount of site-specific adaptation. It must be evaluated in a closed loop under realistic NR measurement. Its gain must be stated against the strongest available non-learned alternatives, with pre-registered statistical rules rather than post-hoc selection.

Formally, let *P*~t~(*b*) be the received power of beam *b* ∈ {1, …, 64} at frame *t*, and *b*~t~^∗^ = argmax~b~ *P*~t~(*b*). A strategy selects a set *S*~t~ of K beams from the information available before frame *t*, measures them, and serves the beam *b̂*~t~ in *S*~t~ with the strongest measured power *P̃*~t~(*b*), where *P̃* is the measured (noisy, quantised) power. The cost is the overhead K/64. The quality is the loss in dB of the served beam against the best beam, defined in {eq:loss} (Chapter 3).

## 1.4 Objectives

The specific technical challenge is to cut the beam sweep by more than 90% at an unseen site while keeping the loss of the served beam close to that of an exhaustive sweep, and to prove the result under deployment-like conditions.

The synopsis (October 2026) set broader goals, including sim-to-real transfer with the DeepVerse digital twin of Scenario 31 and a 3D digital-twin demonstration. After the internal audit of 6 November 2026, the objectives were consolidated into the five below, and their numeric criteria were fixed at that stage; the O2 threshold is the pre-registered rule of experiment E5. The digital-twin objective was dropped because the audit invalidated the twin results (the twin's codebook had been fitted on validation labels), and the demonstration was built as a 2D map-and-panels replay instead of a 3D twin. The five objectives are:

1) **O1, learned predictor.** Build a transformer that predicts the best beam from served-beam history and GPS. On drive-grouped cross-validation it must beat the persistence baseline (repeat the last beam) and match or beat an LSTM given identical inputs.
2) **O2, unseen sites.** Train on the other sites (leave one site out) and adapt with at most two labelled drives per scenario, so that the adapted model beats hold-and-local-sweep (re-measuring the last served beam and its neighbours) at equal K at a majority (at least 6 of 8) of unseen sites.
3) **O3, honest closed-loop evaluation.** Evaluate every strategy at all 8 sites in a closed-loop replay with exact (C0) and realistic (C1: 1 dB error plus NR L1-RSRP report quantisation) measurement, against strong non-learned baselines (a self-calibrating GPS tracker, hold with periodic refresh, a noisy full sweep). Every comparison must use a reading rule fixed before its results exist, a drive-level bootstrap, and Holm correction (a step-down adjustment of p-values for running several tests at once).
4) **O4, overhead in 3GPP units.** Quantify the sweep overhead saved (target: K ≤ 5, at least 92% of beams not measured) and the airtime cost per UE for the uplink and the downlink, and find where prediction pays.
5) **O5, deployability.** Deliver a model under 1 MB with decision latency under 5 ms on a laptop CPU, in a service that reproduces the evaluated policy exactly, with automated tests, a model card and a containerised build.

Chapter 5 checks each objective against these criteria ({tab:objectives}).

## 1.5 Social and Environmental Relevance

mmWave links are one of the few ways to deliver multi-gigabit wireless capacity in dense cities, stadiums and transport corridors, and fixed wireless access over mmWave can bring broadband to areas where laying fibre is slow or costly. Making these links cheaper to operate widens access.

**Energy and spectrum.** Every beam measurement costs transmit energy at the gNB, receive processing at the UE and airtime that cannot carry data. A full 64-beam sweep every 100 ms occupies 0.57% of the airtime per UE in the configuration analysed in Chapter 5, and a 3-beam measurement 0.035%. At 16 vehicles per cell, the sweep alone would use about 9.1% of the airtime against about 0.57% for the 3-beam predictor. Fewer measurements also mean less UE battery spent on beam reports.

**Road transport.** Reliable V2I links carry safety messages, map updates and remote-driving support. A predictor that keeps the beam on a moving vehicle without a long re-sweep shortens outages.

**Responsible data use.** The work uses a public research dataset under its licence (CC BY-NC-ND 4.0) and only beam indices and GPS positions relative to the base station. No personal data is collected or redistributed. Section 6.2 discusses the ethical points in more detail.

## 1.6 Project Plan

### 1.6.1 Work Breakdown Structure

The work was divided into five packages ({fig:wbs}): study and planning; the data platform; models; evaluation; and deployment and documentation. Each package ended in an artefact that the next one depended on. For example, the drive-grouped splits (work package 2.2) had to exist before any model comparison (work package 4.2) could be trusted, and the closed-loop replay (work package 4.3) had to exist before the service (work package 5.1) could be checked for parity with it.

FIG wbs | figs/fig_wbs.png | Work breakdown structure of the project. | 6.3

### 1.6.2 Timeline (Gantt Chart)

{fig:gantt} shows the timeline. The engineering bars are dated by the project's git history (194 commits from 28 September to 10 November 2026). The study phase before the first commit, the synopsis phase in October and the documentation work after 10 November (demonstration polish, paper draft, research review and this report) produced no code commits and are shown approximately. The project ran in three technical phases:

- **Phase 1 (28–30 September):** the code scaffold, a DeepMIMO simulation pipeline and the first real-data models on DeepSense Scenario 9.
- **Phase 2 (4–8 November):** 3GPP KPIs, BM-Case1 and Case2, radar, LiDAR and camera inputs, Scenario 31, an internal audit, and a pre-registered confirmatory test on three untouched scenarios.
- **Phase 3, v2 (8–10 November):** a rebuilt benchmark over 13 scenarios and 8 sites with 13 pre-registered experiments (E1–E13) and deployment engineering, followed by the demonstration, paper draft and report.

FIG gantt | figs/fig_gantt.png | Project timeline. Engineering work is dated by git commits; the study phases are approximate. | 6.3

### 1.6.3 Roles and Responsibilities

This was an individual project carried out under the supervision of the project guide. {tab:roles} lists the responsibilities. Annexure IV records the contributions in the form the NBA framework asks for.

TAB roles | Roles and responsibilities.
| Role | Person | Responsibilities |
| Student (project lead, developer, analyst) | Dakksh Gupta (23119041) | Problem definition, literature study, data pipelines, models, experiments, statistics, deployment, demonstration, documentation and report |
| Project supervisor | Prof. Vijay Khare | Guidance on scope and direction, periodic review of progress, approval of the synopsis and the final report |
| Associate Head of Department | Associate Head, Department of ECE | Departmental review and certification |
| External data provider (not a team member) | DeepSense 6G team, Arizona State University | Public dataset used under CC BY-NC-ND 4.0 |

### 1.6.4 Challenges and Risk Management

Several risks were identified at the start, and others appeared during the work. {tab:risks} lists the main ones with the mitigation that was actually applied.

TAB risks | Risks and how they were managed.
| Risk | Effect if ignored | Mitigation applied |
| Data leakage between overlapping windows | Inflated accuracy (up to +10 points top-1 measured at a 5-step horizon) | Splits by whole drive; windows never cross a drive; leakage probes |
| Tuning on the reported data | Results that do not transfer | Audit on 6 November; pre-registered confirmatory test on untouched scenarios S32–S34; every v2 experiment pre-registered |
| Stacking leak in fine-tuned camera features | The camera model looked strong but made sequence models worse | Cross-fitted camera probabilities, checked with a linear-probe leakage test |
| Open-loop metrics overstating gains | Overhead claims that cannot be achieved | Closed-loop replay; open-loop numbers labelled as upper bounds |
| Weak baselines | Gains that vanish against a good non-learned method | E7 baseline suite (tracker, hold + refresh, noisy full sweep) |
| Laptop compute and memory limits | Crashed or slow runs | At most 3 GPU jobs; batched training engine (8.3× throughput per replica with 15 replicas); resumable drivers with exit markers |
| Code change during a running experiment | E1 crashed on 8 November after a merge into the working copy | Long runs from their own worktree; drivers write an exit marker; waiters check for tracebacks |
| Paid cross-dataset access (DataPort) | No external-dataset validation | Recorded as a limitation; scope limited to DeepSense 6G |
| Hosted CI blocked at the GitHub account level | No automatic test runs | Local CI script (ruff, strict mypy, full test suite); Docker image runs the tests |

## 1.7 Scope and Limitations

**In scope.** The work covers:

- temporal beam prediction (BM-Case2) and its fixed-Set-B form;
- the spatial form (BM-Case1) in the early phase;
- 60 GHz V2I links with a 64-beam receive codebook at the base station;
- 13 DeepSense 6G scenarios at 8 sites in Arizona;
- learned and non-learned strategies, with closed-loop replay under exact and realistic measurement;
- a cost model in 3GPP units;
- a deployable service and an interactive demonstration.

**Out of scope or limited.**

- There is no over-the-air experiment. All results replay recorded powers with a measurement model, so beam-switch latency and interference are not modelled.
- A single testbed family (DeepSense 6G) is used. Cross-dataset validation was not possible without a paid data subscription.
- Only vehicles are covered: no pedestrians, drones or indoor users.
- Each scenario is one recording session, so the statistics describe drives within a session.
- At the low-SNR sites, many differences are hundredths of a dB, below the 1 dB resolution of NR reports.

These limits are discussed in Section 6.3.

POBOX PO1 Engineering knowledge: mmWave propagation, NR beam management (P1–P3, L1-RSRP), the TR 38.843 framework and machine-learning sequence models are applied to define the problem (Sections 1.1–1.3). ;; PO2 Problem analysis: the gap between open-loop accuracy and closed-loop value is identified and turned into measurable objectives O1–O5 (Sections 1.2–1.4). ;; PO6 The engineer and the world: energy, spectrum and transport relevance, and responsible data use (Section 1.5). ;; PO8 Individual and collaborative work: roles and responsibilities, supervision (Section 1.6.3). ;; PO10 Project management and finance: WBS, git-dated Gantt chart, risk register with applied mitigations (Section 1.6).
