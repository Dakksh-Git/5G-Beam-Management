# Synthetic / ray-traced datasets and generators for beam prediction (research, 2026-11-08)

Web + local reading only. Nothing downloaded or run; no repo file changed except this report. STATED = said by the cited page (fetched through a summarising tool, so wording is paraphrase); INFERENCE = mine. Several pages returned little (deepmimo.net, deepverse6g.net, lasse.ufpa.br/raymobtime failed or were empty), so those cells say "not found". No number below is invented.

## 0. What the repo already did (do not re-propose)
* DeepMIMO v4.0.5, scenario `o1_60`, 18 BS: loader `src/beammgmt/data/deepmimo.py`; result Transformer 73.2 / LSTM 73.6 vs persistence 67.7 top-1 (SYNOPSIS_MASTERPROMPT 8a): too easy at 0.2 m/step.
* DeepVerse DT31 (twin of S31, 7,012 scenes, DeepMIMO-v2 ray format, 60 GHz, 16x1 array): loader `deepverse.py`, `scripts/build_dt31_powers.py`, `scripts/sim_to_real.py`. Results (SESSION_HANDOFF_20261104 sections 11w/11x, then AUDIT_20261106):
  * zero-shot twin to real S31, beam history: tf_beam 33.6% all-frames vs scratch 44.8% and persistence 37.5% (below persistence); S9 zero-shot 2.4%.
  * twin pretrain + fine-tune with full real data: -0.9 to +0.1 pts (no gain). GPS arm: twin ft 51.1 vs 60-epoch scratch 50.7 at h1 (+0.4); h5 +1.0 (most of an earlier +1.7 was extra epochs).
  * low data (10% / 25% of real passes) vs 60-epoch scratch: tf_beam +7.6 / +16.0 pts (all/link) at 10%, +4.3 / +7.6 at 25%; about 0 at 50%.
  * AUDIT items that weaken this: #3 the DT31 codebook (variant/mirror/shift, 544 choices) was fitted on S31 link labels of ALL passes (split-half shows about +14 pts in-sample optimism), so every DT31 arm uses validation-tuned twin labels; #4 low-data scratch controls are step-starved (120-360 optimizer steps vs about 1650 for the twin; scratch 10% = 27.6% < persistence 42.1%) and the "survives the control" claim was withdrawn; #9 fine-tune restarts at lr 1e-3. The low-data benefit is UNPROVEN, not refuted.
* Sionna / Raymobtime / ViWi: only mentioned in docs/RESEARCH.md; nothing built.

## 1. Catalogue
| Source | Freq | Array/codebook configurable | Per-beam power | Mobility | Modalities | Scale (stated) | License/access | Compute |
|---|---|---|---|---|---|---|---|---|
| DeepMIMO v4 (github.com/DeepMIMO/DeepMIMO; deepmimo.net) | scenario-dependent (o1_60 = 60 GHz) | STATED: modules ant_patterns.py, geometry.py (beamforming), a Beamforming tutorial; exact API not confirmed. Repo already uses its own 64-beam codebook (INFERENCE: configurable) | channels, you compute beams | STATED: DynamicDataset class, "Doppler & Mobility" tutorial, "Dynamic Ray Tracing" application listed; no details fetched. Repo uses contiguous grid rows as pseudo-trajectories | geometry only | "100s of datasets" (no exact count) | Apache-2.0, pip install deepmimo (py3.11+) | CPU; scenario download only |
| DeepVerse 6G (Demirhan, Taha, Alkhateeb; IEEE DataPort, DOI 10.21227/nk8m-6087) | scenario-dependent | parametric MATLAB generator (wireless_params.m etc.) | channels | per-scene dynamic objects (DT31 has a trajectory file); SynthSoM-Twin paper says DeepVerse treats scenarios as static (secondary claim) | wireless, radar, LiDAR, camera, position | DataPort lists only Scenario1.zip, 21.77 GB; DT31 on deepverse6g.net (repo handoff) | CC BY 4.0; DataPort login; generation needs MATLAB | CPU + MATLAB; DT31 RGB/LiDAR downloads were cancelled earlier for disk |
| Raymobtime (UFPA/NCSU; ITU AI/ML 5G 2020 challenge ITU-ML5G-PS-012) | 60 GHz (S008 Rosslyn: 10 mobile Rx, 0.1 s between scenes, 30 s between episodes, 2086 episodes, 1 scene/episode, about 11K valid channels; table columns unclear). S009 spec not found | fixed DFT codebooks at Tx and Rx; 256 beam pairs in challenge | beam-pair gain index | SUMO traffic, but S008 has 1 scene per episode (little within-episode time series) | ray tracing (Wireless InSite), LiDAR, camera, GNSS | winning LiDAR CNN reported 59.5 / 87.0 / 92.2 top-1/5/10 | not found | precomputed |
| ViWi / ViWi-BT (arXiv 1911.06257, 2002.02445) | 28 GHz (ViWi-BT) | fixed | beams | ViWi-BT predicts future beams from past beams + images, multi-BS | RGB, depth, channels (Blender + ray tracing) | not found | academic | precomputed |
| WAIR-D (arXiv 2212.02159) | not found | no | ray-tracing paths | static grids | channel + environment maps | Scenario 1: 10,000 environments (sparse UEs); Scenario 2: 100 environments (dense UEs); >40 real cities | mobileai-dataset.com (not checked) | precomputed |
| SynthSoM / SynthSoM-Twin (arXiv 2511.11503) | not stated | not stated | channel fading data | dynamic objects tracked; trajectories not described | RGB, depth, LiDAR, mmWave radar, channel | 66,868 snapshots; AirSim + WaveFarer + Sionna RT | no dataset link or licence on arXiv page | n/a |
| M3SC (arXiv 2306.14125) | sub-6 and mmWave | not stated | CIR matrices | not stated | RGB, depth, LiDAR, radar, CIR (AirSim, WaveFarer, Wireless InSite) | 120k RGB, 240k depth, 120k LiDAR, 108k CIR | not found | n/a |
| Multimodal-Wireless (arXiv 2511.03220) | not stated | not stated | no | 100 Hz sensors synced to CSI; trajectory details not given | CSI, LiDAR, RGB+depth, IMU, radar (CARLA + Sionna) | about 160,000 frames, 4 towns, 16 scenarios | open source, le-liang.github.io/mmw, licence not named | n/a |
| Sionna RT (NVlabs; arXiv 2504.21719) | any | yes (your arrays, patterns, scene) | you compute | mobility supported since v0.17; docs advise explicit per-position tracing for longer trajectories | geometry only | generate-your-own | open source (licence not verified here) | GPU; 8 GB fine for small scenes (INFERENCE, no memory figures found) |
| e-FLASH / S-FLASH (genesys-lab.org/smart) | 60 GHz | fixed router beams | not stated | vehicle V2X episodes | LiDAR, camera, GPS; synthetic via Blender, Blensor, Wireless InSite | real 10,853 samples; synthetic twin 26,600 (page table sums to 13,300, inconsistent) | Dataverse + GitHub, licence not stated | n/a |
| NYUSIM / QuaDRiGa | 0.5-150 GHz (NYUSIM); 3GPP 36.873/37.885/38.901 (QuaDRiGa) | yes | you compute | NYUSIM spatial-consistency mode; QuaDRiGa 2.2 dual mobility | none | unlimited | NYUSIM open (licence unconfirmed); QuaDRiGa free MATLAB/Octave | CPU |

## 2. Scoring against the issues (INFERENCE unless cited)
* I1 (few real drives): synthetic supplies unlimited trajectories only if the scene matches the real site. Generic DeepMIMO/Sionna scenes are other sites, and the repo's own S9 to S31 zero-shot (2.4%) shows cross-site beam-history models do not transfer. DT31 replays the 7,012 frames of the real S31 passes (repo handoff), so it adds no new drives, only a simulated relabel of the same geometry. Verdict: weak for I1.
* I2 (oversampled codebook sets the ceiling): strong. Ray-traced paths let us steer 16 elements with 16/32/64/128 beams and measure top-1 ceiling, adjacent-beam gap and dB loss against oversampling. Cheapest: DeepMIMO o1_60 and DT31 raw rays, both already local (path-level angle + power).
* I3 (label noise): strong. Noise-free labels plus injected power jitter (real still-frame jitter 0.06-0.10 dB median, dataset_ceiling.md) show how much top-1 collapses.
* I4 (position vs beam determinism): strong in noise-free sim (beam is a deterministic function of geometry); compare with real same-spot agreement 28-35%.
* I5 (cross-site): WAIR-D (10,000 envs) and DeepMIMO's hundreds of scenarios allow it, but at other frequencies/arrays and static grids; weak relevance to real S31-S34 shift.
* I6 (time series): DT31, own Sionna trajectories, DeepMIMO contiguous rows. Raymobtime/WAIR-D mostly static.
* I7/I8: grouped splits trivial in sim. Practicality: DeepMIMO/DT31 local > Sionna RT (new scene, effort) > MATLAB DeepVerse generator > sets with no data link.

## 3. Sim-to-real evidence
No paper found that pretrains on DeepMIMO / DeepVerse / Raymobtime / Sionna and fine-tunes on real DeepSense6G with a pass-grouped split for future-beam prediction. What exists:
1. arXiv 2507.14180 (digital-twin-assisted explainable beam prediction): the "real" data is itself DeepMIMO Boston5G ray tracing; the twin is the same scene with foliage removed and buildings shifted 2 m (D_R 24,485; D_T 57,144). Claims 70% less real data (fine-tune on 30% of D_R vs full) and 62% less overhead (12 vs 32 sensing beams). Text does not say whether test is disjoint from fine-tune samples. Not real-world, not DeepSense.
2. arXiv 2301.11283 (Real-Time Digital Twins, ASU): DeepSense Scenario 1 plus replica; a search summary says 91.4% top-2 after 200 replica samples and about 20 real samples calibrate the mismatch. PDF >10 MB could not be opened, so split and leakage UNVERIFIED. Scenario 1 is not ours.
3. SMART, IEEE TMC 2025 (DOI 10.1109/TMC.2025.3576203): sim (S-FLASH, 60 GHz, Wireless InSite) pretrain + MAML/TL + minimal real fine-tune on e-FLASH; claims "up to 4.09x gains" (metric and split not retrieved, PDF unreadable here). Real data is 10,853 samples from vehicle episodes; whether fine-tune and test are episode-disjoint is unknown. Treat as possibly leaky until checked.
4. arXiv 2610.14593 (DeepSense Scenario 23 UAV, "image-position-synthetic fusion"): its "synthetic" input is a deterministic transform of position, not simulation; sample-level 80/20 split with 88.7% of test samples within 150 ms of a training sample. Leaky and not sim-to-real.
5. arXiv 2512.12449 (stochastic vs ray-tracing datasets, Asilomar 2025): CSI compression and channel prediction, in-domain / cross-domain / small-data fine-tune; qualitative on the abstract page; no DeepSense.
6. SynthSoM-Twin 2511.11503 claims Sim2Real transfer incl. sensing-assisted beam generation; no numbers fetched, no data link.
7. Our own DT31 to S31 (repo): the only grouped (pass-level) sim-to-real test of an S31 question I know of: no gain at full data, possible gain at 10-25% data, with the audit caveats in section 0.

Verdict: published sim-to-real gains are mostly simulated-vs-simulated, sample-level splits, or low-real-data regimes. None tests S9/S31-S34 with pass-grouped CV. Our DT31 result fits the pattern: a twin helps when real data is scarce, not when about 5k real windows exist. Synthetic data is NOT a proven fix for I1; it is a good tool for I2-I4.

## 4. Digital twins of our scenarios
* DT31 (S31) exists and is used. I found no public DeepVerse/DeepMIMO twin of S9, S32, S33 or S34: DataPort and deepverse6g.net fetches gave no scenario list and searches found none. Not found is not proof of absence; check deepverse6g.net/scenario/ and the DeepMIMO scenario index by hand.
* A twin of S32-S34 would have to be built by us (Sionna RT + site geometry); I do not know a geometry source for that site.

## 5. Ranked shortlist
1. DT31 raw rays and DeepMIMO o1_60 (both local): controlled codebook-oversampling and noise-injection study (I2, I3, I4). No download, CPU only. Avoid the validation-fitted DT31 codebook (AUDIT #3).
2. Re-run DT31 low-data sim-to-real (I1) with a fixed protocol: step-matched controls, codebook fitted on training passes only, pass-bootstrap CIs. Settles I1 with existing data.
3. Sionna RT own scenes: long trajectories for I6/I2 on a generic site; effort high, relevance to real sites low without geometry.
4. DeepMIMO v4 DynamicDataset / dynamic ray tracing: inspect the API before building.
5. Raymobtime S008 / ViWi-BT: literature comparators only (beam-pair labels, different codebooks; ViWi-BT 28 GHz).
6. WAIR-D, M3SC, Multimodal-Wireless, SynthSoM-Twin: static, or no beam labels, or no data link; skip.
7. NYUSIM / QuaDRiGa: statistical, no site; only for codebook-oversampling theory.
