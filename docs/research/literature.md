# Literature check: are the model and the dataset the main limit? (2026-11-08)

Scope: public sources only; nothing from the repo was uploaded. SOURCE = stated by the paper (re-read this session unless marked CARRIED). INFERENCE = mine.
CARRIED = taken from docs/RESEARCH_NOTES.md (verified 2026-11-07 by earlier agents); not re-opened today.
Not obtained this session: full text of Morais et al. 2205.09054 (PDF unreadable), the DeepSense dataset paper 2211.09769 (abstract only), the challenge paper 2209.07519 body (too large to fetch). Anything depending on them is marked.

## 1. Published results and how they split

| Paper (venue/id, year) | Data | Task / inputs / model | Split | Headline | Leakage? |
|---|---|---|---|---|---|
| Charan et al., Multi-Modal Beam Prediction Challenge 2022: Towards Generalization, arXiv 2209.07519 (https://arxiv.org/abs/2209.07519) | S31-S34 | Current-time best beam; 5 camera/LiDAR/radar frames + 2 GPS; 64 beams; metric DBA, K=3, delta=5 | Hidden test: about half S31 (unseen site), rest S32-34; tiny adaptation set (CARRIED) | Organisers' GPS baseline top-1/2/3 0.267/0.444/0.534 on their own 70/20/10 split (CARRIED) | Hidden test: no |
| Challenge leaderboard best (Nokia "Avatar", BeamBench report) (CARRIED) | same | camera autoencoder + radar + GPS | hidden test | DBA 0.716 overall, 0.654 on S31 | no; it is not camera+GPS only |
| Multimodal Transformers for Wireless Communications: A Case Study in Beam Prediction, arXiv 2309.11811 (https://arxiv.org/abs/2309.11811), 2023 (TII) | S31-34 | images+GPS, ResNet34 backbone, 55.0M params | dev+adaptation randomly split 90/10 for training/val; scored on the hidden challenge test (SOURCE) | DBA 0.7844 (S31 0.730) vs leaderboard best 0.7162 (SOURCE) | Hidden test: no leak, but test shares sites with dev |
| Charan, Alkhateeb et al., Vision-Position Multi-Modal Beam Prediction Using Real Millimeter Wave Datasets, arXiv 2111.07574, 2021 | S5, S6 (not S9) | ResNet-50 / MLP, 32 beams | 70/30 per location, no test set (SOURCE) | vision 71.3/72.3% top-1, position 61.6/53.3%, fused 75.9/73.7% (day/night) | Likely yes (random frames, val used as test) |
| Morais et al., Position Aided Beam Prediction in the Real World: How Useful GPS Locations Actually Are?, arXiv 2205.09054, 2022 | S9 | GPS only | random 60/20/20 (CARRIED) | GPS-only top-1 38.7% (CARRIED) | Yes (random) |
| Knowledge Distillation for Sensing-Assisted Long-Term Beam Tracking in mmWave, arXiv 2509.11419, 2025 | S9, 4,060 usable samples | 8 past camera frames -> current + 6 future beams; teacher 1.79M params, student 0.107M | 80/20 (3,286/774); split method not stated; validation set reused as test (SOURCE) | teacher avg top-1 44.9%, top-3 81.5%, DBA 95.0%; student 43.4% (L=8) | Likely yes (overlapping windows, no held-out test) |
| Computer Vision Aided Beam Tracking in A Real-World Millimeter Wave Deployment, arXiv 2111.14803, 2021 | S8 | 8 past frames (YOLO boxes) -> beams 1-5 ahead; GRU hidden 64 | 70/20 by sequence (one vehicle pass) (SOURCE) | top-1 64.47%, norm. power 97.66%, top-5 98.95% | No. A baseline using 8 past beams is also given |
| BeamGuard, arXiv 2608.25433 (CARRIED) | S32+S33, H=8, T=5 | multimodal | segment-level | top-1/3/5 0.393/0.778/0.897; cross-scenario to S31/S34 top-1 0.7-6% | No |
| arXiv 2601.01033 (CARRIED) | S33 | power/GPS/camera | contiguous 70/15/15 | power-only 0.60; +camera 0.51 (worse); GPS-only 0.31 | No |
| arXiv 2603.25799 (CARRIED) | S31 | multimodal incl. previous power | by sequence | top-1/3 50.9/86.5; single-snapshot GPS 20.5/44.7 | No |
| AMBER 2512.11331; BEV-Fusion 2604.05668 (CARRIED) | S31-34 | | random 80/20; stratified 80/10/10 | DBA 0.929; 0.865 | Yes; not comparable |
| arXiv 2607.00936 (CARRIED) | S9+S31 merged | ResNet-GRU | 80/20 per scenario | top-1 about 0.38-0.42 | Probably |

Flag (INFERENCE): every figure with DBA above about 0.86 or top-1 above 60% on S9/S31-34 that I found is on a random/frame-level or reused-validation split. DBA is a top-3 distance metric and far more forgiving than top-1.

## 2. Limits the literature states

* GPS: "position data ... not accurate enough for narrow beam prediction" (2111.07574, SOURCE). TII found GPS reduced to an angle from two samples beat a distance+angle variant (DBA 0.7425 vs 0.6266) (SOURCE 2309.11811). Whether RTK fix was achieved per scenario is not reported anywhere I found (CARRIED).
* Beam ambiguity / oversampling: 16-element ULA with 64 beams over 90 degrees, so about 4x oversampled (CARRIED). The literature leans on top-3/5, DBA and normalised power because of this: 2111.14803 reports top-1 64% with 97.7% of optimal power and says top-1 is "relatively low, though receive power stays near optimal" (SOURCE).
* Small data / few drives: 2509.11419 states only 4,060 usable samples, class imbalance, one site, no held-out test (SOURCE). S31 had the least training data and is the weakest daytime scenario (SOURCE 2309.11811).
* Dev/test shift: S31 differs in car, colour and mobility (BeamBench, CARRIED); S32/S33 share a site at different times; S33/S34 are night. Cross-site collapse to 0.7-6% top-1 (BeamGuard, CARRIED).
* Camera: image+GPS helped on unseen S31 for TII (SOURCE) but the camera hurt on S33 in 2601.01033 (CARRIED). Segmentation and brightness enhancement did not beat raw images; segmentation was poor at night; radar/LiDAR struggle to isolate the target (SOURCE 2309.11811). 2111.07574 notes no depth, lighting sensitivity, single user (SOURCE).
* Label noise in power vectors and GPS sync error: no paper I found quantifies either (not found).

## 3. Does capacity matter, or is it data-limited?

* SOURCE 2309.11811: ResNet18 beat ResNet34 on radar and LiDAR (authors blame overfitting); the challenge winner's dense head was only 0.3M params; a 42K-param GPS-only angle model reached DBA 0.7425, within about 4 points of the 55M-param images+GPS model (0.7844).
* SOURCE 2509.11419: 0.107M student with distillation loses only about 1.6 points of top-1 against a 1.79M teacher (43.4 vs 44.9%).
* SOURCE 2111.14803: a single-layer GRU of hidden size 64 reaches 64% top-1.
* BeamBench (CARRIED): temporal modelling gave little benefit.
* I found no scaling curve in which larger models win on these datasets. The pattern is that gains come from input choice, augmentation (flip) and more or different sites.
* Our own S9 drive-count sweep (docs/EXPLORATORY_RESULTS.md section 2: scores rise steadily from 12 to 109 drives) is consistent with data limitation (INFERENCE).

## 4. Calibrated verdict (INFERENCE)

* Honest comparators: sequence/segment/contiguous splits give top-1 of about 0.39-0.65 (BeamGuard 0.393 at multi-step forecast; 2601.01033 0.60 on S33; 2603.25799 50.9 on S31; 2111.14803 64.5 on S8, an easier LOS scene). Our pass-grouped 47-61% top-1 sits in this band. Higher published numbers trace to random or val-as-test splits.
* Our measured leak inflation (up to +10 points top-1 at h=5 on S32-34, near zero on S9 with 136 drives) implies S9 random-split numbers are least suspect and S31-S34 random-split numbers most suspect. No paper I found measured this on beam data (CARRIED).
* Binding constraint, in order of support: (1) data: few drives and sites, and the cross-site collapse shows models learn site-specific structure; (2) label ambiguity from a 4x oversampled codebook caps top-1 (power loss near zero while top-1 is about 50-65%), so top-1 understates quality; (3) GPS noise relative to beamwidth; (4) not model capacity, since small published models match large ones.
* Direct answer: yes, mostly the dataset (size, site diversity, label ambiguity), not the model. Caveat: no source isolates label noise or GPS sync error quantitatively, so (2) and (3) are partly inference.
* Not verified: split type in 2509.11419; the challenge winner's exact approach beyond BeamBench figures; Morais full results.
