# Standards, challenge datasets and blind spots (research, 2026-11-08)

Scope: public web sources and existing repo results only. No dataset downloaded, nothing from the repo uploaded.
Labels: SOURCE = stated by a page/paper I opened this session (page text came through a summarising fetch tool, so quotes are as returned, not char-verified); CARRIED = taken from `docs/RESEARCH_NOTES.md` (already verified there, not re-opened); INFERENCE = mine; NOT FOUND = I searched and did not find it.
Not duplicated: other DeepSense scenarios, other real datasets, synthetic/ray-traced catalogues (the 2020 ITU/Raymobtime item below is mentioned only as a fact about the challenge series).
Limits of this session: I could not extract text from PDFs (no PDF library; fetch tool returned binary for arXiv PDFs 2309.10575 and 2211.09769, and the ITU 2020 PDF). The DeepSense license page was not readable (see 6).

---------------------------------------------------------------------------------------------------

## A. Standards and challenge datasets

### A1. What TR 38.843 specifies for beam-management (BM) evaluation (SOURCE: itecspec mirror of TR 38.843 clause 6.3.1, https://www.itecspec.com/3gpp/38.843/s/6.3.1; the V18/V19 numbers in RESEARCH_NOTES come from the official zips, CARRIED)

* Cases: BM-Case1 = spatial, Set A predicted from Set B measured now. BM-Case2 = temporal, Set A predicted from historic Set B.
* Data generation: "system level simulation approach is adopted as baseline", link-level optional. FR2 30 GHz, 120 kHz SCS, UMa 7 sites x 3 sectors, 200 m ISD, 80 MHz; gNB 32 or 64 Tx beams, UE 4 or 8 Rx beams/panel; UE speed 3 km/h (spatial), 30 km/h baseline for temporal (60/90/120 optional); measurement periodicity 20-960 ms; trajectories linear with random/smooth direction change or random straight line; trajectories shorter than observation+prediction window are discarded.
* Labels: Top-1 or Top-K beams, or L1-RSRP of all beams. "Top-1 genie-aided beam" = Tx beam with largest L1-RSRP over all Tx/Rx beams.
* KPIs: Top-1 (%), Top-K/1 (%), optional Top-1/K; "1 dB margin" accuracy (predicted Top-1 correct if its ideal L1-RSRP is within 1 dB of the genie beam's); average L1-RSRP difference of the Top-1 predicted beam plus its CDF; quantisation (1 dB best beam, 2 dB differential) and measurement error (Gaussian/uniform) as robustness studies; RS overhead reduction (1 - N/M for Case1; Case2 variants 1 - Mt/(Mt+Pt), 1 - X/Y, 1 - 1/Y); UCI overhead and latency reduction; UE throughput; model/computational complexity (required).
* Baselines: temporal Option 1 = best beam from all Set A RS (sample-and-hold), Option 2 = from Set B only; spatial Option 1 = exhaustive Set A sweep, Option 2 = Set B only. "RAN1 does not attempt to define any common AI/ML model as a baseline."
* Generalization: Case 1 train=test config; Case 2 train A, test different; Case 3 train mixed, test single; Case 2A (optional) train A, fine-tune on another dataset, test on another. Dimensions listed include deployment, UE mobility, UE parameters, gNB codebook, Set B patterns, T1/T2.

### A2. Are datasets public? (3GPP)
* SOURCE (3GPP RAN4 working-document search results, e.g. https://www.3gpp.org/ftp/Meetings_3GPP_SYNC/RAN4/Inbox/drafts/%5B116%5D%5B131%5D%20NR_AIML_air_part1/ ): companies are asked to generate their own ideal L1-RSRP dataset from the SLS assumptions of TR 38.843 Table 6.3.1-1. RAN4 has been converging on CDL-based channel models for AI/ML BM testing.
* NOT FOUND: any public company-contributed BM dataset or released 3GPP-compliant simulator. A 5G-Advanced study used a proprietary calibrated simulator (search snippet of arXiv 2404.15326, https://arxiv.org/pdf/2404.15326). The 3GPP numbers in TR 38.843 are therefore simulated, ideal-measurement results that cannot be reproduced from released data.
* INFERENCE: no public real-measured data exists in the TR; DeepSense is the realistic substitute, and "TR-style" framing can only be a methodological mapping, never a numeric comparison.

### A3. ITU AI/ML in 5G Challenge, beam problems
| Year | Problem | Dataset | Source |
|---|---|---|---|
| 2020 | ITU-ML5G-PS-012 beam selection (UFPA/LASSE), LIDAR/camera/GNSS top-k classification; dataset imbalance flagged | Raymobtime (SUMO + Remcom ray tracing; synthetic) | search results via https://itu.int/en/ITU-T/AI/challenge/2020/Documents/itu_challenge_beam_selection_aug07.pdf and https://www.lasse.ufpa.br/raymobtime (PDF body not readable here) |
| 2020 | ML5G-PHY channel estimation (not beam prediction) | Raymobtime s004 | https://research.ece.ncsu.edu/ai5gchallenge (opened; no license stated on page) |
| 2021 | UFPA statement described as drone beam selection "INLOOP CAVIAR" | not established | search snippet only; UNVERIFIED |
| 2022 | ML5G-PS-011 Multi-modal beam prediction: towards generalization; 5 camera/LiDAR/radar frames + 2 GPS -> current best beam, metric DBA | DeepSense S31-S34 | arXiv 2209.07519 (CARRIED); repo archive https://github.com/ITU-AI-ML-in-5G-challenge lists DeepSense6G_TII under ML5G-PS-011 |
| 2023-2025 | NOT FOUND: no DeepSense or other beam-prediction problem statement located in the challenge archive listing I could open (only first 10 of 154 repos visible) | | |

Take-away (INFERENCE): the only ITU challenge on real measured beam data is 2022, and its task is current-time identification, not future prediction, and not partial-RSRP reporting. It has no BM-Case2 analogue.

### A4. O-RAN / AI-RAN / other benchmarks
NOT FOUND in this session: a public O-RAN or AI-RAN Alliance beam-prediction benchmark with data. I did not exhaustively search; treat as "not located", not "does not exist".

### A5. How to frame our results to map onto TR 38.843 (INFERENCE built on A1 and RESEARCH_NOTES section 2)
1. State up front: BM-Case2 on real 60 GHz measurements, 16-element ULA, 64 beams, measured (noisy, un-ideal) RSRP, slow vehicles (about 9 Hz sampling; TR baseline 30 km/h), not SLS-ideal. So only the KPI definitions and baselines transfer, not the numbers.
2. KPI table with TR names: Top-1, Top-K/1 (K=1..4), 1 dB-margin accuracy (= our `within_1db`), average L1-RSRP difference (= our dB loss; disclose measured vs ideal), overhead reduction 1 - N/M with extra measurements counted, complexity (params, FLOPs; `complexity_cpu.json` exists).
3. Baselines as TR Option 1 (sample-and-hold of full Set A) and Option 2 (Set B only). Report AI gain relative to Option 1/2 at the SAME overhead, since the TR's own Huawei row compares unequal overheads (CARRIED).
4. Generalization in TR language: pass-grouped CV = Case 1 (same scenario, unseen drives); train S32-34, test S31 = Case 2; pooled training = Case 3; fine-tune on few S31 passes = Case 2A. Name them so.
5. Add the cheap TR robustness items still missing: quantised RSRP input (1 dB / 2 dB differential), Set B pattern mismatch, measurement noise. (Already listed as follow-up 5 in RESEARCH_NOTES.)

---------------------------------------------------------------------------------------------------

## B. Blind spots (what / why here / evidence / cheapest action)

### 1. Label ambiguity and the headline metric
* What: top-1 treats near-tied adjacent beams as wrong.
* Why here: repo ceiling work (`outputs/research/dataset_ceiling.md`, own measurement): on S31-S34 the best beam beats the 2nd by a median 0.04-0.08 dB, the 2nd is adjacent in 82-92%, and with the vehicle stopped the argmax changes in 30-60% of consecutive frame pairs. Always picking the 2nd best costs 0.06-0.11 dB. So about half the top-1 error is not recoverable. Separately (INFERENCE from the results files): `within_1db` is near saturation. Persistence already scores 97.4% within 1 dB on S32 fold 0, so the TR's 1 dB margin KPI will not discriminate models on S31-S34 (it does somewhat on S9: median gap 0.215 dB, 95% of gaps <= 1 dB).
* Evidence: TR 38.843 defines 1 dB margin and L1-RSRP difference precisely because top-1 is brittle (SOURCE A1). DBA correlates better with power ratio than top-K (arXiv 2209.07519, CARRIED). 2111.14803 reports top-1 64% with 97.7% of optimal power (CARRIED).
* Recommendation: yes, change the headline. Lead with mean/median/p90 link dB loss (TR "average L1-RSRP difference") and top-3 (TR Top-K/1), keep top-1 as the TR/continuity column, add DBA and power ratio (already written in results rows: `dba`, `power_ratio`, `rsrp_diff_db`) for comparability with the challenge. Add tighter tolerances (within 0.25 / 0.5 dB) because 1 dB saturates. Do NOT claim model gains on S31-S34 from top-1 alone.
* Cheapest action: table-only. Recompute from existing rescored jsonl; no training.

### 2. Pooling sites, leave-one-site-out (LOSO)
* What: evaluate on a site/scenario never seen in training, and train on pooled sites.
* Why here: all your headline CV is within-scenario (unseen drives, same site, same session). S32 and S33 share a site at different times, S33/S34 are night, S31 differs in car, colour, mobility (CARRIED, BeamBench). The fair claim from within-scenario CV is "new drive at a known site", not "new site".
* Evidence: BeamGuard train S32+S33 -> S31/S34 top-1 0.7-6% (CARRIED). TR generalization Cases 2/3 and the finding that mixed training recovers to within 10% in all 7 sources (CARRIED). The ITU 2022 task itself tested an unseen S31 (arXiv 2209.07519, CARRIED). NOT FOUND: a standard DeepSense LOSO benchmark; 2607.00936's "cross-environment" is merged training with 80/20 split, not zero-shot (search snippet + CARRIED).
* Caveat (INFERENCE): you have only 5 scenario groups and S32/S33 are the same physical site, so true LOSO has effectively 3 sites (S9, S31, S32/33, S34 location unverified by me). Do not call S32->S33 a new-site test.
* Cheapest action: one cheap GPS-only and beam-only LOSO table (train 4 scenarios, test 1; plus S32->S33 flagged "same site"), using the existing small transformers; report in TR Case 2 / Case 3 wording. Needs the shared beam-index convention across scenarios (all 64 beams, 90 degree FoV, CARRIED), but GPS must be expressed in a BS-relative frame (the repo already does metres E/N of BS).

### 3. Transfer / few-shot to a new site
* What: Case 2A, fine-tune on a few passes of the target site.
* Why here: the challenge itself supplied tens of adaptation samples for S31-S33 (SOURCE: arXiv 2309.11811 via https://arxiv.org/html/2309.11811), and your learning curves still rise at 100% of train passes on S32-S34 (dataset_ceiling.md, section 4), so adaptation data is where gain probably is.
* Evidence: related (not DeepSense beams): fine-tuning a reference gNB model to a target gNB, no-fine-tune loss about 75 points (search-result summary of a transfer paper; I did not open it, treat as lead); smart-factory transfer reaching 94% top-10 after fine-tuning (https://arxiv.org/pdf/2405.15339, snippet only). CM-MAE (https://arxiv.org/pdf/2608.15972) does cross-scenario DeepSense but uses the contemporaneous 64-beam power vector (so not reduced-sweep). Kumar et al. ICLR 2022: full fine-tuning can hurt OOD vs linear probing (CARRIED).
* Cheapest action: a k-pass adaptation curve (k = 0, 1, 2, 4, 8 target passes) from a model pre-trained on the other scenarios, re-using the pass-grouped fold structure; head-only vs full fine-tune. Report as TR Case 2A.

### 4. Data augmentation for beam sequences
* What: label-preserving transforms for beam/GPS sequences.
* Evidence (SOURCE, arXiv 2309.11811 Table 1): horizontal flip with beam index mapped 65 - i and GPS angle reversed raised overall DBA 0.7767 -> 0.7844 (S31 0.7253 -> 0.7298); photometric image augmentation LOWERED overall DBA to 0.7127 (S31 0.5764). No seeds/variance reported, so +0.008 may be within noise (paper states no variance, SOURCE). Other work: cyclic time-shift and signal-splicing augmentation for beam prediction with few samples (search-result snippet, Huang/Gui et al. 2023, not opened). NOT FOUND: noise-injection or mirror results specific to RSRP sequences.
* Why here (INFERENCE): mirror symmetry is only valid if the scene/road geometry and the 16-ULA pattern are symmetric about boresight; the 64 beams span 90 degrees, so flipping is plausible for the beam axis but the site layout (road on one side) is not symmetric, which can hurt GPS models. Sequence-level noise on power (matched to measured 0.06-0.10 dB still jitter, from dataset_ceiling.md) is the physically grounded augmentation. Time-warp must respect the 0.11 s step and the h definition.
* Cheapest action: one ablation on S32-S34 GPS+beam models: (a) none, (b) power jitter at measured sigma, (c) flip with 65 - i, with the same fold SD reporting; only keep if gain exceeds paired fold SD (see 5).

### 5. Power analysis: how many drives for a given CI width
Method (INFERENCE, `outputs/crossval_s3x/rescored_conf_a.jsonl`, `outputs/crossval/rescored_base.jsonl`, h=1, `all` frames top-1, seeds averaged per fold, 5 folds, CPU only). Per-fold means (%) and SD across folds:
| Scenario | tf_gps fold SD | paired (tf_gps - tf_beam) fold SD | held-out passes/fold | total passes |
|---|---|---|---|---|
| S32 | 4.47 | 2.59 (mean diff +10.1) | 3 | 15 |
| S33 | 4.68 | 2.66 (+7.6) | 3-4 | 18 |
| S34 | 4.19 | 2.97 (+6.9) | 6-7 | 31 |
| S9 | 1.70 | 0.70 (-19.0) | 27-28 | 136 |
Implied per-pass SD = fold SD x sqrt(passes per fold) (assumes a fold mean of m roughly equal, independent passes; the fold SD also contains training-set and seed variation, so this is an approximation). Passes needed for 95% half-width h: n = (1.96 x per-pass SD / h)^2.
| Scenario | single-model per-pass SD | n for +-3 pts | +-2 | +-1 | CI half-width with current passes | paired per-pass SD | n for +-2 (paired) | +-1 (paired) | paired CI now |
|---|---|---|---|---|---|---|---|---|---|
| S32 | 7.7 | 26 | 58 | 231 | +-3.9 | 4.5 | 19 | 78 | +-2.3 |
| S33 | 8.9 | 34 | 76 | 303 | +-4.1 | 5.0 | 24 | 98 | +-2.3 |
| S34 | 10.4 | 47 | 105 | 419 | +-3.7 | 7.4 | 53 | 210 | +-2.6 |
| S9 | 8.8 | 33 | 75 | 300 | +-1.5 | 3.6 | 13 | 51 | +-0.6 |
Reading: the naive t-interval over 5 folds is wider (+-5.2 to +-5.8 on S32-S34 single-model, +-3.2 to +-3.7 paired) because 4 degrees of freedom. Paired comparisons need far fewer drives than absolute levels (about 2-4x smaller SD), so S32-S34 can resolve method differences of about 3 points but not 1 point; an absolute top-1 claim of +-1 point would need 230-420 passes, i.e. 15-30x the data. S9 (136 drives) resolves 1-2 points on paired contrasts. The camera/fusion deltas of 1-3 points on S32-S34 are therefore inside the noise; treat as inconclusive (consistent with the repo's "camera inconclusive").
Evidence for the principle: Varoquaux, "Cross-validation failure: small sample sizes lead to large error bars" (arXiv 1706.07581, preprint; states CV error bars are underestimated and fold SE greatly underestimates uncertainty, +-10% at n=100 in neuroimaging). Bouthillier et al., MLSys 2021 (https://arxiv.org/abs/2103.03098): data sampling, initialisation and HP choice all contribute; single-split comparisons miss improvements or false-detect.
Not done: a pass-level bootstrap (needs frame-level files `*_frames.npz`; a cheap next step that would replace the sqrt(m) approximation).
Cheapest action: report pass-level bootstrap CIs for headline contrasts and state a minimum detectable effect per scenario in the report; do not rank models by gaps smaller than the paired CI.

### 6. Licensing and citation
* What is established (SOURCE): the DeepSense 6G dataset is "publicly available" at https://deepsense6g.net/ (arXiv 2211.09769, via ar5iv https://ar5iv.labs.arxiv.org/html/2211.09769 ; that text states no license, no terms, no explicit citation request, no mention of face/plate blurring). IEEE DataPort lists DOI 10.21227/wq34-a443 (license field not readable without subscription).
* NOT established: the actual dataset license/terms. The aggregator claim "academic, CC BY-NC-SA-inspired, commercial use needs written permission, cite foundational works" is from Emergent Mind (https://www.emergentmind.com/topics/deepsense-6g-dataset), a secondary AI-generated source; treat only as a lead.
* Why here: your repo is PRIVATE and a B.Tech major project, possibly public later; plus any Behance/portfolio use is arguably non-academic. Unreadable terms = unknown NC clause.
* Cheapest action: while logged in at deepsense6g.net, read the Terms / "Citation" text on the scenario pages for S9, S31-S34 and copy it verbatim into the README. Meanwhile cite (a) Alkhateeb et al., "DeepSense 6G: A Large-Scale Real-World Multi-Modal Sensing and Communication Dataset", arXiv 2211.09769 / IEEE Commun. Mag. 2023; (b) Charan et al., "Multi-Modal Beam Prediction Challenge 2022: Towards Generalization", arXiv 2209.07519 for S31-S34 and the DBA metric; (c) per-scenario papers where the site asks. Do not redistribute raw data or derived frames/crops (camera images show people/vehicles) in a public repo; share code + split manifests + result jsonl only.

### 7. Reproducibility and compute (RTX 4060 8 GB)
* Why here: the project already runs 5 folds x seeds x configs on one 8 GB GPU; earlier sessions hit a driver reset with 8 parallel jobs (memory notes).
* Evidence: Bouthillier et al. (above) show that varying data split + seed + HP is needed for reliable comparisons and that cheaper "biased" estimators with more variation sources are better than fixed-split ones, at a 51x cost reduction (SOURCE abstract). TR 38.843 requires reporting model/computational complexity (SOURCE A1), which a small-model project can satisfy cheaply.
* Cheapest action: (i) ship a manifest: fold assignment (pass ids), seeds, config hashes, package versions, `complexity_cpu.json`; (ii) report params/FLOPs/latency per model in the TR format; (iii) state GPU, wall-clock per fold. Models are small (tf_gps 159,872 params in the results rows), so full re-runs on a single 4060 are feasible, which is itself a point to make.

### 8. Additional blind spots I would add
a. Mobility/sampling gap vs TR (INFERENCE from RESEARCH_NOTES): about 9 Hz, slow vehicles, versus TR 30 km/h and 20-160 ms. TR says AI gain over sample-and-hold grows with horizon (80-640 ms) and is similar/negative at 80-160 ms (CARRIED), so the h=1 results are in the regime where the TR itself expects no gain. Cheap: add h=2,3,5,10 Case2 curve to show where AI overtakes persistence.
b. Multiple comparisons: many configs x scenarios x horizons x metrics; pre-register the primary contrast and apply Holm/BH on the rest (RESEARCH_NOTES says no beam paper does this, CARRIED; NOT FOUND otherwise).
c. Random-split control: your measured inflation (up to +10 points top-1 at h=5 on S32-34, ~0 on S9, from literature.md) is itself a publishable control; keep one random-split row so readers can map to the 0.86-0.93 DBA papers.
d. Ceiling honesty: dataset_ceiling.md ties GPS-only to about 50% top-1; frame S32-S34 conclusions as "data- and label-limited".

---------------------------------------------------------------------------------------------------

## Ranked cheapest actions
1. Re-headline on dB loss + top-3 + DBA/power ratio, add 0.25/0.5 dB tolerances (table only).
2. Pass-level bootstrap CIs and a minimum-detectable-effect line per scenario (CPU only).
3. Read and paste the DeepSense terms into the README; cite 2211.09769 and 2209.07519.
4. TR-vocabulary mapping (Cases 1/2/2A/3, Option 1/2 baselines, overhead formulas, complexity).
5. LOSO + k-pass adaptation curve (small GPU runs).
6. One augmentation ablation judged against paired CI.

## Source list
* https://www.itecspec.com/3gpp/38.843/s/6.3.1 (TR 38.843 cl. 6.3.1, mirror)
* https://www.3gpp.org/ftp/Meetings_3GPP_SYNC/RAN4/Inbox/drafts/ (RAN4 AI/ML BM simulation assumptions drafts)
* https://itu.int/en/ITU-T/AI/challenge/2020/Documents/itu_challenge_beam_selection_aug07.pdf ; https://www.lasse.ufpa.br/raymobtime ; https://research.ece.ncsu.edu/ai5gchallenge ; https://github.com/ITU-AI-ML-in-5G-challenge
* https://arxiv.org/abs/2209.07519 ; https://arxiv.org/html/2309.11811 ; https://arxiv.org/abs/2211.09769 ; https://ar5iv.labs.arxiv.org/html/2211.09769
* https://arxiv.org/abs/1706.07581 ; https://arxiv.org/abs/2103.03098
* https://arxiv.org/pdf/2608.15972 ; https://arxiv.org/pdf/2607.00936 ; https://arxiv.org/pdf/2405.15339 ; https://arxiv.org/pdf/2404.15326 ; https://arxiv.org/pdf/2309.10575 (not readable here)
* https://www.emergentmind.com/topics/deepsense-6g-dataset (secondary, unverified)
