# Other DeepSense6G scenarios: what could help this project (research only, 2026-11-08)

No dataset was downloaded, no repo file was changed, nothing was uploaded. Read-only inputs: the repo notes listed in the brief (`dataset_ceiling.md`, `src/beammgmt/data/deepsense6g.py`) and public web material.

## 0. Sources and how reliable they are
* The scenario pages of deepsense6g.net are a JavaScript app that returns an empty shell to a plain fetch. The Claude-in-Chrome extension was not connected, so I could not open the logged-in download pages. I therefore read the site's own public front-end bundle (`https://www.deepsense6g.net/assets/index-D9i131kE.js`, a static file served to every visitor), which contains the scenario page texts. Cited below as **[site-bundle]**. A request to the site's backend `/api` was blocked by the permission system and I did not retry it.
* **[paper]** = DeepSense 6G paper, arXiv 2211.09769 (PDF read; only has the testbed/scenario overview table, no per-scenario drive counts).
* **[V2V paper]** = DeepSense-V2V, arXiv 2406.17908, https://arxiv.org/html/2406.17908v1 (read through a summarising fetch tool, so numbers are second-hand).
* "Inference" marks my own reasoning. "Not found" means I looked and the public text does not say.
* The site text has copy/paste slips (details in section 4). Where I could cross-check against our own repo counts (S9 5964, S31 7012, S32 3235, S33 3981, S34 4439 frames, all matching `dataset_ceiling.md`), the sample counts are right.
* Download sizes: **not found** for every scenario (they are on the login-only download pages). Only generic text: "download a 10 GB file in roughly 1 hour" [site-bundle]. The user's logged-in account must be used to read them.

## 1. What our data already is (for matching)
S9 = testbed 1; S31-S34 = testbed 5 (the page for S31 also carries a stray "testbed 3" tag, but its text says testbed 5). Both families: stationary 16-element 60 GHz phased-array receiver, over-sampled codebook of 64 beams, mobile quasi-omni transmitter on a car, 10 Hz nominal, GPS-RTK on the car [site-bundle]. S9: McAllister Ave, Tempe, 2-lane street. S31: 2-lane street, 10.6 m wide; S32-S34: 2-lane street, 13 m wide, pedestrians present [site-bundle].

## 2. Catalogue

Legend: "64-beam / 16-el" means a 16-element 60 GHz array with an over-sampled 64-beam codebook (same family as ours). "pwr" = per-beam 64-vector received power given. Samples are the site's numbers. "Passes" = independent runs: **not found** unless stated. Sequence ids: the S1 page says the car "travelled multiple times in front of the base station" and all samples with the same sequence index belong to the same run, and a direction-of-travel column exists [site-bundle]. I assume the other testbed-1 scenarios follow the same convention (inference).

### 2.1 V2I, testbed 1 (same hardware as S9)
| Scn | Site (as stated) | Samples | Rate (Hz, site) | Extra modalities | Notes |
|---|---|---|---|---|---|
| 1 | McAllister Ave, Tempe, 2 lanes, 3-way intersection, LED lighting | 2411 | 6.97 | RGB, GPS-RTK, pwr | |
| 2 | same street as S1 | 2974 | 6.77 | RGB, GPS, pwr | |
| 3 | Downtown Tempe 6-lane street, ~24 m wide, 45 mph, big vehicles block | 1486 | 6.04 | RGB, GPS, pwr | blockage by buses/trucks |
| 4 | same 6-lane street as S3 | 1867 | 5.56 | RGB, GPS, pwr | |
| 5 | McAllister Ave north, Tyler parking structure, sodium lighting | 1867 (identical to S4; probably a copy slip) | 5.56 (same) | RGB, GPS, pwr | different lighting; part of data at night (page text truncated) |
| 6 | lot-59 parking lot (bigger BS-to-street distance) | 915 | 7.21 | RGB, GPS, pwr | |
| 7 | side-view, high-speed vehicle design | 854 | 7.21 | RGB, GPS, pwr | |
| 8 | McAllister Ave, same street as S1/S2/S5, a little south; BS next to a parking-lot entrance | 4043 | 7.79 | RGB, GPS, pwr, 2D LiDAR | same street/area as S9 |
| 9 (ours) | McAllister Ave, same location as S8 | 5964 | 7.67 on the page (our loader doc says ~9 Hz; measure) | RGB, GPS, pwr, LiDAR, radar | |
| 13-15 | Downtown Tempe: S13/14 on McAllister Ave, S15 on University Dr; "different times of day" | not listed separately (paper: testbed-1 total 14,322 for S1-7 + S13-15) | not found | RGB, power; GPS not listed on the page | page lists no GPS |
| 35 | 6-lane Tempe street (as S3/S4), BS at 33.41766367, -111.9265825 | 3045 | 10 | RGB, radar, GPS, pwr (no LiDAR) | **low-SINR regime**: best beam only a few dB above the noise floor |

Common to S1-S9, S35: 16-element array, 64 over-sampled beams, 60 GHz, pwr 64-vector per sample, GPS-RTK at 10 fps on the car. All [site-bundle]. Labelled test set: none described; these are plain scenario downloads (single zip for scenarios <= 35 per the download page text).
Pedestrian S10-12 (1,528 samples total, ASU campus, person carries the transmitter, RGB + pwr only): wrong task for us.

### 2.2 V2I, testbed 5 siblings (our site family)
S31 (7012 samples, our data), S32 (3235), S33 (3981), S34 (4439): 10 Hz, RGB + pwr + GPS + 3D LiDAR + radar [site-bundle]. No other scenario of this testbed exists in the list (S35 is back on testbed 1).

### 2.3 Fixed wireless (static transmitter, blockage)
| Scn | Site | Samples | Notes |
|---|---|---|---|
| 16 | indoor conference room, 8 m link, moving metal blocker, horn antenna | 9,827 | RGB + pwr, no GPS; 10-degree horn, not the 64-beam array family |
| 17-22 | outdoor 2-lane street, units on opposite sides, 6-12 samples/s (average 10) | 70000/120000/160000/70837/20000/20000 (page total 460,837) | RGB, GPS, pwr; static TX |
| 24-29 | same street + LiDAR | 40000/80000/80000/100000/100000/100000 (500,000) | |
| 30 | same street + LiDAR + radar, average 9 samples/s | 14,660 in the paper table; the page text says 760,000 (probably a slip) | |

### 2.4 Drone
Scenario 23: public RC-flying park, Chandler AZ (205 m x 152 m flying zone); BS (same 16-element/64-beam family) faces the sky at ~1.5 m; RC drone carries the transmitter + GPS. 11,387 samples, 10 Hz, GPS lat/lon + height, speed, heading, pitch/roll; RGB + pwr [site-bundle]. Number of flights: not found.

### 2.5 V2V, testbed 6 (scenarios 36-39)
All from [site-bundle] unless marked.
* Link: both vehicles move. Unit 1 (receiver) has **four** 60 GHz 16-element ULA phased arrays (front, right, back, left), each with an over-sampled 64-beam codebook, plus 360-degree RGB camera, four 76-81 GHz radars, 32-channel 3D LiDAR, GPS RTK. Unit 2 (transmitter) has a quasi-omni antenna always pointed at the receiver and a GPS receiver. [V2V paper]: centre frequency 62.64 GHz, 64 beams spanning -45 to +45 degrees per array, GPS "within 0.5 m (>90% of the time)", always within a metre.
* Power: four 64-vectors per sample (`pwr1..pwr4` = front/right/back/left), per-array `best-beam` (0-63) and `unit1_overall-beam` (0-255) labels. Yes, per-beam power exists, so dB loss is computable (inference: needs a small adapter, see I8).
* Samples: S36 24,800 | S37 31,000 | S38 36,000 | S39 20,400 (sum 112,200; the V2V paper says ">125k data points", >3.5 h, 120 km, so the page and paper disagree by ~13k; reason not found).
* Rate: stable 10 Hz, 100 ms spacing [site-bundle, V2V paper].
* Sites: S36, S37 long inter-city drives at relatively high speed; S38, S39 short urban commutes (all Tempe, AZ per the V2V paper's table). Per-scenario distance/duration/speed: in a figure only, not found as text. Drive/route count: not found.
* Sequences: `seq_index` exists. A new index starts at any break > 100 ms **and** every 20 s (max 200 samples per sequence) "to create 20-second chunks that can be separated for training and testing". If consecutive `abs_index` values join two chunks, they are the same continuous drive. So `seq_index` is NOT an independent-drive id (consecutive chunks come from one drive); an honest grouped split needs drives rebuilt by joining chunks that continue each other (inference from the page text). At 200 samples per chunk the minimum chunk count is 24,800/200 = 124 (S36), 155 (S37), 180 (S38), 102 (S39), i.e. >= 561 in total; the number of real drives will be far smaller (inference).
* GPS is interpolated in post-processing ("interpolating GPS data to ensure proper synchronization"), the same issue our `causal_positions` handles for S31 (the interpolation uses the next fix).
* Labelled test set: the 2023 ITU/DeepSense V2V beam-tracking challenge used a hidden test set built from this data. The page's baseline table reports a "testset" row (APL -7.56 dB, top-1 13.64%), so labels exist at the organisers; whether they are public: not found. The dev CSV is windowed: 5 input samples per row plus the expected output.
* Baseline difficulty (position-extrapolation baseline from the challenge page): S36 top-1 31.18%, S37 24.05%, S38 10.69%, S39 22.45%, test set 13.64%; average power loss -4.1 to -8.1 dB. This is a much harder, different task (relative geometry of two moving cars, blockage, curves), not the same problem as ours.
* Size: not found; RGB 180/360-degree images and LiDAR/radar are large; download is split into multi-part Dropbox transfers (S38 has the most parts) and each modality can be fetched alone ("GPS and CSV only" is possible). The power + GPS + CSV part (page: "Part 1 modalities: GPS, PWR, RGB180 + CSV") is therefore the one needed.

### 2.6 RIS, ISAC, indoor-sensing
* S40 (RIS, testbed 7): paper table says 5,000 samples with RGB, GPS, pwr, 3D LiDAR, radar; the public page text was not in the bundle. Not found beyond the paper row. Different hardware class; skip.
* S41: 22,500 samples, McAllister Ave 3-lane street (~12 m, 30 mph), BS plus two roadside surveillance cameras; stationary BS with the same 16-element/64-beam arrays; GPS-RTK accuracy "within one metre" [site-bundle]. Built for vision/multi-camera tasks; the page's hardware paragraphs are partly copy-pasted from V2V (3 x 64 power vectors vs. "four arrays"), so hardware match is **unconfirmed**. Passes: not found.
* S42-44: indoor ISAC lab at Politecnico di Milano, 6,300 samples (page), only beams 22-42 (21 beams) used, ISAC waveform sensing of walkers/robots. Not a V2I beam-tracking dataset. Skip.

## 3. Scores against our issues

Scale: ++ clearly helps, + helps somewhat, 0 neutral/unknown, - hurts or not usable. All are my inferences from the catalogue; nothing was measured.

| Scenario group | I1 more drives | I2 less ambiguity | I3 noise | I4 pos->beam | I5 cross-site | I6 time series | I7 grouped split | I8 practical |
|---|---|---|---|---|---|---|---|---|
| S1-S8 (testbed 1) | + (hundreds of samples per street; pass counts not found; 6-8 Hz, coarser than ours) | 0 (same 64 over-sampled beams) | 0 | 0 (same GPS-RTK + street geometry) | ++ (a real way to test cross-site, same hardware as S9) | + (seq id, 5.5-7.8 Hz) | + (seq id = run, per S1 text) | + (same CSV style as S9, loader aliases already cover `unit1_beam`/`unit2_loc`; sizes unknown) |
| S35 | 0 | 0 | + (low-SNR regime stresses the link filter) | 0 | + | + (10 Hz) | + | + |
| S13-15 | 0 | 0 | 0 | - (no GPS on the page) | + | 0 | 0 | 0 |
| S36-S39 V2V | + in samples (112k), - in independent drives (unknown, probably few long drives) | 0 (same codebook idea, 4 arrays x 64 beams over +-45 degrees: overall-beam 0-255 spans the full circle, a coarser per-array coverage but the same per-array oversampling) | 0 | - (absolute position says nothing; relative position of two GPS fixes at metre accuracy over a few metres separation) | + (very different task; transfer unlikely) | ++ (10 Hz, long continuous drives) | - until drives are rebuilt from 20 s chunks | - (new column layout, 4 arrays, large modality files, multi-part Dropbox) |
| S23 drone | 0 | 0 | 0 | - (3D, no road constraint) | + (cross-domain) | + | 0 (flights = passes? not found) | 0 |
| S17-S30 fixed wireless | 0 | 0 | ++ (see section 5, noise measurement) | n/a | n/a | - (beam almost constant, blockage events) | 0 | - (460k-760k samples) |
| S16, S10-12, S40, S41, S42-44 | - | - | - | - | - | - | - | - |

No scenario offers a *less* oversampled codebook: every 60 GHz array in the catalogue uses an over-sampled 64-beam codebook (S42-44 use 21 of 64, for ISAC sensing). I2 therefore cannot be fixed by pooling. It can only be handled by the metric (dB loss, top-K) or by coarsening our own labels (inference).

## 4. Site-text inconsistencies worth knowing
S5 repeats S4's sample count and rate; S30 shows 760,000 samples vs 14,660 in the paper; V2V total 112,200 (page) vs ">125k" (paper); S9 rate 7.67 Hz (page) vs ~9 Hz (our loader docstring); S31 carries a testbed-3 tag in the page data. Trust only counts that match our own files.

## 5. Options beyond the checklist (inference)
1. **Pooling same-hardware scenarios.** (a) S32+S33+S34 (+S31) share the testbed-5 hardware and the same kind of street; pooling them multiplies passes (15+18+31 = 64 in our files) at the cost of session shift. Check whether the repo already trains pooled; `dataset_ceiling.md` evaluates each site alone. That is the most direct answer to I1 and needs no new download. (b) S8 is the same street/area and almost the same hardware as S9 (S9 adds radar), so S8+S9 can be pooled or used as a within-site extra; but S9 is the least data-limited of our sites (136 passes, learning curve flat), so the gain is small.
2. **Cross-site transfer test (I5) with testbed-1 scenarios.** Train on S9 (or S1-S8) and test on S35 or S3/S4 (6-lane street) and the reverse; the DeepSense paper itself shows training on one scenario and testing on another (S1 to S5) works on beam prediction [paper, Fig. 4]. This gives a genuine cross-site number without new modelling.
3. **Measure label noise directly (I3).** The fixed-wireless scenarios (17-30, 16) hold a static transmitter and static receiver. The argmax flip rate between consecutive frames with no blocker in view gives a clean measurement-noise rate. Our current estimate rests on only 112-392 "stopped car" frame pairs in S32-S34. A small slice of one such scenario would do, but blockage by traffic contaminates it, and only the pwr/CSV part is needed (not images).
4. **V2V as a harder case.** Position-extrapolation baselines reach 10-31% top-1 there. It would be an extension chapter, not a fix. It needs: a new loader for 4 arrays and `overall-beam` 0-255, drive rebuilding from 20 s chunks for a grouped split, and a decision about relative-GPS features. Do not pool with V2I.
5. **Low-SNR S35** tests our link definition (best-beam SNR >= 3 dB over the noise floor): the site states the best beam is only a few dB above the noise floor throughout, so most of S35 might count as "no link" under our rule (inference; needs a check on the data).
6. **Sampling-rate caveat when pooling S1-S8.** Their rates are 5.6-7.8 Hz against 10 Hz in S31-S34; h=1 and h=5 steps then mean different physical time. Resample or normalise horizons in time, not frames.

## 6. Ranking for this project (my judgement)
1. **Pool S31-S34 (already on disk) and run leave-one-site-out checks** (I1, I5). Free, same hardware.
2. **S8 (same site/hardware as S9) and S35, then S1-S7**: testbed-1 family, GPS-RTK, sequence ids, CSV format close to S9. Use for cross-site transfer and pretraining of the beam-history model; verify pass counts and sizes on the logged-in pages first.
3. **A small slice of a fixed-wireless scenario (S17-S22)** only for the label-noise number.
4. **S36-S39 V2V**: only if the project wants a harder-case chapter; high effort, no help for I1-I4.
5. **S23 drone**: optional cross-domain curiosity.
6. Skip S10-16, S40-S44, and S24-S30 (LiDAR/radar-heavy, huge).

## 7. To check next in the logged-in account (my tools could not)
Download sizes, pass/run counts (`seq_index` unique values and `unit2_direction`) for S1-S8, S35, S23; whether the V2V `seq_index` chunks join (`abs_index` continuity); GPS-RTK accuracy fields (hdop) per scenario.
