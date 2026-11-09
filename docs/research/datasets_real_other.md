# Real-world measured beam datasets other than DeepSense6G (web survey, 2026-11-08)

Method: web search + fetch of dataset landing pages only; nothing downloaded. "Stated" = taken from the cited page; "Inference" = mine. Anything unconfirmed is "not found". Most IEEE DataPort pages are login-gated, so file-level columns could not be inspected. Not exhaustive.

## 1. Candidate table (stated facts unless marked)

| # | Dataset | Freq / hardware | Per-beam power? | Modalities | Samples / independent runs | Rate | License / access | Status |
|---|---|---|---|---|---|---|---|---|
| A | **FLASH / e-FLASH** (Northeastern). https://genesys-lab.org/multimodal-fusion-nextg-v2x-communications ; e-FLASH https://ieee-dataport.org/documents/e-flash (DOI 10.21227/qz96-yh44); paper https://arxiv.org/abs/2201.04712 | 60 GHz, 802.11ad TP-Link Talon AD7200 (QCA9500), 34-sector codebook (IDs 1-31, 61-63) | YES: RSSI per sector + data rate, time-synced. SNR not mentioned | GPS 1 Hz, LiDAR 10 Hz, camera 30 fps | FLASH: 31,923 samples, 210 episodes (60+50+60+40, 4 categories). e-FLASH: 10,853 samples, 90 episodes, 3 days, ~23 GB, downtown Boston | GPS 1 Hz; episode length not found | e-FLASH CC BY 4.0 but IEEE DataPort subscription needed; FLASH/NEU on Northeastern repository (hdl 2047/D20423477 raw, D20423471 processed), license not stated, cite papers; contact gu.je@northeastern.edu | Static (Aug 2023) |
| B | **5G Beams** (UMN, INFOCOM'22). https://ieee-dataport.org/documents/5g-beams ; https://5gbeams.umn.edu | Commercial US mmWave NR, two operators, smartphone tools | Abstract: per-beam signal strength, beam-switch times, per-beam throughput. Field names NOT visible (login) | PHY/MAC/app logs | 62-70 MB CSV; paper table: >1,260 min, 73.8 km walked, 69.1 km driven; run count not found | not found | CC BY 4.0, DataPort login; authors offer extra low-layer data on request; v0.91/0.92 "not final" | Pre-final |
| C | **Lumos5G** (UMN). https://ieee-dataport.org/node/3598 | Commercial mmWave NR, Minneapolis 1.3 km Loop | NO beams/SSB. Fields: nr_ssRsrp, nr_ssRsrq, nr_ssSinr, lte_*, tower_id, throughput, speed, compass, lat/lon | GPS + KPIs | 1.53 MB CSV; run_num + seq_num exist; counts not stated | 1 s | CC BY 4.0, free IEEE login | Static (2020) |
| D | **TalTech UAV/ground n258 SSB** https://zenodo.org/records/18889490 | n258 SA NR, R&S TSME6 scanner | YES: PCI, SSB Index, SSB-RSSI, SS-RSRP, SS-SINR, SS-RSRQ + lat/lon/alt | position | >300,000 rows, 242.7 MB CSV, 3 campaigns (UAV, ground walk, roof walk); session count not stated | not found | Research Use License; files RESTRICTED, owner approval | New (Mar 2026) |
| E | **Chennai HO/BM/TA dataset** https://arxiv.org/abs/2605.12453 | Commercial n78 SA (sub-6, not mmWave); 8 SSB beams | RSRP per detected SSB index (serving cell avg 3.65 beams reported; neighbours best beam only) | RRC/MAC via QXDM, Samsung A53 | 117,390 reports, episodes <=30 min, Nov 2025-Mar 2026; walk/bike/car/bus/train | variable, config 5.12 s | NOT released ("upon acceptance") | Unavailable |
| F | **mMobile** (UCSD) https://github.com/ucsdwcsng/mMobile | 28 GHz, CSI 256 subcarriers (array: 64-element per search snippet) | beam-angle scan at each location; power derivable (inference) | none | 129 UE locations in 4 experiments (grid, not time series) | per-location | public GitHub, license not stated | 2020 |
| G | **POWDER 28 GHz V2X** https://ieee-dataport.org/node/12580 | 28 GHz sliding-correlator + horn on robotic steering platform | continuous alignment, no codebook RSRP found | GPS logs | 7 routes; drive count not stated; ~227 GB (my sum) | not found | CC BY 4.0, login, AWS | Static |
| H | **802.11ad V2I** (Mattos) https://pmc.ncbi.nlm.nih.gov/articles/PMC9957741/ ; Zenodo 10.5281/zenodo.7026550 | 60 GHz, Talon AD7200 x3, Trimble GPS | SLS SNR report in control frames; full per-sector vector not confirmed | GPS 1 Hz, throughput | 2 campaigns (2020, 2021), numbered traces, count not stated | 1 Hz | dataset license not stated in article | Static |
| I | IMDEA 60 GHz traces https://softwarewng.networks.imdea.org/es/?p=107 | 60 GHz COTS | beam patterns + mobility degradation; format unknown | - | not found | - | not stated | "Preliminary" |
| J | Aveiro 802.11ad mesh (Zenodo 10.5281/zenodo.10050012) | rooftop backhaul | PHY/MAC, not mobile | - | - | - | CC BY-NC-ND 4.0 | Unsuited |
| K | WiPerf (Zenodo 6761917) | Talon AD7200 on 2 vehicles | not verified | - | - | - | not verified | - |
| L | Wang situational-awareness beam training https://ieee-dataport.org/node/1385 | DFT codebook, top-100 beam RSRP, >100K samples | yes but **SIMULATED** (ray tracing) | - | - | - | CC BY 4.0 | Exclude |
| M | NIST (mds2-3188 28 GHz beamforming; 60 GHz sounder) | chamber / synthetic aperture | not drive beam sweeps | - | - | - | NIST open; 60 GHz raw not confirmed public | Exclude |
| N | Sub-THz (240-300 GHz anechoic; 142 GHz UMi walk) | channel sounding | no codebook beam power | - | - | - | DataPort | Exclude |
| O | Feng et al. mmNets'23 operational 5G mmWave BM https://wcsng.ucsd.edu/mmNets2023/assets/files/feng.pdf | Verizon/AT&T, Boston | public release NOT found | | | | not found | Paper only |

Not found: open COSMOS or Colosseum mmWave beam-tracking dataset; NIST per-beam drive dataset; any real (non-simulated) M3SC/MVX set (could not verify these exist as real data). DeepSense-V2V (arXiv 2406.17908) is the same family as DS6G, so excluded.

## 2. Scoring vs. our issues (3 good, 2 partial, 1 weak, 0 none, ? unknown; these scores are my inference from the stated facts)

| Dataset | I1 runs | I2 ambiguity | I3 noise | I4 pos->beam | I5 cross-site | I6 time series | I7 grouped split | I8 practical | I9 BM-Case1/2 |
|---|---|---|---|---|---|---|---|---|---|
| A FLASH/e-FLASH | 3 | 3 (34 wide sectors, expect far less ambiguity than our 64; unmeasured) | 2 (COTS RSSI) | 2 | 2 | 1 (GPS 1 Hz, episode length unknown) | 3 | 2 (22 GB, login) | 2 (full 34-sector vector allows subsets, no 3GPP timing) |
| B 5G Beams | ? | ? | 2 | ? | 2 | 2 | 2 | 3 (70 MB) | 3 if per-beam RSRP columns exist (UNVERIFIED) |
| C Lumos5G | 2 | n/a | 2 | 2 | 1 | 2 | 3 | 3 | 0 (no beams) |
| D TalTech | ? | 3 | 2 | 2 | 1 | 1 | 2 | 1 (restricted) | 3 (real SSB RSRP; UAV/static) |
| E Chennai | ? | 3 | 2 | 1 | 1 | 0 (5 s) | ? | 0 | 3 (partial SSB reports ~ Case 2) |
| F mMobile | 1 | 2 | 3 | 3 | 1 | 1 | 1 | 3 | 2 (spatial only) |
| G POWDER | 2 | 0 | 3 | 2 | 2 | 2 | 2 | 0 (227 GB) | 0 |
| H 802.11ad V2I | 2 | 2 | 2 | 2 | 1 | 2 | 2 | 3 | 1 |

I2 caveat: sets with sparse codebooks (A, H, B, D) should have much lower label ambiguity than our oversampled 64-beam codebook; this is inference and must be computed once data is in hand.

## 3. What these would let the project claim beyond DeepSense

* Real commercial NR SSB beams (D, B, E, O): BM-Case1/2 evidence on actual SSB RSRP, the strongest 3GPP-relevance argument. D is restricted, E unreleased, B unverified.
* Different hardware, band and codebook (A 60 GHz/34 sectors, D n258, E sub-6): a genuine cross-dataset test of I5 with different label geometry (coarser sectors make top-1 meaningful).
* Many short independent episodes (A: 90-210): helps I1/I7 for one site. GPS 1 Hz plus short episodes makes 8-step windows with h=5 marginal (inference; episode length not found).
* Commercial-network realism (B, C): blockage, handover, operator beam management; C supports only a temporal RSRP-prediction side note.
* No found set offers high-rate 64-beam oversampled vehicular sweeps like DeepSense, so claims are about generalisation and realism, not a drop-in fix for I2 or I4.

## 4. Ranked shortlist

1. FLASH / e-FLASH (A): only open measured set with per-sector power, multimodal data and many independent episodes with explicit grouping. Next step (no download): check the NEU repository / contact gu.je@northeastern.edu for episode length, rate, RSSI scale.
2. 5G Beams (B): cheapest to verify (70 MB CSV, CC BY); confirm per-beam RSRP columns first, otherwise request the low-layer data from authors.
3. TalTech n258 SSB (D): best match to 3GPP Case1/2 on paper but restricted, UAV/walk, one campus; request access.
4. 802.11ad V2I (H): open on Zenodo, GPS + SLS SNR, feasibility set only.
5. mMobile (F), Lumos5G (C) as supplementary; Chennai (E) when released. Exclude L (simulated), G, J, M, N.

## 5. Access check, 2026-11-09 (signed-in IEEE DataPort account, no subscription)

Checked for the optional cross-dataset test (charter phase 6). Nothing was downloaded in full; zip listings were read from the
central directory by HTTP range requests in the browser.

* **5G Beams (B), DataPort:** "Standard Dataset". A signed-in free account still sees "Subscribe to access dataset files"
  (5GBeams-v0.91.zip 62.7 MB, v0.92.zip 70.1 MB). Needs a paid DataPort subscription (or the authors: fivegophers@umn.edu).
  The project site 5gbeams.umn.edu redirects to networking.umn.edu/5g-beams, which returned HTTP 403.
* **e-FLASH (A), DataPort:** "Standard Dataset", one file e-FLASH-processed.zip (22.3 GB). Same subscription wall.
* **FLASH / e-FLASH, Northeastern repository** (hdl 2047/D20423471 -> repository.library.northeastern.edu/files/neu:k930bx06g):
  a browser-verification page that reported "Verification is currently unavailable. Please sign in or contact DRS Staff".
  Not bypassed.
* **SMART / e-FLASH, Texas Dataverse** (doi:10.18738/T8/9K6RR3, CC0, open): the real-world files
  (Cat_1_Episodes_0-9, Cat_4_Opposite_Front_View_Episodes_0-9, ~17 GB) contain **only camera PNGs** (Front_View, Side_View),
  with no RSSI, sector labels or GPS. The S-FLASH files are ray-traced (synthetic) and do not count as a real cross-dataset test.

**Result:** no real per-beam dataset is reachable with the current access. Phase 6 stays open. Routes: a DataPort
subscription (e.g. institutional, via the university library), or e-mail the FLASH (gu.je@northeastern.edu) or 5G Beams
authors for the RF files.
