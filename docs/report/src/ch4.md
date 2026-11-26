# CHAPTER 4: IMPLEMENTATION AND TESTING

## 4.1 Development Details

The system was built in software only: recorded radio measurements were replayed, not transmitted. The repository holds about 25,800 lines of Python across 495 tracked files, developed in 194 commits. This section describes the build in the order it was done.

### 4.1.1 Step 1: Scaffold and Simulation Pipeline (Phase 1)

The project started with a configurable training framework (Hydra configurations, a training loop, seeding), an LSTM and a transformer beam predictor, metrics, and a synthetic random-walk dataset used only as a smoke test. A DeepMIMO pipeline [@deepmimo] followed. It loads the ray-traced 60 GHz scenario *o1_60* with 18 base stations, labels each receiver position with its best beam from a 64-beam DFT codebook on a 32-antenna array, and turns adjacent receiver rows into trajectories (467 k sequences). The first results showed a leakage problem: overlapping windows had been split at random. After the split was grouped by trajectory, the transformer reached 73.2% top-1 against 67.7% for persistence. This showed that the simulated task was too easy, and the work moved to real data.

### 4.1.2 Step 2: Real Data and Multimodal Models

A DeepSense 6G loader was written for Scenario 9 (5,964 frames in 136 drives, about 9 Hz). It reads the 64-beam power vector, the GPS fixes, RGB images, raw FMCW radar cubes and LiDAR scans. The published best beam was checked against the argmax of the power vector on every row. A multimodal transformer tokenises each input:

- the beam through an embedding;
- GPS through an MLP;
- the camera as 16 vertical strips of ResNet-18 features [@resnet];
- radar as range-angle maps;
- 3D LiDAR as polar bird's-eye maps.

Evaluation used 5-fold cross-validation grouped by drive, with 3 seeds. The same folds and seeds were used for every configuration.

Three engineering problems were found and fixed in this step:

- **Exact metric.** The DBA metric was re-implemented to the exact ITU definition, which is stricter than the first version.
- **Camera stacking leak.** A ResNet-18 fine-tuned on the training drives made the sequence models *worse*. A linear probe showed why: features of frames the backbone had seen were far easier than features of unseen frames (probe gap +25.5 points). The fix was to **cross-fit** the backbone's 64-way beam probabilities. Each training frame gets the probabilities of an inner backbone that never saw its drive. This removed the leak (probe gap −1.3 points).
- **3GPP metrics.** The dB loss, the 1 dB margin, BM-Case1 (Set B → Set A) and closed-loop BM-Case2 scoring were added. An overhead curve measures the loss when only the model's top K beams are measured ({fig:overhead}).

FIG overhead | figs/overhead_stacked.png | Phase 2, Scenario 9: loss when only the model's top-K beams are measured (open loop, exact measurements); top: 1 step ahead (0.11 s), bottom: 5 steps ahead (0.55 s); mean of 15 runs per model. | 4.2

### 4.1.3 Step 3: Audit, Pre-registration and the Confirmatory Test

On 6 November 2026 an internal audit found that recipe, epochs, fusion variants and baselines had all been chosen on Scenario 31's cross-validation folds. The development scenarios (9 and 31) could therefore no longer give an unbiased test. A pre-registration was committed on 7 November, before any model was trained on Scenarios 32–34. It froze:

- the recipe: pre-LayerNorm transformer, causal GPS features, epoch budget chosen inside each training fold;
- six model configurations;
- the BM-Case2 design;
- the metric, the strata, the tests and Holm correction;
- the decision rule for four hypotheses (P1–P4).

The confirmatory runs finished on 8 November. Section 5.1.2 reports the results.

### 4.1.4 Step 4: The v2 Benchmark Platform

v1 was frozen (tag *v1.0*), and v2 was built as a separate package with strict typing. Its parts are:

- **Data registry and data cards.** One JSON card per scenario with CSV and power-vector hashes, site, measured frame rate, noise floor, link fraction, near-tie rate, GPS quality and beam usage.
- **Windows in seconds.** Up to 8 frames within 1 s and horizons Δ in seconds. Scenarios record at 5–11 Hz, so frame counts are not comparable across scenarios.
- **Batched training engine.** Several seeds or folds train as one vectorised model, 8.3× faster per replica than separate runs.
- **Experiment drivers.** One resumable driver per experiment (E1–E13). Each writes an exit marker with its exit code, because an earlier run had crashed unnoticed.
- **Evaluation library.** 3GPP KPIs, baselines, drive-level bootstrap, sign-flip tests, Holm correction and minimum-detectable-effect calculations, each with golden-value tests.

The 13 experiments were run and read against their pre-registered rules ({tab:experiments}).

### 4.1.5 Step 5: Deployment Engineering

Each deployed site model is exported to ONNX and quantised to dynamic INT8 (328 KB). A per-UE *session* runs exactly the strategy objects used by the replay, and the FastAPI service exposes them ({fig:api}).

- **Parity.** With the deployed INT8 models, the session reproduces the replay's served beams exactly on the first test drive of all 13 scenarios under C1.
- **Life-cycle management (LCM).** A JSON sidecar next to each model records its hash, scope (site, scenarios, calibration, tracker gain), provenance, parity check and evaluated losses. At start-up the service refuses a model whose file, codebook, window, inputs or site do not match the requested scenario. It then steps down a ladder: model + tracker → model → tracker → hold + refresh.
- **Packaging.** A Docker image (Python 3.12, CPU torch 2.6.0) runs the test suite by default, or the service on request.

FIG api | figs/shot_api_docs_crop.png | Screenshot (cropped): the beam-prediction service's OpenAPI page, with the per-UE decide, report and drop endpoints, health, prediction, feedback and metrics. | 5.6

Appendix B gives further code listings and the commands that reproduce the experiments, and Appendix C lists the repository documents that hold the full records.

FIG code | figs/shot_code_union.png | Screenshot: source code of the union ranking and the hybrid decision (src/beammgmt/v2/deploy/hybrid.py). | 6.3

### 4.1.6 Step 6: Interactive Demonstration

A browser dashboard replays held-out test drives ({fig:demo}). For each frame it shows:

- the camera image, as context only (not a model input);
- a satellite map with the base station, the vehicle and the beam sectors;
- the 64 measured beam powers, with the tracker's and the model's beams highlighted;
- per-drive statistics for every strategy.

A cost-versus-loss chart places each strategy by beams measured and mean loss. A guided 9-step mode presents the argument for the viva, and a live mode calls the running service instead of the stored replay.

FIG demo | figs/shot_demo_main.png | Screenshot: the interactive demonstration on Scenario 9, drive 55, the drive used in the demonstration (one drive, not an average). The union hybrid measures 6.9% of the beams for a mean loss of 0.04 dB on this drive. Camera frame from DeepSense 6G Scenario 9 [@deepsense] (CC BY-NC-ND 4.0); map imagery © Esri, Maxar, Earthstar Geographics. | 6.3

{fig:demopanel} enlarges the beam-power panel of the same frame.

FIG demopanel | figs/shot_demo_panel.png | Close-up of the beam-power panel in {fig:demo} (frame 22): the tracker's beam (orange) and the model's two beams (blue) are measured, the other 61 beams (grey) are not; the served beam is also the true best beam. | 4.3

## 4.2 Experimental Setup

### 4.2.1 Hardware and Software

TAB setup | Hardware and software components.
| Component | Specification |
| Processor | Intel Core i5-12450HX, 8 cores / 12 threads |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB, CUDA 12.4 |
| Memory | 24 GB RAM; about 39.8 GB commit limit with page file |
| Operating system | Windows 11 Home (build 26200); WSL 2 and Docker Desktop 4.98 for containers |
| Language and ML | Python 3.13 (3.12 in the container), PyTorch 2.6.0, torchvision, NumPy, SciPy, pandas, scikit-learn |
| Deployment | ONNX, ONNX Runtime (dynamic INT8), FastAPI, Uvicorn, Docker |
| Quality and tracking | pytest, ruff, mypy (strict for v2), MLflow, git |
| Data | DeepSense 6G scenarios 1–9 and 31–34 (60 GHz, 64 beams, GPS, camera, radar, LiDAR); DeepMIMO o1_60 |
| Demonstration | HTML/JavaScript dashboard, Leaflet map, Python HTTP server |

### 4.2.2 Experiments

TAB experiments | The pre-registered v2 experiments.
| Exp. | Question | Design |
| E1 | At a known site, does the transformer beat gradient boosting and hold? | 4 sites (S9, S31, S32+S33, S34) × horizons 0.1–2 s; open loop |
| E2 / E2b | Does a model trained on other sites work at an unseen site? | Leave one site out with 3 (E2) and 7 (E2b) training sites |
| E3 | Do angle-aware tokens, an expected-dB loss or stronger regularisation help? | 4 arms against the E1 control |
| E4 | Does fine-tuning on a few drives of the new site help? | 1, 2 or 4 drives per scenario |
| E5 | In a closed loop, does the recipe beat hold + local sweep at equal K? | Replay of 555 test drives, INT8 on CPU, K = 1, 3, 5 |
| E6 / E6b | Can a monitor detect a model that no longer fits its site? | E6: stand-in degraded models (invalid, see Section 5.1.9); E6b: simulated 30° calibration fault |
| E7 | Does the model beat strong non-learned baselines under realistic measurement? | Tracker, hold + refresh, hierarchical search, noisy full sweep; C0 and C1 |
| E8 / E8b | Does combining model and tracker beat both? | Fused hybrid (pre-registered); union hybrid confirmed on unused drives 3–4 |
| E9 | When does prediction pay in 3GPP units; can the network host it? | NR timing, SRS/CSI-RS airtime, position delay, noise and bias |
| E10 | Is the K = 1 collapse exposure bias, and can training fix it? | Open vs closed loop; noise injection; DAgger, 3 rounds |
| E11 | Can a shortlist carry a coverage guarantee? | Split conformal vs adaptive conformal with audit sweeps |
| E12 | Do results survive holding out neighbouring sites, and session shift? | Sites within 200 m held out together; cross-session adaptation |
| E13 | Does BM-Case2 with a fixed Set B work, and match the hybrid at equal beams? | Set B of 8 or 16 beams plus K predicted |

## 4.3 Test Cases

The system was verified at three levels: automated unit and integration tests, validation checks on the pipeline itself, and functional tests of the deployed service.

### 4.3.1 Automated Test Suite

The repository has 296 test functions, which expand to 374 test cases. On 26 November 2026 the full suite, including the tests that need the raw data, passed on the CPU: 374 passed in 13 min 30 s ({fig:tests}). A continuous-integration workflow is configured to run the data-free subset on Python 3.11–3.13 together with ruff and strict mypy, but hosted runs were blocked at the GitHub account level, so the same steps were run locally through a script and in the Docker image. {tab:testareas} summarises what the tests cover.

FIG tests | figs/shot_tests.png | Excerpt of the test output (26 November 2026): the full suite of 374 tests passing; progress lines and the warnings summary are omitted. | 5.6

TAB testareas | Coverage of the automated tests.
| Area | Example checks |
| Metrics | Golden values for dB loss, top-K, within 1 dB, DBA, overhead; NaN power rows floored correctly |
| Data and splits | Windows never cross a drive; folds grouped by drive; leakage controls; data-card hashes; ingest of every scenario layout |
| Statistics | Bootstrap and sign-flip on known cases; Holm ordering; minimum detectable effect |
| Training engine | Batched multi-seed engine equals separate runs; E3 control bit-identical to the pre-E3 code (golden file) |
| Replay and strategies | Hold, tracker, hybrid, Set B, conformal shortlist behave as specified; measurement model and NR quantisation |
| Deployment | ONNX output equals PyTorch; INT8 tolerance; service equals session; session equals replay; LCM refusal and fallback |
| Claims | The headline numbers in the README and model card are recomputed from the result files (this test caught a rounding error, −0.50 → −0.49 dB) |

### 4.3.2 Pipeline Validation Checks

TAB validation | Validation checks of the pipeline (input vs expected vs observed).
| Check | Input | Expected output | Observed |
| Labels | DeepSense beam column vs argmax of the 64 powers | Identical on every row (1-based) | Identical for S1, S2, S3, S5, S6, S7, S8, S9; S4 has no column, so its label is the argmax; S31–S34 differ on 79, 21, 38 and 50 rows (rows with missing powers), where the argmax is used |
| Leakage probe (camera) | Fine-tuned vs cross-fitted ResNet features, linear probe on seen vs unseen frames | Gap near 0 for a leak-free input | Fine-tuned +25.5 pts (leaky); cross-fitted −1.3 pts (passes) |
| Rescoring | Saved checkpoints re-predicted frame by frame | Reproduces reported top-1 exactly | Exact |
| Development check | Confirmatory analysis code on S31 | Reproduces the pre-registered S31 numbers | P1 −0.0277 dB, P4 −0.031 dB: reproduced |
| Batched engine | Same seeds trained batched vs separately | Same numbers within float tolerance | Passed |
| Session parity | Per-UE service session vs replay, INT8 models, C1 | Identical served beams | Identical on 13 of 13 scenarios |
| Claims test | README and model-card numbers vs result JSON files | All equal after rounding | Passed after fixing one rounding error |

### 4.3.3 Functional Tests of the Service

The service was started with the Scenario 9 site model and the union hybrid at K = 3, and called with the requests in {tab:apitests} on 26 November 2026. The "observed" column is the actual response.

TAB apitests | Functional tests of the deployed service (input vs expected vs observed).
| # | Input | Expected output | Observed output | Result |
| 1 | POST /ue/test1/decide, new UE, no history | Full sweep fallback, K = 64, reason no_history | 64 beams, fallback = true, reason "no_history" | Pass |
| 2 | POST /ue/test1/report with position and a full sweep peaking at beam 30 | Served beam 30 recorded | served = 30, measured = true | Pass |
| 3 | Nine decide/report cycles, vehicle moving, peak drifting | K = 3 beams near the peak, one from the tracker, decision < 5 ms | K = 3 every time (e.g. [30, 32, 31], tracker beam 30); 1.0–1.7 ms | Pass |
| 4 | POST /predict with a malformed body | Treated as invalid input: full sweep | 64 beams, fallback = true | Pass |
| 5 | POST /predict with beam index 99 | Invalid beam: full sweep | 64 beams, reason "bad_beam" | Pass |
| 6 | POST /ue/test1/report with a non-numeric beam key | Rejected with HTTP 422 | 422, "bad swept powers" | Pass |
| 7 | GET /metrics after the above | Counts of requests, fallbacks, K and latency | 12 requests, 3 fallbacks (no_history 2, bad_beam 1), K = 3 nine times | Pass |
| 8 | Service started with the S34 model for scenario S9 | Model refused; policy steps down; reason given | applicability false: "scenario S9 is outside the model's site S34 (S34)"; level "hold" | Pass |
| 9 | DELETE /ue/test1 | Session dropped | dropped = true | Pass |

In a Docker container on the same laptop CPU, a full decision took 1.07 ms (median) and 1.83 ms (95th percentile), well inside the 100 ms decision period and the 5 ms target of objective O5.

## 4.4 Safety Measures

**Radio and electrical safety.** No radio signal was transmitted at any point. All experiments replay recorded measurements, so there was no RF exposure risk and no spectrum licence was needed. Long training runs were limited to at most three GPU jobs and about 80% CPU load, sized by the Windows commit limit. This avoided thermal stress and out-of-memory failures on the laptop.

**Data protection and licence compliance.**

- The DeepSense 6G data are used under CC BY-NC-ND 4.0: non-commercial use, with attribution, and no distribution of adapted material. The project also chose not to redistribute the data: raw data, processed data and the demonstration's DeepSense-derived files are excluded from the repository (.gitignore) and from the Docker image (.dockerignore). The only exception is the demonstration screenshot in {fig:demo}, which shows one unmodified camera frame with attribution.
- The deployed model uses only beam indices and GPS positions relative to the base station, with no images.
- The code, documentation and result files are publicly available at https://github.com/Dakksh-Git/5G-Beam-Management; the DeepSense data must be obtained from the dataset's own site.

**Cyber security of the service.**

- The service binds to 127.0.0.1 (localhost) by default and must be exposed deliberately with --host.
- Cross-origin requests are allowed only from the demonstration's own origin, and only for GET, POST and DELETE.
- Every request is validated by typed schemas. Malformed or out-of-range input never reaches the model: it produces a safe full-sweep fallback or an HTTP 4xx error (tests 4–6 in {tab:apitests}).
- Models are loaded only with a matching LCM sidecar (hash, codebook, inputs and site checked); otherwise the service refuses them and degrades to a non-learned policy (test 8).
- In the container, models are mounted read-only.
- No credentials or secrets are stored in the code. Dependencies are pinned in a lock file, which keeps builds reproducible and avoids unreviewed upgrades.

**Research integrity safeguards.**

- Designs were pre-registered and committed before their results existed.
- Negative and inconclusive results are reported as computed.
- Three amendments (two in E9, one in E11) are disclosed; the post-hoc one (E9 amendment 2) is reported with both the original and the corrected analysis.
- An automated test recomputes the published headline numbers from the result files, so documentation cannot drift from the data.

POBOX PO3 Design and development of solutions: step-by-step implementation of the data platform, models, benchmark and service (Section 4.1). ;; PO4 Conduct investigations of complex problems: 13 pre-registered experiments, a confirmatory test and leakage probes (Sections 4.1.3–4.2.2). ;; PO5 Engineering tool usage: PyTorch, ONNX Runtime, FastAPI, Docker, pytest, mypy, MLflow (Sections 4.1.5 and 4.2.1). ;; PO6 The engineer and the world: licence compliance, data protection, service security and RF safety (Section 4.4).
