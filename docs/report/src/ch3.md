# CHAPTER 3: SYSTEM DESIGN AND METHODOLOGY

## 3.1 Design Constraints

The design had to satisfy technical, economic, environmental, social, political, ethical, health and safety, and sustainability constraints. They apply to the system as it would run in a mobile network, and {tab:constraints} lists them with the design decision each one forced. The constraints on building the prototype (one laptop, free data, no radio hardware) are covered in Sections 3.4, 4.4 and 5.3.4.

TAB constraints | Design constraints of the deployed system and the decisions they led to.
| Type | Constraint | Design decision |
| Technical | A beam decision every 0.1 s (DeepSense frame rate 5–11 Hz); NR L1-RSRP reports are quantised (1 dB absolute, 2 dB differential, 30 dB range) [@ts38214] | Decision latency budget of a few ms; realistic measurement condition C1 in every closed-loop test |
| Technical | Fixed 64-beam over-sampled codebook; many near-tied beams | dB loss and within-1 dB as primary metrics, top-1 only as secondary |
| Technical | GPS fixes can be missing, late or noisy | Input validation with full-sweep fallback; E9 tests position delay, noise and bias |
| Economic | Must run on what a mmWave cell already has (a 64-beam array that already sweeps, NR positioning); no new radio hardware or sensors; small per-UE compute; little site-specific labelling | Software-only policy that chooses which existing beams to measure; 164 k-parameter model (328 KB as INT8) on a CPU; adaptation to a new site with two drives per scenario; GPS inputs only, no camera at the base station |
| Environmental | Beam reference signals cost transmit energy at the base station and battery and processing at the UE; the added computation must stay small | K = 3 beams instead of a 64-beam sweep (airtime per UE 0.57% → 0.035% at 100 ms); small INT8 model on a CPU, no GPU at the base station |
| Social | The network would use each vehicle's position; service must not degrade for users at sites where the model fits poorly | Positions relative to the base station only, no images or identity data in the model input; applicability check and fallback ladder down to non-AI hold + refresh |
| Political / regulatory | Must fit the 3GPP AI/ML framework and NR signalling | TR 38.843 KPIs and sub-cases; overhead stated in NR symbols and airtime; life-cycle management sidecar and fallback ladder |
| Ethical | Decisions taken by a learned model inside the radio network must be accountable and must not fail silently | LCM sidecar per model (hash, scope, provenance, evaluated losses); out-of-scope models refused; opt-in drift monitor; fallback to non-AI operation |
| Health and safety | Beamformed transmission must stay within RF-exposure limits; V2I links may carry safety messages, so beam outages must stay short | Only the choice of beams to measure changes, not transmit power or the codebook; decision in about 1 ms against a 100 ms period; full-sweep fallback on missing history or invalid input |
| Sustainability | The model must keep working as sites and traffic change, and new sites must be cheap to add | Two-drive site adaptation; LCM scope checks; opt-in drift monitor; versioned models, data cards and a container image for retraining |

## 3.2 Methodology

### 3.2.1 Design Approach

The project followed an iterative, evidence-first approach in three phases (Section 1.6.2). Two rules governed every phase:

1) **No claim before its control.** A result is stated only after its matched baseline, the persistence check and a confidence interval exist.
2) **Pre-registration.** From November 2026, every experiment's design, metric, statistical test and reading rule was committed to the repository before any of its results existed. A change made after a smoke run is disclosed as an amendment.

This approach followed an internal audit on 6 November 2026, which found that the Scenario 31 numbers had been tuned on the same folds they were reported on. The confirmatory test on Scenarios 32–34 and the whole of v2 were designed to remove that weakness.

### 3.2.2 System Architecture

{fig:arch} shows the system in four layers.

- **Data layer.** A registry holds one record per scenario: file hashes, the base-station site, the noise floor and the link fraction ({fig:dataset}). Windows of up to 8 frames within 1 s are cut inside a drive only.
- **Learning layer.** The transformer, the baselines and the training engine. The engine trains several seeds as one batched model (8.3× throughput per replica).
- **Evaluation layer.** The closed-loop replay, the 3GPP KPIs and the statistics.
- **Deployment layer.** ONNX/INT8 export, per-UE sessions, a FastAPI service and the demonstration.

FIG arch | figs/fig_architecture.png | System architecture of the beam-management pipeline. | 6.3

FIG dataset | figs/fig_dataset.png | The DeepSense 6G scenarios used: frames, drives and share of frames with a usable link, coloured by base-station site (from the data cards). | 6.3

Appendix A lists the per-scenario counts and rates.

**Sites.** Two scenarios belong to the same site when their base-station GPS fixes are within 15 m. This gives 8 sites:

- S1/S2/S31 (the S31 base station is 6.2 m from S1/S2's);
- S3/S4, S5, S6 and S7 (S7 is about 19 km from all the others);
- S8/S9 (identical fixes);
- S32/S33 (5.3 m apart);
- S34 (66–68 m from S32/S33).

S35 is excluded because no frame passes the link rule.

### 3.2.3 Predictive Model

The predictor ({fig:model}) is a transformer encoder [@vaswani] over two token streams:

- **Beam tokens.** The beam served at each of the last *T* ≤ 8 frames within 1 s, through a learned 64 × 64 embedding.
- **GPS tokens.** An 18-dimensional feature vector per frame, mapped by an MLP with LayerNorm. The vector holds:
  - east and north position and range, in units of 50 m;
  - sine and cosine of the bearing from the base station at harmonics 1, 2, 4, 8, 16 and 32;
  - the displacement since the previous frame;
  - a validity flag.

  Positions are rotated by the scenario's calibrated boresight, so that different sites share one frame of reference.

Each token gets a sinusoidal time encoding and a learned modality embedding. A learned [CLS] token is prepended, and three pre-LayerNorm encoder layers (4 heads, width 64, feed-forward 256, GELU, dropout 0.1) attend across both time and modality. A linear head on the [CLS] output gives 64 logits for the frame Δ seconds ahead (Δ = 0.1 s in deployment). The model has 164,032 parameters.

FIG model | figs/fig_transformer.png | The transformer beam predictor (code name tf_beam_gps): served-beam and GPS tokens, shared self-attention, 64 beam logits. | 6.3

**Training.** The model is trained with cross-entropy against the measured best beam, using AdamW (learning rate 10⁻³, weight decay 10⁻⁴), a cosine schedule, batch 128, gradient clipping at 1 and three seeds. The epoch budget (5, 10, 20, 40 or 80 epochs) is chosen by the loss on an inner 15% of the training drives, so the test data never influence it. A site model is trained on the other seven sites (leave one site out). It is then adapted to its own site in three steps:

1) calibrate the GPS bearing-to-beam map on the first drive of each scenario;
2) rotate positions to that boresight;
3) fine-tune on the first two drives of each scenario, called A₂ (learning rate 10⁻⁴, 200 steps).

The model adapted this way is called the **fine-tuned model** in this report (code name ft_2, for two adaptation drives). The early phase also used an LSTM [@lstm] baseline with identical inputs, and camera (ResNet-18 [@resnet]), radar and LiDAR encoders. These are described in Chapter 4.

### 3.2.4 Strategies Compared

Every strategy chooses K beams per frame using only information available before that frame:

- **Hold ±n:** sweep the last served beam and its *n* neighbours on each side. With "+ refresh R", it also does a full sweep every R frames.
- **GPS geometric pointer:** the beam predicted by the first-drive calibration from the newest GPS fix (no extrapolation, no memory and no learning).
- **Self-calibrating GPS tracker:** the same calibration applied to a constant-velocity extrapolation of the position, plus an offset learned online from each observed sweep ({eq:tracker}). The offset gain is chosen per scenario from {0.1, 0.3, 0.6, 1.0} on A₂.
- **Fine-tuned model (ft_2:K):** the fine-tuned model's top K beams.
- **Union hybrid (code name hybu:K):** the tracker's nearest ⌈K/3⌉ beams first, then the model's ranking without duplicates ({fig:union}). For K = 3 this is one tracker beam plus the model's top 2. The combination itself has no parameters, so it cannot overfit.
- **Fused hybrid:** the model's log-probabilities plus a Gaussian prior (σ = 2 beams) around the tracker beam. This was the pre-registered hybrid of E8.
- **Set-B prediction (BM-Case2 with a fixed Set B):** every frame measures a fixed Set B (every 8th or every 4th beam) plus K beams predicted from GPS and the observed Set-B powers of the last 8 frames (E13).
- **ACI shortlist:** a conformal set whose size adapts to keep a target coverage (E11, Section 3.3).
- **Noisy full sweep:** all 64 beams, measured with error; the reference that a deployment would really get.

FIG union | figs/fig_union.png | The union hybrid: one geometric beam from the self-calibrating tracker plus the learned model's top two. | 6.0

**Algorithm 1: union hybrid decision for one UE at frame *t*.**

1) If there is no history or the inputs fail validation (stale GPS, invalid beam index), return a full sweep of 64 beams.
2) Build the model input from the last ≤ 8 served beams and GPS fixes; compute the 64 scores.
3) Compute the tracker centre *c* from the latest fix, constant-velocity extrapolation and the current offset.
4) If *c* is valid, the head is the ⌈K/3⌉ beams nearest *c*; otherwise the head is empty.
5) Append the model's ranking without duplicates and sweep the first K beams.
6) Serve the strongest *observed* beam, add it to the history and update the tracker offset from the observed peak.

### 3.2.5 Closed-Loop Replay

{fig:loop} shows how strategies are evaluated. The recorded drive is replayed frame by frame. At frame *t* the strategy sees GPS fixes and its own served beams up to *t* − 1. It chooses K beams, the replay returns their *observed* powers, and the strategy serves the strongest observed beam. The loss is scored on the *true* powers. Two measurement conditions are used:

- **C0:** exact powers.
- **C1:** Gaussian error of 1 dB per beam plus NR L1-RSRP report quantisation.

DeepSense measures the beams at the base station's receiver, whereas L1-RSRP reporting is a UE procedure. C1 therefore uses the NR report's resolution as a representative measurement resolution for whichever side measures, not as a literal signalling path; experiment E9 (Section 5.1.8) treats the network-side uplink case separately.

Each strategy starts a drive with a full sweep. Learned arms are averaged over three seeds per frame. The served beam is fed back, so a model that makes a mistake sees that mistake in its next input. Feeding the model the true past best beams instead gives an *open-loop* (genie) result, which can only be an upper bound.

FIG loop | figs/fig_closed_loop.png | Closed-loop replay used to evaluate every strategy. | 6.3

### 3.2.6 Evaluation Protocol

{fig:protocol} shows the protocol. Each of the 8 sites is held out in turn. Within the held-out site, the drives are ordered in time:

- A₂, the first two drives of each scenario, for calibration and fine-tuning;
- drives 3–4, kept unused for a later confirmation (E8b);
- all later drives as test drives; 555 of them (over the 8 sites) enter the statistics.

The primary metric is the mean dB loss on *link frames*, those whose best beam is at least 3 dB above the scenario's noise floor. On the other frames the best-beam label is close to random.

FIG protocol | figs/fig_protocol.png | Evaluation protocol: leave one site out, then a time-ordered split of the held-out site's drives. | 6.3

## 3.3 Modelling

**Received power and codebook.** For a base-station array with beamforming vector **w**~b~ of beam *b*, the received power at frame *t* is given by {eq:power}, where **h**~t~ is the channel. DeepSense measures *P*~t~(*b*) directly for all 64 beams. For Scenarios 31–34 the array has 16 elements and the codebook covers about 90°, so it is about 4× over-sampled [@deepsense]. On Scenario 9, the median frame has 4 beams (the best and 3 others) within 1 dB of the best ({fig:beamwidth}).

EQ power | P_t(b) = \left| \mathbf{w}_b^{H} \mathbf{h}_t \right|^2 , \quad b^\star_t = \mathrm{arg\,max}_{b \in \{1,\dots,64\}} P_t(b)

FIG beamwidth | figs/beam_width_stacked.png | Why top-1 accuracy understates link quality: top: power lost by moving away from the best beam (median and interquartile range); bottom: number of beams within 1 dB of the best per sample (DeepSense Scenario 9, 5,964 samples). | 4.3

**Loss of the served beam.** The primary KPI is the L1-RSRP difference of TR 38.843 [@tr38843], computed on true powers for the beam served from the swept set *S*~t~:

EQ loss | L_t = 10 \log_{10} \frac{P_t(b^\star_t)}{P_t(\hat{b}_t)} \;\; [\mathrm{dB}], \quad \hat{b}_t = \mathrm{arg\,max}_{b \in S_t} \tilde{P}_t(b)

**Overhead.** With *K* beams swept, the fraction of the codebook not measured is given by {eq:overhead}:

EQ overhead | \text{saved} = 1 - \frac{K}{64}

**Top-K accuracy and 1 dB margin.** For *N* scored frames, {eq:topk} defines top-K accuracy and the share of frames whose served beam is within 1 dB of the best:

EQ topk | \mathrm{Acc}_K = \frac{1}{N}\sum_{t=1}^{N} \mathbf{1}\left[ b^\star_t \in S_t^{(K)} \right], \qquad R_{1\,\mathrm{dB}} = \frac{1}{N}\sum_{t=1}^{N} \mathbf{1}\left[ L_t \le 1 \right]

**Distance-based accuracy.** Used in the early phase for comparability with the ITU challenge [@challenge], with a tolerance of *D* = 5 beams and top-*m* sets for *m* = 1, 2, 3:

EQ dba | \mathrm{DBA} = \frac{1}{3}\sum_{m=1}^{3} \left( 1 - \frac{1}{N}\sum_{n=1}^{N} \mathrm{min}_{k \le m} \mathrm{min}\left( \frac{|\hat{y}_{n,k} - y_n|}{D}, 1 \right) \right)

**Link frames.** A frame is scored if {eq:link} holds, where the noise floor *F* of a scenario is the median over frames of each frame's 10th-percentile beam power:

EQ link | 10\log_{10} \frac{\mathrm{max}_b P_t(b)}{F} \ge 3\ \mathrm{dB}

**Transformer attention.** Each encoder layer applies multi-head self-attention [@vaswani] to the token matrix:

EQ attn | \mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left( \frac{Q K^{T}}{\sqrt{d_k}} \right) V

The model is trained with cross-entropy on the logits *z*~t~ for the target frame:

EQ ce | \mathcal{L}_{\mathrm{CE}} = -\log \frac{e^{z_t(b^\star_{t+\Delta})}}{\sum_{b=1}^{64} e^{z_t(b)}}

**Self-calibrating tracker.** The beam index follows the bearing β of the vehicle from the base station through a sine law. The slope is fixed by the codebook (*a* = 45.3), and the boresight θ and intercept *d* are fitted by least squares on the link frames of the first drive. The tracker evaluates this law at a constant-velocity extrapolation of the position and adds an online offset *o*. A full sweep re-anchors the offset to the observed best beam; after any other sweep of at least 3 beams, the offset moves with gain *g* towards a sub-beam estimate of the peak, *b̃*~peak~, from a parabolic fit around the served beam:

EQ tracker | c_t = a \cdot \sin\left(\beta_t - \theta\right) + d + o_t , \qquad o_{t+1} = o_t + g \left( \tilde{b}_{\mathrm{peak},t} - c_t \right)

**Measurement model C1.** Each swept beam is observed with Gaussian error and then quantised as an NR L1-RSRP report: the strongest in 1 dB steps, the others as differences in 2 dB steps, within a 30 dB range:

EQ meas | \tilde{P}_t(b)\,[\mathrm{dB}] = \mathcal{Q}\left( P_t(b)\,[\mathrm{dB}] + \epsilon_{t,b} \right), \quad \epsilon_{t,b} \sim \mathcal{N}(0, 1\ \mathrm{dB}^2)

**Adaptive conformal shortlist.** The non-conformity score of a calibration frame is 1 minus the largest predicted probability among the beams within 1 dB of the best. Let *q*(α~t~) be the ⌈(*n* + 1)(1 − α~t~)⌉-th smallest of the *n* calibration scores, computed on drives 3–4 in a K = 1 closed loop. The shortlist contains every beam whose predicted probability *p*~b~ is at least 1 − *q*(α~t~). On audit frames (a full sweep every 20 frames) the working level α~t~ is moved towards the fixed target miscoverage α^∗^, where err~t~ is 1 if the observed audit sweep's best beam was not covered and 0 otherwise, with step γ = 0.05 [@gibbs]:

EQ aci | \alpha_{t+1} = \alpha_t + \gamma \left( \alpha^{\ast} - \mathrm{err}_t \right)

**Airtime in 3GPP units.** In FR2 with numerology μ = 3 (120 kHz subcarrier spacing) there are 8 slots of 14 symbols per millisecond, i.e. 112 symbols per ms. With one symbol per receive beam, a set of K̄ beams on average swept every *P* ms occupies the airtime share in {eq:airtime}. A full sweep (K̄ = 64) every 100 ms gives 64 / 11 200 = 0.57%. The union hybrid at K = 3 (K̄ = 3.97 including its fallback sweeps) gives 0.035%.

EQ airtime | \eta = \frac{\bar{K}}{112\,P}

**Statistics.** For two strategies A and B, the per-frame difference *L*~t~^A^ − *L*~t~^B^ is averaged over seeds and frames. The 95% confidence interval is a bootstrap over whole drives (10,000 resamples in the v1 confirmatory test, 5,000 in v2), and the p-value a sign-flip permutation over drives. Within each pre-registered family of *M* tests, Holm's procedure compares the *i*-th smallest p-value with 0.05 / (*M* − *i* + 1). The verdict labels, with δ = 0.1 dB, are:

- **From E7 on:** "better (practical)" means Holm-significant, with the Bonferroni-adjusted interval entirely below −δ; "better (< δ)" means Holm-significant but not beyond δ; "equivalent" means the adjusted interval lies inside ±δ; "worse (practical)" and "worse (< δ)" are defined symmetrically; anything else is "unresolved".
- **E1–E6:** "win" or "loss" by Holm significance, "tie" when the minimum detectable effect is at most 0.01 dB, otherwise "unresolved".
- **E8b:** "not worse" means the adjusted upper bound is below +δ.
- **v1 confirmatory test:** an equivalence margin of ±10% of the baseline's mean loss.

## 3.4 Tool and Technique Selection

{tab:tools} justifies the main choices of tools and techniques.

TAB tools | Tools and techniques, and why each was chosen.
| Choice | Alternatives considered | Reason |
| DeepSense 6G real measurements | Ray-traced DeepMIMO only; paid DataPort datasets | Real 60 GHz powers of all 64 beams with synchronised GPS across 13 scenarios and 8 sites; free for research. DeepMIMO was too easy (persistence 67.7% top-1). Paid data not affordable |
| Transformer encoder | LSTM, GRU, gradient boosting, LLM backbones | Handles short mixed-modality sequences with one attention stack. Matched the LSTM on beam history and was ahead on sensing inputs at 5 steps; small (164 k parameters) |
| Leave-one-site-out + 2-drive fine-tune | Random or per-scenario splits | Measures deployment to a new site with a realistic labelling budget; random splits leak |
| Closed-loop replay with NR measurement model | Open-loop accuracy only | Only the closed loop measures achievable overhead and exposes exposure bias |
| Drive-level bootstrap, Holm correction, δ = 0.1 dB | Fold standard error, uncorrected p-values | Drives are the independent units; many tests per family; a practical threshold separates real from trivial differences |
| Python 3.13, PyTorch 2.6 [@pytorch], NumPy, SciPy | TensorFlow, MATLAB | Ecosystem, GPU support on the laptop. Torch is pinned to 2.6.0 because newer versions change the numerics of the committed results |
| ONNX Runtime with dynamic INT8 | TorchScript, FP32 | 328 KB model, about 0.3 ms per CPU inference, framework-independent serving |
| FastAPI service, Docker | Flask, bare scripts | Typed requests with automatic validation, OpenAPI page, reproducible container |
| pytest, ruff, strict mypy, MLflow | Manual checks | 296 test functions including golden values for every metric, and tests that recompute the headline claims; experiment tracking |
| Hardware: laptop, Intel Core i5-12450HX (8 cores), NVIDIA RTX 4060 Laptop GPU (8 GB), 24 GB RAM, Windows 11 | Cloud GPUs | Available at no cost; models small enough to train locally |

POBOX PO3 Design and development of solutions: constraints listed and turned into design decisions; system architecture, predictive model, union hybrid algorithm and closed-loop evaluation designed (Sections 3.1–3.2). ;; PO5 Engineering tool usage: modelling equations for power, loss, overhead, KPIs, attention, tracker, measurement and airtime (Section 3.3); justified choice of datasets, frameworks, statistics and deployment tools (Section 3.4).
