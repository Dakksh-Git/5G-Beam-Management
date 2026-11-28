# CHAPTER 6: CONCLUSION AND FUTURE SCOPE

## 6.1 Summary of Achievements

The project set out to cut the mmWave beam sweep with learned prediction and to prove the gain under deployment-like conditions. It did so, and the proof changed what is recommended.

1) **A learned predictor that works.** On real 60 GHz drives, a 164 k-parameter transformer over served beams and GPS beats persistence by about 31 points of top-1 at 0.1 s and holds about 44% top-1 at 0.55 s, where persistence collapses. On identical inputs it ties the LSTM on beam history and leads on sensing inputs at the longer horizon.
2) **Transfer to unseen sites.** Trained on seven sites and adapted with two drives per scenario, it beats hold-and-local-sweep at all 8 unseen sites in a closed loop, measuring 95% fewer beams than a full sweep at K = 3.
3) **An honest answer about learning versus geometry.** Under realistic NR measurement, a self-calibrating GPS tracker captures 64–105% of the model's gain at 7 of 8 sites, and the learned model alone is not better than this tracker in general. A parameter-free **union hybrid** (one tracker beam plus the model's top two) is better than both, confirmed on unused drives (−0.12 dB against the model, not worse; −0.49 dB against the tracker), and robust when neighbouring sites are held out and across recording sessions.
4) **New measurements of closed-loop behaviour.** The K = 1 collapse of beam-history models is exposure bias, which two standard remedies did not fix. A conformal shortlist gives a coverage guarantee at all 8 sites, at 1.1–3.9 times the beams. In 3GPP units, prediction pays in the uplink from 16 UEs per cell at a 100 ms period.
5) **A deployable result.** The 328 KB INT8 model takes about 1 ms per decision on a CPU, in a tested service that reproduces the evaluated policy exactly, with life-cycle management, safe fallback, a Docker image and an interactive demonstration.

So the problem was solved in the form stated in Section 1.3: the sweep at an unseen site is cut by more than 90% with a loss close to, and at some sites below, that of a noisy exhaustive sweep. The answer to "is a learned transformer the right beam predictor?" is more specific than the starting hypothesis: *a learned model is most valuable as a partner to geometry*.

## 6.2 Impact on Society, Environmental Sustainability, Ethical Issues and Compliance

**Society.** Cheaper beam management makes mmWave capacity more practical for vehicle connectivity, dense urban access and fixed wireless broadband. The results also give operators and standards work a measured counterpoint to simulation: prediction pays at scale in the uplink, and position quality matters.

**Environment.** In deployment, the predictor reduces reference-signal airtime per UE about sixteen-fold (0.57% → 0.035% at a 100 ms period). Fewer measured beams mean less transmit energy for reference signals and less UE processing and reporting. The computation it adds is small: a 328 KB model and about 1 ms of CPU per decision, with no GPU at the base station. Building the prototype used at most about 39 kWh of electricity in the heaviest experimentation week (Section 5.3.4). Annexure III gives the full sustainability statement.

**Ethics.**

- **Position data in use.** A deployed predictor uses each vehicle's position relative to the base station, which is personal data. A network deployment must use it only for beam management, and lawfully under data-protection law (in India, the Digital Personal Data Protection Act, 2023). The model needs only the last second of positions and no images or identity data.
- **Accountable decisions.** A learned model that acts inside the radio network must be traceable and must fail safely. Every model carries an LCM sidecar that records its scope, provenance and evaluated losses; a model outside its scope is refused; and the policy falls back to non-AI operation.
- **Data and integrity in this project.** The DeepSense data were used under their licence (CC BY-NC-ND 4.0) with the requested citation [@deepsense] and were not redistributed. Designs were pre-registered, and negative outcomes are reported, among them the camera result, the failed fused hybrid and the failed DAgger mitigation.

**Compliance.** A deployment would have to comply with the following.

- **3GPP.** The design follows the Release 18 AI/ML beam-management framework (KPIs, BM-Case1/2, monitoring, life-cycle management) and NR L1-RSRP reporting.
- **Spectrum and RF exposure.** The predictor only chooses which existing beams to measure; it changes neither transmit power nor the codebook. The base station's spectrum licence and its compliance with RF-exposure limits (in India, set by the Department of Telecommunications) are therefore unchanged.
- **Data protection.** Position data are handled as described under Ethics.
- **Network security.** The prototype service binds to localhost, validates every input and refuses models outside their scope, but it has no authentication. A network deployment must add authentication and encrypted transport.

The project itself transmitted no radio signal, so no spectrum or EMF regulation applied to the build.

## 6.3 Limitations

The system cannot do the following, or has not been shown to:

- **One testbed.** All data come from DeepSense 6G in Arizona, with vehicles only. Cross-dataset validation needed a paid subscription and was not done.
- **Replay, not radio.** Results replay recorded powers with a measurement model. Beam-switch latency, interference, multi-user scheduling and beam-failure recovery are not simulated, and there is no over-the-air test.
- **Small margins at weak sites.** At S31–S34 the median link SNR is 4.7–5.7 dB and 16–31 beams lie within 3 dB of the best, so many "better" verdicts are hundredths of a dB, below the 1 dB resolution of NR reports.
- **Statistical scope and weak sites.** Each scenario is one recording session, and several site-level rules were unresolved rather than met. Geometry calibration is weak at S3/S4 and S7; at S7 every 3-beam strategy loses 1.58–3.39 dB under C1, against 0.67 dB for a noisy full sweep.
- **No learned gain over geometry in general.** The model alone is practically better than the tracker at only 4 of 8 sites; only the hybrid improves on both, and by about 0.1 dB against the model.
- **Untuned components and open problems.** The fine-tuning recipe and the adaptive-policy operating point were fixed in advance and never tuned; the drift monitor is partial and opt-in; exposure bias is unsolved for beam-history models at K = 1.

## 6.4 Future Work

The following directions would most improve the work for a future batch of students, ordered by the evidence that supports them.

1) **A Kalman-filter baseline and gated fusion.** Add a classical Kalman filter on position as a second geometric baseline, and test a gated fusion of model and tracker against the union hybrid with a pre-registered stop rule.
2) **A multi-UE system simulator.** No released simulator was found that models SSB, CSI-RS P1/P2/P3, SRS-based uplink sweeps, beam-failure recovery and beam-switch latency with an external policy. Building one would turn the E9 airtime analysis into throughput and outage results with many UEs.
3) **Cross-dataset and over-the-air validation.** Obtain another dataset with per-beam power and GPS, and if possible test on a 60 GHz testbed.
4) **Exposure bias.** Train on closed-loop histories with a memoryless fallback, or build Set-B inputs into the hybrid (E13 shows that fixed Set-B inputs remove the bias).
5) **Camera as a bearing sensor and digital twins.** Use the camera only to estimate the vehicle's bearing, instead of fusing raw features, and use digital twins for few-sample adaptation studies [@alkhateeb_dt; @arnold_dt].
6) **Release 19 alignment.** Map the work onto the normative Release 19 signalling for BM-Case1/2 and the UE- versus network-side model options.

POBOX PO6 The engineer and society: societal value and limits of the result stated honestly (Sections 6.1–6.3). ;; PO7 Environment and sustainability: airtime and energy reduction in deployment, a small CPU-only model, the build's energy use (Section 6.2). ;; PO8 Ethics: position data and accountable decisions in deployment, licence compliance, pre-registration, reporting of negative results (Section 6.2). ;; PO11 Life-long learning: future work identifies the next skills and methods (Kalman filtering, system simulation, Release 19) (Section 6.4).
