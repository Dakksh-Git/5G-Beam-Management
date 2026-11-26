@@ CERTIFICATE

This is to certify that the work titled **"Transformer-Based Predictive Beam Management for 5G-Advanced mmWave MIMO Networks"**, submitted by **Dakksh Gupta** (Enrolment No. **23119041**) in partial fulfilment of the requirements for the award of the degree of Bachelor of Technology in Electronics and Communication Engineering (Advanced Communication Technology) at Jaypee Institute of Information Technology, Noida, is a record of the student's own work carried out under my supervision. This work has not been submitted elsewhere for the award of any other degree or diploma.

SIGN Signature of Supervisor || Prof. Vijay Khare || Professor, Department of Electronics & Communication Engineering || Jaypee Institute of Information Technology, Noida || Date:

SIGN Signature of Associate Head || Associate Head, Department of Electronics & Communication Engineering || Jaypee Institute of Information Technology, Noida || Date:

@@ DECLARATION OF ORIGINALITY

I hereby declare that the work presented in this report, titled **"Transformer-Based Predictive Beam Management for 5G-Advanced mmWave MIMO Networks"**, is my own work, carried out under the supervision of Prof. Vijay Khare. To the best of my knowledge and belief, it contains no material previously published or written by another person, except where due acknowledgement has been made in the text, and it has not been submitted for the award of any other degree or diploma.

I declare that:

- all sources of data, code, figures and text from other authors are cited, and the DeepSense 6G dataset is used under its licence (CC BY-NC-ND 4.0) with the citation its authors request;
- all results reported are produced by the code and data described in this report; no result has been fabricated, altered or selectively reported, and negative and inconclusive results are reported as computed;
- experiment designs were committed before their results existed, and every change made afterwards is disclosed;
- I take full responsibility for the content and correctness of this report;
- the report has been checked for plagiarism as required by the institute.

SIGN Signature of Student || Dakksh Gupta || Enrolment No. 23119041 || Date:

@@ ACKNOWLEDGEMENT

I express my sincere gratitude to my supervisor, Prof. Vijay Khare, for guidance, encouragement and constructive review throughout this project. I thank the Associate Head of the Department of Electronics & Communication Engineering and the faculty of the department for their support and for the facilities provided.

I am grateful to the DeepSense 6G team at Arizona State University for making their real-world multimodal 60 GHz dataset publicly available, and to the developers of the open-source software on which this work depends, including Python, PyTorch, ONNX Runtime, FastAPI and the scientific Python ecosystem.

Finally, I thank my family and friends for their patience and support.

SIGN Dakksh Gupta || Enrolment No. 23119041

@@ ABSTRACT

**Problem.** At millimetre-wave frequencies, 5G base stations steer narrow beams towards moving users. Finding the best beam by sweeping a 64-beam codebook costs airtime, energy and latency, and the sweep must be repeated as a vehicle moves. 3GPP Release 18 studies AI/ML beam prediction to cut this overhead, but most published predictors are evaluated open loop, with the true past best beams as input, and against weak baselines.

**Methodology.** A 164 k-parameter transformer predicts which K of 64 beams to measure from the beams served so far and the vehicle's GPS track. It is trained on real 60 GHz drives from the DeepSense 6G dataset (13 scenarios, 41,482 frames, 626 drives, 8 base-station sites), on seven sites at a time, and adapted to the eighth with two labelled drives per scenario. Every strategy is replayed in a closed loop under exact and realistic NR measurement (1 dB error, L1-RSRP quantisation), against strong non-learned baselines. One confirmatory test and 13 experiments were pre-registered, with drive-level bootstrap statistics and Holm correction.

**Key results.** The adapted model beats hold-and-local-sweep at all 8 unseen sites while measuring 95% fewer beams. Under realistic measurement, a self-calibrating GPS tracker captures 64–105% of the model's gain at 7 of 8 sites. A parameter-free union of the tracker's beam and the model's top two is better than both, confirmed on unused drives (−0.12 dB against the model, not worse; −0.49 dB against the tracker). The K = 1 collapse of beam-history models is shown to be exposure bias. A conformal shortlist guarantees coverage at all 8 sites, at 1.1–3.9 times the beams of a fixed K. Reference-signal airtime per UE falls from 0.57% to 0.035%, and prediction pays in the uplink from 16 UEs per cell. The 328 KB INT8 model decides in about 1 ms on a CPU, in a tested service that reproduces the evaluated policy exactly.

**Societal relevance.** Cheaper beam management makes mmWave capacity more practical for vehicle connectivity and broadband access, and saves reference-signal energy and airtime. The closed-loop, pre-registered evaluation gives a realistic, reproducible measure of what learned beam prediction delivers.

**Keywords:** 5G-Advanced, mmWave, beam management, beam prediction, transformer, GPS, closed-loop evaluation, 3GPP TR 38.843.

@@ LIST OF ABBREVIATIONS

ABBR 3GPP | 3rd Generation Partnership Project
ABBR ACI | Adaptive Conformal Inference
ABBR AI/ML | Artificial Intelligence / Machine Learning
ABBR API | Application Programming Interface
ABBR BEV | Bird's-Eye View
ABBR BM | Beam Management
ABBR BM-Case1/2 | 3GPP beam-management sub-use-cases: spatial / temporal prediction
ABBR CC BY-NC-ND | Creative Commons Attribution-NonCommercial-NoDerivatives licence
ABBR CI | Confidence Interval; also Continuous Integration
ABBR [CLS] | Classification token of a transformer
ABBR CPU / GPU | Central / Graphics Processing Unit
ABBR CSI-RS | Channel State Information Reference Signal
ABBR CSV | Comma-Separated Values
ABBR CUDA | NVIDIA's parallel-computing platform for GPUs
ABBR DAgger | Dataset Aggregation (imitation-learning algorithm)
ABBR DBA | Distance-Based Accuracy
ABBR DFT | Discrete Fourier Transform
ABBR ECE | Electronics and Communication Engineering
ABBR EMF | Electromagnetic Field
ABBR FMCW | Frequency-Modulated Continuous Wave (radar)
ABBR FP32 / INT8 | 32-bit floating point / 8-bit integer number format
ABBR FR2 | Frequency Range 2 (24.25–71 GHz)
ABBR GELU | Gaussian Error Linear Unit
ABBR gNB | Next-generation NodeB (5G base station)
ABBR GPS | Global Positioning System
ABBR GRU | Gated Recurrent Unit
ABBR HTML / HTTP | HyperText Markup Language / HyperText Transfer Protocol
ABBR IEEE | Institute of Electrical and Electronics Engineers
ABBR INR | Indian Rupee
ABBR ITU | International Telecommunication Union
ABBR JIIT | Jaypee Institute of Information Technology
ABBR JSON | JavaScript Object Notation
ABBR KPI | Key Performance Indicator
ABBR L1-RSRP | Layer-1 Reference Signal Received Power
ABBR LCM | Life-Cycle Management
ABBR LiDAR | Light Detection and Ranging
ABBR LLM | Large Language Model
ABBR LN | Layer Normalisation (pre-LN: applied before each sub-layer)
ABBR LoS | Line of Sight
ABBR LSTM | Long Short-Term Memory
ABBR MIMO | Multiple-Input Multiple-Output
ABBR MLP | Multi-Layer Perceptron
ABBR mmWave | Millimetre Wave
ABBR NBA | National Board of Accreditation
ABBR NR | New Radio (5G air interface)
ABBR ONNX | Open Neural Network Exchange
ABBR PO / PSO | Programme Outcome / Programme Specific Outcome
ABBR RAM | Random-Access Memory
ABBR RF | Radio Frequency
ABBR RGB | Red-Green-Blue (colour image)
ABBR RS | Reference Signal
ABBR SNR | Signal-to-Noise Ratio
ABBR SRS | Sounding Reference Signal
ABBR SSB | Synchronisation Signal Block
ABBR TR / TS | 3GPP Technical Report / Technical Specification
ABBR UE | User Equipment
ABBR V2I | Vehicle-to-Infrastructure
ABBR WBS | Work Breakdown Structure
ABBR WSL | Windows Subsystem for Linux
