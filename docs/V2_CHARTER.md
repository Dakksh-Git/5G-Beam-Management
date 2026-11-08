# v2 charter: an industry-grade beam-prediction benchmark and predictor

Started 2026-11-08 on branch `v2`, after tag `v1.0`. v1 (docs/CONFIRMATORY_RESULTS.md, frozen, and
docs/EXPLORATORY_RESULTS.md sections 1-5) is never edited or relabelled. Everything here is v2 work.
Its motivation is in `docs/research/`.

## Question

On real 60 GHz vehicle-to-infrastructure data, how much beam-sweep overhead can a learned predictor save
at a bounded received-power loss?

* at a **known site**: new drives, site seen in training;
* at an **unseen site**: leave one site out;
* later, on a **different dataset** (FLASH / e-FLASH).

## Why v2 differs from v1 (from the 2026-11-08 research)

1. **Top-1 is a weak headline.** On S31-S34 the 2nd-best beam is within 0.5 dB of the best on ~99% of link
   frames (`docs/research/dataset_ceiling.md`). Our GPS model has 49-60% top-1 but 97-98% within
   0.5 dB (`docs/research/tolerance_rescore.json`). v2 headlines dB loss and overhead.
2. **No unseen-site test existed.** v1 tests new drives at known sites only.
3. **S32-S34 have 15-31 drives each.** Pooling sites on the same hardware is the cheapest fix.
4. **Small data, small models.** The models are ~160k parameters and overfit. Capacity is not the limit.
5. **h = 1 frame (~0.1 s) is too short.** At that horizon 3GPP expects little gain over sample-and-hold.
   v2 sets horizons in seconds.

## Data

* **DeepSense6G testbed 3:** S31, S32 + S33 (one base-station site, so one site), S34.
* **DeepSense6G testbed 1:** S9 (and S8, the same street), S1-S7, S35. These are downloaded in v2 and
  each needs a data card first.
* **Site** = one physical base-station location. Scenarios at the same site share a site id.
* Every scenario gets a data card with:
  * drives;
  * sampling rate;
  * link fraction;
  * near-tie rate;
  * GPS quality;
  * licence and citation.

  Raw files are hashed in a manifest.
* **Licence:** DeepSense terms are copied verbatim into the README before any release. Data is never
  redistributed.

## Task and protocols

* **Inputs:** an input window of past observations, at most 1 s, plus horizons
  Δ ∈ {0.1, 0.5, 1.0, 2.0} s.
  * The target is the frame of the same drive nearest to t + Δ, within half a sampling period.
  * Otherwise the sample is dropped. Drop counts are reported.
* **Protocol A (known site):** pass-grouped 5-fold cross-validation within each site, as in v1.
* **Protocol B (unseen site):** leave one site out. Train on all other sites, test on the held-out site.
  * Inputs must be site-agnostic: position relative to the base station, beam as angle, not raw ids.
* **Protocol C (cross-dataset):** optional, after A and B.
* **Seeds:** 3 per configuration. **Budget selection** stays on an inner pass split of the training data
  only.

## Metrics

* **Primary:**
  * mean link-frame dB loss of the chosen beam;
  * the **overhead curve**: dB loss vs K, where the predictor's top-K beams are swept and the best is
    kept. Reported at K ∈ {1, 2, 4, 8}, with overhead reduction 1 − K/64.
* **3GPP TR 38.843 KPIs:**
  * Top-1;
  * Top-K/1 (the true best beam is in the predicted top K);
  * 1 dB-margin accuracy;
  * average L1-RSRP difference;
  * overhead reduction.
* **Tolerance accuracy:** within 0.25 / 0.5 / 1 dB.
* **Secondary:** top-1, top-3, DBA, power ratio.

## Baselines (a learned model must beat these at equal K)

* full sweep: 64 beams, 0 dB;
* sample-and-hold: last beam, K = 1;
* hold + local sweep: last beam ± neighbours, K = 3, 5, 9;
* hierarchical search: wide then narrow;
* GPS k-NN lookup;
* gradient boosting on the same features.

## Statistics and decision rules

* **Unit of resampling:** the pass. Pass-bootstrap 95% CIs, and sign-flip p-values for paired contrasts.
* **Multiple comparisons:** Holm correction within each declared family.
* **MDE:** the minimum detectable effect is reported for every site.
* **Decision rule:** "model X beats baseline Y at K" needs the paired dB-loss CI to exclude 0 after Holm,
  at that site (protocol A) or on the leave-one-site-out aggregate (protocol B).
* **Matched controls:** no gain is stated before its matched control has run. Each experiment's design is
  committed before it runs.

## Engineering

* **Package:** `src/beammgmt`.
  * New v2 code lives in `beammgmt.v2` (data registry, evaluation harness, models).
  * v1 code paths keep their behaviour, so v1 results stay reproducible.
* **Configs and tracking:** YAML configs; MLflow tracking (local).
* **Tests:** golden-value tests on every metric; CI (GitHub Actions) running tests, lint and type checks.
* **Deployment:** ONNX + INT8 export with CPU latency and memory figures; a FastAPI inference service; a
  closed-loop replay simulator; drift monitoring with confidence-based fallback to a full sweep.
* **Machine limits:**
  * GPU: at most 3 jobs; never 2 image fine-tunes at once.
  * CPU: about 80% load, sized by commit headroom.

## Phases

0. Freeze v1 (tag `v1.0`), write this charter.
1. Data platform: downloads, registry, data cards, manifest.
2. Evaluation harness: metrics, baselines, statistics.
3. Modelling: pooled training, adjacency-aware beam input, dB-aware loss, confidence/fallback, site
   adaptation.
4. Deployment readiness: export, service, simulator, monitoring.
5. Engineering polish: CI, tracking, Docker, documentation, demo.
6. Optional cross-dataset validation.
