# Model card: `tf_beam_gps` beam predictor (v2)

## What it is

* **Model:** a small transformer encoder: 164,032 parameters, 754 KB FP32 ONNX, 328 KB dynamic-INT8 ONNX.
* **Inputs:** the last ≤ 8 frames within 1 s, made of:
  * the beam served at each frame (64-beam codebook);
  * GPS features of the vehicle: east/north and range in 50 m units, bearing Fourier features, per-frame
    displacement, and a validity flag.
* **Output:** 64 beam logits for a frame Δ seconds ahead.
* **Deployment:** the K highest-scoring beams are swept, and the strongest is served
  (`docs/v2/DEPLOYMENT.md`).
* **Source:** `beammgmt.v2.models.zoo.build_model("tf_beam_gps", ...)`.
* **Training:** AdamW, lr 1e-3, weight decay 1e-4, cosine schedule, batch 128, gradient clip 1. The epoch
  budget is chosen on an inner 15% pass split. 3 seeds.

## Intended use

* **Task:** proactive beam selection (TR 38.843 BM-Case 2, temporal prediction) for 60 GHz
  vehicle-to-infrastructure links.
  * It cuts the beam sweep from 64 beams to a short list.
  * It falls back to a full sweep when inputs are invalid or confidence is low.
* **Recommended recipe for a new site (E4):**
  1. train on the other sites;
  2. calibrate the GPS bearing on the first pass of each scenario;
  3. fine-tune on the first 2 labelled passes of each scenario (lr 1e-4, 200 steps).

  The GPS position is rotated by the boresight estimate from step 2.
* **Not intended for:** other frequency bands, codebooks or array geometries; pedestrians, drones or indoor
  links; or any site whose base-station orientation is unknown and cannot be calibrated.

## Evaluation data

* **Data:** DeepSense 6G scenarios S1-S9 and S31-S34 (`docs/v2/data_cards/`), grouped into 8 sites.
* **Excluded:** S35. No frame passes the 3 dB link rule, so the metric is undefined there.
* **Metric:** frames with a usable link, scored by dB loss of the best swept beam against the true best.
* **Statistics:** the pass is the unit of every interval.

## Results (pre-registered; full tables in `docs/v2/experiments/`)

**Known site (E1, Δ = 0.1-2 s):**
* It beats sample-and-hold at every site and horizon.
* It beats a tuned gradient-boosting baseline clearly only at S9. Elsewhere the difference is unresolved.
* At Δ = 0.1 s, a 4-beam shortlist (94% fewer beams measured) loses 0.006-0.014 dB.

**Unseen site, no adaptation (E2b, 7 training sites):**
* Better than hold in 85 of 96 site × horizon × K cells, and worse in none.
* Wherever a site-trained model exists for comparison, a gap remains. It is largest at S9: up to 6.1 dB at
  K=1, 2 s.

**Unseen site, fine-tuned on 2 passes (E4):**
* The pre-registered rule is met: 7 of 8 sites benefit, none is hurt.
* At K=1, 1 s it closes 0.1-2.5 dB of the loss.
* With 4 passes it is level with or better than the site-trained model at S32+S33 and S34 (context, not a
  test).

**Closed-loop deployment (E5):** the setup is INT8 on the CPU, served-beam history, and 555 held-out drives.
* The fine-tuned model sweeping its top 3 or 5 beams beats hold + local sweep at the same K at all 8 unseen sites:
  22 of 24 cells are better and none is worse.
* Examples at K=3: 0.05 dB against 5.44 dB at S8S9, and 0.02 against 0.21 dB at S34.
* The untuned adaptive policy sweeps 5.7-9.6% of the beams for 0.015-0.47 dB, at every site except az_s7.

## Known limitations and failure modes

* **Volatile sites.** At S9 the beam changes fastest, and even the fine-tuned model is 1-1.6 dB behind a
  site-trained model at 1-2 s (K=1).
* **Fine-tuning on a single pass can hurt.** At tempe_s5 it made 5 cells worse, by up to 0.45 dB. Use 2 passes.
* **Unreliable GPS calibration** at S3/S4 and S7, where the beam-vs-bearing fit is poor (R² 0.59/0.85/0.64).
  These were flagged in advance. GPS-based gains there are less trustworthy.
* **Small test sets** at tempe_s6 (8 test passes) and az_s7 (5 Hz, 36% link frames). Many effects there are
  unresolved, not absent.
* **Recipes are not tuned.** The fine-tuning recipe (lr 1e-4, 200 steps) and the deployment operating point
  (mass 0.9, k_max 16, min_conf 0.15) were fixed in advance and never tuned.
* **Do not deploy with K = 1.** The model is trained on true best-beam histories but deployed on served-beam
  histories. With a single beam, one miss corrupts the next input. In E5, the closed-loop K=1 loss is
  0.86-4.1 dB, against 0.08-0.49 dB open loop. At K ≥ 3 the closed-loop loss stays close to the open-loop
  value.
* **az_s7 is not served well** by any predictor (5 Hz, 36% link frames). The best non-full strategy loses
  1.7 dB with 54% outage.
* **Drift monitor: off by default; `--monitor loss` is the validated opt-in.**
  * In E6b (a simulated 30° array rotation), the loss-window monitor cut the extra loss at 6 of 8 sites,
    exactly the threshold.
  * The rescue is partial, and it raises the overhead by 13-19 pp while active.
  * The old PSI monitor false-alarms, at about 0.6 overhead on healthy drives at tempe_s31.
  * After a fault, recalibrate on one labelled pass. The monitor only bridges the gap.
* **Not modelled in the data:** no measurement noise, beam-switch cost or latency. Swept powers are taken as
  exact.
* **Data scope:** one testbed family (DeepSense 6G, Arizona), daytime and nighttime drives, vehicles only. No
  cross-dataset validation has been done (charter phase 6, optional).

## Ethics and data

* **Privacy:** the dataset contains vehicle GPS tracks and, in other modalities, camera images. This model
  uses only beam indices and GPS relative to the base station. No raw data is redistributed.
* **Licence:** the dataset's licence and citation requirements are in the README.
