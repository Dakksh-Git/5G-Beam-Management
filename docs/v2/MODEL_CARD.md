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
* It beats a gradient-boosting baseline clearly only at S9. Elsewhere the difference is unresolved. The GBM used
  fixed hyperparameters and fewer history features than the transformer; it was not tuned.
* At Δ = 0.1 s, a 4-beam shortlist loses 0.006-0.014 dB **open loop**: the input history is the true best beam,
  which needs a full sweep, so the 94% saving is an upper bound. The achievable figures are the closed-loop ones
  (E5).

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
* The baseline never re-sweeps. A hold ±2 with a full sweep every 10 frames (about 17-18% overhead) reaches
  0.017 dB at S34 and 0.51 dB at S8S9 (reviewers' replay, reproduced, not pre-registered). The model still wins
  at most sites at a third of the overhead, but by much less.
* The untuned adaptive policy sweeps 5.7-9.6% of the beams for 0.015-0.47 dB, at every site except az_s7.

**Against strong non-learned baselines (E7, closed loop, realistic measurement: 1 dB error + NR L1-RSRP
quantisation):**
* The pre-registered rule for "the learned predictor is justified over non-learned tracking" is **not met**.
* Against a self-calibrating GPS tracker at K=3, `ft_2` is practically better at 4 sites (S3/S4, S8S9, S32+S33,
  S34: 0.45-0.65 dB), unresolved at tempe_s31, S5 and S6, and worse at az_s7 (+0.61 dB).
* It matches or beats a hold that re-sweeps every 10 frames at 7 of 8 sites, at about 40% of its overhead.
* Measurement noise hurts the non-learned arms more: at S34 `ft_2` K=3 goes from 0.02 to 0.23 dB, the tracker
  from 0.17 to 0.88 dB.
* With noisy reports a full sweep loses 0.50-0.67 dB; `ft_2` at K=5 loses less than that at 5 of 8 sites.
* **Recommended use (E8b):** the union hybrid, which sweeps the self-calibrating tracker's nearest beam plus the
  model's top 2 (K=3).
  * On unused passes (26 drives, pooled, realistic measurement) it was not worse than `ft_2` (−0.12 dB, CI upper
    bound +0.05 dB) and better than the tracker (−0.49 dB).
  * The sample is small and pooled. At S8S9-like fast-beam sites `ft_2` alone was lower (0.32 vs 0.53 dB).
  * The pre-registered fusion hybrid (E8) failed and is not recommended.
* **How much is geometry:** the label-free tracker reaches 64-105% of `ft_2`'s gain over random beams at 7 of 8
  sites (E8, descriptive).
* **Placement and position quality (E9):**
  * The model can run network-side with position updates delayed by 100 ms.
  * Feed it filtered positions. Independent per-fix noise of 0.5 m per axis costs the union hybrid 0.45 dB (the
    model alone 1.0 dB), because velocity is taken from successive fixes. A constant 1 m bias costs about 0.1 dB.
* **Coverage guarantee (E11):** if a stated coverage is required, wrap the model in adaptive conformal inference
  with periodic audit sweeps (valid at 8/8 sites). It costs 1.1-3.9 times the beams of a fixed K with the same coverage.
* **Do not deploy at K=1 with beam-history input (E10).** In closed loop the model trusts served beams as if they
  were the true best (exposure bias). At K=1 a GPS-only model is better at 7 of 8 sites. DAgger and noise-injected
  training did not fix this without regressing at K=3.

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
* **Do not deploy the beam-history models with K = 1.** The model is trained on true best-beam histories but
  deployed on served-beam histories. With a single beam, one miss corrupts the next input. In E5, the closed-loop K=1 loss is
  0.86-4.1 dB, against 0.08-0.49 dB open loop. At K ≥ 3 the closed-loop loss stays close to the open-loop
  value.
  * A memoryless GPS geometric pointer (the first-pass calibration alone) does better at K=1 at 5 of 8 sites,
    e.g. S34 0.34 against 0.86 dB (reviewers' analysis, reproduced, not pre-registered).
* **az_s7 is not served well** by the learned models (5 Hz, 36% link frames): `ft_2` K=5 loses 1.7 dB with 54%
  outage. The GPS geometric pointer does better there at every K (K=5: 1.16 dB).
* **Drift monitor: off by default; `--monitor loss` is an experimental opt-in.**
  * In E6b (a simulated 30° calibration error on the GPS input), the loss-window monitor met the pre-registered
    rule at 6 of 8 sites, exactly the threshold. At one of them (tempe_s3_s4) the fault had lowered the loss
    (0.47 → 0.34 dB), so it rescued 5. There was no overhead-matched control, and a GPS-free tracker that
    re-sweeps is immune to this fault.
  * The rescue is partial, and it raises the overhead by 13-19 pp while active.
  * The old PSI monitor false-alarms, at about 0.6 overhead on healthy drives at tempe_s31.
  * After a fault, recalibrate on one labelled pass. The monitor only bridges the gap.
* **Not modelled in the data:** no measurement noise, beam-switch cost or latency. Swept powers are taken as
  exact. The overhead counts beams only, not GPS uplink, beam reports or the SSB burst that a cell sends anyway.
* **Physical scale.** At S31-S34 the link SNR is low (median 4.7-5.7 dB, noise included) and 16-31 beams lie
  within 3 dB of the best. Many verdicts are hundredths of a dB, below the 1 dB step of NR L1-RSRP reports.
* **Statistical scope.** Each scenario is one recording session, so intervals describe drives within that
  session. Some held-out sites have training sites 38-66 m away (S34 vs S32+S33, tempe_s31 vs S5).
  **E12 (2026-11-10)** held out every site within 200 m together. The union hybrid stayed better than the model alone
  and than the tracker (pooled, C1), and per-site differences stayed within ±0.16 dB, mostly unresolved. The LOSO
  base alone moves by up to ±1 dB with the training mix, so always fine-tune and run the hybrid.
* **Alternative for budgets of about 11 beams per frame (E13).** A Set-B model (`runner_e13.py`, `deploy/setb.py`)
  sweeps every 8th beam plus 3 predicted ones and never reads its own served beams. It has no exposure bias,
  matches the hybrid at 11 beams at 4 of 8 sites and is the most robust option at S7. It is not packaged for the
  service.
* **Service position frame.** The E5 models take positions rotated to the scenario's calibrated boresight.
  Start the service with `--scenario <id>` so it applies the stored calibration to east/north input.
* **Life-cycle sidecar and scope check (2026-11-10).**
  * Each deployed file carries a sidecar (`<model>.json`, `scripts/v2_lcm_sidecars.py`) with its hash, site,
    scenarios, calibration, provenance, parity and evaluated losses.
  * The service refuses a model whose file, codebook, window or inputs do not match, or whose site does not contain
    the requested scenario. It then steps down to the scenario's tracker or to hold + refresh
    (`docs/v2/DEPLOYMENT.md` section 5).
  * The per-UE API runs the union hybrid with the same code as the replay. Its served beams equal E8's on every
    checked scenario.
* **Data scope:** one testbed family (DeepSense 6G, Arizona), daytime and nighttime drives, vehicles only. No
  cross-dataset validation has been done (charter phase 6, optional).

## Ethics and data

* **Privacy:** the dataset contains vehicle GPS tracks and, in other modalities, camera images. This model
  uses only beam indices and GPS relative to the base station. No raw data is redistributed.
* **Licence:** the dataset's licence and citation requirements are in the README.
