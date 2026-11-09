# E13: BM-Case2 with a fixed Set B (pre-registration)

Registered 2026-11-10, after E7-E11 and while E12 ran, before any E13 code ran. Roadmap: `docs/v2/ROADMAP_V2_1.md`,
optional item 2.

## 1. Question

3GPP TR 38.843 BM-Case2 predicts the best beam of Set A (here the 64-beam codebook) at a future time from
**measurements of a fixed Set B** at past occasions. All earlier v2 models instead take their own served beams as
input. E10 showed this feedback costs up to several dB at small K (exposure bias), and no training fix removed it.
A Set-B model's inputs are always measured, so its history cannot depend on its own past choices.

Two questions:
1. Does a learned Set-B predictor add value over the **same Set B used without a model**?
2. At an **equal number of beams per frame**, does it match the deployed beam-history hybrid (`hybu`)?

## 2. What was already seen (disclosure)

* All E1-E12 design documents and the E1-E11 results.
* E12 was running when this was written; none of its results had been read.
* No Set-B model has been trained. v1 had a different Case-2 analysis (`scripts/crossval_case2.py`, open loop, with a
  different input definition). Its numbers are not reused.

## 3. Set B and inputs (fixed now)

**Set B.**
* `B8` = {4, 12, 20, ..., 60}: 8 beams, uniformly spaced.
* `B16` = {2, 6, 10, ..., 62}: 16 beams, uniformly spaced.

**Set-B feature of a frame.** f_b = clip(1 + (x_b − max_{b'∈B} x_{b'}) / 30, 0, 1), where x is the measured power in
dB of each beam of B.
* Powers pass through the metrics floor rule (`sanitize_powers`).
* The strongest beam of B reads 1, and beams 30 dB or more below it read 0.
* A frame with no measurement, and the training pad, read all zeros.

**Model** (`sb8`, `sb16`).
* The v1/E1 `MultimodalBeamTransformer` in its `tf_gps` configuration (one token per frame), with the token vector =
  [calibrated GPS features (the `tf_beam_gps` GPS input) ; Set-B features].
* **No beam-history input.** Same width, depth, window (8 frames within 1 s) and Δ = 0.1 s target as `tf_beam_gps`.
* Training uses the exact recorded powers.
* At run time the features come from the strategy's **own observed** Set-B measurements: under C1 these are noisy and
  NR-quantised, exactly what a UE would report.

**Training protocol.** Identical to the deployed beam-history recipe:
* E2b LOSO base on the other 7 sites;
* budget selected on the inner 15% pass split from {5, 10, 20, 40, 80} (E2 rule);
* refit with 3 seeds;
* the `ft_2` fine-tune (lr 1e-4, 200 steps, batch 128) on the site's A_2 windows;
* INT8 ONNX, seeds averaged per frame.

## 4. Strategies (closed loop, E7 test drives, lag 1, C0 and C1)

Let M = |B| + K be the beams measured per frame.

| Strategy | Sweep at frame j |
|---|---|
| `sbN:K{1,3}` | B ∪ the top K of the Set-B model's ranking among beams **not in B** (M = N + K). |
| `sbN:hold{1,3}` (no model) | B ∪ the K beams nearest the last served beam that are not in B (`hold_ranking` order). |
| `sbN:only` (no model, context) | B alone (M = N). |
| `hybu:K{M}`, `ft_2:K{M}` | The E8 union hybrid and the `ft_2` model at the same M: 9, 11, 17 and 19. |
| Context | `hybu:K3`, `hier_8x8` (E7), `hold_local_n1+refresh10`. |

* The first frame of a drive and invalid inputs fall back to a full sweep, as for every other arm.
* The served beam is the best **observed** swept beam, and the loss is scored on true powers (E7).

## 5. Statistics

* Pass bootstrap (5000); sign-flip p as (b+1)/(B+1); Holm within each family per site and condition.
* Bonferroni-adjusted CI; δ = 0.1 dB; E7 verdicts and "not worse".
* Seed 20261125.

**Families (per site and condition).**
* **A (model value over the same Set B):** `sb8:K1 − sb8:hold1`, `sb8:K3 − sb8:hold3`, `sb16:K1 − sb16:hold1`,
  `sb16:K3 − sb16:hold3`.
* **H (equal beams against the beam-history hybrid):** `sb8:K1 − hybu:K9`, `sb8:K3 − hybu:K11`,
  `sb16:K1 − hybu:K17`, `sb16:K3 − hybu:K19`.

## 6. Reading rules (fixed now; C1 is primary)

* **RR1, AI value over Set B.** A learned Set-B predictor **adds value** if `sb8:K3 − sb8:hold3` is better
  (Holm-significant, mean < 0) at ≥ 5 of 8 sites.
* **RR2, parity at equal beams.** BM-Case2 **matches the beam-history hybrid at equal overhead** if
  `sb8:K3 − hybu:K11` is not worse at ≥ 6 of 8 sites.
* **RR3, descriptive.**
  * The C0 open-loop vs closed-loop gap of `sb8:K1` and `sb16:K1` against `ft_2:K1` (E5/E10).
  * The loss vs beams-per-frame frontier of every strategy per site.
  * No rule: whether Case 2 is "worth it" depends on the price of its |B| fixed measurements, which E9's cost model
    reports.

## 7. Checks

* **Parity.** On a sample of C0 replay frames, the run-time input builder gives the same features, and INT8/FP32
  logits within tolerance, as the training table for the same windows.
* **No exposure bias by construction.** Under C0, a frame's Set-B features in the closed loop equal the training
  features, whatever the strategy served before.
* **Regression.** `hybu:K3`, `ft_2:K3` and `hold_local_n1+refresh10` reproduce E7/E8 per drive.
* **Unit tests:**
  * the sweep is B ∪ K new beams with |sweep| = |B| + K;
  * the features match the definition;
  * observed Set-B values are recorded from the strategy's own sweep.

## 8. Smoke run and outputs

* **Smoke:** S34 and `tempe_s5`; 1 seed, budget 2, 20 fine-tune steps, A_2 drives; disclosed, not analysed.
* **Outputs:**
  * `outputs/v2/e13/`;
  * `E13_results_DRAFT.md`;
  * an E13 section in `ROUND2_interpretation.md`.
* **GPU:** one job. With E12's GPU stage this makes at most 2 batched-engine jobs at once.
