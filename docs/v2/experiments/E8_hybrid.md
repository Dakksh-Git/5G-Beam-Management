# E8: physics-anchored hybrid (pre-registration)

Registered 2026-11-09, after E7 and before any E8 code ran. Roadmap: `docs/v2/ROADMAP_V2_1.md`.

## 1. Question

E7 found that the learned predictor `ft_2` and the self-calibrating GPS tracker fail at different sites. `ft_2` is
practically better where beams move fast or the calibration is poor (S3/S4, S8S9, S32+S33, S34). The tracker is
better at C0 where the geometry is clean (tempe_s31, S5, S6) and at az_s7.

Does a closed-loop policy that combines the two, with no site-specific choice, do at least as well as **both**
components at every site?

## 2. What was already seen (disclosure)

* All E7 results (per-site losses of `ft_2` and the tracker under C0 and C1). The hybrid is motivated by them.
* An exploratory open-loop proxy from the review: adding a kinematic-geometry prior to the unadapted `loso` logits at
  1 s, with fusion weights chosen on half of the test passes. It cannot be cited.
* E8 therefore fixes its fusion parameters **a priori** (no selection on any data), uses exactly the E7 drives,
  conditions, tracker gains and statistics, and states its reading rules now.

## 3. Arms (closed loop, E5/E7 harness, lag 1, the E7 test drives)

| Arm | Definition |
|---|---|
| `ft_2:K{3,5}`, `trk:K{3,5}`, `loso:K3` | As E7, recomputed in this run; they must reproduce E7 exactly. |
| `hyb:K{3,5}` (**primary**) | Fusion. Rank beams by log p_model(b) − (b − c)² / (2σ²), with p_model the `ft_2` softmax and c the tracker centre (pointer + offset, the tracker's own state). Sweep the top K. λ = 1 and σ = 2 beams, fixed a priori: about the beam step of one tracker update and the half-width of a K=5 sweep. |
| `hybu:K{3,5}` (secondary) | Union. The tracker's nearest ⌈K/3⌉ beams (1 for K=3, 2 for K=5), then the model's ranking fills the remaining slots without duplicates. Parameter-free. |
| `hybl:K3` (label-free) | Fusion with the `loso` model, no fine-tuning labels (the first-pass calibration only). |

**Shared mechanics.**
* The tracker inside a hybrid keeps its own state (E7 §4.2 gains per scenario) and is updated from the hybrid's
  observed sweep.
* Its sub-beam peak estimate uses the parabola only when both neighbours of the served beam were swept. The
  "outward neighbour" edge rule assumes a contiguous sweep, so it applies only when the swept set is contiguous;
  otherwise the estimate is the served beam.
* Fallbacks:
  * a model input that fails validation gives a full sweep, as in `ft_2`;
  * when the tracker has no usable position, the hybrid uses the model alone.
* Models: the E5 INT8 files, 3 seeds averaged per frame as in E5/E7.

## 4. Conditions, metrics, statistics

* Conditions C0 and C1, exactly as E7 (same seeds, same error matrices).
* Primary metric: mean dB loss on link frames. Also reported: overhead, outage.
* Pass bootstrap, sign-flip p as (b+1)/(B+1), Holm within family per site, Bonferroni-adjusted CI.
* δ = 0.1 dB. Verdicts as E7 §7. Bootstrap seed 20261117.

**Families**, per site and condition:
* **Hm:** `hyb:K3 − ft_2:K3`, `hyb:K5 − ft_2:K5`.
* **Ht:** `hyb:K3 − trk:K3`, `hyb:K5 − trk:K5`.
* **Hl (C1 only):** `hybl:K3 − loso:K3`.

## 5. Reading rules (fixed now; headline condition C1, K=3)

* **RR1 (dominance).** The hybrid *dominates* if both of these hold:
  * at all 8 sites it is not worse than `ft_2` **and** not worse than the tracker (E7's "not worse" definition);
  * at ≥ 6 sites it is practically better than at least one of them.

  If RR1 holds, the docs recommend `hyb:K3` as the single deployment policy in place of the per-site choice.
* **RR2 (no-regret).** If RR1 fails but `hyb:K3` is not worse than `ft_2` at ≥ 7 sites, it may be described as
  "a safe default that never loses to the learned model by more than δ at 7 or more sites". Otherwise the per-site
  recommendation from E7 stands.
* **RR3 (label-free).** If `hybl:K3` is practically better than `loso:K3` at ≥ 4 sites under C1, the docs may say
  the geometric anchor substitutes for part of the fine-tuning labels.
* `hybu` is context only.

## 6. Sanity checks (before analysis)

1. `ft_2:K3/K5`, `trk:K3/K5` and `loso:K3` reproduce the E7 per-drive results exactly under C0 and C1.
2. Unit tests:
   * with σ → ∞, `hyb` ranks exactly as `ft_2`;
   * with the model scores constant, `hyb` sweeps the tracker's nearest beams;
   * `hybu` never sweeps a duplicate and always includes the tracker's nearest beam.

## 7. Descriptive analysis (no tests): how much is geometry

Per site and condition, the share of `ft_2`'s gain over random-3 that the tracker already achieves:
(loss_random3 − loss_trk:K3) / (loss_random3 − loss_ft_2:K3), with pass-bootstrap intervals.

## 8. Smoke run and outputs

* Smoke: the A_2 adaptation passes, 2 per scenario, both conditions; disclosed, not analysed.
* Outputs: `outputs/v2/e8/`, `E8_results_DRAFT.md`, and an E8 section in `ROUND2_interpretation.md`.
