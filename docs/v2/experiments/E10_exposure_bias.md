# E10: exposure bias in closed-loop beam prediction (pre-registration)

Registered 2026-11-09, during the E9 run and before any E10 code ran. Roadmap: `docs/v2/ROADMAP_V2_1.md` (E10, F8).

## 1. Question

`ft_2` is trained on **genie histories**: the true best beam of every past frame. Deployed closed loop, it sees the
**served** beams, the best of what it chose to sweep. At K=1 its loss collapses (E5, C0):

| Site | Open loop (dB) | Closed loop (dB) |
|---|---|---|
| tempe_s31 | 0.18 | 2.85 |
| S8S9 | 0.26 | 4.20 |
| S34 | 0.08 | 0.86 |

Two questions:
* Is this collapse caused by the history input (exposure bias)?
* Do training on perturbed histories, or on the model's own closed-loop histories (DAgger), fix it within the same
  label budget?

Part of any closed-loop gap is unavoidable: a served history carries less information than a genie history. E10
does not claim the gap can be closed; it measures how much of it training can recover.

## 2. What was already seen (disclosure)

* All E5-E9 results, including the E5 open-vs-closed table above (test drives, C0).
* No model has been trained on non-genie histories, and no memoryless GPS-only model has been replayed closed loop.

## 3. Arms

All arms use the same LOSO base protocol and the same adaptation passes (A_2), so labels come only from A_2. Each has
3 seeds, exported to INT8 ONNX as in E5, and the closed-loop replays average the seeds per frame.

| Arm | Definition |
|---|---|
| `ft_2` (control) | E5 models, unchanged. |
| `gps_2` (mechanism) | `tf_gps` (GPS only, **no beam history**), LOSO base with the same per-site step budgets as `tf_beam_gps` (E2b budgets, fixed a priori), then the `ft_2` fine-tune recipe on A_2. Memoryless in its beam input, so it cannot suffer exposure bias. |
| `noise_2` | The `ft_2` recipe, on the A_2 windows plus 3 perturbed copies (detailed below). |
| `dagger_2` | The `ft_2` recipe on an aggregated set built over 3 rounds (detailed below). |

**`noise_2` perturbation.**
* In each copy, every history beam becomes true + o, clipped to [0, 63].
* o is drawn i.i.d. per step from the empirical distribution of (served − true best). That distribution comes from
  the round-1 rollout below: `ft_2`, K=1, C0, on the A_2 passes, pooled per site.
* Seed 20261122.

**`dagger_2` rounds.** For r = 1, 2, 3:
1. Roll out model r−1 (r = 1: `ft_2`; the same seed; FP32 PyTorch) closed loop on the A_2 passes. The rollout uses
   the E5 harness at C0, lag 1, K=1, and records the served beam of every frame.
2. Copy each A_2 window with its history beams replaced by the served beams.
3. Fine-tune a fresh copy of the LOSO base on the A_2 windows plus all rollout copies so far, with the `ft_2` step
   budget (200 steps; the epochs are recomputed for the larger set).

The final model is round 3. `noise_2` has the same data size as `dagger_2` (A_2 + 3 copies).

**Compute is matched.** Every fine-tune uses the same 200 steps, learning rate and batch size as `ft_2`. Only
`dagger_2` additionally pays for the rollouts.

## 4. Evaluation

* **Drives and harness.** The E7 test drives in the E7 closed-loop harness (lag 1), C0 and C1 (E7 conditions).
* **Strategies.** For each arm, fixed K=1 and K=3. Context arms (secondary, no reading rule):
  * hold ±1 + refresh 10;
  * `hybu:K3` built on `dagger_2` instead of `ft_2`.
* **Regression.** The `ft_2:K3` per-drive losses must equal E7 exactly under C0 and C1. `ft_2:K1` under C0 must
  equal E5 exactly.
* **Open loop.** K=1 and K=3 loss on the E4 test windows (genie histories), scored on the frames the closed loop
  scores, as E5's `open_vs_closed`.
* **Metrics:**
  * mean dB loss on link frames (primary);
  * the open-closed gap;
  * recovery time: scored frames from a frame with loss > 1 dB until the next frame with loss ≤ 1 dB, per drive,
    censored at the drive end; median and mean;
  * outage.

## 5. Statistics

* Pass bootstrap (5000), sign-flip p as (b+1)/(B+1), Holm within family per site and condition, Bonferroni-adjusted
  CI. Bootstrap seed 20261121. δ = 0.1 dB.
* Verdicts as in E7.

**Families** (per site and condition):
* **M (K=1):** `gps_2:K1 − ft_2:K1`, `noise_2:K1 − ft_2:K1`, `dagger_2:K1 − ft_2:K1`.
* **D (K=3):** `noise_2:K3 − ft_2:K3`, `dagger_2:K3 − ft_2:K3`.

## 6. Reading rules (fixed now)

* **RR1, mechanism (C0, K=1).** Exposure bias is **supported** if at ≥ 6 of 8 sites both of these hold:
  * open loop, `ft_2` has a lower K=1 loss than `gps_2` (the history helps when it is genie);
  * closed loop, `ft_2:K1` is not better than `gps_2:K1` (the family-M verdict for `gps_2 − ft_2` is not
    "worse …").

  Otherwise "not supported": the collapse is then not attributed to the history input.
* **RR2, mitigation (C1, the realistic condition).** A fix (`noise_2` or `dagger_2`) **mitigates** if both of these
  hold:
  * it is practically better than `ft_2` at K=1 at ≥ 5 of 8 sites;
  * it is not worse than `ft_2` at K=3 at ≥ 7 of 8 sites (no regression at the deployed set size).
* **RR3, deployment (descriptive).** If a fix mitigates, the K=3 contrasts and `hybu:K3` on `dagger_2` versus E8's
  `hybu:K3` are reported. They are not tested, and the recommended policy changes only through a later confirmatory
  test.

## 7. Smoke run and outputs

* **Smoke.** 2 sites (S34, tempe_s5), 1 seed, 20 fine-tune steps, A_2 drives only; disclosed, not analysed.
* **Outputs.**
  * `outputs/v2/e10/` (models, rollouts, replays, `e10_results.json`);
  * `E10_results_DRAFT.md`;
  * an E10 section in `ROUND2_interpretation.md`.
* **GPU.** One job at a time (the base refit, then the fine-tunes). The replays are CPU.
