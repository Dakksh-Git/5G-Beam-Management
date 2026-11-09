# E8b: confirmatory test of the union hybrid on unused passes (pre-registration)

Registered 2026-11-09, after E8 and before any E8b run. Context: `ROUND2_interpretation.md` (E8, exploratory union
result).

## 1. Why

In E8 the context-only union hybrid `hybu:K3` (the tracker's nearest beam plus the model's top 2) had the lowest
C1 point estimate at 7 of 8 sites. Those test drives have now been seen, so the result is exploratory. E8b tests it
once on data no closed-loop experiment has used.

## 2. Data (fresh)

* Passes 3 and 4 of every scenario: A_4 minus A_2.
* None of E5-E8 replayed them:
  * those experiments test outside A_4;
  * `ft_2` was fine-tuned on A_2;
  * E7's tracker gains were selected on A_2.
* They entered only E4's `ft_4` training and no closed-loop result.
* 26 drives (13 scenarios × 2), 8 sites.

## 3. Arms (unchanged from E8; nothing re-tuned)

* `hybu:K3` (E8 definition, the E7 tracker gains).
* `ft_2:K3`.
* `trk:K3`.

Models: the E5 INT8 files, 3 seeds averaged per frame.

## 4. Conditions and statistics

* Conditions: C1 (primary) and C0 (secondary), exactly as E7.
* With 2-6 passes per site, per-site tests have no power. The test is therefore **pooled over all 8 sites**:
  * frames of all sites concatenated, the pass as the unit (pass uids are unique across scenarios);
  * frame-weighted mean difference, pass bootstrap (5000), sign-flip p as (b+1)/(B+1);
  * Holm over the two contrasts of each condition, Bonferroni-adjusted CI;
  * bootstrap seed 20261118.
* δ = 0.1 dB.

Contrasts:
* `hybu:K3 − ft_2:K3`
* `hybu:K3 − trk:K3`

## 5. Reading rule (fixed now, C1)

The union hybrid is **confirmed as a single default policy** if, pooled under C1:
* it is not worse than `ft_2:K3` (adjusted CI upper bound < +δ), **and**
* it is better than `trk:K3` (Holm-significant, mean < 0).

Otherwise the E7 per-site recommendation stands and the union result stays exploratory. Per-site losses are
reported descriptively.

## 6. Sanity and outputs

* Sanity: under C0 on these drives, `ft_2:K3` and `trk:K3` behave as the same code did in E7. The same code path is
  used, so the check is that the code is unchanged since E8 (commit recorded in the results).
* Outputs: `outputs/v2/e8b/`, `E8b_results_DRAFT.md`, and a section in `ROUND2_interpretation.md`.
