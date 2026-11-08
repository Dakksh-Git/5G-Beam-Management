# E3: model improvements against a matched control (protocol A), pre-registered 2026-11-08

Written and committed before any E1 or E2 result was seen; the E1 and E2 runs were still in progress.
The hypotheses come from `docs/research/model_audit.md`. This is v2 work.

## Question

Do three changes suggested by the audit improve the beam + GPS predictor at known sites? The control is
the E1 `tf_beam_gps`.
* an angle-aware beam input;
* a loss aligned with dB;
* stronger regularisation.

## Design

* Same as E1:
  * sites: S9, S31, S32+S33, S34;
  * horizons Δ ∈ {0.1, 0.5, 1.0, 2.0} s;
  * pass-grouped 5 folds (seed 0) × 3 seeds;
  * windows;
  * inner-split budget selection;
  * batched engine.
* **Control:** the E1 `tf_beam_gps` score files, which are the same folds and frames. The control is not
  retrained. A matched GPU re-run is required only if the E1 control's code path changes; the E3 code
  must leave it bit-identical, and a test checks this.
* **Arms (each a single change from the control):**
  * **A1, angle-aware beam tokens.** The beam embedding is the learned embedding plus a fixed sinusoidal
    encoding of the steering coordinate u (`beam_to_steering`) at 8 frequencies, plus a Δbeam channel
    (change from the previous step). This tests whether giving the model beam adjacency helps.
  * **A2, expected-dB loss.**
    * L = Σᵢ softmax(z)ᵢ · ℓᵢ + 0.1·CE, where ℓᵢ is the dB loss of beam i for that frame (0 for the best
      beam).
    * Unmeasured beams are floored as in `beammgmt.v2.eval.metrics`.
    * Budget selection uses the same hard CE as every arm, so only the training objective differs.
  * **A3, regularisation.** Dropout 0.3, weight decay 1e-2, and the budget grid extended down by one
    step:
    * S9 and S31: 5 / 10 / 20 / 40 / 80;
    * others: 3 / 5 / 10 / 20 / 40 / 80.
  * **A4, all three combined.**

## Metrics

* **Primary:** link-frame mean dB loss of the best beam in the top K, K ∈ {1, 2, 4} (as E1).
* **Also reported:** the overhead curve, the TR 38.843 KPIs, and the full-history / pass-start split.

## Pre-specified contrasts (pass-level paired; Holm per site within each arm's family)

* **Family Aₖ**, per arm k ∈ {1, 2, 3, 4} and per site, over 4 Δ × 3 K = 12 tests: dB(arm) − dB(control).
* **No arm-vs-arm contrasts are primary.** A4 − best single arm is reported as context.

## Reading rules

* **An arm "improves"** the predictor at (site, Δ, K): its Holm-adjusted CI excludes 0 in favour of the
  arm.
* **An arm is "adopted" into the v2 default model** if it improves in at least one cell at ≥ 3 of the 4
  sites and is never significantly worse anywhere. Otherwise the control stays the default.
* **Effect size:** an improvement under 0.005 dB is reported as "detectable but negligible".

## Sanity checks

* The control reproduces E1 exactly: the same score files are used, and the arm code path does not
  change the control.
* A2's training loss falls and its hard-CE selection loss is finite.

## Implementation clarifications (2026-11-08, before any E3 result; the design is unchanged)

* **"Holm-adjusted CI excludes 0"** is implemented as Holm rejection plus the sign of the effect, as in
  E1. Bonferroni(12) bootstrap CIs are also reported.
* **Adoption** counts negligible improvements, as written above. Adoption excluding negligible cells is
  also reported.
* **"Best single arm"** for the A4 context is the single arm with the lowest mean dB in that cell. It is
  unadjusted and non-primary.
* **A1's Δbeam channel** is Δu, the change in steering coordinate between consecutive steps, and 0 at the
  oldest step.
* **A2 floor rule:** for the per-beam loss table ℓ, unmeasured beams are floored by `sanitize_powers`.
  Frames with no measured beam get ℓ = 0.
* **The control path** is proven bit-identical by a golden test: logits, training loss and selection
  loss match output recorded before any code change.
