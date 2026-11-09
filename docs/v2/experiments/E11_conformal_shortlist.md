# E11: coverage-guaranteed beam shortlist (pre-registration)

Registered 2026-11-09, after E9 and E10 and before any E11 code ran. Roadmap: `docs/v2/ROADMAP_V2_1.md` (E11).

## 1. Question

Fixed-K sweeps give no guarantee: their coverage swings from site to site and drifts within a drive. Can a beam
shortlist built by **conformal prediction** reach a stated coverage on unseen drives at a lower beam cost than
fixed K? The coverage target is: the swept set contains a beam within 1 dB of the true best. The method is split
calibration plus adaptive conformal inference (ACI) updated only from audit sweeps, and the cost includes the
audits.

## 2. What was already seen (disclosure)

* All E5-E10 results, including fixed-K losses of `ft_2` under C1 at K = 1, 3 and 5.
* Coverage, as defined here, has not been computed for any arm.
* E8b used passes 3-4 of every scenario as its test set. Here they are used only for calibration, not for a test.

**Deviation from the roadmap.** The roadmap said to calibrate on the adaptation passes (A_2). `ft_2` was fine-tuned
on A_2, so scores computed there are optimistic and would under-cover. E11 calibrates on passes 3-4 (A_4 minus A_2)
instead. `ft_2` has never been trained on them.

## 3. Method

**Score.** p̄ = the mean of the softmaxes of the three `ft_2` seeds (INT8, E5 files) on the closed-loop history.

**Nonconformity of a frame.** s = 1 − max over G of p̄_b, where G is the set of beams within 1 dB of the best beam.

**Shortlist at threshold q.**
* S(q) = {b : p̄_b ≥ 1 − q}, ordered by p̄. If S(q) is empty, it is the top-1 beam.
* The swept set covers G exactly when s ≤ q.

**Split calibration.**
* Calibration frames: replay passes 3-4 closed loop under C1 with `ft_2:K3` (seed-mean scorer) and compute s on
  every link frame. G here uses the true powers: the recorded data has every beam.
* q(α) is the ⌈(n+1)(1−α)⌉-th smallest calibration score, computed per site.
* α ≤ 0 means a full sweep; ⌈(n+1)(1−α)⌉ < 1 means the top-1 beam.

**ACI online, on the test drives.**
* Start at α_0 = α\*. Every R-th frame (j mod R = 0) is an **audit**: a full sweep, counted as overhead.
* At an audit the system computes the score from its **observed** (noisy, quantised) sweep, with G_obs = the beams
  within 1 dB of the observed best. It then updates α ← α + γ(α\* − err), where err = 1 if s_obs > q(α).
* γ = 0.05, fixed a priori; audits are sparse, so the step is larger than the γ = 0.005 of Gibbs & Candès.
* The state is kept across the drives of a site in time order (one deployed cell) and reset per site.
* α is clipped to [−0.5, 1.5]; the q(α) rules above apply outside [0, 1].

## 4. Arms (C1 only: realistic measurement; E7 test drives, lag 1)

| Arm | Definition |
|---|---|
| `cp_split:a{10,5}` | Split conformal at α\* = 0.10 / 0.05, no audits, no updates. |
| `aci:a{10,5}:R{10,20,50}` | ACI as above. |
| `ft_2:K{1..8}` | Fixed K, seed-mean scorer (comparators). |
| `ft_2:adaptive_A` | Policy A, untuned, seed-mean scorer. |
| `hold_local_n{1,2}+refresh10`, `hybu:K{3,5}` | Context (`hybu` with the seed-mean scorer). |

**Coverage.** Measured on every scored link frame, with the true powers: does the swept set contain a beam within
1 dB of the true best? The replay records this per frame (`eval_covered`). Loss and overhead are as E7; audits and
fallbacks count as overhead.

## 5. Reading rules (fixed now; C1; per site)

* **RR1, validity.** ACI with R = 20 is **valid** at a site if its realised coverage is ≥ 1 − α\* − 0.02. The
  method is "valid" if this holds at ≥ 7 of 8 sites for both α\* = 0.10 and 0.05. `cp_split` is reported alongside
  to show the drift that ACI corrects (no rule).
* **RR2, efficiency (α\* = 0.10, R = 20).**
  * Comparator: the cheapest `ft_2:K` (K = 1..8) whose realised coverage at that site is at least ACI's.
  * ACI is **efficient** at a site if its overhead (audits included) is lower than that comparator's.
  * The method is "efficient" if this holds at ≥ 5 of 8 sites.
  * If no K ≤ 8 reaches ACI's coverage, the site counts as efficient for ACI.
* **No hypothesis tests.** Coverage and overhead are reported per site with pass-bootstrap 95% CIs (seed 20261123).
  The rules use point estimates against fixed margins, as stated.

## 6. Checks

* **Regression.** `hold_local_n1+refresh10` must reproduce E7 per drive exactly. The conformal and seed-mean arms
  are new and have no earlier counterpart.
* Unit tests:
  * the conformal set covers G exactly when s ≤ q;
  * q(α) follows the finite-sample quantile rule;
  * the ACI update moves α in the right direction.

## 7. Smoke run and outputs

* **Smoke:** the A_2 passes as test drives, 2 sites, R = 10 only; disclosed, not analysed.
* **Outputs:**
  * `outputs/v2/e11/`;
  * `E11_results_DRAFT.md`;
  * an E11 section in `ROUND2_interpretation.md`.

## 8. Amendment 1 (2026-11-10, after the smoke run, before the full run)

**Problem found in the smoke run.** The smoke run used the A_2 passes, 2 sites, and its numbers are not analysed.
* Calibration in a **K=3** closed loop produced small scores: with good histories the model is confident.
* The deployed shortlist was then mostly one beam. Its own closed loop degraded the history, which is E10's exposure
  bias, and coverage at S34 fell to 0.40.
* ACI answered by pushing α below 1/(n+1). Below that point the threshold is infinite, which means full sweeps, and
  the overhead reached 0.76.

Split conformal needs the calibration scores to come from the same distribution as the deployed ones. A K=3
calibration loop gives better histories than the shortlist's own loop, so the scores are not from the same
distribution.

**Change.**
* Calibrate in the **K=1** closed loop: `Calibrator(k=1)`, the worst-case history per E10.
* The deployed loop's history lies between K=1 and genie, so the calibration is conservative by construction
  (expected coverage at or above target).

**Unchanged.** Everything else: arms, R, γ, targets and reading rules.
