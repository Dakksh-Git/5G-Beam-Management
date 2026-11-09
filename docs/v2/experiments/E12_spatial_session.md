# E12: spatially grouped hold-out and session split (pre-registration)

Registered 2026-11-10, after E7-E11 and before any E12 code ran. Roadmap: `docs/v2/ROADMAP_V2_1.md`, optional item 1.

## 1. Questions

1. **Spatial leakage.** Leave-one-site-out (E2b) holds out one base-station site at a time. Several Tempe sites lie
   within about 150 m of each other, so the LOSO base of one site was trained on drives along the same streets.
   Do the deployed results (the `ft_2` recipe and the union hybrid `hybu:K3`) survive when every site within reach is
   held out together?
2. **Session transfer.** Several sites were recorded in separate sessions (different scenarios, different times of
   day). `ft_2` was fine-tuned on the first 2 passes of *every* scenario of a site, so each test session had its own
   adaptation labels. Does an adaptation done in one session carry to another session at the same site?

## 2. What was already seen (disclosure)

* All E1-E11 results, including the per-site E7/E8 losses of `ft_2:K3`, `loso:K3`, `hybu:K3`, `trk:K3` and
  hold ±1 + refresh 10 on the test drives used here.
* No model has been trained without its neighbouring sites, and no model has been adapted on one session only.
* The base-station positions and the UE-to-BS ranges (data cards) were read to build the groups (section 3) before
  this document was written. No result of any grouped or session model exists.

## 3. Spatial groups (fixed rule)

**Rule.** Two sites belong to the same group if their base stations are within **200 m** of each other (single
linkage over the data-card BS positions). 200 m is twice the largest UE-to-BS range in the data (98 m, S34), so two
sites further apart cannot share a street segment within coverage.

| Group | Sites (scenarios) | BS distances |
|---|---|---|
| Tempe-central | `tempe_s31` (S1, S2, S31), `tempe_s5` (S5), `tempe_mcallister_s8s9` (S8, S9) | 6-153 m |
| Tempe-west | `S32+S33`, `S34` | 5-68 m |
| (singletons) | `tempe_s3_s4` (298 m to S8), `tempe_s6` (538 m to S34), `az_s7` (19 km) | — |

**Deviation from the roadmap.** The roadmap named the groups {S32, S33, S34} and {S1, S2, S5, S31}. It omitted
S8/S9, which is 110-153 m from S1/S5/S31 and would have leaked into the Tempe-central base. The rule above is used
instead. The singleton sites are already spatially isolated under E2b and are not rerun.

## 4. Arms (Δ = 0.1 s, the deployment horizon of E5-E11; 3 seeds each)

**Spatial (the 5 grouped sites).**

| Arm | Definition |
|---|---|
| `losog` | `tf_beam_gps` (calibrated GPS) base trained on every site **outside the held-out site's group**. One fold per held-out site, exactly the E2b fold code with the exclusion set widened to the group. The budget is selected on the inner 15% pass split of the training sites from the E2b grid {5, 10, 20, 40, 80} (the E2 rule), then refit with 3 seeds. |
| `ft2g` | `losog` fine-tuned with the `ft_2` recipe (E4: lr 1e-4, 200 steps, batch 128) on the site's A_2 windows. |
| `hybug:K3` | The union hybrid (E8) with `ft2g` as its model; the tracker and its gain are the E7/E8 ones. |

**Session (the sites with more than one scenario).**

| Site | Adaptation scenario | Test scenarios (local clock time, UTC−7, median frame) |
|---|---|---|
| `tempe_s31` | S1 (17:53) | S2 (19:25), S31 (18:52) |
| `tempe_s3_s4` | S3 (18:44) | S4 (19:35) |
| `tempe_mcallister_s8s9` | S8 (15:40) | S9 (10:27) |
| `S32+S33` | S32 (18:39) | S33 (21:25) |

Rule: the adaptation scenario is the first scenario of the site in the site registry; the others are test sessions.
Recording dates are not in the data, so these are reported as sessions with clock times, not as day vs night.

| Arm | Definition |
|---|---|
| `ft2s` | The E5 `loso` base (unchanged, standard E2b exclusion) fine-tuned with the `ft_2` recipe on the A_2 windows **of the adaptation scenario only** (200 steps). |
| `hybus:K3` | The union hybrid with `ft2s`. |

**Disclosed limitation.** Model inputs use each scenario's own GPS calibration, fitted on its first pass, as in every
earlier arm. The test session therefore still contributes one labelled pass, used for calibration and never for
fine-tuning. Only the fine-tune labels are restricted to the other session.

**Reference arms (all sites):** `ft_2:K3`, `loso:K3`, `hybu:K3`, `trk:K3` and `hold_local_n1+refresh10`. These are the
E5 INT8 models, replayed again and checked against E7/E8 per drive.

## 5. Evaluation

* **Drives.** The E7 test drives (outside A_4), closed loop, lag 1, under C0 and C1 (E7 conditions). The session
  contrasts use only the frames of the test scenarios.
* **Open loop (descriptive).** K=1 and K=3 loss of `losog`/`ft2g` against `loso`/`ft_2` on the E4 test windows.
* **Statistics.**
  * Pass bootstrap (5000); sign-flip p as (b+1)/(B+1); Holm within each family per site and condition.
  * Bonferroni-adjusted CI; δ = 0.1 dB; verdicts and "not worse" exactly as E7.
  * Bootstrap seed 20261124.

**Families (per site, per condition).**
* **G (spatial sites):** `hybug:K3 − hybu:K3`, `ft2g:K3 − ft_2:K3`, `losog:K3 − loso:K3`.
* **S (session sites, test-session frames):** `ft2s:K3 − loso:K3`, `ft2s:K3 − ft_2:K3`, `hybus:K3 − hybu:K3`.
* **P (pooled over the 5 spatial sites, the E8b method):** `hybug:K3 − ft2g:K3` and `hybug:K3 − trk:K3`. Frames are
  concatenated with the pass as the unit, and Holm is applied over the 2 contrasts.

## 6. Reading rules (fixed now; C1 is primary)

* **RR1, spatial robustness.** The deployed recipe is **robust to spatial grouping** if, at ≥ 4 of 5 sites, both of
  these are not worse:
  * `hybug:K3 − hybu:K3`;
  * `ft2g:K3 − ft_2:K3`.

  Otherwise E2b's per-site numbers at the grouped sites are reported as optimistic by the measured amount.
* **RR2, the default policy without neighbours.** E8b's rule, applied to the grouped models pooled over the 5 sites.
  The union hybrid **remains the default** if both of these hold:
  * `hybug:K3 − ft2g:K3` is not worse (adjusted CI upper bound < δ);
  * `hybug:K3 − trk:K3` is better (Holm-significant, mean < 0).
* **RR3, session transfer.** Adaptation **transfers across sessions** if `ft2s:K3 − loso:K3` is better
  (Holm-significant, mean < 0) at ≥ 3 of 4 session sites.
* **RR4, one session suffices.** One-session adaptation **suffices for the deployed policy** if
  `hybus:K3 − hybu:K3` is not worse at ≥ 3 of 4 session sites.
* `losog − loso` (the size of the leak) and the open-loop numbers are reported descriptively. They have no rule.

## 7. Checks

* **Fold checks.**
  * No window of any site in the held-out site's group reaches `losog` training or budget selection.
  * `ft2s` training windows all lie in the adaptation scenario's A_2.
  * No test window is in any training set.
* **Regression.** The reference arms reproduce E7, and `hybu:K3` reproduces E8, per drive under C0 and C1.
* **Recipe check.** The `ft_2` fine-tune from the E5 `loso` base on the full A_2 reproduces the E4 `ft_2` logits (as
  in E10).

## 8. Smoke run and outputs

* **Smoke:** S34 (spatial) and `tempe_s3_s4` (session); 1 seed, budget 2 epochs, 20 fine-tune steps, A_2 drives;
  disclosed, not analysed.
* **Outputs:**
  * `outputs/v2/e12/`;
  * `E12_results_DRAFT.md`;
  * an E12 section in `ROUND2_interpretation.md`.
* **GPU:** one job (the budget selection and refit, then the fine-tunes). The replays run on the CPU.
