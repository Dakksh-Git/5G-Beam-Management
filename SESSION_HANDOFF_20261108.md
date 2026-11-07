# Session handoff, 2026-11-08

Branch `deepsense6g-multimodal`. The repo is private on GitHub. The 2026-11-07 work was pushed;
everything since then is local. **Ask the user before pushing.**

## State

* **The confirmatory test is finished** (`CONFIRM_EXIT 0`, 2026-11-08 00:30). The full write-up
  is in `docs/CONFIRMATORY_RESULTS.md`:
  * P1 (GPS beats beam history), P3 and P4 (BM-Case2 overhead) are **confirmed** in all three
    scenarios.
  * P2 (camera) is **inconclusive** under the rule, but its direction is harmful: significantly
    worse on S32 and S34. The rule has no "hurts" outcome.
* **Nothing is running.** The GPU is free.
* **The frozen analysis must not change.** Anything new is exploratory and has to be labelled
  that way.

## Done this session (2026-11-07 to 08)

* Camera cross-fitting was moved to one fine-tune at a time, because two at once paged VRAM.
  Commits 6a952e0, be607a0. The probe fix is a5f17ee.
* Verified literature notes are in `docs/RESEARCH_NOTES.md`: 126 claims checked by two verifier
  agents, plus fixes to the SYNOPSIS, RESEARCH.md and README (98098e1).
* `scripts/post_hoc_metrics.py` (2342f06) computes DBA, 3GPP Top-K/1 and late fusion from the
  saved predictions. Results are in `outputs/posthoc/`.
* The confirmatory write-up, the README section and this handoff.

## Known issue

The camera-feature hash check in `outputs/run_confirm_camera.ps1` wrote no hash files, so its
`S32_CAMPROB_REWRITE_IDENTICAL True` line is not evidence. File write times show that no rewrite
happened. See Deviations §1 in the results doc. If that script is reused, fix the hashing first.

## Next (exploratory, ranked; see RESEARCH_NOTES "Follow-ups")

1. Random-frame vs pass-grouped split control: one configuration on the same data, to measure
   the inflation.
2. Camera post-mortem:
   * S9 subsampled to 15 and 31 passes;
   * a learned gate between GPS and camera (equal-weight late fusion was mixed);
   * optionally a frozen-backbone probe.
3. Soft labels in the 2607.00936 form, against a label-smoothing control.
4. Quantised RSRP inputs and a Set B mismatch.
5. Write-ups still open: the DT31 v2 summary (`outputs/s31_s2r_v2.log`) and the S31 case2
   K = 16 pass-level table.

GPU limits: at most 3 GPU jobs, never 2 image fine-tunes at once, and judge the GPU by watts and
PCIe traffic, not util %. Logs are UTF-16, so read them with `tr -d '\0\r'`.
