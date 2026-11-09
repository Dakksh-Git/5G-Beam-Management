# E9: 3GPP-timed system replay (pre-registration)

Registered 2026-11-09, after E7, E8 and E8b and before any E9 code ran. Roadmap: `docs/v2/ROADMAP_V2_1.md` (E9).

## 1. Questions

1. **Placement (inferential).** Network-side placement means the model runs at the gNB and positions arrive via the
   network. Can the recommended policy (the union hybrid `hybu:K3`) run there with Rel-17 commercial positioning
   (about 1 m horizontal error at 90%, 100 ms latency) without losing more than δ = 0.1 dB against exact, undelayed
   GPS?
2. **GPS budget (inferential).** How much position delay and error does each GPS-using arm tolerate?
3. **Cost (descriptive).** What do the E7/E8 strategies cost in 3GPP units:
   * reference-signal (RS) OFDM symbols and airtime;
   * uplink control information (UCI) bits;
   * sweep duration and report rounds.

   What net spectral efficiency do they deliver? At how many UEs per cell does a predicted, UE-specific set become
   more expensive than one shared sweep?

## 2. What was already seen (disclosure)

* All E7, E8 and E8b results: losses under C0 and C1, overheads and fallback counts.
* No GPS degradation has been run, and no uplink measurement condition without report quantisation.
* The arms, the drives (the E5/E7 test drives outside A_4, 555 drives at 8 sites) and the tracker gains are
  unchanged. Nothing is tuned in E9.

## 3. Standards basis (checked against the spec text on 2026-11-09 unless marked)

| Item | Value | Source |
|---|---|---|
| Numerology | FR2, μ = 3, 120 kHz SCS, 8 slots/ms, 14 symbols/slot, so 112 symbols/ms | TS 38.211 §4 (background, not re-read) |
| SRS resource | 1, 2 or 4 adjacent OFDM symbols; beam management uses 1 symbol per gNB receive beam | TS 38.214 V16.2 §6.2.1 (read) |
| CSI-RS for beam management | 1 symbol per resource (1 port) | TS 38.211 Table 7.4.1.5.3-1 (background) |
| SSB | 4 OFDM symbols per block; Case D (120 kHz), at most 64 blocks | TS 38.211 §7.4.3, TS 38.213 §4.1 (background) |
| L1-RSRP report | CRI = ⌈log2 K_s⌉ bits; RSRP 7 bits; differential RSRP 4 bits; at most 4 CRI/RSRP pairs per report (fields #1-#4) | TS 38.212 V16.2 Table 6.3.1.1.2-6 and the CSI field table; TS 38.214 V16.2 §5.2.1.4.3 (read) |
| Predicted-beam report (Rel-19 UE side) | **Assumed** at most 4 beam IDs per report, the legacy limit. The Rel-19 maximum was still open in the drafts found. | RAN1 drafts (not final) |
| Maximum SE | 7.4063 bit/s/Hz (256QAM, MCS 27) | TS 38.214 V16.2 Table 5.1.3.1-2 (read) |
| Attenuated Shannon | SE = 0.6·log2(1+SNR), 0 below −10 dB, capped at 7.4063 | TR 36.942 Annex A.2 (not re-read). Only relative SE is interpreted. |
| Rel-17 positioning, commercial | horizontal ≤ 1 m for 90% of UEs; end-to-end latency 100 ms | RAN1 #103-e agreement (chairman's notes, TR 38.857) |
| Inference latency | `ft_2` architecture, INT8, batch 1, 1 thread: p95 0.61 ms | `outputs/v2/deploy/export_report.json` (measured) |

**Assumptions** (stated, not standards):
* At most 12 RS symbols per slot (2 reserved for control).
* SRS multiplexing of M ∈ {1, 4} UEs per symbol in a shared uplink sweep (comb/cyclic shift).
* UE-specific predicted sets of different UEs are not multiplexed (conservative for prediction).

## 4. Mappings and measurement conditions

| Mapping | Who measures | Measurement condition | Replays |
|---|---|---|---|
| **NW-UL** (faithful, F6) | gNB receives SRS; car transmits quasi-omni (as DeepSense) | **C1u**: 1 dB Gaussian error per beam, **no** report quantisation (the gNB sees its own measurement); same seed as C1 | new (all E7 and E8 arms) |
| **UE-DL** (emulated Rel-19) | UE measures CSI-RS and reports L1-RSRP | **C1**: as E7 (1 dB error + NR L1-RSRP quantisation) | existing E7/E8 replays |
| reference | exact | C0 | existing E7/E8 replays |

"Exact" network mode (C0, no GPS degradation) is the E5/E7 replay. **Regression:** E9's cost wrapper adds no loss
computation of its own, so its C0 losses are E7's, which E7 checked against E5.

## 5. GPS realism grid (new replays)

* **Grid:** delay d ∈ {0, 1, 2, 5, 10} frames (0-1 s at 10 Hz) × error σ ∈ {0, 0.5, 1, 3, 5} m. σ is the standard
  deviation **per horizontal axis**, so the 90% horizontal radius is 2.146σ; σ = 0.5 m is the Rel-17 commercial
  1 m (90%) point.
* **Error model, primary:** white Gaussian error per fix, added on top of the recorded positions (whose own error is
  unknown).
* **Error model, secondary:** two extra cells, d = 0 with a constant per-drive bias of σ ∈ {1, 3} m (fully
  correlated error).
* **Common random numbers:** one standard-normal draw per drive (seed 20261119, drive name hash), scaled by σ, shared
  by every arm and cell.
* **Delay:** at frame t the system sees the fix of frame t − d (with its validity); frames t < d have no fix.
* **Arrival-time stamping:** the system does not know a fix is d frames old. The tracker therefore does not
  compensate for the delay, and the model sees shifted positions. This is a symmetric, conservative choice; a
  delay-aware variant is out of scope.
* **Arms:**
  * `hybu:K3`, `ft_2:K3` (3 seeds averaged per frame, as E5-E8);
  * `trk:K3` (E7 gains);
  * `geo:K3` (memoryless pointer);
  * GPS-free reference `hold_local_n1+refresh10` (GPS-independent, replayed once per condition).
* **Conditions:** C1u (primary for placement) and C1.
* **Size:** 27 cells × 2 conditions × 8 sites.
* **Regression:** cell (0, 0) under C1 must reproduce the E8 C1 per-drive losses of `hybu:K3`, `ft_2:K3` and
  `trk:K3`, and the E7 C1 losses of `geo:K3` and `hold_local_n1+refresh10`, exactly.

## 6. Statistics (grid)

* Pooled over all 8 sites: frames concatenated, the pass as the unit (pass uids are unique), as E8b.
* Per arm A and cell c ≠ (0, 0), the contrast is A(c) − A(0, 0):
  * pass bootstrap (5000), sign-flip p as (b+1)/(B+1), bootstrap seed 20261120;
  * Bonferroni-adjusted CI over the 26 cells of that arm and condition.
* **Tolerated** means both of these hold:
  * the adjusted CI upper bound < δ = 0.1 dB;
  * the mean overhead rises by at most 1 percentage point (degraded GPS can push arms into full-sweep fallbacks,
    which would hide loss behind overhead).
* **GPS still pays** at a cell: `hybu:K3`(c) − `hold_local_n1+refresh10` has an adjusted CI upper bound < δ, at its
  lower overhead.

## 7. Reading rules (fixed now)

* **RR1, network-side placement (C1u, NW operating point d = 1, σ = 0.5 m):**
  * **supported** if `hybu:K3` is tolerated at (1, 0.5);
  * **supported with a loss** if it is not tolerated but GPS still pays at (1, 0.5);
  * **not supported** otherwise.
* **RR2, GPS budget (each arm, C1u and C1):**
  * d* is the largest d such that every cell (d′ ≤ d, σ = 0) is tolerated;
  * σ* is the largest σ such that every cell (d = 0, σ′ ≤ σ) is tolerated.

  These are the only budget statements allowed.
* **RR3, which component is robust (C1u):** an arm "is more robust to GPS degradation" only if its tolerated cells
  are a strict superset of the other's. This is compared for `trk:K3` vs `ft_2:K3`. Otherwise "no ordering".

## 8. Cost model (descriptive; formulas fixed now)

**Per-UE beams per occasion.** K̄ = beams_swept / frames from each replay. It includes fallbacks, refreshes and the
hierarchical wide stage. The fraction of full-sweep occasions = (fallbacks + refreshes) / frames.

**RS symbols per occasion.** K̄ × s, where:
* s = 1 for NW-UL (SRS) and UE-DL CSI-RS;
* s = 4 for an SSB-based full sweep.

**Airtime.** η = cell RS symbols per period / (P × 112), with P ∈ {20, 40, 80, 100, 160} ms. **Losses always come
from the 100 ms replay.** Faster periodicities enter the cost only, never the loss (no channel interpolation). A
shorter period would, if anything, lower prediction loss, which is not claimed.

**Resource models, with N UEs per cell:**
* shared sweep:
  * DL: 64·s per period, independent of N;
  * UL: 64·⌈N/M⌉ per period;
* UE-specific predicted sets: N·K̄·s per period.

**Crossover N\*.** The largest N at which the UE-specific cost is at most the shared cost:
* DL: N\* = ⌊64·s_shared / (K̄·s)⌋, computed for CSI-RS and for SSB;
* UL: computed for M = 1 and 4.

**A priori note.** In DL an SSB sweep already exists for initial access. The DL saving of prediction is therefore
in P2/P3 CSI-RS, UCI and UE measurement effort, not in SSB symbols. The tables will show this rather than hide it.

**UCI bits per occasion (UE-DL only):**
* full sweep reported with 4 beams: 4·6 + 7 + 3·4 = 43 bits;
* a K-set:
  * chosen by the network: ⌈log2 K⌉ + 7 bits;
  * chosen by a UE-side model: a predicted report of 6·K bits in ⌈K/4⌉ report instances, plus ⌈log2 K⌉ + 7 bits.

The mean is weighted by the full-sweep fraction. NW-UL has no beam UCI.

**Latency per occasion:**
* inference (0.61 ms p95 for model arms; 0 for non-learned);
* sweep duration ⌈K/12⌉ slots × 0.125 ms;
* report rounds:
  * NW-UL: 0;
  * UE-DL with a network model: 1;
  * UE-DL with a UE-side model: 2.

Procedural constants that are equal for all strategies (scheduling, beam indication) are not modelled.
**Pre-stated expectation:** these differences are below 1 ms against a 100 ms update period, so latency is not
expected to discriminate. It is reported for completeness.

**Spectral efficiency.**
* Per scored frame: SNR = max(p_served − N0, 0.01·N0) / N0 × 10^(O/10), with the link-budget offset
  O ∈ {0, +10, +20} dB, because the absolute budget is unknown.
* Attenuated Shannon as §3.
* Relative SE = SE(served) / SE(best).
* **Net relative SE** at (N, P, resource model) = mean relative SE × (1 − η), with η the airtime of that model.
* **Operating map (descriptive):** per site and mapping, the arm with the highest net relative SE among:
  * full sweep;
  * hold ±1 + refresh 10;
  * hierarchical 8+8;
  * `trk:K3`, `ft_2:K3`, `hybu:K3`;

  at N ∈ {1, 4, 16, 64} UEs and P ∈ {20, 100} ms, offset +10 dB.

No hypothesis tests on the cost tables: the loss tests are E7/E8's, and the cost is a deterministic function of
the replay.

## 9. Smoke run and outputs

* **Smoke:** the A_2 adaptation passes, grid cells (0, 0) and (2, 1), both conditions; disclosed, not analysed.
* **Outputs:**
  * `outputs/v2/e9/` (grid replays, C1u replays, `e9_results.json`);
  * `docs/v2/experiments/E9_results_DRAFT.md`;
  * an E9 section in `ROUND2_interpretation.md`.
* **Code:**
  * `deploy/nr_system.py` (numerology, cost, UCI, SE, GPS degradation);
  * `pipeline/runner_e9.py`;
  * `scripts/v2_run_e9.py`.

## 10. Amendment 1 (2026-11-09, after the smoke run, before the full run)

**Problem found in the smoke run.**
* Under the delay model, frames j ≤ d of every drive have no position at all (j = 0 is a full sweep in every cell).
* This is an artefact of cutting the data into passes: a real UE has fixes from before a pass starts.
* Those frames force full sweeps. In the smoke run this raised overhead by 1.85 pp at d = 2, so the 1 pp overhead
  rule of §6 would have failed every arm at every d ≥ 1 for this reason alone. It would also have mixed winner's-curse
  full sweeps into the loss.

**Change.**
* For a cell with delay d, frames j ≤ d of every drive are excluded from both sides of the contrast: the cell, and its
  exact-GPS reference (or `hold_local_n1+refresh10` for "GPS still pays").
* The exclusion applies to the loss and to the overhead. d = 0 cells exclude frame 0, which is a full sweep in every
  arm.
* To support this, the replay now records the beams measured at every frame (`DriveResult.frame_swept`). Nothing else
  in the replay changes.

**Unchanged.** Everything else: δ, the 1 pp rule, the reading rules and the cells.

**Disclosure.** The smoke numbers (A_2 passes, cell (2, 1)) were seen. They are not analysed and are not cited.

## 11. Amendment 2 (2026-11-09, POST HOC: written after the full results were seen)

**Problem.** Amendment 1 removed frames j ≤ d from the scoring. In those frames the delayed system has no position
and does a full sweep. Arms that learn from full sweeps carry that information into later frames, while the
exact-GPS reference never had those sweeps. The comparison therefore favoured delay. It showed up as an implausible
*gain* for the tracker under delay (−0.58 dB at d = 5, C1u).

**Diagnosis (exploratory).** Exact GPS with the same forced full sweeps at frames 1..d had a tracker loss of
0.567 dB, against 0.722 dB with a 5-frame delay and 1.298 dB with plain exact GPS. The start-up sweeps, not the
delay, made the difference.

**Correction.** For a cell with d > 0 the reference becomes exact GPS **plus forced full sweeps at frames 1..d**
(`d{d}_s0_fs`, the `ForcedStart` wrapper). That holds for each arm and for the hold ± 1 + refresh 10 reference of
"GPS still pays". The same rules (§6-§7) are applied to these corrected contrasts.

**What stands.**
* d = 0 cells (error only, white and bias) are unaffected; their pre-registered results stand.
* For delay cells, both versions are reported:
  * the pre-registered (amendment 1) result;
  * the corrected result, labelled **post hoc**.
* The corrected delay budgets are not confirmatory.
