# Exploratory results after the confirmatory test (2026-11-08)

None of this is pre-registered. Every experiment here was designed after the confirmatory verdict
(`docs/CONFIRMATORY_RESULTS.md`), and none of it changes that verdict.
* p-values are pass-level sign-flip tests, uncorrected.
* CIs are 95% bootstraps over whole drive passes.
* The queue is run by `outputs/supervisor.ps1`.

## 1. Random-split control: how much a leaky split inflates beam-prediction scores

**Question.** Most published DeepSense results split frames at random (`docs/RESEARCH_NOTES.md`
§5). With overlapping 8-frame windows, a random split puts neighbouring windows of the same drive
on both sides. How much does that inflate scores, compared with our pass-grouped split?

**Design.**
* `tf_gps` and `tf_beam` are retrained with `crossval.py --split random`: window-level 5-fold,
  and a random inner selection split.
* Everything else matches each scenario's reference run: the same recipe and the same
  epoch-budget grid.
* Every window is held out exactly once under both schemes, so each frame has one prediction per
  scheme. The table reports the per-frame difference, random minus grouped, with seeds averaged.
* Script: `scripts/split_inflation.py`. Runs: `outputs/run_split_control.ps1`. Results:
  `outputs/split_control/split_inflation.json`.

**Inflation, random − grouped.** Top-1 is in points on all frames. dB loss is on link frames, where
negative means the random split looks better.

| Scenario (drives) | h | GPS top-1 (pts) | Beam top-1 (pts) | GPS link dB | Beam link dB |
|---|---|---|---|---|---|
| S9 (136) | 1 | +0.4 [-0.2, +1.0] (n.s.) | +0.2 [-0.4, +0.8] (n.s.) | -0.027 [-0.057, +0.004] (n.s.) | -0.005 [-0.012, +0.002] (n.s.) |
| S9 (136) | 5 | +0.9 [+0.1, +1.6] | +0.4 [-0.3, +1.1] (n.s.) | -0.088 [-0.152, -0.024] | -0.043 [-0.063, -0.024] |
| S31 (52) | 1 | +0.2 [-0.3, +0.6] (n.s.) | +0.4 [-0.4, +1.1] (n.s.) | +0.001 [-0.002, +0.004] (n.s.) | -0.013 [-0.022, -0.004] |
| S31 (52) | 5 | +0.4 [-0.1, +0.9] (n.s.) | +2.4 [+1.6, +3.4] | -0.003 [-0.007, -0.000] (n.s.) | -0.041 [-0.065, -0.019] |
| S34 (31) | 1 | +1.5 [+0.3, +3.0] | +2.5 [+0.6, +4.3] | -0.008 [-0.014, -0.003] | -0.025 [-0.033, -0.016] |
| S34 (31) | 5 | +5.7 [+2.4, +10.3] | +9.8 [+6.7, +13.1] | -0.043 [-0.070, -0.021] | -0.207 [-0.251, -0.165] |
| S33 (18) | 1 | +1.0 [-0.2, +2.3] (n.s.) | +2.7 [+0.7, +5.7] | -0.020 [-0.039, -0.005] | -0.046 [-0.105, -0.013] |
| S33 (18) | 5 | +3.9 [+1.5, +7.0] | +7.4 [+5.9, +9.4] | -0.067 [-0.177, -0.006] | -0.239 [-0.399, -0.138] |
| S32 (15) | 1 | +0.7 [-0.7, +2.4] (n.s.) | +4.1 [+2.0, +6.5] | -0.007 [-0.018, -0.001] | -0.089 [-0.174, -0.047] |
| S32 (15) | 5 | +4.7 [+2.0, +7.6] | +10.2 [+6.2, +15.2] | -0.079 [-0.221, -0.018] | -0.341 [-0.536, -0.235] |

**The random split also distorts the comparison between models** (GPS − beam, link dB loss):

| Scenario | h | Grouped split | Random split | GPS advantage hidden |
|---|---|---|---|---|
| S31 | 1 | -0.028 [-0.041, -0.015] | -0.014 [-0.026, -0.003] | 50% |
| S31 | 5 | -0.071 [-0.101, -0.042] | -0.033 [-0.049, -0.016] | 54% |
| S34 | 1 | -0.050 [-0.064, -0.037] | -0.033 [-0.043, -0.025] | 34% |
| S34 | 5 | -0.257 [-0.304, -0.215] | -0.093 [-0.109, -0.079] | 64% |
| S33 | 1 | -0.066 [-0.122, -0.027] | -0.039 [-0.050, -0.030] | 41% |
| S33 | 5 | -0.254 [-0.337, -0.186] | -0.083 [-0.111, -0.061] | 67% |
| S32 | 1 | -0.172 [-0.305, -0.100] | -0.091 [-0.168, -0.051] | 47% |
| S32 | 5 | -0.469 [-0.737, -0.325] | -0.206 [-0.352, -0.125] | 56% |

On S9, beam history beats GPS under both splits (+1.16 vs +1.14 dB), and the split barely matters.

### What it shows

1. **Inflation grows as the number of drives shrinks.**
   * S9 has 136 drives and shows almost none.
   * S31 has 52 and shows little.
   * S34 (31), S33 (18) and S32 (15) show significant inflation, up to +10 points of top-1 at
     5 steps.
   * With few drives, a random split lets the model memorise drive-specific trajectories that
     reappear on the test side.
2. **The beam-history model profits most.**
   * At 5 steps, a random split roughly halves its dB loss on S32-S34 (0.36-0.63 → 0.16-0.29 dB).
   * Its windows overlap the test target's own history, so neighbouring windows almost give away
     the answer.
   * GPS gains much less.
3. **So a random split hides 34-67% of GPS's real advantage over beam history.** The sign
   never flips here, but the ranking of models, which is what a paper concludes from, is
   distorted along with the absolute scores.
4. **Implication for the literature comparison** (`docs/RESEARCH_NOTES.md` §1):
   * Published random-split numbers on the small DeepSense scenarios are optimistic.
   * The optimism is largest for history-based models and long horizons.
   * It is not a constant offset, so it cannot be corrected after the fact.

To our knowledge (search of 2026-11-07, §5 of the notes), this has not been measured for beam
prediction before.

## 2. S9 small-data camera test (running)

*To be written when the runs finish.*

First result: the single-frame camera classifier, trained with the full cross-fitting pipeline on
only **12** S9 training drives, still reaches **56.3%** held-out top-1. It reached **59.5%** with
all 109 drives. On S32-S34, with 12-25 training drives, it reaches about 29-46%. Cutting S9 to
S32's size costs the camera only about 3 points, so the camera's failure on the new scenarios is
mainly about the scenes, not the amount of data. The sequence-model results at 12, 25 and 50
drives follow.

## 3. Quantised L1-RSRP reports (queued)

## 4. Gated GPS + camera fusion (queued)
