# Model / training-recipe audit (read-only), 2026-11-08

Question: are our MODELS and TRAINING RECIPE the limiting factor? Method: code reading, existing results_*.jsonl and TensorBoard
event files, plus three small CPU-only data probes (no neural training, no GPU, no repo edits).
"EVIDENCE" = read from code/logs or computed; "SPECULATION" = inference.

## 1. Capacity and inputs (EVIDENCE)

Parameter counts are the `n_params` recorded in the results files (written at `scripts/crossval.py` record dict).

| config | params | structure | what it sees |
|---|---|---|---|
| tf_beam | 158,464 | pre-LN transformer, d=64, 4 heads, 3 layers, ff 256, dropout 0.1, CLS pooling (`models/multimodal.py:62-103`, `eval/protocol.py:80-83`) | 8 beam-index tokens (nn.Embedding(64,64), `multimodal.py:72`) + CLS = 9 tokens |
| tf_gps | 159,872 | same, GPS MLP(18->64->64)+LN token | 8 tokens of 18 geo features (east/north/range in 50 m units, bearing harmonics 1..32, displacement, validity; `data/deepsense6g.py` geo_features) |
| tf_image_camprob | 158,720 | same | 8 tokens, each a 64-way cross-fitted camera log-prob vector |
| tf_all_camprob | 168,448 | same | beam+gps+camprob, 3 tokens/step |
| lstm_beam | 243,776 | 2x LSTM 128 (`models/lstm.py:41-50`) | beam embedding |
| lstm_all_camprob | 323,392 | | |
| gate_gps_cam | 318,705 | two transformers + 5-feature gate (`models/gated.py`) | gps + camprob |

* All sequence models are 0.16-0.32 M parameters, trained on 3,321 fit windows on S9 (about 87 passes; stride-1 windows, ~38 per pass, heavily overlapping). S32-S34 have 15-31 passes.
* Input is 8 steps (~0.9 s at ~9 Hz) for both horizons (`crossval.py` --seq-len default 8). No sequence-length ablation exists in docs/ or outputs.
* No config combines beam + GPS without the camera (`eval/protocol.py:23-44` CONFIGS has no `tf_beam_gps`). The only beam+GPS model is `tf_all*`, which includes the camera.

## 2. Under- vs over-fitting (EVIDENCE)

Mean over 5 folds of `train/loss` and `val/loss` from `outputs/soft_labels/*/logs/*_budget{20,80}` (val here = the inner selection split, which `Trainer.fit` evaluates each epoch; `crossval.py` budget probes). Train loss is measured with dropout on, so it is somewhat inflated relative to val.

| run (h=1) | budget | ep1 train/val | ep20 train/val | final train/val | val-loss minimum |
|---|---|---|---|---|---|
| S9 tf_beam | 20 | 3.16/2.45 | 1.11/1.28 | 1.11/1.28 | ep 20 (1.284) |
| S9 tf_beam | 80 | same | 1.05/1.35 (ep21) | 0.64/1.68 | ep 16 (1.298), then rises |
| S31 tf_beam | 80 | 2.96/2.29 | 1.27/1.67 (ep21) | 0.84/2.09 | ep 8 (1.588) |
| S32 tf_beam | 80 | 3.28/2.85 | 1.24/1.98 (ep21) | 0.71/2.57 | ep 15 (1.909) |
| S9 tf_gps | 80 | 3.28/2.66 | 1.96/1.98 (ep21) | 1.79/2.03 | ep 16 (1.962) |
| S31 tf_gps | 80 | 2.81/2.07 | 1.37/1.44 (ep21) | 1.27/1.44 | ep 25 (1.421) |
| S9 gate_gps_cam | 80 | 6.33/2.56 | 2.71/1.21 (ep21) | 2.33/1.22 | ep 30 (1.190), flat after |

* Beam-history models clearly OVERFIT with more epochs: S9 tf_beam train loss falls 1.11 -> 0.64 while val loss rises 1.30 -> 1.68. 158k parameters can memorise the training windows, so raw capacity is not the problem and the models are not underfitting.
* The val-loss minimum is a broad shallow valley near epochs 15-25; all budgets 10-40 are within ~0.02-0.1 in select loss.
* Chosen budgets (seed 0, per fold; grid {10,20,40,80}, S32-S34 {5,10,20,40,80}):
  * S9: tf_beam 20 in 5/5 folds, tf_gps 20 (4) / 40 (1), camprob 40 (4) / 20 (1).
  * S31 tf_beam h=1 sits at the BOTTOM of the grid: 10 in 4/5 folds (select loss 1.59 @10, 1.59 @20, 1.73 @40, 2.10 @80); h=5 likewise (10 in 4/5); gate_gps_cam on S31 picks 10 in 3/5. The optimum may be below 10 epochs.
  * Top-of-grid (80) is rare in full-data runs but is the norm in the S9 small-data camera arms: `tf_image_camprob_n12` h1 chose 80 in 5/5 folds (`outputs/s9_small/n12`), with 4 optimizer steps per epoch (about 320 steps total). Those arms are step-starved (same issue as AUDIT_20261106 item 4).
* Seed variance vs model differences (same folds):
  * seed SD within fold: 0.2-0.9 pt on S9, 0.2-1.4 pt on S31-S34; fold SD 1.2-2.4 pt on S9, 4-7 pt on S32-S34.
  * tf_beam vs lstm_beam on S9: 53.9 vs 53.5 (h1), 44.2 vs 43.4 (h5), within noise despite 1.5x parameters and a different inductive bias.
  * tf_beam hard / label-smoothed / power-soft targets: 53.9 / 53.8 / 53.7 top-1.
  * tf_image_camprob vs tf_all_camprob: 57.4 vs 57.2.
  * Only a change of input modality moves results beyond seed noise (beam -> camera +3.5 pt on S9; GPS 19 pt below beam on S9).
* tf_gps may be mildly underfit (train loss 1.79 at 80 epochs, S9), but the kNN probe below shows its input carries little more.

## 3. Input pipeline

EVIDENCE
* Beam index: `nn.Embedding(64, d)` (`multimodal.py:72`, `lstm.py:30`, `transformer.py:33`), a free lookup table with no ordinal structure, and the 64-way head is an unconstrained Linear. Adjacency matters here: on S9 the beam moves a median 1 index per step (|d|<=1 in 52% of steps, <=3 in 91%, 0 in 25%, mean 1.73) and beam index correlates 0.987 with bearing from the BS. The embedding must learn adjacency from ~3.3k overlapping windows. No experiment in the repo tests an ordinal or delta-beam encoding. CPU probe: rounded ridge regression on [last beam, deltas] gives 32.8% top-1 / 88.6% within-1 dB (h1) vs tf_beam 53.9% / 94.2%, so the transformer learns much more than a linear ordinal rule; this does not say whether an adjacency prior would help on top.
* GPS representation: v2 `geo` mode: metres east/north of the BS, fixed 50 m scale, bearing Fourier harmonics up to 32, displacement, validity flag, causal replacement of interpolated fixes. Reasonable, nothing fitted on validation data. v1 per-axis standardisation was the earlier undertraining cause (AUDIT lines 25-28).
* GPS information on S9 (CPU probe, not neural training): GPS is very smooth within a pass (second-difference RMS 3.4 cm, mean HDOP 1.2); vehicle is 7.8-14.9 m from the BS, bearing 45-148 deg. A kNN from the TARGET-time position (non-causal, optimistic) to the measured beam, pass-grouped 5-fold, gets 35.4% top-1 / 70% within-1 dB (bearing+range features: same). Trained causal tf_gps gets 34.6% / 68%. A global fit beam ~ f(bearing, range) leaves residual std 2.9 beams (MAE 2.0) with lag-1 residual autocorrelation 0.68, i.e. a slowly varying, pass-specific offset that position alone cannot resolve but beam history can.
* Normalisation: radar/LiDAR/GPS(v1) statistics use all frames without labels (small, AUDIT item 12); camera = frozen ResNet18 features or cross-fitted log-probs.
* Leakage/bugs checked: windows are cut inside one pass (`deepsense6g.py` _build_windows); history/target indexing is consistent; outer folds and the inner selection split are by pass, fixed across configs (`crossval.py` kfold_indices, inner_pass_split seed 1000+fold). `Trainer.evaluate` saves `best.pt` on outer-val top-1 (`trainer.py:99-101`) but crossval scores last-epoch weights, so it does not enter reported numbers. The budget is chosen on seed 0 only and reused for seeds 1-2. Known confound (AUDIT 6): ~40 configs tuned on the same seed-0 folds.
* Metric quirk: mean `rsrp_diff_db` over all frames is `inf` for many S31-S34 rows (NaN power set to 0 W, log of 0). Docs already use link-frame dB, but raw all-frame dB columns are unusable there.

## 4. Loss / target (EVIDENCE)

* Plain CE on the argmax label (`trainer.py:35`). On S9 the second-best beam is within 0.1 dB of the best in 27.8% of frames, within 0.5 dB in 80.6%, within 1 dB in 95.3% (median 4 beams within 1 dB). Top-1 vs argmax is a noisy target.
* Objective misalignment was already tested and does not explain the S9 plateau: power-soft targets and label smoothing give top-1 53.7-53.8 vs 53.9 hard and dB 0.224-0.228 (h1), 0.518-0.535 vs 0.525 (h5) (`outputs/soft_labels/s9`; all arms select on hard CE). tf_gps: identical. Index-neighbour smoothing is untested, but the model is insensitive to the target distribution.
* Within-1 dB is already 94.2% (tf_beam) and 96.5% (camera/gate) on S9. Much of the top-1 gap is near-ties that dB metrics barely penalise.

## 5. What the S9 small-data learning curve implies

Top-1 h1 at 12/25/50/109 drives (`docs/EXPLORATORY_RESULTS.md` sec 2; `outputs/s9_small`): beam 43.9/47.8/51.6/53.9, camera 50.3/55.3/56.6/57.4, GPS 30.2/32.7/34.2/34.6, tf_all_camprob 45.6/52.2/55.4/57.2.
* Beam history: +2 to +4 pt per doubling, not flat at 109 drives: DATA-limited (and regularisation-limited, given steep S31/S32 overfitting). SPECULATION: a regulariser or input prior would act like extra data.
* Camera: +0.8 from 50 to 109 drives: near its ceiling for this representation.
* GPS: flat from 25 drives and equal to the kNN probe: INFORMATION-limited with the inputs we give it, not capacity-limited.
* Fusion anomaly: tf_all_camprob is BELOW tf_image_camprob at every small size (-4.7/-3.1/-1.2 pt), equal at full size. Adding beam+GPS to the camera never helps on S9. This is a recipe/model symptom or "no extra information"; the tests below separate them.

## 6. Ranked hypotheses and cheapest tests (exploratory; each gain claimed only vs a matched control)

1. The 54-57% S9 top-1 is mostly a label-noise/information ceiling, not a model limit. Support: arch-invariant (tf = lstm), loss-invariant (hard/LS/soft), within-1 dB 94-97%, 28% of frames with a 0.1 dB tie. Test (no training): re-score the saved OOF frames (`outputs/crossval/rescored_*_frames.npz`) with tolerance metrics (top-1 within 0.25/0.5 dB) and simulate an oracle that knows the true power vector plus 0.3-0.5 dB noise to get its top-1 ceiling (minutes on CPU).
2. Beam-history models are data/regularisation-limited (overfit from epoch ~8-20; S31 budget at grid floor; curve unsaturated). Test: tf_beam with dropout 0.3, wd 1e-2, or d=32/2 layers, plus a grid extended downward {3,5,10,20,40}, on S31 and S32 vs existing tf_beam; paired pass-bootstrap on link dB and within-1 dB (~15 min per arm on S31).
3. Free beam embedding ignores adjacency though 91% of steps move <=3 beams. Test: tf_beam with extra channels (beam/63, delta from previous step) or a fixed sinusoidal-of-index embedding; same grid and folds. Expect the largest effect on S32-S34 and S9 n12/n25.
4. GPS is information-limited alone but its complement to beam history is untested (pass-specific offset, autocorr 0.68). Test: add `tf_beam_gps` to CONFIGS (one line) and run S9 + S31 vs tf_beam and tf_gps; optionally a feature "bearing-predicted beam minus observed beam".
5. Fused models do not exploit extra modalities (tf_all_camprob <= tf_image_camprob at n12-n50): modality competition. Test: modality-token dropout (p=0.3) on tf_all_camprob vs the same model without it, S9 n12/n25. The gated model already recovers camera level (57.4).
6. Small-data arms are step-starved (n12 camera at grid top 80 in 5/5 folds, 4 steps/epoch). Test: express the grid in optimizer steps (160/320/640) and rerun n12 camera and tf_beam; this tells whether "camera lead is largest at small data" is partly a recipe effect.
7. Sequence length 8 untested. Test: `--seq-len 4/8/16` on tf_beam, S9 and S31 (one flag).
8. Raw capacity is not limiting (158k fits train to loss 0.64; LSTM 244k identical). Lowest priority; width 32/128 only inside (2).

Verdict: logs and probes do not support "the model is too small". They support (i) a label-noise ceiling on top-1, (ii) overfitting/data-limitation for history-based models, (iii) an information limit for GPS and camera that recipe changes on the same inputs will not fix, and (iv) a modest, specific recipe issue in fusion and small-data step budgets that can distort modality comparisons.
