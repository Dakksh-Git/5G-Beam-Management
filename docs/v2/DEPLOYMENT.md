# Deployment readiness (charter phase 4)

Code: `src/beammgmt/v2/deploy/` (policy, inputs, runtime, export, replay, monitor, service). Scripts:
`scripts/v2_export.py`, `scripts/v2_deploy_replay.py`, `scripts/v2_serve.py`. Tests: `tests/v2/test_deploy_*.py`.
Install the extras with `pip install -e ".[serve,dev]"`.

> **All numbers below are engineering measurements on an UNTUNED, small-budget model** (S34, Delta = 0.1 s,
> fold 0 of the E1 fold plan, 8 CPU epochs, one seed, no budget selection). They are not accuracy results and
> must not be quoted as such. The weights are not committed (`outputs/` is git-ignored); regenerate with
> `python scripts/v2_export.py` (about 50 s on CPU).

## 1. Export (ONNX, dynamic INT8)

`export_onnx`: torch legacy exporter, opset 17, dynamic batch axis on every input and on the logits (the fused
`TransformerEncoderLayer` fast path is switched off for the export because it has no ONNX symbolic).
`quantize_int8`: onnxruntime `quantize_dynamic`, QInt8 weights; the attention score MatMuls have no constant
operand and stay FP32.

ONNX inputs: `beam` (B, 8) int64 and/or `gps` (B, 8, 18) float32 (the v1 `geo_features` of the causal positions);
output `logits` (B, 64). `inputs.build_model_inputs` builds both from a raw observation history exactly as
`pipeline.features.build_inputs` does for training (same pad rule).

| model | params | FLOPs / inference (batch 1) | FP32 size | INT8 size |
|---|---|---|---|---|
| tf_gps | 159,872 | 2.75 M | 736 KB | 320 KB |
| tf_beam_gps | 164,032 | 5.11 M | 754 KB | 328 KB |

FLOPs are `torch.utils.flop_counter` totals (2 x MACs of matmuls and attention; LayerNorm, softmax and GELU are
not counted).

**Parity.** ONNX FP32 vs PyTorch, 959 held-out windows: max |logit difference| 2.4e-6 (both models).

**INT8 vs FP32 on the same held-out windows** (959 frames; the reference is the FP32 ONNX model):

| model | max abs logit diff | top-1 agreement | FP32 top-1 inside INT8 top-3 / top-8 | mean overlap of top-8 sets |
|---|---|---|---|---|
| tf_gps | 0.111 | 98.9 % | 100 % / 100 % | 99.4 % |
| tf_beam_gps | 0.128 | 99.6 % | 100 % / 100 % | 99.6 % |

Held-out top-1 / top-3 / top-8 hit rate of the true best beam: tf_gps 0.456 / 0.840 / 0.969 (FP32) and identical
to three decimals for INT8; tf_beam_gps 0.465 / 0.840 / 0.970 (FP32), 0.465 / 0.839 / 0.970 (INT8).

**CPU latency** (onnxruntime CPU provider, `session.run` wall clock, 300 iterations after 30 warm-up, windows
cycled from the held-out set). Measured on a shared workstation while an unrelated GPU experiment was running,
so treat the tails as upper-ish bounds. ms, p50 / p95 / p99:

| model | precision | threads | batch 1 | batch 64 |
|---|---|---|---|---|
| tf_gps | FP32 | 1 | 0.30 / 0.65 / 0.88 | 4.71 / 6.96 / 7.94 |
| tf_gps | INT8 | 1 | 0.27 / 0.32 / 0.44 | 3.61 / 5.07 / 5.59 |
| tf_gps | FP32 | 4 | 0.40 / 0.46 / 0.51 | 4.16 / 5.42 / 6.01 |
| tf_gps | INT8 | 4 | 0.40 / 0.46 / 0.53 | 3.67 / 4.57 / 5.51 |
| tf_beam_gps | FP32 | 1 | 0.34 / 0.52 / 0.74 | 8.54 / 11.4 / 13.2 |
| tf_beam_gps | INT8 | 1 | 0.33 / 0.61 / 0.76 | 6.68 / 9.68 / 10.8 |
| tf_beam_gps | FP32 | 4 | 0.42 / 0.51 / 0.64 | 6.49 / 8.52 / 9.26 |
| tf_beam_gps | INT8 | 4 | 0.48 / 0.73 / 1.11 | 5.67 / 6.80 / 8.14 |

Reading: at batch 1 the model is far below a 10 Hz frame period (about 100 ms) with either precision; INT8 gives
2.3x smaller files and about 1.3x faster batch inference, but at batch 1 it is within noise of FP32 (the models
are tiny, so dispatch overhead dominates). Extra threads do not help at batch 1. Process memory was not measured.
Raw JSON: `outputs/v2/deploy/export_report.json`.

## 2. Confidence policy and safe fallback (`policy.py`)

Pure functions. `decide(scores, cfg, invalid_reason, force_reason)` returns the beams to sweep:

* adaptive: the smallest K whose cumulative softmax mass is >= `mass`, clipped to `[k_min, k_max]`, the K
  best-scored beams, best first;
* FULL sweep (all 64, ordered by score when the scores are usable) when the top-1 probability is below
  `min_conf` (`low_confidence`), the scores are non-finite or mis-shaped (`bad_scores`), or `force_reason` is set
  (the drift monitor uses `drift`).

`validate_inputs` returns a reason (`no_history`, `history_too_long`, `bad_beam`, `gps_shape`, `bad_gps`,
`no_gps_fix`, `gps_stale`) for empty or too-long history, beam ids that are not integers in [0, 64), mismatched or
non-finite GPS of a valid fix, no fix at all, a newest frame without a fix, or a newest fix older than
`max_gps_age_s` (0.5 s). **Guarantee, tested over many garbage-confident score vectors: any invalid or forced
input yields the full 64-beam sweep, never a partial one.** The HTTP service applies the same rule to any JSON body.

Defaults: `mass` 0.9, `k_max` 16, `min_conf` 0.15, temperature 1. These are placeholders, not tuned.

## 3. Closed-loop replay (`replay.py`)

Frame by frame, the strategy sees only the beams it SERVED earlier (best of the beams it actually swept, never the
genie best), the causal GPS and time (history ends `lag` = 1 frame before the served frame, i.e. the S34
Delta = 0.1 s case; at most 9 frames within 1 s). It measures only the swept beams and serves the best of them, so
a wrong sweep corrupts the next input and errors compound. Per drive: mean overhead (swept / 64), mean dB loss vs
the oracle best beam and outage fraction (served-beam SNR < 3 dB) over link frames, fallbacks (scheduled
`refresh` sweeps counted apart). First frame of a drive has no history and is a full sweep for every strategy.

Held-out S34 drives of fold 0 (7 passes, 1,046 frames; the models never trained on them), INT8 models.
`A` = (mass 0.9, k_max 16, min_conf 0.15), `B` = (0.95, 24, 0.10), `C` = (0.8, 8, 0.25).
Operating points were fixed in advance and not tuned:

| strategy | overhead | loss (dB) | outage | fallbacks |
|---|---|---|---|---|
| full sweep | 1.000 | 0.00 | 0.000 | 0 |
| sample-and-hold (K = 1) | 0.022 | 2.54 | 0.521 | 7 |
| hold + local, n = 2 (K = 5) | 0.084 | 0.01 | 0.002 | 7 |
| hold + local n = 2, refresh / 20 | 0.127 | 0.04 | 0.002 | 7 (+49 refreshes) |
| tf_gps adaptive A | 0.235 | 0.00 | 0.002 | 78 |
| tf_gps adaptive B | 0.349 | 0.00 | 0.002 | 8 |
| tf_gps adaptive C | 0.357 | 0.01 | 0.002 | 321 |
| tf_beam_gps adaptive A | 0.198 | 0.00 | 0.002 | 41 |
| tf_beam_gps adaptive B | 0.340 | 0.00 | 0.001 | 11 |
| tf_beam_gps adaptive C | 0.250 | 0.01 | 0.002 | 203 |
| tf_beam_gps adaptive A + refresh / 20 | 0.234 | 0.00 | 0.001 | 38 (+49) |

Findings (S34, one fold, one untuned seed; descriptive only):

* Sample-and-hold is stuck in closed loop (it never re-measures any other beam): 2.5 dB loss, 52 % outage.
  Hold + local with n = 2 follows the vehicle at 8.4 % overhead with essentially zero loss on this site.
* The untuned learned policy is NOT cheaper than hold + local here: 20 to 36 % overhead at near-zero loss, because
  the weak model is often unsure (many `low_confidence` fallbacks to the full sweep) and, when sure, sweeps
  K up to 16. This is a statement about an 8-epoch model on S34, not about the E1 models, and hold + local is the
  baseline the charter requires a learned model to beat at equal K.
* The outage floor (0.001 to 0.002) is the same for every strategy that is not a full sweep, i.e. frames whose
  best beam is itself marginal; the full sweep has none by construction.
* Scheduled refreshes cost overhead but bound how long a compounding error can last.

Raw JSON (including per-drive rows): `outputs/v2/deploy/replay_report.json`.

## 4. Drift monitor (`monitor.py`)

Named scalar streams (inputs: `range_m`, `step_m`; outputs: `confidence`; feedback: `loss_db`, the dB gap between
the model's top-1 and the best SWEPT beam, observable without an oracle) are compared over a sliding window with a
reference (set explicitly, e.g. from training windows, or the stream's first `reference_size` samples). Statistics:
PSI on reference-quantile bins (flag at 0.25 by default) and the two-sample KS statistic and p-value (reported, not
used for the flag since consecutive frames are autocorrelated). `loss_db` is also flagged one-sidedly when its
window mean rises more than `loss_margin_db` above the reference. The flag has hysteresis (clears after
`recovery` consecutive checks below half the threshold) and forces the full-sweep fallback (`reason: drift`).
`flag_streams` restricts which streams may raise the flag.

Finding from the replay: PSI of `range_m` and `step_m` against the pooled training distribution **false-alarms**
on 300-frame windows (a pass is non-stationary in range, and vehicle speed differs between passes), latching the
fallback for most of the run (overhead 0.65 to 0.67 with the inputs flagged versus 0.20 to 0.24 without). In the
shipped replay the monitor therefore flags on `loss_db` only (no alarm on these healthy drives: results identical
to the unmonitored policy) and reports the input PSIs. Input-feature drift on this task needs windows spanning many
passes or a conditional reference (e.g. PSI of speed within range bands); not done here. The synthetic drift,
hysteresis and one-sided-loss behaviour are covered by `tests/v2/test_deploy_monitor.py`.

## 5. Service (`service.py`, `scripts/v2_serve.py`)

```
python scripts/v2_serve.py --model outputs/v2/e5/models/S34/ft_2_seed0.int8.onnx --scenario S34 --port 8000
```

* `POST /predict` body `{"beams": [...], "positions": [[e, n], ...], "gps_valid": [...], "gps_age_s": 0.05}`
  (history oldest first, at most 9 entries, served beams, metres east/north of the BS; for a GPS model the
  service rotates them to the scenario's calibrated boresight, so start it with `--scenario <id>`) returns
  `{"beams": [ranked beams to sweep], "k", "confidence", "fallback", "reason", "latency_ms"}`. Any malformed body
  gives HTTP 200 with the full sweep, `fallback: true` and a reason.
* `POST /feedback` `{"top1": 3, "swept": {"3": 1.2e-6, "4": 3.0e-6}}` (linear power of the swept beams) updates the
  monitor's realised-loss stream.
* `GET /health` model name, ONNX inputs, drift flag. `GET /metrics` request / fallback counts and reasons,
  histogram of K, cumulative latency histogram (ms buckets), drift snapshot (PSI, KS, means per stream).

The beam-only models are served with `requires_gps=False` (detected from the ONNX inputs by `v2_serve.py`).

### Docker (CPU)

The repo `Dockerfile` builds a CPU image with the `dev` and `serve` extras. Data and outputs are not copied in;
models are mounted read-only.

```
docker build -t beammgmt:v2 .
docker run --rm beammgmt:v2                                   # no-data test suite
docker run --rm -p 8000:8000 -v "<repo>/outputs/v2/e5/models:/models:ro" beammgmt:v2 \
    python scripts/v2_serve.py --model /models/S34/ft_2_seed0.int8.onnx --scenario S34 --host 0.0.0.0 --port 8000
```

Checked 2026-11-09 with Docker Desktop 4.98 (engine 29.9.2, WSL 2):
* the image builds (2.6 GB); the no-data suite passes inside it (315 passed, 6 skipped: raw-data tests);
* `torch` is pinned to 2.6.0, the version behind the committed results. With an unpinned torch (2.15) the E3
  bit-identity test failed, because the training numerics changed;
* the service, run in the container with `S34/ft_2_seed0.int8.onnx` mounted and `--monitor loss`, answered
  `/health`, `/predict` (K=3, about 4 ms), a malformed body (full sweep, reason `no_history`), `/feedback` and
  `/metrics`.

## 6. Limitations

* **Drift monitor: off by default since 2026-11-09 (E6, `experiments/E6_drift_monitor.md`).**
  * On healthy drives the PSI monitor below latched on the realised loss. With a fine-tuned model in E5, the
    overhead was about 0.6 at tempe_s31.
  * E6 did not validate a replacement. Its stand-in "broken" models had been trained on the site's own
    drives.
  * `create_app` therefore takes no monitor unless one is passed. `v2_serve.py --monitor loss` (the E6
    LossMonitor) or `--monitor psi` turns one on.
  * **Update (E6b, `experiments/E6b_monitor_fault.md`):** against a simulated 30° array rotation, the LossMonitor
    cut the loss at 6 of 8 sites, which meets the pre-registered rule. `--monitor loss` is therefore the
    recommended opt-in. It is partial, and adds 13-19 pp of overhead while active. The PSI monitor stays
    unvalidated.
  * The confidence fallback (`min_conf`) and the input-validation fallbacks are unaffected.

* **Fixed 2026-11-09** (found by the E5 parity check): the replay history used to drop the frame before the 1 s
  window. The oldest step's displacement was then 0, whereas training takes it from the previous frame of the
  pass. It now passes that frame as `lead`, with the training window's 1e-9 s edge tolerance. Inputs now match
  the training windows exactly at all 8 E2b sites. At 10 Hz sites such as S34 nothing changed, because the
  extra frame was already inside the window. The S34 numbers above predate the fix.

* Untuned 8-epoch models on one fold of one site; the export/latency/parity numbers are properties of the
  architecture and runtime, the replay numbers are only a demonstration of the simulator.
* The replay feeds the served beam as the beam history, whereas the models were trained on argmax beams
  (open-loop); no closed-loop fine-tuning. Delta = 0.1 s only (lag 1 frame).
* Replay and outage use the logged, already-sanitised power vectors; there is no measurement noise, beam-switch
  cost, or latency model, and a swept-beam power is assumed exact.
* The service holds one global monitor (not per-client) and keeps state in memory; there is no authentication,
  batching or model hot-swap. `max_gps_age_s` is the client's responsibility to report.
* INT8 is dynamic weight quantisation only (no static calibration); attention score MatMuls remain FP32. Memory
  footprint and ARM/edge latency were not measured.
