# Demo dashboard plan

Agreed with the user on 2026-11-04. The user's request: a multimodal viewer with beam power, LiDAR, range-angle map and range-Doppler map, like the DeepSense 6G scenario viewer, "or something even better when the project is full and final".

This is the target for the final demo (the "demo" item in the plan). Refer to it before building any demo or visualisation work.

## Reference

DeepSense 6G's viewer, as seen in the user's screenshot of 2026-11-04:
- A top bar for data selection: a sample slider, sample and sequence steppers, and Play / Pause / Stop.
- A camera image panel and a satellite image panel, with markers for the base station and the user and the line of the link between them.
- Four bottom panels:
  - beam power, as a bar chart of 64 beams;
  - LiDAR, as a 2D scan (samples against angle);
  - a range-angle map;
  - a range-Doppler map.

That viewer shows raw data only. Ours must also show what the model decided and why.

**Do not copy** the Wireless Intelligence Lab or DeepSense layout pixel for pixel, or their logos or branding. Use our own design, and credit "data: DeepSense 6G (Alkhateeb et al.)".

## Panels: raw data (parity with the reference)

| Panel | Source | Status |
|---|---|---|
| Camera image | `unit1/camera_data` in Scenario 9 and Scenario 31 | on disk |
| Beam power (64 beams) | `unit1/mmWave_data`, loaded by `DeepSense6GBeamDataset.powers` | on disk |
| Range-angle map | `data/processed/deepsense6g/scenario{9,31}_radar_ra64_r128.npy`; raw cubes in `unit1/radar_data` | computed (128 range × 64 angle) |
| Range-Doppler map | the same raw radar cubes, `range_velocity_map` in `src/beammgmt/data/radar.py` (no clutter removal, so the static scene is the zero-Doppler line) | exported |
| LiDAR, Scenario 9 | `unit1/lidar_data/Lidar_data_*.mat` (5,964 files): key `data`, rows of (range m, angle rad), a 360° 2D scan, 0 = no return; plus `unit1/lidar_SCR_data` (same format, fewer points, narrower angles; what "SCR" means is not yet confirmed from DeepSense's docs) | exported |
| LiDAR, Scenario 31 | `unit1/lidar_data/*.ply` (ASCII, 3D) | on disk; render as a rotatable 3D point cloud |
| Map | Leaflet 1.9.4 (cdnjs) with Esri World Imagery, plus GPS for the base station and the user; offline it falls back to a metric plot | built |

Radar facts for axis labels:
- Range per bin: 0.249 m in Scenario 9; about 0.51 m measured in Scenario 31 (0.453 m in theory).
- Raw cube shape in Scenario 31: 4 receive antennas × 256 samples × 250 chirps, complex64.

## Panels: beyond the reference (what makes it better)

1. **Prediction overlay on beam power.** Show the true best beam, the model's top 3 with their probabilities, and the loss in dB for that frame. The loss in dB is the L1-RSRP difference from 3GPP TR 38.843.
2. **Beam direction drawn on every view.**
   - The predicted beam as a cone on the map.
   - A line on the range-angle map.
   - A wedge on the camera image.
   - This is justified by the radar calibration: in Scenario 9, the peak radar angle tracks the beam index with Spearman 0.93.
3. **Look-ahead track.** Show predictions 1 to 5 steps ahead as a path, so the model visibly anticipates the user's motion.
4. **Which input mattered.** For each frame, show side by side what each model predicts: beam history only, camera, radar, and all inputs. This makes the radar and soft-label results visible.
5. **Measurement savings (BM-Case1).**
   - Highlight the measured Set B beams (for example 8 of 64).
   - Overlay the 64-beam profile that `SpatialMLP` rebuilds against the true profile.
   - Keep a running count of measurements saved against a full sweep.
6. **Timeline strip.** Colour each frame by its outcome (top-1 correct, within 1 dB, or a miss), and allow clicking to jump to failures.
7. **Scenario switcher.** Scenario 9, Scenario 31, and the DT31 digital twin shown beside the matching real frame (sim against real).

Possible extras, if time allows:
- A short exported clip (GIF or MP4) of one pass for the report and slides.
- Statistics for each pass in a side drawer.

## Architecture (recommended)

- **Static web page with precomputed predictions** as the default.
  - An export script writes, for each pass, a compact bundle:
    - JSON for beam power, predictions, probabilities, losses and set B;
    - downscaled JPEG frames;
    - PNGs or quantised arrays for the radar and LiDAR maps.
  - The bundle comes from the **final cross-validation models**: each frame is predicted by the model of the fold where it was in the **validation** set, so nothing shown is a training-set prediction.
  - The page runs offline on any laptop with no GPU, which makes it safe for the viva.
- **Optional live mode**: a small local server that runs a checkpoint on the selected window.
- Follow the project's normal web conventions:
  - Pin every library version.
  - Support dark and light themes.
  - Make it work at laptop and projector widths.

## Sequencing

1. **Now, on the CPU, without disturbing the GPU queue:**
   - the raw-data panels;
   - range-Doppler extraction;
   - the Scenario 9 LiDAR loader;
   - the map panel;
   - the export format.
2. **After the final results land:**
   - the camera fix (OOF cross-validation);
   - the Scenario 31 cross-validation;
   - the 3D LiDAR encoder;
   - the DT31 sim-to-real comparison.

   Then add the prediction layers (items 1 to 6) from the final checkpoints.
3. **Last:** the scenario switcher with DT31, the polish, and the exported clip for the report.

## Related files

- `docs/demo_mockup.html`: the earlier mockup. The local radar/LiDAR variant was reverted on 2026-11-04 and a backup kept in `outputs/demo_mockup_local_radar_lidar_backup.html`. Treat it as a starting point only; this plan supersedes it.
- `SESSION_HANDOFF_20261104.md`: the current project state.

## Status and how to run (2026-11-05)

**Stage 1 (raw-data panels) is built and checked in Chrome.** Files:
- `scripts/export_demo_bundle.py` writes the bundle to `demo/data/` (gitignored). The default is 6 passes of Scenario 9 and 4 of Scenario 31: 113 MB, about 90 s on the CPU. Use `--scenarios` and `--passes` to choose others.
- `demo/index.html`, `demo/style.css` and `demo/app.js` make up the page. There is no build step and no framework. Leaflet is the only external script.
- `tests/test_demo_export.py` holds 4 tests: LiDAR polar to x/y, the `.ply` reader with crop and subsample, pass picking, and quantisation.

To run it:

```
python scripts/export_demo_bundle.py
python -m http.server 8791 --bind 127.0.0.1 -d demo   # open http://127.0.0.1:8791/
```

**Use port 8791, not 8765.** Another local project left a service worker on `127.0.0.1:8765` that hijacks requests, so the page silently loads that project's `app.js`. Leave that worker alone; it belongs to the other project.

What is in the page now:
- the camera;
- a satellite map with the base station, the pass trail, the user, and the link line;
- beam power in dB relative to the best beam, with a linear toggle and the best beam highlighted in its 1-based published index;
- LiDAR: Scenario 9 as a top-down 2D view with an SCR overlay toggle, and Scenario 31 as a 3D orbit view (drag to orbit, scroll to zoom, colour = height, 8k points subsampled within 80 m);
- the range-angle map, with angle ticks at sin θ = (k − 32)/32;
- the range-Doppler map, in m/s for Scenario 9 and in bins for Scenario 31;
- playback at 0.5× to 4×, and keyboard control (space, left and right arrows);
- dark and light themes;
- on screens at least 1101 px wide and 600 px tall, the whole page fits one view.

Display ranges: 30 m for Scenario 9, where users are 9–15 m away; 90 m for Scenario 31, where users reach 85 m.

Sanity checks seen in the viewer:
- Scenario 9, pass 1: the radar range of the car matches its GPS distance (frame 1: radar about 14 m, GPS 13.3 m, at about −30°; frame 23: radar about 10 m, GPS 9.1 m, at about 0°).
- Scenario 31, pass 2, frame 61: radar about 37 m, GPS 35.3 m. This is consistent with 0.51 m per bin.
- The best beam moves from 2 (car at about −30°) to 37 (car at about 0°). The beam index runs across the field of view, which the beam-cone overlay will need. Fit the exact beam-to-angle mapping from the data before drawing cones.

Not yet checked: the phone-width layout (`resize_window` does not work in this environment), and vendoring Leaflet for fully offline use in the viva.

Stage 2 (prediction layers) is next, once the final cross-validation results land.

## Status (2026-11-09): stage 2, the prediction layer from E5

* **Source:** `scripts/export_demo_predictions.py`, run after `export_demo_bundle.py`, takes about a minute on
  the CPU.
  * It replays every bundle pass that is an E4/E5 **test** drive, exactly as E5 does: the history is the
    beams the strategy itself served, INT8 seed-0 models, lag 1 frame. It writes `pred.json` beside the
    pass.
  * Passes used to calibrate or fine-tune the model are marked in the manifest and show no predictions.
  * In the default bundle, Scenario 9 pass 1 and Scenario 31 pass 2 are such passes. The other 8 passes are
    test drives.
  * Per-frame losses average exactly to the replay's own totals (checked on all 8 drives).
* **Strategies** (chips in the new "Beam decision" panel):
  * hold + local sweep at K=3 (the baseline);
  * the model trained on 7 other sites, top 3;
  * the model fine-tuned on 2 passes, top 3 (the recommended recipe);
  * the fine-tuned model with adaptive K and fallback.
* **Shown:**
  * the model's top 3 with probabilities;
  * the beams measured, shaded blue on the beam-power chart;
  * the served beam (▼) against the true best;
  * the frame's dB loss;
  * any full-sweep fallback and its reason;
  * a clickable timeline of the drive coloured by loss (≤ 0.5 dB, ≤ 3 dB, > 3 dB, no link; underline =
    fallback);
  * totals for the drive: beams measured, saving, mean loss and outage, with the baseline beside them.
* **Checked in Chrome** at 1536 px, in the dark and light themes, on Scenario 9 pass 28.
  * On one frame, hold + local served beam 16 against a true best of 26 (5.19 dB). The fine-tuned model swept
    22, 23 and 26 and served 26 (0 dB).
  * Over the drive: 0.03 dB against 5.81 dB, both measuring 6.8% of the beams.
* **Beam-direction cones on the map (added 2026-11-09).**
  * The served beam is drawn as a filled blue cone, and the true best beam as an orange outline.
  * Each beam index is converted to a bearing by inverting the scenario's own E2b first-pass calibration:
    bearing = θ + asin((beam − b)/a).
  * Check, printed on the map: the true best beam's direction against the user's GPS bearing has a median
    error of 1.1-2.7° on the S31 drives and 4.5-17° on the S9 drives. S9 users pass only 9-15 m from the base
    station, so GPS error becomes a large angle.
  * The cone width (±1.5°) is about one codebook step. It is not a measured beam pattern.
  * The offline metric plot draws the same cones.
* **Decided against:**
  * **Vendoring Leaflet.** Offline, the CDN script fails and the page falls back to its own metre-scale canvas,
    which still shows the drive and the cones. A vendored Leaflet would show a blank tile map, because the
    satellite tiles need the internet.
  * **Look-ahead track.** Each v2 model predicts one fixed horizon (Δ = 0.1 s here), so there are no 1-5-step
    predictions to draw without training new models.
* **Still open:**
  * cones on the camera and range-angle views, which need a camera and radar calibration;
  * the per-modality comparison (the v2 models use beam + GPS only);
  * the BM-Case1 Set-B overlay and the DT31 switcher, both v1 material;
  * a phone-width check (`resize_window` does not work in this environment).

## Post-review fixes (2026-11-09, docs/v2/REVIEW_20261109.md)

* Load race fixed (a sequence token: only the latest pass/scenario load writes state); selects are blurred after a
  change so the arrow keys step frames. Labels come from the loaded pass, not the dropdown.
* Opens on the first test drive, mid-drive, on a scored frame. Pass options say "test drive" or "calibration /
  fine-tune".
* No-link frames: "not scored", with the SNR; cones hidden. Totals show "n of N frames scored" and flag drives with
  fewer than 20 (S31 pass 23 has 4).
* `export_demo_predictions.py` adds hold + local K=5, fine-tuned K=1 (the closed-loop failure), per-frame SNR above
  the noise floor, per-drive summaries for seeds 0/1/2, and the site's hierarchical 8+8 reference (E2b, open loop,
  emulated wide beams).
* Map: beam sectors of +/- the drive's median calibration error (4.5-17 deg at S9), labelled approximate; scale bar;
  falls back to the canvas map when tiles fail.
* Title "Beam + GPS predictor"; camera, LiDAR and radar panels say "context only, not a model input".
* Projector: the one-view layout needs >= 860 px height; shorter screens scroll with full-size charts.
* Colour-blind-safe outcome colours, link/outage definitions, "replayed offline (seed 0 of 3)", frame-skipping
  playback, theme refreshes the map colours, unmeasured bars labelled as reference.
