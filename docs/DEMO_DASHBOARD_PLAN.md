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
| Range-Doppler map | the same raw radar cubes, with an FFT across chirps instead of antennas (`load_radar_cube` in `scripts/extract_radar_features.py`) | **to compute** |
| LiDAR, Scenario 9 | `unit1/lidar_data/Lidar_data_*.mat` (5,964 files) plus `unit1/lidar_SCR_data` | on disk; format not yet inspected |
| LiDAR, Scenario 31 | `unit1/lidar_data/*.ply` (ASCII, 3D) | on disk; render as a rotatable 3D point cloud |
| Map | an open tile source with attribution, plus GPS from `unit1/GPS_data` (base station) and `unit2` (user) | to build |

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
