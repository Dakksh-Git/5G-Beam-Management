# Demo runbook (viva day)

A five-minute live demonstration of the beam-management system on held-out DeepSense 6G test drives.
Tested end to end on 2026-11-10 (results at the bottom).

## Before the viva (the day before, on the laptop you will present from)

1. `git pull` on branch `v2`. Check that `.venv` exists and that `demo/data` is present (about 113 MB).
2. From PowerShell in the repository root: `.\scripts\demo.ps1`. It should print three "ready" lines, and the browser
   opens `http://127.0.0.1:8791`.
3. Press **Ctrl+F5** once, so the browser does not keep an old copy of the page.
4. Do one dry run of the script below, then `.\scripts\demo.ps1 -Stop`.
5. Plug in the charger. Turn off sleep and notifications.

No internet is needed. Without it the satellite map is replaced by a plain metric map: base station at the origin,
north up. Everything else is local.

## On the day

Double-click **`Start-Demo.cmd`** in the repository root. It starts the viewer on 8791, the Scenario 9 service on 8000
and the Scenario 31 service on 8001, checks each one, and opens the demo as a tab in Chrome (the default browser if
Chrome is not installed). **`Stop-Demo.cmd`** stops everything it started.

The same from PowerShell:

```powershell
cd C:\5G-Beam-Management
.\scripts\demo.ps1          # viewer on 8791, Scenario 9 service on 8000, Scenario 31 service on 8001
```

The page opens on Scenario 9, pass 55 (★ in the Drive menu), in the light theme. The Service URL follows the site
automatically: 8000 for Scenario 9, 8001 for Scenario 31. The pill next to **Stream live** shows whether that site's
service is ready.

## The screen

| Area | What it shows |
|---|---|
| Strategy bar | Recommended (the hybrid), No learning (hold ±1, ±2), Model alone (top 3, other sites, adaptive, top 1), Live. Keys 1–8. |
| Timeline | One square per frame, coloured by the selected strategy's loss (green ≤ 0.5 dB, amber ≤ 3 dB, red > 3 dB, grey = no usable link). Click or drag it to move. |
| Camera, map | Context. On the map: the car, the base station, the served beam (white sector) and, for the hybrid, the GPS tracker's beam (orange dashed line). |
| This frame | Which beams were measured and why: orange = the GPS tracker's beam, blue = the model's, grey = not measured. Served and true-best markers, the loss, and who won. |
| This drive | Beams measured, mean loss and outage against the no-learning policy with the same budget; a cost-versus-loss chart of every strategy, with the ones at about 7% of the beams listed in a zoom box. |
| Inside the model (button or M) | The model call inside the hybrid on this frame, from its real weights. **Inputs and output:** the GPS fixes the model received around the base station, and its probability for each of the 64 beams, with the tracker's beam, the beams measured, the served beam and the true best beam. **The network:** the 17 tokens ([CLS], 8 beam, 8 GPS; 0 = newest) through the 3 attention layers into the 64-beam output. *Trace the decision* follows back what the final [CLS] token read (attention rollout) and gives the beam / GPS / [CLS] shares; *All attention* shows every link above 6%; H1–H4 pick one head; click a dot to trace from it. It replaces the main panels like Other sensors; **Main view**, M or Esc goes back. It always shows the hybrid's model, whatever strategy is selected. Frames with a full sweep (frame 1) have no model call. Uses the FP32 copy of the served INT8 model (same top beam on 41 of 42 calls on pass 55). Data from `python scripts/export_demo_nn.py`; Start-Demo prints "Inside the model: data ready". |
| Other sensors (button or S) | LiDAR, range-angle and range-Doppler maps, and the live-service settings. It replaces the main panels (the timeline stays, so the drive still plays); **Main view**, S or Esc goes back. Context only: not model inputs. |
| Compare strategies (button under the timeline, or C) | The timeline becomes one strip per strategy, frame by frame, with each one's mean loss on the right. Click a name to select it; hover a cell for that frame's loss. Step 6 of the guided demo turns it on. |
| Latency chart (live only) | Under the live result line: the round trip of every streamed frame (line) and the time inside the service (grey band), with the medians as labels. Spikes above the scale are marked ▲; hover for the value. |
| Dotted underline | Hover (or Tab to) any dotted term, a strategy chip or a strip name for a one-line explanation: loss, outage, full sweep, scored frame, GPS tracker, the model, exposure bias, round trip and so on. |
| ⤢ on any panel | That panel fills the screen (the browser goes full screen too), with the playback controls and timeline docked underneath; the beam chart, the drive panel and the map also get the strategy chips and Stream live. Space and ←/→ work too; Esc or the button restores it. Changing guided step restores the normal view. |

## What to show: the guided demo (about 5 minutes)

Press **Guided demo** (or G). **Page Down** advances and **Page Up** goes back, so a presentation clicker works;
Esc leaves. Each step sets the site, drive, strategy and frame itself and shows a one-line caption to talk over.

| Step | What it shows | The point |
|---|---|---|
| 1 | Scenario 9, pass 55, frame 1: a full sweep (no history yet). | The problem: 64 beams, a decision every 0.1 s, measuring all of them costs too much. |
| 2 | A frame where the tracker's beam won although the model ranked it lower. | How the hybrid picks 3 beams: the tracker's beam (orange) plus the model's best two others (blue), serve the strongest. |
| 3 | A frame where a model beam won. | The two cover each other's mistakes. |
| 4 | The drive plays at half speed. | 6.9% of the beams, 0.04 dB mean loss, no outage. |
| 5 | Model top 1. | Exposure bias: the timeline turns red; 3.73 dB loss, 18.6% outage. Hence at least 3 beams. |
| 6 | Hold ±1, the no-learning policy with the same budget; the comparison strips turn on. | 7.40 dB loss, 46.5% outage against 0.04 dB: the beam cannot follow the car. |
| 7 | The cost-versus-loss chart. | Bottom-left is best. Honest caveat on screen: on this drive the model alone is slightly better (0.02 vs 0.04 dB); pooled over 26 drives (E8b) the hybrid is not worse than the model (−0.12 dB) and 0.49 dB better than the tracker. |
| 8 | The drive streamed live to the service; the latency chart fills in frame by frame. | The deployed INT8 ONNX service with a session per car; same beams as the replay (43 of 43), about 12 ms round trip, about 2.5 ms in the service. |
| 9 | Scenario 31, pass 42, streamed live. | A second site with its own calibration. If asked: here the no-learning policy is already good (0.67 dB), so the gain is small; Scenario 9 is where it breaks down. |

Without the guided demo, the same keys work by hand: Space plays, ←/→ step frames, 1–7 pick a strategy, L streams the
drive live. Avoid **Scenario 31 pass 23**: only 4 of its 148 frames have a usable link (the Drive menu marks it
near-empty).

## If something goes wrong

| Symptom | Fix |
|---|---|
| Pill says "no service · replay only" | A service is not running. Run `.\scripts\demo.ps1` again; it starts only what is missing. |
| Pill says "service runs …, not …" | Another program is on port 8000 or 8001. Run `.\scripts\demo.ps1 -Stop`, close it, and start again. |
| Page looks old, blank, or a button is missing | Press Ctrl+F5 (the browser kept an old copy). |
| Map is grey or plain | No internet. This is expected; the metric map is correct. |
| Start-Demo prints "Inside the model: no data yet" | Run `.venv\Scripts\python.exe scripts\export_demo_nn.py` once (about 20 s), then reload the page. The rest of the demo works without it. |
| Services will not start at all | Run `.\scripts\demo.ps1 -Static`. Steps 1–7 need no service; the guided demo says so at step 8. |

Stop everything afterwards with `.\scripts\demo.ps1 -Stop`.

## Why a few frames can differ from the replay

The demo bundle rounds positions to 1 cm and stores the beam powers the page sends back, so a near-tie between two
beams can resolve differently. Each mismatch whose cost was measured below cost 0.1 dB or less.

## Test record (2026-11-10)

| Drive | Live frames matching the offline replay | Round trip p50 / p95 | In-service p50 / p95 |
|---|---|---|---|
| Scenario 9, pass 55 (the one to present) | 43 / 43 | 12.5 / 18.9 ms | 2.25 / 3.71 ms |
| Scenario 9, pass 82 | 39 / 41 (mismatches cost 0.02 and 0.08 dB) | 12.5 / 23.5 ms | 2.51 / 4.02 ms |
| Scenario 9, pass 109 | 42 / 44 | 13.4 / 18.8 ms | 2.85 / 4.11 ms |
| Scenario 31, pass 23 | 146 / 148 (mismatches cost 0.10 and 0.00 dB) | 8.9 / 16.2 ms | 1.43 / 3.51 ms |
| Scenario 31, pass 42 | 110 / 111 (twice: once by hand, once through `demo.ps1`) | 11.1–13.8 / 20.7–30.6 ms | 1.69–2.66 / 3.15–4.23 ms |

Re-run through the redesigned page (guided demo, 2026-11-10): Scenario 9 pass 55 43 / 43, round trip 12.1–12.7 ms
(2.5 ms in the service); Scenario 31 pass 42 110 / 111, 12.4 ms (2.4 ms). The service now also reports which swept
beam came from the GPS tracker (`tracker_beam`), so live mode colours it like the replay.

Fixed during this test: live mode failed on every Scenario 31 drive. Scenario 31 writes frame times as
`HH:MM:SS-microseconds` where Scenario 9 writes `HH-MM-SS-milliseconds`, and the page parsed only the second form.
