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

```powershell
cd C:\5G-Beam-Management
.\scripts\demo.ps1          # viewer on 8791, Scenario 9 service on 8000, Scenario 31 service on 8001
```

The **Service** field follows the scenario automatically: 8000 for Scenario 9, 8001 for Scenario 31.

## What to show (about 5 minutes)

| Step | Action | What to say |
|---|---|---|
| 1 | Scenario 9, pass 55 (43 of 43 frames scored), strategy **Union hybrid** (selected by default). Press **Play**. | "Camera, LiDAR and radar are context only. The model sees beam history and GPS. Each frame it measures 3 of 64 beams: the tracker's beam plus the model's top 2." |
| 2 | Point at the summary on the right. | "On this drive it measures about 7% of a full sweep, so it saves about 93%, for a mean loss of about 0.04 dB." |
| 3 | Click **Fine-tuned, top 1 only (fails in closed loop)**. | "The same model trusted with one beam: this is exposure bias. It feeds on its own mistakes. That is why the deployed policy sweeps 3." |
| 4 | Click **Hold + local sweep (K=3)**. | "The no-learning baseline at the same cost. This is the control that every gain is measured against." |
| 5 | Press **Stream drive to service**. | "Now the same drive is streamed frame by frame to the deployed service: an INT8 ONNX model behind a per-UE HTTP API, with its life-cycle sidecar checked at start-up." |
| 6 | When it finishes, read the status line. | "Round trip about 10 ms, about 2 ms inside the service, and the same served beam as the offline replay on all but one or two frames." |
| 7 | Optional: Scenario 31, pass 42, then **Stream drive to service** again. | "A second site, a different base station, its own calibrated service. Grey squares are frames with no usable link, so they are not scored." Be honest if asked: at this site the simple baseline is already good (0.67 dB at K=3), so the gain here is small; Scenario 9 is where the baseline breaks down. |

Avoid **Scenario 31 pass 23**. Only 4 of its 148 frames have a usable link, so its numbers look empty.

## If something goes wrong

| Symptom | Fix |
|---|---|
| "No service at …" | A service is not running. Run `.\scripts\demo.ps1` again; it starts only what is missing. |
| "The service runs scenario …" | Another program is on port 8000 or 8001. Run `.\scripts\demo.ps1 -Stop`, close it, and start again. |
| Page looks old or a button is missing | Press Ctrl+F5. |
| Map is grey or plain | No internet. This is expected; the metric map is correct. |
| Services will not start at all | Run `.\scripts\demo.ps1 -Static`. Replay mode (steps 1–4) needs no service. |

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

Fixed during this test: live mode failed on every Scenario 31 drive. Scenario 31 writes frame times as
`HH:MM:SS-microseconds` where Scenario 9 writes `HH-MM-SS-milliseconds`, and the page parsed only the second form.
