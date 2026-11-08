"""Beam index vs bearing fit per scenario (see docs/v2/notes/beam_orientation.md).

best beam = a * sin(bearing - theta) + b on link frames with a valid GPS fix, theta = circular-mean bearing of the
traffic at that scenario; boresight estimate = theta + asin((31.5 - b) / a).
Usage: python scripts/v2_beam_orientation.py S1 S2 ...   (data root: env BEAMMGMT_DATA_ROOT)
"""
import sys

import numpy as np

from beammgmt.v2.data.table import load_scenario


def fit(scenario_id: str) -> dict[str, float]:
    t = load_scenario(scenario_id)
    m = t.link & t.gps_valid
    all_frames = bool(m.sum() < 50)  # S35 has no link frames under the 3 dB rule: fall back to every frame with a GPS fix
    if all_frames:
        m = t.gps_valid & (t.powers.max(axis=1) > 0)
    brg = t.bearing_rad[m]
    y = t.beam[m].astype(np.float64)
    theta = float(np.arctan2(np.sin(brg).mean(), np.cos(brg).mean()))
    x = np.sin(brg - theta)
    a, b = np.polyfit(x, y, 1)
    res = y - (a * x + b)
    r2 = 1.0 - float((res**2).sum() / ((y - y.mean()) ** 2).sum())
    s = (31.5 - b) / a
    bore = (np.degrees(theta + np.arcsin(np.clip(s, -1, 1)))) % 360.0
    return {"a": float(a), "b": float(b), "r2": r2, "rmse": float(np.sqrt((res**2).mean())), "theta_deg": float(np.degrees(theta) % 360),
            "boresight_deg": float(bore), "n_frames": int(m.sum()), "all_frames_fallback": float(all_frames), "bearing_span_deg": float(np.degrees(np.ptp((brg - theta + np.pi) % (2 * np.pi) - np.pi)))}


if __name__ == "__main__":
    print("| Scenario | a | b | R2 | RMSE | boresight deg | mean traffic bearing deg | frames | bearing span deg |")
    for sid in sys.argv[1:]:
        f = fit(sid)
        print(f"| {sid} | {f['a']:+.1f} | {f['b']:.1f} | {f['r2']:.3f} | {f['rmse']:.1f} | {f['boresight_deg']:.0f} | {f['theta_deg']:.0f} | {f['n_frames']} | {f['bearing_span_deg']:.0f} |{' all-frames fallback (no link frames)' if f['all_frames_fallback'] else ''}")
