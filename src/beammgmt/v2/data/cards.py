"""Per-scenario data cards (JSON + markdown) and the data manifest."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from .registry import get_scenario
from .table import FrameTable, load_scenario, pass_bounds
from .windows import build_windows

HORIZONS_S = (0.1, 0.5, 1.0, 2.0)
TIE_DB = (0.5, 1.0)


def _near_tie_rate(powers: npt.NDArray[Any], link: npt.NDArray[Any], thr_db: float) -> float:
    """Share of link frames whose 2nd-best beam is within thr_db of the best (2nd best must be > 0)."""
    p = np.sort(powers[link], axis=1)
    p1, p2 = p[:, -1], p[:, -2]
    ok = p2 > 0
    gap = np.full(len(p1), np.inf)
    gap[ok] = 10.0 * np.log10(p1[ok] / p2[ok])
    return float((gap <= thr_db).mean()) if len(gap) else float("nan")


def _q(x: npt.NDArray[Any], qs: tuple[int, ...] = (0, 10, 50, 90, 100)) -> dict[str, float]:
    return {f"p{q}": float(v) for q, v in zip(qs, np.percentile(x, qs), strict=True)}


def scenario_card(scenario_id: str, table: FrameTable | None = None) -> dict[str, Any]:
    spec = get_scenario(scenario_id)
    t = table if table is not None else load_scenario(scenario_id)
    meta = t.meta[scenario_id]
    bounds = pass_bounds(t.pass_uid)
    per_pass = np.diff(bounds)
    same = t.pass_uid[1:] == t.pass_uid[:-1]
    dt = np.diff(t.t_s)[same]
    dt_pos = dt[dt > 0]
    med = float(np.median(dt_pos))
    counts = np.bincount(t.beam, minlength=spec.num_beams)
    share = counts / counts.sum()
    nz = share[share > 0]
    top = np.argsort(-counts)[:5]
    link = t.link
    card = {
        "scenario": scenario_id,
        "site": spec.site,
        "site_assumed": spec.site_assumed,
        "site_evidence": spec.site_evidence,
        "ue_loc_column": meta.get("ue_loc_column"),
        "timestamp_resolution": meta.get("timestamp_resolution", "fraction"),
        "published_beam_available": meta.get("published_beam_available", True),
        "testbed": spec.testbed,
        "nominal_hz": spec.nominal_hz,
        "csv": spec.csv,
        "csv_sha256": meta["csv_sha256"],
        "powers_sha256": meta["powers_sha256"],
        "bs_position_latlon": meta["bs_position_latlon"],
        "frames": len(t),
        "passes": int(len(per_pass)),
        "frames_per_pass": {**_q(per_pass), "mean": float(per_pass.mean())},
        "measured_dt_s": {"median": med, "iqr": [float(np.percentile(dt_pos, 25)), float(np.percentile(dt_pos, 75))],
                          "p1": float(np.percentile(dt_pos, 1)), "p99": float(np.percentile(dt_pos, 99)),
                          "max": float(dt.max())},
        "measured_hz": 1.0 / med,
        "noise_floor": meta["noise_floor"],
        "link_fraction": float(link.mean()),
        "near_tie_rate_link_frames": {f"within_{d}_db": _near_tie_rate(t.powers, link, d) for d in TIE_DB},
        "gps": {
            "valid_fraction": float(t.gps_valid.mean()),
            "interpolated_fraction": float(t.gps_interp.mean()),
            "speed_mps_median_derived": float(np.nanmedian(t.speed_mps)),
            "speed_mps_p90_derived": float(np.nanpercentile(t.speed_mps, 90)),
            "reported_speed_available": bool(np.isfinite(t.speed_reported_mps).any()),
            "range_m": _q(t.range_m[t.gps_valid]),
        },
        "beam_usage": {
            "distinct_beams": int((counts > 0).sum()),
            "effective_beams_exp_entropy": float(np.exp(-(nz * np.log(nz)).sum())),
            "top5": [{"beam": int(b), "share": float(share[b])} for b in top],
        },
        "timestamp_anomalies": meta["anomalies"],
        "drops_per_horizon": {},
    }
    for h in HORIZONS_S:
        ws = build_windows(t, h)
        card["drops_per_horizon"][str(h)] = ws.stats
    return card


def card_markdown(c: dict[str, Any]) -> str:
    a = c["timestamp_anomalies"]
    d = c["measured_dt_s"]
    lines = [
        f"# Data card: {c['scenario']}",
        "",
        f"* Site: `{c['site']}`" + (" (assumed, verify)" if c["site_assumed"] else ""),
        f"* Testbed {c['testbed']}, nominal {c['nominal_hz']} Hz, file `{c['csv']}`",
        f"* CSV SHA-256: `{c['csv_sha256']}`",
        f"* Power-array SHA-256: `{c['powers_sha256']}`",
        f"* BS position (lat, lon): {c['bs_position_latlon']}",
        *([f"* Site evidence: {c['site_evidence']}"] if c.get("site_evidence") else []),
        *([f"* UE position column: `{c['ue_loc_column']}`"] if c.get("ue_loc_column") else []),
        *(["* WARNING: whole-second timestamps only; sub-second times are an even spread inside each second (estimate)"]
          if c.get("timestamp_resolution") == "seconds" else []),
        *(["* No published beam column in the CSV: beam = argmax of the power vector"] if c.get("published_beam_available") is False else []),
        "",
        "## Size and timing",
        f"* Frames: {c['frames']}; passes: {c['passes']}",
        "* Frames per pass: " + ", ".join(f"{k}={v:.0f}" for k, v in c["frames_per_pass"].items()),
        f"* Measured sampling: median dt {d['median']:.4f} s = {c['measured_hz']:.2f} Hz "
        f"(IQR {d['iqr'][0]:.4f}-{d['iqr'][1]:.4f}, p1 {d['p1']:.4f}, p99 {d['p99']:.4f}, max {d['max']:.3f} s)",
        "",
        "## Link and ambiguity",
        f"* Link fraction (SNR >= 3 dB over noise floor {c['noise_floor']:.3g}): {c['link_fraction']:.3f}",
        f"* Near-tie rate on link frames: 2nd best within 0.5 dB {c['near_tie_rate_link_frames']['within_0.5_db']:.3f}, "
        f"within 1 dB {c['near_tie_rate_link_frames']['within_1.0_db']:.3f}",
        f"* Beam usage: {c['beam_usage']['distinct_beams']} distinct beams, effective {c['beam_usage']['effective_beams_exp_entropy']:.1f}; top-5 "
        + ", ".join(f"{x['beam']} ({x['share']:.3f})" for x in c["beam_usage"]["top5"]),
        "",
        "## GPS",
        f"* Valid (causal) fraction {c['gps']['valid_fraction']:.4f}; flagged-interpolated fraction {c['gps']['interpolated_fraction']:.4f}",
        f"* Derived speed median {c['gps']['speed_mps_median_derived']:.1f} m/s, p90 {c['gps']['speed_mps_p90_derived']:.1f}; "
        f"reported speed column: {c['gps']['reported_speed_available']}",
        "* Range to BS (m): " + ", ".join(f"{k}={v:.0f}" for k, v in c["gps"]["range_m"].items()),
        "",
        "## Timestamp / structure anomalies",
        *[f"* {k}: {v}" for k, v in a.items()],
        "",
        "## Samples dropped per horizon (window 1 s, min_frames 1, target within half a period)",
        "| horizon s | candidates | kept | dropped | drop % | past pass end | gap |",
        "|---|---|---|---|---|---|---|",
    ]
    for h, s in c["drops_per_horizon"].items():
        lines.append(f"| {h} | {s['candidates']} | {s['kept']} | {s['dropped']} | {100 * s['drop_frac']:.2f} | {s['dropped_past_pass_end']} | {s['dropped_gap']} |")
    lines += ["", "Licence and citation: DeepSense 6G terms apply (copied verbatim into the README before any release); data is not redistributed.", ""]
    return "\n".join(lines)


def write_cards(scenario_ids: list[str], out_dir: str | Path, manifest_path: str | Path) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "powers_hash_definition": "sha256 over the (N,64) power array, rows in CSV `index` order, NaN->0, little-endian float64, C order",
        "scenarios": {},
    }
    if Path(manifest_path).exists():  # additive: entries of scenarios not regenerated now are kept as they are
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    cards = {}
    for sid in scenario_ids:
        c = scenario_card(sid)
        cards[sid] = c
        (out_dir / f"{sid}.json").write_text(json.dumps(c, indent=2), encoding="utf-8")
        (out_dir / f"{sid}.md").write_text(card_markdown(c), encoding="utf-8")
        manifest["scenarios"][sid] = {k: c[k] for k in ("csv", "csv_sha256", "powers_sha256", "frames", "passes")}
    Path(manifest_path).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return cards
