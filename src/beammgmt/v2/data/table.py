"""Uniform per-frame table for any registered DeepSense6G scenario.

Conventions (all documented here because downstream code relies on them):

* Row order is the CSV `index` order (stable sort), as in v1.
* `t_s`: time stamp in seconds. Two formats are parsed by `parse_timestamp`:
    S1-S9     "['16-45-05-799']"   HH-MM-SS-mmm   (fraction = milliseconds; S1-S5, S7, S8 write a bare "0" at each
                                  whole second, which is also correct: 0 ms)
    S31-S34   "01:30:31-839374"    HH:MM:SS-uuuuuu (fraction = microseconds)
  i.e. HH, MM, SS separated by '-' or ':', then '-' and a fractional part whose digit count sets its scale.
  S6 has no fraction at all (whole seconds, ~10 frames per second): the registry key `timestamp_resolution:
  seconds` makes the loader spread the frames of each run of equal-second stamps evenly over that second
  (`spread_subseconds`); this is an ESTIMATE of timing, flagged in the data card (`timestamp_resolution`).
  The value is UTC time of day; a midnight roll-over inside a file is unwrapped by adding 86400 s. Different
  recording sessions are NOT on one clock (no date is given), so time differences are only meaningful
  inside a pass; `t_s` is not globally monotone and nothing may compare it across passes.
* `pass_uid` = scenario number * 1_000_000 + seq_index: unique across pooled scenarios. A pass is one drive
  past the BS (v1 `seq_index`); frames of a pass are contiguous rows (verified at load, reported in meta).
* `powers`: (N, 64) linear received power, NaN -> 0 (v1 rule). `beam`: 0-based argmax of `powers`.
* `link`: v1 definition, max power > 0 and 10 log10(max power / noise_floor) >= 3 dB, where noise_floor is
  the scenario's median over frames of each frame's 10th-percentile measured (>0) power (identical to
  scripts/rescore_checkpoints.noise_floor; parity is tested).
* `pos_en`: UE position in metres east/north of the BS (v1 `_relative_position_m` on the calibrated fix).
  `pos_causal`/`gps_valid`: v1 `causal_positions` (fixes flagged interpolated are replaced by a causal
  extrapolation; invalid before a pass's first real fix). `gps_interp` is the CSV flag (False if absent).
* `speed_mps`, `heading_deg`: backward differences of `pos_causal` over `t_s` inside the pass (NaN at the
  first frame of a pass, next to an invalid fix, or for dt <= 0). Heading is compass degrees (0 = north,
  clockwise), NaN if the displacement is < 0.05 m. `speed_reported_mps` is the CSV column when present.
* Site-agnostic features: `range_m` and `bearing_rad` (compass bearing, atan2(east, north)) of the causal
  position relative to the BS, NaN where the fix is invalid; `steer_u` is the best beam mapped to a normalised
  steering coordinate (see `beam_to_steering`).
* `period_s`: the scenario's measured median dt (inside passes), used for the half-sampling-period tolerance.
"""

import dataclasses
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from beammgmt.data.deepsense6g import _column, _load_columns, _relative_position_m, causal_positions

from .registry import ScenarioSpec, cache_root, get_scenario

# Column renames that map a non-S9 CSV layout onto the S9 column names the loader reads (additive; S9/S31-S34 are
# layout "csv_v1", which needs no renames). S35: abs_idx/timestamp/unit1_gps/unit1_pwr/unit2_gps/best_beam.
CSV_LAYOUTS: dict[str, dict[str, str]] = {
    "csv_v1": {},
    "csv_s35": {
        "abs_idx": "index",
        "timestamp": "time_stamp",
        "unit1_gps": "unit1_loc",
        "unit1_pwr": "unit1_pwr_60ghz",
        "unit2_gps": "unit2_loc",
        "best_beam": "unit1_beam_index",
    },
}

LINK_SNR_DB = 3.0
PASS_UID_SCALE = 1_000_000

_TS_RE = re.compile(r"(\d{1,2})[-:](\d{2})[-:](\d{2})-(\d+)")
_TS_SEC_RE = re.compile(r"(\d{1,2})[-:](\d{2})[-:](\d{2})")


def parse_timestamp(value: object) -> float:
    """Time-of-day seconds from either supported format; NaN if unparseable."""
    m = _TS_RE.search(str(value))
    if not m:
        return float("nan")
    h, mi, s, frac = m.groups()
    return float(int(h) * 3600 + int(mi) * 60 + int(s) + int(frac) / 10 ** len(frac))


def parse_timestamp_seconds(value: object) -> float:
    """Whole-second time of day from a stamp that may have no fraction (S6); NaN if unparseable."""
    m = _TS_SEC_RE.search(str(value))
    if not m:
        return float("nan")
    h, mi, s = m.groups()
    return float(int(h) * 3600 + int(mi) * 60 + int(s))


def spread_subseconds(tod: npt.NDArray[Any], seq: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Estimate sub-second times for whole-second stamps: the m frames of a run of equal stamps inside one pass
    get offsets 0, 1/m, ..., (m-1)/m. Used only where the registry says timestamp_resolution == "seconds"."""
    out = tod.astype(np.float64).copy()
    n = len(tod)
    start = 0
    for i in range(1, n + 1):
        if i == n or tod[i] != tod[start] or seq[i] != seq[start]:
            m = i - start
            out[start:i] = tod[start] + np.arange(m) / m
            start = i
    return out


def noise_floor(powers: npt.NDArray[Any]) -> float:
    """Median over frames of each frame's 10th-percentile measured (>0) power (== rescore_checkpoints)."""
    p10 = [np.percentile(row[row > 0], 10) for row in powers if (row > 0).any()]
    return float(np.median(p10))


def beam_to_steering(beam: npt.NDArray[Any], num_beams: int = 64) -> npt.NDArray[Any]:
    """0-based beam index -> normalised steering coordinate u in [-1, 1].

    ASSUMPTION (not stated in any local file: scenario resource folders hold only a map zoom and annotations):
    the DeepSense 16-element array uses an oversampled DFT-style codebook of `num_beams` beams spaced uniformly
    in spatial frequency across the field of view (the V2V paper quotes -45..+45 degrees), so
    u = 2 * b / (num_beams - 1) - 1 and angle = arcsin(u * sin(45 deg)). Beam 0 is one edge, beam 63 the other;
    which physical side is which depends on the array's mounting at each site, so u is comparable across
    sites only up to a per-site sign/offset that has to be fitted or assumed (flag for leave-one-site-out).
    """
    return 2.0 * np.asarray(beam, dtype=np.float64) / (num_beams - 1) - 1.0


def steering_to_angle_deg(u: npt.NDArray[Any], half_fov_deg: float = 45.0) -> npt.NDArray[Any]:
    return np.asarray(np.degrees(np.arcsin(np.clip(u, -1, 1) * np.sin(np.radians(half_fov_deg)))))


@dataclass
class FrameTable:
    scenario: npt.NDArray[Any]  # (N,) str scenario id
    site: npt.NDArray[Any]  # (N,) str site id
    row: npt.NDArray[Any]  # (N,) CSV index
    t_s: npt.NDArray[Any]
    seq_index: npt.NDArray[Any]
    pass_uid: npt.NDArray[Any]
    powers: npt.NDArray[Any]  # (N, 64) float32
    beam: npt.NDArray[Any]
    snr_db: npt.NDArray[Any]
    link: npt.NDArray[Any]
    pos_en: npt.NDArray[Any]  # (N, 2)
    pos_causal: npt.NDArray[Any]
    gps_valid: npt.NDArray[Any]
    gps_interp: npt.NDArray[Any]
    speed_mps: npt.NDArray[Any]
    speed_reported_mps: npt.NDArray[Any]
    heading_deg: npt.NDArray[Any]
    range_m: npt.NDArray[Any]
    bearing_rad: npt.NDArray[Any]
    steer_u: npt.NDArray[Any]
    period_s: npt.NDArray[Any]
    meta: dict[str, Any] = field(default_factory=dict)  # scenario id -> dict (not sliced by indexing)

    def __len__(self) -> int:
        return len(self.t_s)

    def select(self, mask_or_idx: Any) -> "FrameTable":
        kw = {f.name: getattr(self, f.name)[mask_or_idx] for f in dataclasses.fields(self) if f.name != "meta"}
        return FrameTable(**kw, meta=self.meta)

    def scenario_table(self, scenario_id: str) -> "FrameTable":
        return self.select(self.scenario == scenario_id)


def pool(tables: list[FrameTable]) -> FrameTable:
    """Concatenate tables (e.g. scenarios of one or several sites); pass_uid stays unique."""
    kw = {f.name: np.concatenate([getattr(t, f.name) for t in tables]) for f in dataclasses.fields(FrameTable) if f.name != "meta"}
    meta = {}
    for t in tables:
        meta.update(t.meta)
    return FrameTable(**kw, meta=meta)


def pass_bounds(pass_uid: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """(n_runs + 1,) row offsets of the contiguous runs of equal pass_uid."""
    return np.concatenate([[0], np.flatnonzero(np.diff(pass_uid)) + 1, [len(pass_uid)]])


def _unwrap_day(t: npt.NDArray[Any]) -> npt.NDArray[Any]:
    jumps = np.concatenate([[0], (np.diff(t) < -43200).astype(int)])
    return t + 86400.0 * np.cumsum(jumps)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def powers_sha256(powers: npt.NDArray[Any]) -> str:
    """SHA-256 of the (N, 64) power array: NaN->0, little-endian float64, C order, rows in CSV `index` order."""
    return hashlib.sha256(np.ascontiguousarray(powers.astype("<f8")).tobytes()).hexdigest()


def _read_raw(spec: ScenarioSpec, df: pd.DataFrame, csv_sha: str, use_cache: bool) -> dict[str, Any]:
    cache = cache_root() / f"{spec.id}_raw.npz"
    if use_cache and cache.exists():
        z = np.load(cache)
        if str(z["csv_sha"]) == csv_sha and len(z["powers"]) == len(df):
            return {k: z[k] for k in ("powers", "ue", "bs")}
    d = spec.directory
    raw = {
        "powers": _load_columns(d, df["unit1_pwr_60ghz"]),
        "ue": _load_columns(d, df[spec.ue_loc_column or _column(df, "ue_loc")]),
        "bs": np.loadtxt(d / df["unit1_loc"].iloc[0], dtype=np.float64),
    }
    if use_cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, csv_sha=csv_sha, **raw)  # type: ignore[arg-type]  # numpy stubs type savez kwargs as bool
    return raw


def load_scenario(scenario_id: str, registry_path: str | Path | None = None, use_cache: bool = True) -> FrameTable:
    spec = get_scenario(scenario_id, registry_path)
    df = pd.read_csv(spec.csv_path)
    df = df.rename(columns=CSV_LAYOUTS[spec.layout]).sort_values("index", kind="stable").reset_index(drop=True)
    csv_sha = sha256_file(spec.csv_path)
    raw = _read_raw(spec, df, csv_sha, use_cache)
    n = len(df)

    raw_powers = raw["powers"]
    nan_rows = np.isnan(raw_powers).any(axis=1)
    powers = np.nan_to_num(raw_powers, nan=0.0).astype(np.float32)
    if powers.shape[1] != spec.num_beams:
        raise ValueError(f"{scenario_id}: {powers.shape[1]} beams, registry says {spec.num_beams}")
    beam = powers.argmax(axis=1).astype(np.int64)
    has_published_beam = any(c in df.columns for c in ("unit1_beam_index", "unit1_beam"))  # S4 has none
    relabelled: int | None = None
    if has_published_beam:
        published = df[_column(df, "beam")].to_numpy(dtype=np.int64) - spec.beam_base
        relabelled = int((published != beam).sum())

    floor = noise_floor(powers)
    snr = (10.0 * np.log10(np.maximum(powers.max(axis=1), 1e-12) / floor)).astype(np.float32)
    link = (powers.max(axis=1) > 0) & (snr >= LINK_SNR_DB)

    seq = df["seq_index"].to_numpy(dtype=np.int64)
    pass_uid = spec.number * PASS_UID_SCALE + seq
    ts_col = "time_stamp[UTC]" if "time_stamp[UTC]" in df else "time_stamp"
    if spec.timestamp_resolution == "seconds":
        tod = spread_subseconds(np.array([parse_timestamp_seconds(v) for v in df[ts_col]]), seq)
    else:
        tod = np.array([parse_timestamp(v) for v in df[ts_col]])
    n_bad_ts = int(np.isnan(tod).sum())
    t = _unwrap_day(tod)

    bs = raw["bs"]
    pos_en = _relative_position_m(raw["ue"], bs)
    flag = df["unit2_interpolated_position"].to_numpy(dtype=bool) if "unit2_interpolated_position" in df else None
    pos_causal, valid = causal_positions(pos_en, seq, flag)
    interp = flag if flag is not None else np.zeros(n, dtype=bool)

    # pass structure and timing anomalies
    bounds = pass_bounds(pass_uid)
    run_ids = pass_uid[bounds[:-1]]
    non_contiguous = int(len(run_ids) - len(np.unique(run_ids)))
    dt = np.full(n, np.nan)
    same = pass_uid[1:] == pass_uid[:-1]
    dt[1:][same] = np.diff(t)[same]
    idx_gap = np.zeros(n, dtype=bool)
    idx_gap[1:][same] = np.diff(df["index"].to_numpy())[same] != 1
    inside = dt[~np.isnan(dt)]
    median_dt = float(np.median(inside[inside > 0]))
    anomalies = {
        "n_unparseable_timestamps": n_bad_ts,
        "n_noncontiguous_pass_runs": non_contiguous,
        "n_nonpositive_dt_within_pass": int((inside <= 0).sum()),
        "n_dt_gt_1p5_median": int((inside > 1.5 * median_dt).sum()),
        "n_dt_gt_5_median": int((inside > 5 * median_dt).sum()),
        "max_dt_s": float(inside.max()),
        "n_index_gaps_within_pass": int(idx_gap.sum()),
        "n_nan_power_rows": int(nan_rows.sum()),
        "n_published_beam_relabelled": relabelled,
        "n_passes_single_frame": int((np.diff(bounds) == 1).sum()),
    }

    speed = np.full(n, np.nan)
    head = np.full(n, np.nan)
    ok = np.zeros(n, dtype=bool)
    ok[1:] = same & valid[1:] & valid[:-1] & (np.nan_to_num(dt[1:], nan=-1.0) > 0)
    disp = np.zeros((n, 2))
    disp[1:] = pos_causal[1:] - pos_causal[:-1]
    dist = np.hypot(disp[:, 0], disp[:, 1])
    speed[ok] = dist[ok] / dt[ok]
    mov = ok & (dist >= 0.05)
    head[mov] = np.degrees(np.arctan2(disp[mov, 0], disp[mov, 1])) % 360.0
    reported = df["unit2_spd_over_grnd_kmph"].to_numpy(dtype=np.float64) / 3.6 if "unit2_spd_over_grnd_kmph" in df else np.full(n, np.nan)

    east, north = pos_causal[:, 0], pos_causal[:, 1]
    rng_m = np.where(valid, np.hypot(east, north), np.nan)
    bearing = np.where(valid, np.arctan2(east, north), np.nan)

    meta = {
        scenario_id: {
            "csv_sha256": csv_sha,
            "powers_sha256": powers_sha256(powers),
            "noise_floor": floor,
            "median_dt_s": median_dt,
            "bs_position_latlon": bs.tolist(),
            "site": spec.site,
            "site_assumed": spec.site_assumed,
            "published_beam_available": has_published_beam,
            "timestamp_resolution": spec.timestamp_resolution,
            "ue_loc_column": spec.ue_loc_column or _column(df, "ue_loc"),
            "anomalies": anomalies,
            "n_frames": n,
        }
    }
    return FrameTable(
        scenario=np.full(n, scenario_id),
        site=np.full(n, spec.site),
        row=df["index"].to_numpy(dtype=np.int64),
        t_s=t,
        seq_index=seq,
        pass_uid=pass_uid,
        powers=powers,
        beam=beam,
        snr_db=snr,
        link=link,
        pos_en=pos_en,
        pos_causal=pos_causal,
        gps_valid=valid,
        gps_interp=interp,
        speed_mps=speed,
        speed_reported_mps=reported,
        heading_deg=head,
        range_m=rng_m,
        bearing_rad=bearing,
        steer_u=beam_to_steering(beam, spec.num_beams),
        period_s=np.full(n, median_dt),
        meta=meta,
    )
