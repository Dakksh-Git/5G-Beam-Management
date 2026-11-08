"""Site-agnostic GPS construction for E2 (leave one site out).

Raw east/north coordinates are tied to each site's compass geometry, so E2 feeds the models the UE position in
a frame that is rotated about the BS: a UE at range ``r`` and compass bearing ``beta`` becomes the vector
``(r sin(beta - ref), r cos(beta - ref))``. That is exactly range plus bearing relative to a reference bearing
``ref`` (the v1 ``geo_features`` then build range and bearing harmonics from it, so the feature layout and
dimension are the E1 ones). Two references, both built per site from that site's own frames:

* zero-shot: ``ref`` = circular mean of the bearings of the site's valid GPS fixes (GPS only, no labels);
* calibrated: ``ref`` = ``theta``, fitted by least squares on the site's first pass in time (the lowest
  ``pass_uid`` of the site: uids follow the CSV recording order) on best beam = a sin(bearing - theta) + b,
  a = 45.3 fixed, link frames with a valid fix only. Features are measured from the boresight estimate
  ``theta + asin((31.5 - b) / a)`` (the bearing of the codebook-centre beam), see ``Calibration.boresight_rad``.

The same construction is applied symmetrically to the training sites (each uses its own mean direction and its
own first-pass fit, so nothing about the held-out site enters a training feature and nothing about a training
site depends on which site is held out).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np

from beammgmt.v2.data.table import FrameTable

from ._compat import Arr

A_CODEBOOK = 45.3
CENTRE_BEAM = 31.5
TWO_PI = 2.0 * np.pi


def bearing_range(pos: Arr) -> tuple[Arr, Arr]:
    """Compass bearing (atan2(east, north), radians) and range (m) of east/north positions."""
    return np.arctan2(pos[:, 0], pos[:, 1]), np.hypot(pos[:, 0], pos[:, 1])


def circular_mean(angles: Arr) -> float:
    return float(np.arctan2(np.sin(angles).mean(), np.cos(angles).mean()))


def traffic_reference(pos: Arr, valid: Arr) -> float:
    """Zero-shot reference bearing: circular mean bearing of the valid GPS fixes (no labels)."""
    beta, _ = bearing_range(pos[valid])
    return circular_mean(beta)


def rotate_positions(pos: Arr, valid: Arr, ref: float) -> Arr:
    """East/north positions re-expressed relative to bearing ``ref`` (invalid rows keep their (zero) fix)."""
    beta, r = bearing_range(pos)
    out = np.column_stack([r * np.sin(beta - ref), r * np.cos(beta - ref)])
    out[~valid] = pos[~valid]
    return np.asarray(out)


@dataclass
class Calibration:
    theta: float  # radians, in (-pi, pi]
    b: float
    a: float
    rmse: float  # beams
    n_frames: int
    pass_uid: int

    @property
    def theta_deg(self) -> float:
        return float(np.degrees(self.theta) % 360.0)

    @property
    def boresight_rad(self) -> float:
        """Bearing at which the fit gives the codebook centre beam (the beam_orientation.md definition).

        theta and b trade off when one pass spans a narrow bearing range (b was fitted anywhere from 5 to 51 on
        the four sites), so theta alone is not a stable reference; this combination is, and it is the boresight
        estimate that E2's calibrated features are measured from."""
        x = np.clip((CENTRE_BEAM - self.b) / self.a, -1.0, 1.0)
        return float(self.theta + np.arcsin(x))

    @property
    def boresight_deg(self) -> float:
        return float(np.degrees(self.boresight_rad) % 360.0)

    def as_dict(self) -> dict[str, Any]:
        return {"theta_deg": self.theta_deg, "boresight_deg": self.boresight_deg, "b": self.b, "a": self.a,
                "rmse_beams": self.rmse, "n_frames": self.n_frames, "pass_uid": self.pass_uid}


def _sse_over_theta(beta: Arr, beam: Arr, thetas: Arr, a: float) -> tuple[Arr, Arr]:
    """(SSE, b) for every theta with b at its closed-form optimum."""
    model = a * np.sin(beta[None, :] - thetas[:, None])  # (T, n)
    b = (beam[None, :] - model).mean(axis=1)
    resid = beam[None, :] - model - b[:, None]
    return (resid**2).sum(axis=1), b


def fit_calibration(beta: Arr, beam: Arr, a: float = A_CODEBOOK) -> tuple[float, float, float]:
    """Least-squares (theta, b, rmse) of beam = a sin(beta - theta) + b, a fixed.

    b is optimal in closed form for every theta, so theta is found by a 0.25 deg grid over the circle and
    refined on a 0.01 deg grid around the best cell. Returns theta in (-pi, pi]."""
    beta, beam = np.asarray(beta, float), np.asarray(beam, float)
    if len(beta) < 3:
        raise ValueError("calibration needs at least 3 frames")
    coarse = np.deg2rad(np.arange(0.0, 360.0, 0.25))
    sse, _ = _sse_over_theta(beta, beam, coarse, a)
    t0 = coarse[int(np.argmin(sse))]
    fine = t0 + np.deg2rad(np.arange(-0.5, 0.5001, 0.01))
    sse_f, b_f = _sse_over_theta(beta, beam, fine, a)
    i = int(np.argmin(sse_f))
    theta = float((fine[i] + np.pi) % TWO_PI - np.pi)
    return theta, float(b_f[i]), float(np.sqrt(sse_f[i] / len(beta)))


def first_pass_uid(table: FrameTable, rows: Arr) -> int:
    """First pass in time of the frames ``rows``: the lowest pass_uid (uids follow the CSV recording order)."""
    return int(table.pass_uid[rows].min())


def calibrate_site(table: FrameTable, rows: Arr) -> Calibration:
    """Calibration of one site (``rows`` = its frames) on its first pass, link frames with a valid fix."""
    uid = first_pass_uid(table, rows)
    sel = rows[(table.pass_uid[rows] == uid) & table.link[rows] & table.gps_valid[rows]]
    beta, _ = bearing_range(table.pos_causal[sel])
    theta, b, rmse = fit_calibration(beta, table.beam[sel])
    return Calibration(theta, b, A_CODEBOOK, rmse, int(len(sel)), uid)


@dataclass
class SiteFeatures:
    """Pooled-table position arrays under the two references, plus the per-site facts."""

    pos_zero_shot: Arr  # (N, 2)
    pos_calibrated: Arr  # (N, 2)
    references_deg: dict[str, float]  # zero-shot reference bearing per calibration unit
    calibrations: dict[str, Calibration]  # per calibration unit
    first_pass: dict[str, int]  # calibration pass of each calibration unit
    cal_passes: dict[str, int | tuple[int, ...]] = dataclasses.field(default_factory=dict)  # per site
    unit_site: dict[str, str] = dataclasses.field(default_factory=dict)  # calibration unit -> site


def build_site_features(table: FrameTable, site_of_frame: Arr, unit_of_frame: Arr | None = None) -> SiteFeatures:
    """Rotation of the pooled table's causal positions under both references, per calibration unit.

    The unit is the site (E2, ``unit_of_frame`` None) or the scenario (E2b: scenarios sharing a BS position
    need not share an array orientation). Each unit gets its own zero-shot reference, its own first-pass
    calibration, and its first pass excluded from scoring; ``cal_passes[site]`` is the site's one pass (E2,
    an int, as before) or the tuple of its scenarios' first passes (E2b)."""
    units = site_of_frame if unit_of_frame is None else unit_of_frame
    zs = np.array(table.pos_causal, dtype=np.float64, copy=True)
    cal = zs.copy()
    refs: dict[str, float] = {}
    cals: dict[str, Calibration] = {}
    first: dict[str, int] = {}
    unit_site: dict[str, str] = {}
    for unit in dict.fromkeys(units.tolist()):
        rows = np.flatnonzero(units == unit)
        owners = set(site_of_frame[rows].tolist())
        if len(owners) != 1:
            raise ValueError(f"calibration unit {unit} spans sites {sorted(owners)}")
        pos, valid = table.pos_causal[rows], table.gps_valid[rows]
        ref = traffic_reference(pos, valid)
        c = calibrate_site(table, rows)
        zs[rows] = rotate_positions(pos, valid, ref)
        cal[rows] = rotate_positions(pos, valid, c.boresight_rad)
        refs[unit], cals[unit], first[unit] = float(np.degrees(ref) % 360.0), c, c.pass_uid
        unit_site[unit] = owners.pop()
    passes: dict[str, int | tuple[int, ...]] = {}
    for site in dict.fromkeys(site_of_frame.tolist()):
        mine = tuple(first[u] for u, s in unit_site.items() if s == site)
        passes[site] = mine[0] if unit_of_frame is None else mine
    return SiteFeatures(zs, cal, refs, cals, first, passes, unit_site)


def with_positions(table: FrameTable, pos: Arr) -> FrameTable:
    """A copy of the table whose causal positions are ``pos`` (windows built on the original stay valid)."""
    return dataclasses.replace(table, pos_causal=pos)
