"""DeepVerse 6G digital-twin (DT31) beam data, aligned to DeepSense6G Scenario 31.

DT31 is the ray-traced twin of DeepSense6G Scenario 31 (60 GHz V2I). Its wireless
data lives in `data/raw/deepverse/scenarios/DT31/wireless/scene_<k>/`, one folder per
frame, in DeepMIMO-v2 ray format (read here with scipy, without the `deepverse`
package, whose .m config loader uses `eval`):

- `BS1_UE_0-1.mat`: `channels[0,0]['p'][0,0]` is a (10, n_paths) float32 matrix, paths
  sorted by power, rows = phase (deg), ToA (s), received power (dBm), DoA phi, DoA theta,
  DoD phi, DoD theta (deg, global frame, theta = zenith angle so 90 = horizontal),
  LoS flag (1 for the direct path), Doppler velocity, Doppler acceleration.
  `rx_locs` (1, 5) = UE x, y, z (m), BS-UE distance (m), path loss (dB). `tx_loc` = BS.
- `BS1_BS.mat`: the BS-to-BS self channel (unused).
- `params.mat`: carrier 60 GHz, 1 BS, Doppler available. `param/trajectory.mat`: per
  scene the time (s) and the one dynamic object (`user`, a sedan): x, y, speed, heading.

Every scene holds exactly one UE (the S31 unit2 vehicle) and one BS (S31 unit1), so the
DoD at the BS is the angle the BS receive array sees (reciprocity).

BS array: the config (`config/config.m`) gives a 16 x 1 half-wavelength array with
rotation [0, 0, -45.04] deg. In DeepVerse's convention (`deepverse/wireless/Antenna.py`)
a (16, 1) shape puts the elements along the array's local y axis, and the rotation is a
yaw of alpha = -45.04 deg about z, so the local azimuth is phi - alpha and the phase
progression per element is pi * sin(theta) * sin(phi - alpha). Broadside (local +x)
points at global azimuth alpha.

Codebook (an assumption, parameterised): Q = 64 steering vectors of a 16-element ULA,
steered over [angle_min, angle_max] = [-45, 45] deg about broadside, uniform in angle by
default (`spacing_mode="sine"` makes it uniform in sin). The DeepSense6G testbed is
documented as a 16-element phased array with an over-sampled 64-beam codebook; the
angular span and beam order are not in this repo, so scripts/build_dt31_powers.py checks
them against the measured S31 powers (beam-order mirroring and shift sweep).

Alignment: DT31 scene k is the k-th S31 sample after sorting the CSV by `index` (same
51 pass boundaries, identical within-pass time steps, BS-UE distance correlation
0.99996 at lag 0, DT31 xy = S31 GPS east/north up to a 0.49 deg rotation with 3.7 cm
median residual). `DT31_to_S31_index.npy` stores the S31 `index` of each scene.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset, _build_windows, causal_positions, geo_features

LIGHTSPEED = 299_792_458.0

# Row order of the DeepMIMO-v2 path matrix.
PATH_ROWS = ("phase_deg", "toa_s", "power_dbm", "doa_phi", "doa_theta", "dod_phi", "dod_theta", "los", "dop_vel", "dop_acc")


def load_scene(scene_dir: Path, max_paths: int | None = None) -> dict:
    """One DT31 scene folder -> path arrays (strongest first) plus UE location metadata."""
    mat = sio.loadmat(Path(scene_dir) / "BS1_UE_0-1.mat", variable_names=["channels", "rx_locs", "tx_loc"])
    p = mat["channels"][0, 0]["p"][0, 0].astype(np.float64)
    order = np.argsort(-p[2], kind="stable")  # already sorted in DT31; enforce it
    p = p[:, order]
    los_any = bool((p[7] == 1).any())
    if max_paths is not None:
        p = p[:, :max_paths]
    out = {name: p[i] for i, name in enumerate(PATH_ROWS[: p.shape[0]])}
    rx = mat["rx_locs"][0].astype(np.float64)
    out.update(
        ue_xyz=rx[:3], distance_m=float(rx[3]), pathloss_db=float(rx[4]),
        bs_xyz=mat["tx_loc"][0].astype(np.float64), los=los_any, n_paths_total=int(len(order)),
    )
    return out


def spatial_frequency(phi_deg: np.ndarray, theta_deg: np.ndarray, yaw_deg: float) -> np.ndarray:
    """u = sin(theta) sin(phi - yaw): per-element phase / pi of a ULA along the local y axis."""
    return np.sin(np.radians(theta_deg)) * np.sin(np.radians(np.asarray(phi_deg) - yaw_deg))


def local_azimuth_deg(phi_deg: np.ndarray, yaw_deg: float) -> np.ndarray:
    """Azimuth relative to broadside, wrapped to (-180, 180]."""
    return (np.asarray(phi_deg) - yaw_deg + 180.0) % 360.0 - 180.0


def steering(num_antennas: int, u: np.ndarray, spacing: float = 0.5) -> np.ndarray:
    """(len(u), N) ULA responses exp(j 2 pi d n u), unit-modulus entries."""
    n = np.arange(num_antennas)
    return np.exp(1j * 2.0 * np.pi * spacing * np.outer(np.atleast_1d(u), n))


def beam_angles_deg(num_beams: int, angle_min: float, angle_max: float, spacing_mode: str = "angle",
                    shift: int = 0) -> np.ndarray:
    """Steering angles of the codebook, beam 0 at angle_min (pass min > max to reverse).

    `shift` k moves the whole grid by k steps (beam b steers where beam b-k did),
    extrapolating past the ends instead of clipping: the physical version of
    reorient_beams(..., shift=k).
    """
    pos = (np.arange(num_beams) - shift) / (num_beams - 1)
    if spacing_mode == "angle":
        return angle_min + pos * (angle_max - angle_min)
    if spacing_mode == "sine":
        s0, s1 = np.sin(np.radians(angle_min)), np.sin(np.radians(angle_max))
        s = s0 + pos * (s1 - s0)
        if np.abs(s).max() > 1:
            raise ValueError("shifted sine grid leaves [-90, 90] degrees")
        return np.degrees(np.arcsin(s))
    raise ValueError(f"spacing_mode must be 'angle' or 'sine', got {spacing_mode!r}")


def beam_codebook(num_antennas: int, num_beams: int, angle_min: float = -45.0, angle_max: float = 45.0,
                  spacing_mode: str = "angle", spacing: float = 0.5, shift: int = 0) -> np.ndarray:
    """(num_beams, N) unit-norm beamformers w_q = a(sin psi_q) / sqrt(N)."""
    psi = np.radians(beam_angles_deg(num_beams, angle_min, angle_max, spacing_mode, shift))
    return steering(num_antennas, np.sin(psi), spacing) / np.sqrt(num_antennas)


def beam_powers(paths: dict, codebook: np.ndarray, yaw_deg: float, combine: str = "coherent",
                spacing: float = 0.5, subcarrier_freqs_hz: np.ndarray | None = None,
                front_only: bool = False) -> np.ndarray:
    """Received power |w_q^H h|^2 in mW per beam (path powers are dBm, ||w|| = 1).

    `paths` arrays are (L,) for one scene -> returns (Q,), or (n, L) for n scenes padded
    with power_dbm = -inf -> returns (n, Q).

    combine: "coherent" -- narrowband channel h = sum_l sqrt(P_l) e^{j(phase_l - 2 pi f tau_l)} a(u_l),
    power averaged over `subcarrier_freqs_hz` (baseband offsets; default just f = 0);
    "incoherent" -- sum_l P_l |w^H a(u_l)|^2 (phase-free, like a wideband average);
    "los" -- the LoS path alone (pure geometry).
    front_only drops paths behind the array plane (a ULA cannot tell front from back;
    the real patch array has a ground plane). A scene with no path left gets zeros.
    """
    single = np.ndim(paths["power_dbm"]) == 1
    get = (lambda k: np.atleast_2d(np.asarray(paths[k], dtype=np.float64)))
    power_dbm, phi, theta = get("power_dbm"), get("dod_phi"), get("dod_theta")
    num_antennas = codebook.shape[1]

    keep = np.isfinite(power_dbm)
    if front_only:
        keep &= np.abs(local_azimuth_deg(phi, yaw_deg)) <= 90.0
    if combine == "los":
        keep &= get("los") == 1
    elif combine not in ("coherent", "incoherent"):
        raise ValueError(f"combine must be coherent, incoherent or los, got {combine!r}")
    power_mw = np.where(keep, 10.0 ** (np.where(keep, power_dbm, 0.0) / 10.0), 0.0)  # (n, L)

    u = spatial_frequency(np.where(keep, phi, 0.0), np.where(keep, theta, 90.0), yaw_deg)  # (n, L)
    n_el = np.arange(num_antennas)
    a = np.exp(1j * 2.0 * np.pi * spacing * u[..., None] * n_el)  # (n, L, N)
    resp = a @ codebook.conj().T  # (n, L, Q) = w_q^H a(u_l)

    if combine == "incoherent":
        out = np.einsum("nl,nlq->nq", power_mw, np.abs(resp) ** 2)
    else:
        freqs = np.zeros(1) if subcarrier_freqs_hz is None else np.asarray(subcarrier_freqs_hz, dtype=np.float64)
        toa = np.where(keep, get("toa_s"), 0.0)
        phase = np.radians(np.where(keep, get("phase_deg"), 0.0))[:, None, :] - 2.0 * np.pi * freqs[None, :, None] * toa[:, None, :]
        alpha = np.sqrt(power_mw)[:, None, :] * np.exp(1j * phase)  # (n, F, L)
        y = np.einsum("nfl,nlq->nfq", alpha, resp)
        out = (np.abs(y) ** 2).mean(axis=1)
    return out[0] if single else out


def reorient_beams(beams: np.ndarray, num_beams: int, mirror: bool = False, shift: int = 0) -> np.ndarray:
    """Map beam indices to another codebook orientation: b -> (Q-1-b if mirror) + shift, clipped."""
    b = np.asarray(beams)
    if mirror:
        b = num_beams - 1 - b
    return np.clip(b + shift, 0, num_beams - 1)


def reorient_powers(powers: np.ndarray, mirror: bool = False, shift: int = 0) -> np.ndarray:
    """Same map on (n, Q) power vectors: new[b] = old[source(b)], edges replicated.

    Consistent with reorient_beams on the argmax as long as the peak does not hit the edge.
    """
    powers = np.asarray(powers)
    q = powers.shape[-1]
    src = np.clip(np.arange(q) - shift, 0, q - 1)
    if mirror:
        src = q - 1 - src
    return powers[..., src]


def noise_floor(powers: np.ndarray) -> float:
    """Median over frames of each frame's 10th-percentile measured power (scripts/rescore_checkpoints.py)."""
    p10 = [np.percentile(row[row > 0], 10) for row in powers if (row > 0).any()]
    return float(np.median(p10))


def link_mask(powers: np.ndarray, snr_db: float = 3.0) -> np.ndarray:
    """Frames whose peak power is at least snr_db above the scenario noise floor."""
    floor = noise_floor(powers)
    peak = powers.max(axis=1)
    with np.errstate(divide="ignore"):
        return 10.0 * np.log10(np.maximum(peak, 1e-30) / floor) >= snr_db


def per_fold_powers_path(fold: int, frac: float = 1.0, out_dir: str | Path = "data/processed/deepverse") -> Path:
    """DT31 powers whose codebook was chosen on fold `fold`'s training passes only.

    `frac < 1`: chosen on the passes the low-data arm keeps (scripts/sim_to_real.py
    pass_subset). Built by scripts/build_dt31_perfold.py.
    """
    tag = f"_frac{frac:g}" if frac < 1 else ""
    return Path(out_dir) / f"DT31_powers_fold{fold}{tag}.npy"


def selection_mask(frame_pass: np.ndarray, allowed_passes: np.ndarray, link: np.ndarray) -> np.ndarray:
    """Frames the codebook may be chosen on: link frames of the allowed (training) passes only."""
    return np.asarray(link, bool) & np.isin(frame_pass, allowed_passes)


def choose_orientation(candidate_beams: dict, s31_best: np.ndarray, mask: np.ndarray, num_beams: int,
                       shifts=range(-8, 9)) -> tuple:
    """(variant, mirror, shift, mae) minimising the mean |beam error| on `mask` frames.

    `candidate_beams` maps a variant id to its as-built best beam per frame; each is tried
    as built and mirrored with every shift (reorient_beams). Ties keep the first in
    iteration order (variant, then mirror False before True, then shifts ascending).
    """
    if not np.any(mask):
        raise ValueError("empty selection mask")
    best_key, best_mae = None, np.inf
    for i, b in candidate_beams.items():
        for mirror in (False, True):
            for k in shifts:
                mae = float(np.abs(reorient_beams(b[mask], num_beams, mirror, k) - s31_best[mask]).mean())
                if mae < best_mae:
                    best_key, best_mae = (i, mirror, k), mae
    return (*best_key, best_mae)


def dt31_positions_m(meta_json: dict) -> np.ndarray:
    """(n, 2) UE x, y relative to the BS, metres, from the build script's metadata."""
    bs = np.asarray(meta_json["bs_xyz"])[:2]
    return np.array([s["ue_xyz"][:2] for s in meta_json["scenes"]]) - bs


class DeepVerseBeamDataset(DeepSense6GBeamDataset):
    """DT31 ray-traced beam powers as a DeepSense6GBeamDataset-compatible scenario.

    Same attributes and windows as the real Scenario 31 dataset (beams, powers,
    sequences, window_starts, seq_index, group_ids, target_index, num_beams, seq_len,
    horizon, modalities), so WindowBatches, kfold_indices and the Trainer work
    unchanged. Pass ids are S31's `seq_index` through the frame alignment, so
    `kfold_indices(ds, 5, seed=0)` gives the same pass partition (and the same window
    indices) as on S31. Modalities: "beam" and "gps" (UE position relative to the BS
    from the twin's trajectory, standardised on its own statistics).

    `mirror`/`shift` re-map the beam order after the fact (see reorient_powers); leave
    them at the defaults when the powers file was built with the validated orientation.

    `powers_path` selects the label file: the default DT31_powers.npy has its codebook
    chosen on ALL S31 passes (validation passes included, docs/AUDIT_20261106.md finding
    3); per_fold_powers_path(fold, frac) gives one chosen on a fold's training passes only.
    Windows, passes and GPS do not depend on the file, only the beam labels do.

    `gps_mode`: "std" (v1) standardises the twin positions on their own statistics; "geo"
    (protocol v2) runs them through the same causal_positions / geo_features as
    DeepSense6GBeamDataset(gps_mode="geo"), with S31's `unit2_interpolated_position` flags
    mapped frame-for-frame (`gps_s31_flags=True`), so a flagged frame gets the same
    constant-velocity extrapolation the real data gets at deployment. `gps_s31_flags=False`
    keeps every twin position exact.
    """

    def __init__(
        self,
        powers_path: str = "data/processed/deepverse/DT31_powers.npy",
        index_path: str = "data/processed/deepverse/DT31_to_S31_index.npy",
        meta_path: str | None = "data/processed/deepverse/DT31_powers.json",
        s31_csv: str = "data/raw/deepsense6g/scenario31/scenario31_dev.csv",
        num_beams: int = 64,
        seq_len: int = 8,
        horizon: int = 1,
        modalities: tuple[str, ...] = ("beam",),
        mirror: bool = False,
        shift: int = 0,
        gps_mode: str = "std",
        gps_s31_flags: bool = True,
    ):
        powers = np.load(powers_path).astype(np.float64)
        s31_index = np.load(index_path).astype(np.int64)
        if len(powers) != len(s31_index):
            raise ValueError(f"{powers_path} has {len(powers)} rows, {index_path} has {len(s31_index)}")
        if powers.shape[1] != num_beams:
            raise ValueError(f"power vectors have {powers.shape[1]} beams, config says {num_beams}")
        flag_col = "unit2_interpolated_position"
        df = pd.read_csv(s31_csv, usecols=lambda c: c in ("index", "seq_index", flag_col))
        seq_of = dict(zip(df["index"].to_numpy(), df["seq_index"].to_numpy()))
        missing = [i for i in s31_index if i not in seq_of]
        if missing:
            raise ValueError(f"{len(missing)} aligned S31 indices not in {s31_csv}, e.g. {missing[:3]}")
        order = np.argsort(s31_index, kind="stable")  # S31 order (already the identity for DT31)
        powers, s31_index = powers[order], s31_index[order]

        self.powers = reorient_powers(powers, mirror, shift).astype(np.float32)
        self.s31_index = s31_index
        self.scene_ids = order
        self.beams = self.powers.argmax(axis=1).astype(np.int64)
        self.relabelled = np.array([], dtype=np.int64)
        self.image_paths = []

        self.seq_index = np.array([seq_of[i] for i in s31_index], dtype=np.int64)
        self.window_starts = _build_windows(self.seq_index, seq_len + horizon - 1)
        offsets = np.append(np.arange(seq_len), seq_len + horizon - 1)
        self.sequences = self.beams[self.window_starts[:, None] + offsets]
        self.group_ids = self.seq_index[self.window_starts]
        self.target_index = self.window_starts + seq_len + horizon - 1
        self.num_beams = num_beams
        self.seq_len = seq_len
        self.horizon = horizon
        self.modalities = tuple(modalities)

        unknown = set(self.modalities) - {"beam", "gps"}
        if unknown:
            raise ValueError(f"DT31 provides only 'beam' and 'gps', not {sorted(unknown)}")
        if "gps" in self.modalities:
            if meta_path is None:
                raise ValueError("gps needs meta_path (positions are in the build metadata)")
            import json

            meta = json.loads(Path(meta_path).read_text())
            position = dt31_positions_m(meta)[order]
            self.ue_positions_m = position
            if gps_mode == "std":
                self.gps_features = ((position - position.mean(axis=0)) / position.std(axis=0)).astype(np.float32)
            elif gps_mode == "geo":
                flag = None
                if gps_s31_flags and flag_col in df:
                    flag_of = dict(zip(df["index"].to_numpy(), df[flag_col].to_numpy(dtype=bool)))
                    flag = np.array([flag_of[i] for i in s31_index], dtype=bool)
                position, valid = causal_positions(position, self.seq_index, flag)
                self.gps_features = geo_features(position, valid, self.seq_index)
            else:
                raise ValueError(f"gps_mode must be 'std' or 'geo', got {gps_mode!r}")
