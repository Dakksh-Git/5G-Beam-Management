"""DeepSense6G-backed beam-sequence dataset.

Real-world measured data from the DeepSense6G testbed (default: Scenario 9, V2I,
60 GHz, stationary 16-element phased-array BS sweeping a 64-beam codebook, vehicle
UE with GPS-RTK), hand-downloaded from deepsense6g.net — there is no pip package or
scripted fetch (the download pages need a logged-in account).

Unlike DeepMIMO, sequences here are native: the vehicle drove past the BS repeatedly
and every sample carries a `seq_index` naming the pass it belongs to, sampled at
~9 Hz. Windows are cut inside one pass only, never across two.

Beam labels are the measured ones from `scenario9.csv` (`unit1_beam_index`, the
argmax of the 64-dim received power vector). The CSV is 1-based; everything exposed
here is 0-based so it indexes an `nn.Embedding(num_beams)` directly.

Other scenarios use slightly different CSV column names (Scenario 31: `unit1_beam`,
`unit2_loc`); `_column` resolves the known aliases. Scenario 31 also has NaNs in
~1% of its power vectors, and its published label for those rows is the position of
the first NaN (an `argmax`-over-NaN artefact). Following the dataset's own
instruction (treat NaN as 0), powers are NaN->0 and those rows' labels are recomputed
from the powers; on every NaN-free row the published label must equal the argmax.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


_COLUMN_ALIASES = {
    "beam": ("unit1_beam_index", "unit1_beam"),
    "ue_loc": ("unit2_loc_cal", "unit2_loc"),
}


def _column(df: pd.DataFrame, key: str) -> str:
    """The CSV column holding `key`, whichever of its known aliases this scenario uses."""
    for name in _COLUMN_ALIASES[key]:
        if name in df.columns:
            return name
    raise KeyError(f"none of {_COLUMN_ALIASES[key]} in CSV columns {list(df.columns)}")


def _load_columns(scenario_dir: Path, paths: pd.Series) -> np.ndarray:
    """Stack one small whitespace-delimited text file per sample into (n_samples, dim)."""
    return np.stack([np.loadtxt(scenario_dir / p, dtype=np.float64) for p in paths])


def _build_windows(seq_index: np.ndarray, span: int) -> np.ndarray:
    """Start offsets of every stride-1 window of span+1 samples lying inside one pass."""
    starts = []
    boundaries = np.flatnonzero(np.diff(seq_index)) + 1
    for run in np.split(np.arange(len(seq_index)), boundaries):
        starts.extend(run[: max(0, len(run) - span)])
    return np.array(starts, dtype=np.int64)


def image_feature_path(scenario_dir: Path, cache_dir: str, width_bins: int, suffix: str = "") -> Path:
    """Where the feature-extraction scripts write, and the dataset reads, image features.

    `suffix` names a variant of the backbone, e.g. "_ft_fold0" for one fine-tuned on
    the training passes of cross-validation fold 0.
    """
    return Path(cache_dir) / f"{Path(scenario_dir).name}_resnet18_w{width_bins}{suffix}.npy"


def radar_feature_path(scenario_dir: Path, cache_dir: str, angle_fft: int = 64, range_bins: int = 128) -> Path:
    """Where scripts/extract_radar_features.py writes, and the dataset reads, range-angle maps."""
    return Path(cache_dir) / f"{Path(scenario_dir).name}_radar_ra{angle_fft}_r{range_bins}.npy"


def lidar_feature_path(scenario_dir: Path, cache_dir: str, angle_bins: int = 128, range_bins: int = 64) -> Path:
    """Where scripts/extract_lidar_features.py writes, and the dataset reads, polar BEV LiDAR maps."""
    return Path(cache_dir) / f"{Path(scenario_dir).name}_lidar_pa{angle_bins}_r{range_bins}.npy"


def _relative_position_m(ue_positions: np.ndarray, bs_position: np.ndarray) -> np.ndarray:
    """(n, 2) lat/lon -> (n, 2) metres east/north of the BS (flat-earth, fine over tens of metres)."""
    earth_radius = 6_371_000.0
    north = np.radians(ue_positions[:, 0] - bs_position[0]) * earth_radius
    east = np.radians(ue_positions[:, 1] - bs_position[1]) * earth_radius * np.cos(np.radians(bs_position[0]))
    return np.stack([east, north], axis=1)


GEO_BEARING_HARMONICS = (1, 2, 4, 8, 16, 32)
GEO_RANGE_SCALE_M = 50.0


def causal_positions(position_m: np.ndarray, seq_index: np.ndarray, interpolated: np.ndarray | None):
    """Replace interpolated fixes with values known at that time; (positions, valid).

    Scenario 31 flags fixes interpolated between the previous and the NEXT real fix
    (`unit2_interpolated_position`), i.e. built from the future. Each flagged sample gets
    a constant-velocity extrapolation from the pass's last two real fixes (the last one
    held if only one exists). Flagged samples before a pass's first real fix have no
    causal position: `valid` is False there and the position is set to 0.
    """
    pos = position_m.astype(np.float64).copy()
    valid = np.ones(len(pos), dtype=bool)
    if interpolated is None or not interpolated.any():
        return pos, valid
    for p in np.unique(seq_index):
        idx = np.flatnonzero(seq_index == p)
        real = []  # indices of real fixes seen so far in this pass
        for i in idx:
            if not interpolated[i]:
                real.append(i)
                continue
            if not real:
                valid[i] = False
                pos[i] = 0.0
            elif len(real) == 1:
                pos[i] = position_m[real[-1]]
            else:
                a, b = real[-2], real[-1]
                pos[i] = position_m[b] + (position_m[b] - position_m[a]) * (i - b) / (b - a)
    return pos, valid


def geo_features(position_m: np.ndarray, valid: np.ndarray, seq_index: np.ndarray) -> np.ndarray:
    """(n, 2 + 1 + 2*len(GEO_BEARING_HARMONICS) + 2 + 1) fixed-scale GPS features, no data statistics.

    Position east/north and range to the BS in units of 50 m; Fourier features of the
    bearing from the BS (harmonic 32 turns one 1.6 deg beam step into ~50 deg of phase, so
    neighbouring beams are separable); per-sample displacement from the previous sample
    of the same pass in metres (0 at a pass start or next to an invalid sample); a
    validity flag. Fixed physical scaling, so nothing is fitted on validation passes.
    """
    east, north = position_m[:, 0], position_m[:, 1]
    bearing = np.arctan2(east, north)
    rng = np.hypot(east, north)
    parts = [position_m / GEO_RANGE_SCALE_M, (rng / GEO_RANGE_SCALE_M)[:, None]]
    for k in GEO_BEARING_HARMONICS:
        parts += [np.sin(k * bearing)[:, None], np.cos(k * bearing)[:, None]]
    disp = np.zeros_like(position_m)
    same = (seq_index[1:] == seq_index[:-1]) & valid[1:] & valid[:-1]
    disp[1:][same] = position_m[1:][same] - position_m[:-1][same]
    parts += [disp, valid[:, None].astype(np.float64)]
    out = np.concatenate(parts, axis=1)
    out[~valid, :-1] = 0.0
    return out.astype(np.float32)


class DeepSense6GBeamDataset(Dataset):
    """Beam-sequence dataset over one DeepSense6G scenario folder.

    With the default `modalities=("beam",)`, `__getitem__` returns the same
    `(history, target)` beam-index pair as the synthetic and DeepMIMO datasets, so the
    beam-only LSTM/transformer train unchanged. Asking for `"gps"` and/or `"image"`
    makes it return `(inputs, target)` with `inputs` a dict over the seq_len history
    steps: `beam` (seq_len,) int64 — always present, the persistence baseline needs
    it; `gps` (seq_len, 2) UE position in metres east/north of the BS, standardised;
    `image` (seq_len, width_bins, 512) cached frozen-ResNet features; `radar`
    (seq_len, range_bins, angle_fft) range-angle maps (log magnitude, standardised by
    one global mean/std; scripts/extract_radar_features.py); `lidar` (seq_len,
    range_bins, angle_bins) polar bird's-eye-view maps over the full circle (signed log
    point-count residual against the static scene, standardised the same way;
    scripts/extract_lidar_features.py).

    `horizon` is how many steps past the last observed one the target lies (1 = the
    next sample, ~0.11 s ahead in Scenario 9).

    `group_ids` is the pass (`seq_index`) each window came from. Windows overlap
    (stride 1), so train/val must split whole passes — `split_dataset` does this off
    `group_ids`, the same leakage fix as DeepMIMO's `(tx_id, row_id)` grouping.
    """

    def __init__(
        self,
        scenario_dir: str = "data/raw/deepsense6g/scenario9",
        csv_name: str = "scenario9.csv",
        num_beams: int = 64,
        seq_len: int = 8,
        horizon: int = 1,
        modalities: tuple[str, ...] = ("beam",),
        image_width_bins: int = 16,
        image_suffix: str = "",
        cache_dir: str | None = "data/processed/deepsense6g",
        radar_angle_fft: int = 64,
        radar_range_bins: int = 128,
        lidar_angle_bins: int = 128,
        lidar_range_bins: int = 64,
        gps_mode: str = "std",
    ):
        scenario_dir = Path(scenario_dir)
        df = pd.read_csv(scenario_dir / csv_name).sort_values("index", kind="stable").reset_index(drop=True)

        arrays = self._load_arrays(scenario_dir, df, cache_dir)
        raw_powers = arrays["powers"]
        nan_rows = np.isnan(raw_powers).any(axis=1)
        self.powers = np.nan_to_num(raw_powers, nan=0.0).astype(np.float32)  # (n_samples, num_beams)
        self.ue_positions = arrays["ue_positions"]  # (n_samples, 2) lat, lon — float64, RTK precision
        self.bs_position = arrays["bs_position"]  # (2,) lat, lon
        self.image_paths = [scenario_dir / p for p in df["unit1_rgb"]]

        if self.powers.shape[1] != num_beams:
            raise ValueError(f"power vectors have {self.powers.shape[1]} beams, config says {num_beams}")

        published = df[_column(df, "beam")].to_numpy(dtype=np.int64) - 1
        self.beams = self.powers.argmax(axis=1).astype(np.int64)
        if not np.array_equal(published[~nan_rows], self.beams[~nan_rows]):
            raise ValueError("published beam label disagrees with argmax of the NaN-free power vectors")
        self.relabelled = np.flatnonzero(published != self.beams)  # only ever NaN rows

        self.seq_index = df["seq_index"].to_numpy(dtype=np.int64)
        self.window_starts = _build_windows(self.seq_index, seq_len + horizon - 1)
        offsets = np.append(np.arange(seq_len), seq_len + horizon - 1)  # history steps, then the target
        self.sequences = self.beams[self.window_starts[:, None] + offsets]
        self.group_ids = self.seq_index[self.window_starts]
        self.target_index = self.window_starts + seq_len + horizon - 1  # sample each window predicts
        self.num_beams = num_beams
        self.seq_len = seq_len
        self.horizon = horizon
        self.modalities = tuple(modalities)

        unknown = set(self.modalities) - {"beam", "gps", "image", "radar", "lidar"}
        if unknown:
            raise ValueError(f"unknown modalities {sorted(unknown)}")

        if "gps" in self.modalities:
            position = _relative_position_m(self.ue_positions, self.bs_position)
            if gps_mode == "std":  # v1: per-axis standardisation over all samples (no labels involved)
                self.gps_features = ((position - position.mean(axis=0)) / position.std(axis=0)).astype(np.float32)
            elif gps_mode == "geo":  # v2: causal fixes, fixed-scale geometry features (docs/AUDIT_20261106.md)
                flag = df["unit2_interpolated_position"].to_numpy(dtype=bool) if "unit2_interpolated_position" in df else None
                position, valid = causal_positions(position, self.seq_index, flag)
                self.gps_features = geo_features(position, valid, self.seq_index)
            else:
                raise ValueError(f"gps_mode must be 'std' or 'geo', got {gps_mode!r}")

        self._feature_location = (scenario_dir, cache_dir, image_width_bins)
        if "image" in self.modalities:
            self.load_image_features(image_suffix)
        if "radar" in self.modalities:
            radar_path = radar_feature_path(scenario_dir, cache_dir, radar_angle_fft, radar_range_bins)
            if not radar_path.exists():
                raise FileNotFoundError(f"{radar_path} missing -- run scripts/extract_radar_features.py first")
            maps = np.load(radar_path).astype(np.float32)
            if len(maps) != len(self.beams):
                raise ValueError(f"{radar_path} has {len(maps)} rows, CSV has {len(self.beams)}")
            # One scalar mean/std over every map: no labels involved, and per-pixel
            # statistics would erase where in the map the reflection is.
            self.radar_features = ((maps - maps.mean()) / maps.std()).astype(np.float16)
        if "lidar" in self.modalities:
            lidar_path = lidar_feature_path(scenario_dir, cache_dir, lidar_angle_bins, lidar_range_bins)
            if not lidar_path.exists():
                raise FileNotFoundError(f"{lidar_path} missing -- run scripts/extract_lidar_features.py first")
            maps = np.load(lidar_path).astype(np.float32)
            if len(maps) != len(self.beams):
                raise ValueError(f"{lidar_path} has {len(maps)} rows, CSV has {len(self.beams)}")
            self.lidar_features = ((maps - maps.mean()) / maps.std()).astype(np.float16)  # one scalar, as radar

    def load_image_features(self, suffix: str = "") -> None:
        """(Re)load cached image features; `suffix` picks the backbone variant."""
        feature_path = image_feature_path(*self._feature_location, suffix)
        if not feature_path.exists():
            raise FileNotFoundError(f"{feature_path} missing -- run scripts/extract_image_features.py first")
        self.image_features = np.load(feature_path)  # (n_samples, width_bins, 512) float16
        if len(self.image_features) != len(self.beams):
            raise ValueError(f"{feature_path} has {len(self.image_features)} rows, CSV has {len(self.beams)}")

    @staticmethod
    def _load_arrays(scenario_dir: Path, df: pd.DataFrame, cache_dir: str | None) -> dict[str, np.ndarray]:
        """Read the per-sample text files, cached as one .npz (thousands of tiny files are slow)."""
        cache_path = None
        if cache_dir is not None:
            cache_path = Path(cache_dir) / f"{scenario_dir.name}_arrays.npz"
            if cache_path.exists():
                cached = np.load(cache_path)
                if len(cached["powers"]) == len(df):
                    return dict(cached)

        arrays = {
            "powers": _load_columns(scenario_dir, df["unit1_pwr_60ghz"]),
            "ue_positions": _load_columns(scenario_dir, df[_column(df, "ue_loc")]),
            "bs_position": np.loadtxt(scenario_dir / df["unit1_loc"].iloc[0], dtype=np.float64),
        }
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_path, **arrays)
        return arrays

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        seq = self.sequences[idx]
        history = torch.from_numpy(seq[:-1].copy())
        target = torch.tensor(seq[-1])
        if self.modalities == ("beam",):
            return history, target

        steps = slice(self.window_starts[idx], self.window_starts[idx] + self.seq_len)
        inputs = {"beam": history}
        if "gps" in self.modalities:
            inputs["gps"] = torch.from_numpy(self.gps_features[steps])
        if "image" in self.modalities:
            inputs["image"] = torch.from_numpy(self.image_features[steps].astype(np.float32))
        if "radar" in self.modalities:
            inputs["radar"] = torch.from_numpy(self.radar_features[steps].astype(np.float32))
        if "lidar" in self.modalities:
            inputs["lidar"] = torch.from_numpy(self.lidar_features[steps].astype(np.float32))
        return inputs, target


def power_soft_targets(powers: torch.Tensor, tau_db: float) -> torch.Tensor:
    """(n, num_beams) linear received powers -> (n, num_beams) soft training targets.

    q_b = softmax_b(P_dB(b) / tau_db): the best beam gets the most mass, a beam x dB
    weaker gets exp(-x/tau) as much. On Scenario 9 the median sample has 4 beams within
    1 dB of the best (16-element array, 4x over-sampled 64-beam codebook), so the
    hard argmax label is close to a coin flip among near-equal beams; this target says
    so. tau -> 0 recovers the hard label. Only for TRAINING batches: every metric is
    still scored against the measured argmax and the measured powers.
    """
    power_db = 10.0 * torch.log10(powers)
    return torch.softmax(power_db / tau_db, dim=1)


class WindowBatches:
    """On-device stand-in for a DataLoader over a subset of a DeepSense6GBeamDataset.

    The whole scenario fits in GPU memory (the image features are ~100 MB), so batches
    are built by indexing tensors already on the device instead of collating one
    window at a time on the CPU -- identical batches to `DataLoader(Subset(...))`, an
    order of magnitude faster, which is what makes k-fold x multi-seed runs practical.

    With `soft_tau_db`, targets are (B, num_beams) probability vectors from the measured
    powers (`power_soft_targets`) instead of beam indices; nn.CrossEntropyLoss accepts
    either. Use it for training loaders only.
    """

    def __init__(
        self,
        dataset: DeepSense6GBeamDataset,
        indices: np.ndarray,
        batch_size: int,
        shuffle: bool,
        device: str,
        seed: int = 0,
        soft_tau_db: float | None = None,
        soft_mix: float | None = None,
        label_smoothing: float | None = None,
    ):
        self.dataset = indices  # Trainer only needs len(loader.dataset)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.modalities = dataset.modalities
        self.generator = torch.Generator().manual_seed(seed)

        indices = np.asarray(indices)
        self.history = torch.from_numpy(dataset.sequences[indices, :-1]).to(device)
        self.targets = torch.from_numpy(dataset.sequences[indices, -1]).to(device)
        if soft_mix is not None and soft_tau_db is None:
            raise ValueError("soft_mix needs soft_tau_db")
        if label_smoothing is not None and soft_tau_db is not None:
            raise ValueError("label_smoothing and soft targets are separate arms")
        if soft_tau_db is not None:
            powers = torch.from_numpy(dataset.powers[dataset.target_index[indices]]).to(device)
            soft = power_soft_targets(powers, soft_tau_db)
            if soft_mix is not None:  # (1-lam) one-hot + lam power-soft: CE on it = (1-lam) CE_hard + lam CE_soft
                onehot = torch.nn.functional.one_hot(self.targets.long(), soft.shape[1]).to(soft.dtype)
                soft = (1 - soft_mix) * onehot + soft_mix * soft
            self.targets = soft
        elif label_smoothing is not None:  # same as nn.CrossEntropyLoss(label_smoothing=eps)
            onehot = torch.nn.functional.one_hot(self.targets.long(), dataset.num_beams).float()
            self.targets = (1 - label_smoothing) * onehot + label_smoothing / dataset.num_beams
        steps = dataset.window_starts[indices, None] + np.arange(dataset.seq_len)
        self.steps = torch.from_numpy(steps).to(device)  # (n, seq_len) sample index per history step
        if "gps" in self.modalities:
            self.gps = torch.from_numpy(dataset.gps_features).to(device)
        if "image" in self.modalities:
            self.image = torch.from_numpy(dataset.image_features).to(device)  # stays float16 until batched
        if "radar" in self.modalities:
            self.radar = torch.from_numpy(dataset.radar_features).to(device)
        if "lidar" in self.modalities:
            self.lidar = torch.from_numpy(dataset.lidar_features).to(device)

    def __len__(self) -> int:
        return -(-len(self.targets) // self.batch_size)

    def __iter__(self):
        n = len(self.targets)
        order = torch.randperm(n, generator=self.generator) if self.shuffle else torch.arange(n)
        order = order.to(self.targets.device)
        for start in range(0, n, self.batch_size):
            batch = order[start : start + self.batch_size]
            if self.modalities == ("beam",):
                yield self.history[batch], self.targets[batch]
                continue
            inputs = {"beam": self.history[batch]}
            if "gps" in self.modalities:
                inputs["gps"] = self.gps[self.steps[batch]]
            if "image" in self.modalities:
                inputs["image"] = self.image[self.steps[batch]].float()
            if "radar" in self.modalities:
                inputs["radar"] = self.radar[self.steps[batch]].float()
            if "lidar" in self.modalities:
                inputs["lidar"] = self.lidar[self.steps[batch]].float()
            yield inputs, self.targets[batch]
