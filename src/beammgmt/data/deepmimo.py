"""DeepMIMO-backed beam-sequence dataset.

Real ray-traced mmWave channels from an outdoor DeepMIMO scenario (default: 'o1_60',
18-BS street scenario, 60 GHz), loaded via the official `deepmimo` v4 pip package.

DeepMIMO gives static per-location channel snapshots, not native sequences. This
loader turns spatially contiguous rows of the receiver grid into UE trajectories:
consecutive grid indices are confirmed (empirically, see docs/RESEARCH.md) to be
~0.2m apart along a straight line, i.e. a UE driving past the BS — the standard
proxy used in the literature for turning DeepMIMO snapshots into a tracking/
prediction task.

Each snapshot is labeled with its optimal beam index from a steering-vector
codebook (64 steering vectors at angles spaced uniformly over +/-60 degrees azimuth;
note: uniform in angle, so not a strict DFT codebook, which is uniform in sin(angle) --
audit note 2026-11-04, labels unchanged so earlier results stay valid), chosen by matched-filter
beamforming gain |h @ w|^2 — the standard DeepMIMO beam-prediction labeling
convention used across the literature (arXiv:1902.06435 and follow-ups).
"""

import deepmimo as dm
import numpy as np
import torch
from torch.utils.data import Dataset


def _build_dft_codebook(num_antennas: int, num_beams: int, spacing: float = 0.5) -> np.ndarray:
    """Beam codebook: num_beams steering vectors at angles spaced uniformly over +/-60 degrees.

    `steering_vec`'s `array` argument is a panel-shape tuple (Mx, My), matching the
    same convention as ChannelParameters.bs_antenna.shape — not a list of positions.
    """
    angles = np.linspace(-60, 60, num_beams)
    panel_shape = (num_antennas, 1)
    codebook = np.stack([dm.steering_vec(panel_shape, phi=angle, spacing=spacing) for angle in angles])
    return codebook.reshape(num_beams, num_antennas)


def _optimal_beam_indices(channel: np.ndarray, codebook: np.ndarray) -> np.ndarray:
    """channel: (n_ue, n_rx_ant, n_bs_ant, n_taps) -> (n_ue,) best beam index per user.

    Uses the first Rx antenna and first tap (narrowband, single-antenna UE) — matches
    the simplification the beam-prediction literature makes when treating this as a
    codebook classification task rather than full CSI feedback.
    """
    h = channel[:, 0, :, 0]  # (n_ue, n_bs_ant)
    gains = np.abs(h @ codebook.conj().T) ** 2  # (n_ue, num_beams)
    return gains.argmax(axis=1)


class DeepMIMOBeamDataset(Dataset):
    """Beam-sequence dataset spanning multiple BS locations (tx_sets).

    Each tx_set is a different physical BS position looking at the same street grid,
    so pooling across tx_sets gives real angular/geometric diversity — not just more
    rows of the same BS-street pair. `tx_ids`/`row_ids` are kept per-sequence so a
    later evaluation can hold out entire BS or street segments for a proper seen/
    unseen split (see docs/RESEARCH.md section 7), instead of a random split that
    leaks geographically adjacent points between train and val.
    """

    def __init__(
        self,
        scenario_name: str = "o1_60",
        scenarios_dir: str = "data/raw/deepmimo",
        tx_sets: list[int] | None = None,
        rx_set: int = 0,
        num_beams: int = 64,
        num_bs_antennas: int = 32,
        seq_len: int = 8,
        num_rows: int | None = None,
    ):
        if tx_sets is None:
            tx_sets = list(range(3, 21))  # all 18 BS locations in o1_60

        dm.config.set("scenarios_folder", scenarios_dir)
        codebook = _build_dft_codebook(num_bs_antennas, num_beams)

        params = dm.ChannelParameters()
        params.bs_antenna.shape = [num_bs_antennas, 1]
        params.ue_antenna.shape = [1, 1]

        sequences, tx_ids, row_ids = [], [], []
        for tx_set in tx_sets:
            raw = dm.load(scenario_name, tx_sets=[tx_set], rx_sets=[rx_set])
            if isinstance(raw, dm.MacroDataset):
                raw = raw[0]

            row_len, total_rows = int(raw.grid_size[0]), int(raw.grid_size[1])
            rows_to_use = total_rows if num_rows is None else min(num_rows, total_rows)

            for row in range(rows_to_use):
                row_idxs = np.arange(row * row_len, (row + 1) * row_len)
                row_ds = raw.trim(idxs=row_idxs)
                channel = row_ds.compute_channels(params)
                beams = _optimal_beam_indices(channel, codebook)

                for start in range(len(beams) - seq_len):
                    sequences.append(beams[start : start + seq_len + 1])
                    tx_ids.append(tx_set)
                    row_ids.append(row)

        self.sequences = np.array(sequences, dtype=np.int64)
        self.tx_ids = np.array(tx_ids, dtype=np.int64)
        self.row_ids = np.array(row_ids, dtype=np.int64)
        self.num_beams = num_beams
        self.seq_len = seq_len

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        seq = self.sequences[idx]
        history = torch.from_numpy(seq[:-1].copy())
        target = torch.tensor(seq[-1])
        return history, target
