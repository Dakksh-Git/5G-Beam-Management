"""DeepMIMO-backed beam-sequence dataset.

Real ray-traced mmWave channels from an outdoor DeepMIMO scenario (default: 'o1_60',
18-BS street scenario, 60 GHz), loaded via the official `deepmimo` v4 pip package.

DeepMIMO gives static per-location channel snapshots, not native sequences. This
loader turns spatially contiguous rows of the receiver grid into UE trajectories:
consecutive grid indices are confirmed (empirically, see docs/RESEARCH.md) to be
~0.2m apart along a straight line, i.e. a UE driving past the BS — the standard
proxy used in the literature for turning DeepMIMO snapshots into a tracking/
prediction task.

Each snapshot is labeled with its optimal beam index from a DFT beamforming
codebook (steering vectors spanning +/-60 degrees azimuth), chosen by matched-filter
beamforming gain |h @ w|^2 — the standard DeepMIMO beam-prediction labeling
convention used across the literature (arXiv:1902.06435 and follow-ups).
"""

import deepmimo as dm
import numpy as np
import torch
from torch.utils.data import Dataset


def _build_dft_codebook(num_antennas: int, num_beams: int, spacing: float = 0.5) -> np.ndarray:
    """DFT beam codebook: num_beams steering vectors spanning +/-60 degrees azimuth.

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
    def __init__(
        self,
        scenario_name: str = "o1_60",
        scenarios_dir: str = "data/raw/deepmimo",
        tx_set: int = 3,
        rx_set: int = 0,
        num_beams: int = 64,
        num_bs_antennas: int = 32,
        seq_len: int = 8,
        num_rows: int | None = None,
    ):
        dm.config.set("scenarios_folder", scenarios_dir)
        raw = dm.load(scenario_name, tx_sets=[tx_set], rx_sets=[rx_set])
        if isinstance(raw, dm.MacroDataset):
            raw = raw[0]

        row_len, total_rows = int(raw.grid_size[0]), int(raw.grid_size[1])
        rows_to_use = total_rows if num_rows is None else min(num_rows, total_rows)

        params = dm.ChannelParameters()
        params.bs_antenna.shape = [num_bs_antennas, 1]
        params.ue_antenna.shape = [1, 1]

        codebook = _build_dft_codebook(num_bs_antennas, num_beams)

        sequences = []
        for row in range(rows_to_use):
            row_idxs = np.arange(row * row_len, (row + 1) * row_len)
            row_ds = raw.trim(idxs=row_idxs)
            channel = row_ds.compute_channels(params)
            beams = _optimal_beam_indices(channel, codebook)

            for start in range(len(beams) - seq_len):
                sequences.append(beams[start : start + seq_len + 1])

        self.sequences = np.array(sequences, dtype=np.int64)
        self.num_beams = num_beams
        self.seq_len = seq_len

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        seq = self.sequences[idx]
        history = torch.from_numpy(seq[:-1].copy())
        target = torch.tensor(seq[-1])
        return history, target
