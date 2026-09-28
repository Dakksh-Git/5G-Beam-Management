"""Synthetic beam-sequence dataset for pipeline smoke-testing.

Not a research dataset — this exists purely to validate the data -> model -> training
-> metrics pipeline end-to-end before wiring in DeepMIMO/DeepSense6G. It simulates a UE
whose optimal beam index drifts smoothly over time (a random walk with momentum over
the codebook's angular axis), which gives the model real temporal structure to learn —
a next-beam predictor should comfortably beat random-guess (1/num_beams) accuracy here.
If it doesn't, that's a bug in the pipeline, not the model.
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class SyntheticBeamDataset(Dataset):
    def __init__(
        self,
        num_beams: int = 64,
        seq_len: int = 8,
        num_sequences: int = 5000,
        walk_std: float = 1.5,
        momentum: float = 0.8,
        seed: int = 0,
    ):
        self.num_beams = num_beams
        self.seq_len = seq_len

        rng = np.random.default_rng(seed)
        sequences = np.zeros((num_sequences, seq_len + 1), dtype=np.int64)
        for i in range(num_sequences):
            pos = rng.uniform(0, num_beams)
            vel = 0.0
            for t in range(seq_len + 1):
                vel = momentum * vel + rng.normal(0, walk_std)
                pos = (pos + vel) % num_beams
                sequences[i, t] = int(pos)
        self.sequences = sequences

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        seq = self.sequences[idx]
        history = torch.from_numpy(seq[:-1].copy())
        target = torch.tensor(seq[-1])
        return history, target
