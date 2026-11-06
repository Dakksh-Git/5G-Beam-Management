"""3GPP BM-Case2 (temporal beam prediction) inputs on measured DeepSense6G power vectors.

TR 38.843 BM-Case2: from L1-RSRP measurements of a small beam set "Set B" at past time
instants, predict the best beam of the full set "Set A" (here the 64-beam codebook) at a
future instant. The earlier temporal models of this project read the TRUE best beam of
every history step instead, which a real system only knows after sweeping all 64 beams
at every step (docs/AUDIT_20261106.md finding 8). Here the only radio input is what a
Set B sweep would measure: the K Set B powers of each history step.

Per sample, the K Set B powers become dB over a noise floor, clipped and scaled
(`rsrp_features`). The floor is a scalar the caller computes on TRAINING passes only.
`Case2Batches` serves these as the "rsrp" modality and never puts the true beam history
into the model inputs.
"""

from __future__ import annotations

import numpy as np
import torch

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset, WindowBatches

SET_B_PATTERNS = ("uniform", "aligned", "random")
RSRP_CLIP_DB = (-3.0, 20.0)  # S31: measured beams sit at -0.5..+7 dB over the floor (99.9th pct 6.7 dB)
RSRP_SCALE_DB = 5.0


def case2_set_b(num_beams: int, k: int, pattern: str = "uniform", seed: int = 0) -> np.ndarray:
    """Sorted Set B beam indices (K of `num_beams`), fixed for a whole run.

    uniform: evenly spaced, centred in their bins (64, 8 -> 4, 12, ..., 60), as BM-Case1
             (beammgmt.eval.spatial.uniform_set_b) when K divides num_beams;
    aligned: evenly spaced from beam 0 (64, 8 -> 0, 8, ..., 56);
    random:  K distinct beams drawn once with `seed`.
    For K not dividing num_beams the evenly spaced patterns round a linspace.
    """
    if not 1 <= k <= num_beams:
        raise ValueError(f"Set B size {k} must be in 1..{num_beams}")
    if pattern == "uniform":
        step = num_beams / k
        out = np.floor(np.arange(k) * step + step / 2).astype(np.int64)
    elif pattern == "aligned":
        out = np.floor(np.arange(k) * (num_beams / k)).astype(np.int64)
    elif pattern == "random":
        out = np.sort(np.random.default_rng(seed).choice(num_beams, size=k, replace=False)).astype(np.int64)
    else:
        raise ValueError(f"pattern must be one of {SET_B_PATTERNS}, got {pattern!r}")
    if len(np.unique(out)) != k:
        raise AssertionError("Set B indices are not distinct")
    return out


def rsrp_features(
    powers: np.ndarray, set_b: np.ndarray, floor: float, clip_db: tuple[float, float] = RSRP_CLIP_DB,
    scale_db: float = RSRP_SCALE_DB,
) -> np.ndarray:
    """(n, num_beams) linear powers -> (n, K) float32: Set B dB over `floor`, clipped, / scale.

    Purely per sample: row j depends only on powers[j]. An unmeasured beam (power 0, the
    loader's NaN -> 0) lands on the lower clip.
    """
    p = np.maximum(powers[:, set_b].astype(np.float64), 1e-12)
    db = 10.0 * np.log10(p / floor)
    return (np.clip(db, *clip_db) / scale_db).astype(np.float32)


class Case2Batches(WindowBatches):
    """WindowBatches whose inputs are {"rsrp", and optionally "gps", "image"}, never "beam".

    `rsrp` is the (n_samples, K) output of `rsrp_features` for the whole scenario; a batch
    gets its rows at the window's history steps (the same steps every other modality
    uses), so the target sample and anything after it are never read. `inputs` names the
    modalities to serve; "gps" / "image" must be loaded on the dataset.
    """

    def __init__(
        self, dataset: DeepSense6GBeamDataset, indices: np.ndarray, batch_size: int, shuffle: bool, device: str,
        rsrp: np.ndarray, inputs: tuple[str, ...] = ("rsrp",), seed: int = 0,
    ):
        if "beam" in inputs:
            raise ValueError("BM-Case2 inputs must not include the true beam history")
        if len(rsrp) != len(dataset.beams):
            raise ValueError(f"rsrp has {len(rsrp)} rows, dataset has {len(dataset.beams)} samples")
        missing = {m for m in inputs if m != "rsrp"} - set(dataset.modalities)
        if missing:
            raise ValueError(f"dataset was built without {sorted(missing)}")
        super().__init__(dataset, indices, batch_size, shuffle, device, seed=seed)
        self.inputs = tuple(inputs)
        self.rsrp = torch.from_numpy(np.ascontiguousarray(rsrp, dtype=np.float32)).to(device)

    def __iter__(self):
        n = len(self.targets)
        order = torch.randperm(n, generator=self.generator) if self.shuffle else torch.arange(n)
        order = order.to(self.targets.device)
        for start in range(0, n, self.batch_size):
            batch = order[start : start + self.batch_size]
            steps = self.steps[batch]
            out = {"rsrp": self.rsrp[steps]}
            if "gps" in self.inputs:
                out["gps"] = self.gps[steps]
            if "image" in self.inputs:
                out["image"] = self.image[steps].float()
            yield out, self.targets[batch]
