"""DeepMIMO-backed beam-sequence dataset.

Blocked on a manual step: DeepMIMO scenario files require free registration and
download from the official DeepMIMO site (no programmatic/API download exists) before
this loader can be implemented against real data. See README.md "Next: real data".

Once a scenario is downloaded to data/raw/deepmimo/<scenario_name>/, implement this
against the actual `DeepMIMO` pip package's API (`DeepMIMO.generate_data(params)`) —
it returns per-user-location channel matrices, not sequences, so this loader will also
need a UE mobility/trajectory model to turn spatial snapshots into the beam-index
sequences the LSTM/transformer models expect (same (history, target) contract as
SyntheticBeamDataset).
"""

from torch.utils.data import Dataset


class DeepMIMOBeamDataset(Dataset):
    def __init__(self, scenario_dir: str, **kwargs):
        raise NotImplementedError(
            "DeepMIMO loader not yet implemented — needs a downloaded scenario "
            "(see README.md 'Next: real data') before this can be built against "
            "the real data shape."
        )
