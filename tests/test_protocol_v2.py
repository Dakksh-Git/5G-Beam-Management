"""Protocol v2 pieces (docs/AUDIT_20261106.md): causal GPS, geometry features, inner pass split,
early stopping, pre-LN / token-norm models."""

import numpy as np
import torch

from beammgmt.data.deepsense6g import GEO_BEARING_HARMONICS, causal_positions, geo_features
from beammgmt.data.splitting import inner_pass_split
from beammgmt.models.lstm import MultimodalBeamLSTM
from beammgmt.models.multimodal import MultimodalBeamTransformer
from beammgmt.train.trainer import Trainer


def test_causal_positions_never_use_a_later_fix():
    seq = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    pos = np.array([[0, 0], [1, 0], [99, 99], [3, 0], [4, 0], [7, 7], [5, 0], [6, 0]], dtype=float)
    interp = np.array([0, 0, 1, 0, 0, 1, 0, 0], dtype=bool)
    out, valid = causal_positions(pos, seq, interp)
    np.testing.assert_allclose(out[2], [2, 0])  # extrapolated from fixes 0 and 1, not the 99 or the later fix 3
    assert not valid[5] and np.all(out[5] == 0)  # pass 1 starts interpolated: no causal position
    assert valid[[0, 1, 2, 3, 4, 6, 7]].all()
    # changing every later sample must not change an extrapolated one
    pos2 = pos.copy()
    pos2[3:] += 50
    out2, _ = causal_positions(pos2, seq, interp)
    np.testing.assert_allclose(out2[2], out[2])


def test_geo_features_shape_scale_and_displacement():
    seq = np.array([0, 0, 0, 1, 1])
    pos = np.array([[10.0, 20.0], [10.5, 20.0], [11.0, 20.0], [-5.0, 30.0], [-5.0, 30.5]])
    valid = np.array([True, True, True, True, False])
    f = geo_features(pos, valid, seq)
    assert f.shape == (5, 2 + 1 + 2 * len(GEO_BEARING_HARMONICS) + 2 + 1)
    np.testing.assert_allclose(f[1, -3:-1], [0.5, 0.0])  # displacement within a pass
    np.testing.assert_allclose(f[3, -3:-1], [0.0, 0.0])  # pass start
    assert f[4, -1] == 0 and np.all(f[4, :-1] == 0)  # invalid sample zeroed, flag 0
    assert np.abs(f[:, 3:3 + 2 * len(GEO_BEARING_HARMONICS)]).max() <= 1.0


def test_inner_pass_split_holds_back_whole_passes():
    groups = np.repeat(np.arange(20), 10)
    train_idx = np.flatnonzero(groups < 16)
    fit, sel = inner_pass_split(train_idx, groups, 0.25, seed=3)
    assert len(fit) + len(sel) == len(train_idx)
    assert not set(groups[fit]) & set(groups[sel])
    assert set(groups[sel]) <= set(range(16)) and len(set(groups[sel])) == 4


class _Loader:
    def __init__(self, x, y, batch=16):
        self.x, self.y, self.batch, self.dataset = x, y, batch, x

    def __len__(self):
        return -(-len(self.y) // self.batch)

    def __iter__(self):
        for i in range(0, len(self.y), self.batch):
            yield self.x[i:i + self.batch], self.y[i:i + self.batch]


def test_early_stopping_restores_the_best_selection_epoch(tmp_path):
    torch.manual_seed(0)
    x = torch.randint(0, 8, (64, 4))
    y = x[:, -1].clone()
    xs, ys = torch.randint(0, 8, (32, 4)), torch.randint(0, 8, (32,))  # unlearnable selection set
    model = MultimodalBeamTransformer(8, ("beam",), embed_dim=16, num_heads=2, num_layers=1, ff_dim=32,
                                      max_seq_len=4, norm_first=True)
    tr = Trainer(model, _Loader(x, y), _Loader(xs, ys), device="cpu", log_dir=tmp_path, checkpoint_dir=tmp_path,
                 verbose=False, grad_clip=1.0)
    info = tr.fit_early_stopping(_Loader(xs, ys), max_epochs=40, warmup_epochs=2, patience=5)
    assert info["epochs_run"] < 40 and info["best_epoch"] <= info["epochs_run"] - 5
    assert abs(tr.selection_loss(_Loader(xs, ys)) - info["select_loss"]) < 1e-5  # best weights restored
    assert (tmp_path / "run_last.pt").exists()


def test_v2_models_build_and_run():
    b, t = 3, 8
    inputs = {"beam": torch.randint(0, 64, (b, t)), "gps": torch.randn(b, t, 17), "image": torch.randn(b, t, 1, 64)}
    tf = MultimodalBeamTransformer(64, ("beam", "gps", "image"), max_seq_len=t, gps_dim=17, image_width_bins=1,
                                   image_feature_dim=64, norm_first=True, token_norm=True)
    lstm = MultimodalBeamLSTM(64, ("beam", "gps", "image"), gps_dim=17, image_width_bins=1, image_feature_dim=64,
                              strip_dim=64, token_norm=True)
    assert tf(inputs).shape == (b, 64) and lstm(inputs).shape == (b, 64)
    # v1 defaults keep the old parameter names, so saved checkpoints still load
    old = MultimodalBeamTransformer(64, ("gps",), max_seq_len=t)
    assert "encoder.norm.weight" not in old.state_dict()
