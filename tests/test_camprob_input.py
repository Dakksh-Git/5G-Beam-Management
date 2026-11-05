import numpy as np
import torch

from beammgmt.eval.protocol import build_model


def test_models_accept_one_strip_of_64_camera_log_probs():
    """Cross-fitted camera log-probs enter as (B, T, 1, 64); crossval sizes the encoder from the file shape."""
    batch, seq_len = 3, 8
    inputs = {
        "beam": torch.randint(0, 64, (batch, seq_len)),
        "gps": torch.randn(batch, seq_len, 2),
        "image": torch.from_numpy(np.log(np.full((batch, seq_len, 1, 64), 1 / 64, dtype=np.float32))),
    }
    for kind in ("lstm", "transformer"):
        model = build_model(kind, ("beam", "gps", "image"), 64, seq_len, image_width_bins=1, image_feature_dim=64)
        assert model(inputs).shape[-1] == 64
