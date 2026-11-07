import torch

from beammgmt.eval.protocol import CONFIGS, build_model
from beammgmt.models.gated import GatedFusionBeamModel
from beammgmt.train.trainer import Trainer


def _batch(b=6, t=8):
    return {"gps": torch.randn(b, t, 18), "image": torch.randn(b, t, 1, 64)}


def test_gated_outputs_log_probs_and_starts_near_main():
    torch.manual_seed(0)
    m = build_model(*CONFIGS["gate_gps_cam"], 64, 8, gps_dim=18, image_width_bins=1, image_feature_dim=64,
                    norm_first=True, token_norm=True)
    assert isinstance(m, GatedFusionBeamModel)
    m.eval()
    out = m(_batch())
    assert out.shape == (6, 64) and torch.allclose(out.exp().sum(1), torch.ones(6), atol=1e-4)
    assert m.aux_logits is None and (m.last_gate < 0.3).all()


def test_trainer_adds_branch_losses():
    torch.manual_seed(0)
    m = GatedFusionBeamModel(64, ("gps",), gps_dim=18, image_width_bins=1, image_feature_dim=64, max_seq_len=8)
    batches = [(_batch(), torch.randint(0, 64, (6,))) for _ in range(2)]

    class L(list):
        dataset = range(12)

    tr = Trainer(m, L(batches), L(batches), device="cpu", log_dir="outputs/_tmp_logs", checkpoint_dir="outputs/_tmp_ck",
                 verbose=False)
    loss = tr.train_epoch(0)
    m.train()
    x, y = batches[0]
    mix = torch.nn.functional.cross_entropy(m(x), y).item()
    assert loss > mix  # mixture loss plus the two weighted branch losses
