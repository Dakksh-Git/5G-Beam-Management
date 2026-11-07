import torch
from torch import nn

from beammgmt.models.multimodal import MultimodalBeamTransformer


class GatedFusionBeamModel(nn.Module):
    """Late fusion with a learned per-sample gate (exploratory, after the confirmatory camera result).

    Early fusion (`tf_all`) made the camera hurt on S32-S34, and an equal-weight average of the GPS and
    camera models helped where the camera was strong (S9) but hurt where it was weak (S33). This model
    learns the weight per sample instead:

        p = (1 - g) * p_main + g * p_cam,   g = sigmoid(MLP(confidence features))

    * `main` is a transformer over the non-camera inputs (GPS by default), `cam` one over the camera
      log-probs only, both the usual MultimodalBeamTransformer.
    * The gate sees five detached scalars: each branch's entropy and top probability, and their
      agreement sum(p_main * p_cam). Detached, so the gate is a pure combiner and cannot reshape the
      branches.
    * The gate's output bias starts at -2 (g ~ 0.12): the model starts close to the main branch and
      has to learn to trust the camera.
    * Each branch also gets its own cross-entropy (`aux_logits`, weight `aux_weight`), the uni-modal
      supervision that counters modality competition (Du et al., ICML 2023). The Trainer adds it.

    forward() returns log p, which CrossEntropyLoss treats exactly as the mixture's log-likelihood.
    """

    def __init__(self, num_beams: int, main_modalities: tuple[str, ...] = ("gps",), aux_weight: float = 0.5,
                 gate_hidden: int = 16, **kwargs):
        super().__init__()
        if "image" in main_modalities:
            raise ValueError("the camera is the gated branch, not part of main")
        self.modalities = tuple(main_modalities) + ("image",)
        self.main = MultimodalBeamTransformer(num_beams=num_beams, modalities=main_modalities, **kwargs)
        self.cam = MultimodalBeamTransformer(num_beams=num_beams, modalities=("image",), **kwargs)
        self.gate = nn.Sequential(nn.Linear(5, gate_hidden), nn.GELU(), nn.Linear(gate_hidden, 1))
        nn.init.constant_(self.gate[-1].bias, -2.0)
        self.aux_weight = aux_weight
        self.aux_logits = None
        self.last_gate = None

    @staticmethod
    def _entropy(p: torch.Tensor) -> torch.Tensor:
        return -(p * p.clamp_min(1e-12).log()).sum(dim=1)

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        la, lb = self.main(inputs), self.cam(inputs)
        pa, pb = la.softmax(dim=1), lb.softmax(dim=1)
        with torch.no_grad():
            feats = torch.stack([self._entropy(pa), self._entropy(pb), pa.max(dim=1).values, pb.max(dim=1).values,
                                 (pa * pb).sum(dim=1)], dim=1)
        g = torch.sigmoid(self.gate(feats))  # (B, 1)
        self.aux_logits = (la, lb) if self.training else None
        self.last_gate = g.detach().squeeze(1)
        return ((1.0 - g) * pa + g * pb).clamp_min(1e-12).log()
