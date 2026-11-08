"""The three learned E1 predictors, all the v1 ``MultimodalBeamTransformer`` with the v1 recipe-v2 switches.

* ``tf_gps``      modalities ("gps",)         GPS-history tokens only (the v1 tf_gps config).
* ``tf_beam``     modalities ("beam",)        beam-history tokens only (the v1 tf_beam config).
* ``tf_beam_gps`` modalities ("beam", "gps")  early fusion of the two streams.

Fusion mechanism (reused from v1, nothing new is invented): ``MultimodalBeamTransformer`` turns every
modality into tokens of one width (beam index -> learned embedding, GPS feature vector -> MLP + LayerNorm),
adds the sinusoidal time encoding and a learned per-modality embedding, concatenates ALL tokens
(a learned [CLS] first, then T beam tokens, then T GPS tokens) and runs one shared self-attention stack, so
each token attends across both time and modality; the head reads the [CLS] token. This is the same
mechanism v1 used for ``tf_all`` / ``tf_beam_image`` (early, token-level fusion), without the camera tokens.

Hyper-parameters are those of ``beammgmt.eval.protocol.build_model`` / ``model_extras`` under recipe v2:
embed 64, 4 heads, 3 layers, FF 256, dropout 0.1, pre-LN (``norm_first``), GPS token LayerNorm
(``token_norm``), ``max_seq_len`` = the window length.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from beammgmt.v2.pipeline import _compat

MODEL_MODALITIES: dict[str, tuple[str, ...]] = {
    "tf_gps": ("gps",),
    "tf_beam": ("beam",),
    "tf_beam_gps": ("beam", "gps"),
}
LEARNED_MODELS: tuple[str, ...] = tuple(MODEL_MODALITIES)


# ------------------------------------------------------------------------------------------------ E3 arms


@dataclass(frozen=True)
class ArmSpec:
    """One E3 arm: which of the three single changes it switches on (E3_model_improvements.md)."""

    angle_tokens: bool = False  # A1: angle-aware beam tokens
    expected_db_loss: bool = False  # A2: expected-dB training loss (budget selection stays hard CE)
    regularise: bool = False  # A3: dropout 0.3, weight decay 1e-2, extended budget grid


ARMS: dict[str, ArmSpec] = {
    "a1": ArmSpec(angle_tokens=True),
    "a2": ArmSpec(expected_db_loss=True),
    "a3": ArmSpec(regularise=True),
    "a4": ArmSpec(angle_tokens=True, expected_db_loss=True, regularise=True),
}
ARM_NAMES: tuple[str, ...] = tuple(ARMS)
A3_DROPOUT = 0.3
A3_WEIGHT_DECAY = 1e-2
ANGLE_FREQS = 8  # sin and cos of pi * m * u, m = 1..8
EDB_CE_WEIGHT = 0.1


class AngleBeamEmbedding(nn.Module):
    """A1 beam token: learned embedding + linear map of [sin/cos(pi*m*u), m=1..8 ; delta-u] (u = steering coordinate).

    u = ``beam_to_steering`` (2b/(N-1) - 1). The sinusoids are fixed (not learned); only their linear map is.
    The delta channel is u_t - u_(t-1) over the history (0 at the oldest step), so a padded pass start reads 0.
    Frequencies pi*m (m <= 8) keep adjacent beams (du = 2/63) smoothly different: at most 8*pi*2/63 = 0.8 rad."""

    def __init__(self, num_beams: int, embed_dim: int) -> None:
        super().__init__()
        self.num_beams = num_beams
        self.embedding = nn.Embedding(num_beams, embed_dim)
        self.angle_proj = nn.Linear(2 * ANGLE_FREQS + 1, embed_dim)

    def features(self, beam: torch.Tensor) -> torch.Tensor:
        """(..., T) beam ids -> (..., T, 2*ANGLE_FREQS + 1) fixed features."""
        u = 2.0 * beam.float() / (self.num_beams - 1) - 1.0
        freqs = math.pi * torch.arange(1, ANGLE_FREQS + 1, device=beam.device, dtype=u.dtype)
        ang = u.unsqueeze(-1) * freqs
        delta = torch.cat([torch.zeros_like(u[..., :1]), u[..., 1:] - u[..., :-1]], dim=-1)
        return torch.cat([torch.sin(ang), torch.cos(ang), delta.unsqueeze(-1)], dim=-1)

    def forward(self, beam: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.embedding(beam) + self.angle_proj(self.features(beam))
        return out


def build_model(name: str, num_beams: int, seq_len: int, gps_dim: int, seed: int, arm: str | None = None) -> Any:
    """A freshly initialised, seeded model (``set_seed(seed)`` first, as v1 does before building).

    ``arm`` (E3) selects architecture changes: A1/A4 swap the beam embedding for ``AngleBeamEmbedding``, A3/A4 use
    dropout 0.3. With ``arm=None`` the construction is exactly the E1 one."""
    if name not in MODEL_MODALITIES:
        raise KeyError(f"unknown learned model {name!r}; known: {LEARNED_MODELS}")
    if arm is not None and arm not in ARMS:
        raise KeyError(f"unknown E3 arm {arm!r}; known: {ARM_NAMES}")
    mods = MODEL_MODALITIES[name]
    _compat.set_seed(seed)
    kw: dict[str, Any] = {"token_norm": True, "norm_first": True}
    if "gps" in mods:
        kw["gps_dim"] = gps_dim
    spec = ARMS[arm] if arm is not None else ArmSpec()
    if spec.regularise:
        kw["dropout"] = A3_DROPOUT
    model = _compat.MultimodalBeamTransformer(num_beams=num_beams, modalities=mods, max_seq_len=seq_len, **kw)
    if spec.angle_tokens:
        if "beam" not in mods:
            raise ValueError("A1 needs a beam modality")
        embed_dim = model.beam_embedding.embedding_dim
        model.beam_embedding = AngleBeamEmbedding(num_beams, embed_dim)
    return model
