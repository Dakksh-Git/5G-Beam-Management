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

from typing import Any

from beammgmt.v2.pipeline import _compat

MODEL_MODALITIES: dict[str, tuple[str, ...]] = {
    "tf_gps": ("gps",),
    "tf_beam": ("beam",),
    "tf_beam_gps": ("beam", "gps"),
}
LEARNED_MODELS: tuple[str, ...] = tuple(MODEL_MODALITIES)


def build_model(name: str, num_beams: int, seq_len: int, gps_dim: int, seed: int) -> Any:
    """A freshly initialised, seeded model (``set_seed(seed)`` first, as v1 does before building)."""
    if name not in MODEL_MODALITIES:
        raise KeyError(f"unknown learned model {name!r}; known: {LEARNED_MODELS}")
    mods = MODEL_MODALITIES[name]
    _compat.set_seed(seed)
    kw: dict[str, Any] = {"token_norm": True, "norm_first": True}
    if "gps" in mods:
        kw["gps_dim"] = gps_dim
    return _compat.MultimodalBeamTransformer(num_beams=num_beams, modalities=mods, max_seq_len=seq_len, **kw)
