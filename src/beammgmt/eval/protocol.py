"""Shared pieces of the DeepSense6G cross-validation protocol.

Used by `scripts/crossval.py` (training runs) and `scripts/rescore_crossval.py`
(re-scoring saved checkpoints with metrics added later), so both build identical
models and compute identical metrics.
"""

import torch

from beammgmt.eval.metrics import (
    distance_based_accuracy,
    linear_extrapolation_logits,
    power_ratio,
    rsrp_difference_db,
    topk_accuracy,
    within_db_rate,
)
from beammgmt.models.gated import GatedFusionBeamModel
from beammgmt.models.lstm import MultimodalBeamLSTM
from beammgmt.models.multimodal import MultimodalBeamTransformer

# name -> (sequence model, input modalities)
CONFIGS = {
    "lstm_beam": ("lstm", ("beam",)),
    "tf_beam": ("transformer", ("beam",)),
    "tf_gps": ("transformer", ("gps",)),
    "lstm_image": ("lstm", ("image",)),
    "tf_image": ("transformer", ("image",)),
    "tf_beam_image": ("transformer", ("beam", "image")),
    "lstm_all": ("lstm", ("beam", "gps", "image")),
    "tf_all": ("transformer", ("beam", "gps", "image")),
    "lstm_radar": ("lstm", ("radar",)),
    "tf_radar": ("transformer", ("radar",)),
    "tf_beam_radar": ("transformer", ("beam", "radar")),
    "tf_image_radar": ("transformer", ("image", "radar")),
    "lstm_all_radar": ("lstm", ("beam", "gps", "image", "radar")),
    "tf_all_radar": ("transformer", ("beam", "gps", "image", "radar")),
    # LiDAR exists from Scenario 31 on (polar BEV maps, scripts/extract_lidar_features.py)
    "lstm_lidar": ("lstm", ("lidar",)),
    "tf_lidar": ("transformer", ("lidar",)),
    "tf_beam_lidar": ("transformer", ("beam", "lidar")),
    "tf_image_lidar": ("transformer", ("image", "lidar")),
    "lstm_all_lidar": ("lstm", ("beam", "gps", "image", "lidar")),
    "tf_all_lidar": ("transformer", ("beam", "gps", "image", "lidar")),
    # exploratory, after the confirmatory camera result: GPS branch + camera branch, learned per-sample gate
    "gate_gps_cam": ("gated", ("gps", "image")),
}

# Order of the summary-table columns. `rsrp_diff_db` and `within_1db` are the 3GPP TR
# 38.843 KPIs (average L1-RSRP difference of the top-1 beam; top-1 accuracy with a
# 1 dB margin). Records written before 2026-11-04 lack them until re-scored.
METRICS = ("top1", "top3", "top5", "dba", "power_ratio", "rsrp_diff_db", "within_1db")


def build_model(kind: str, modalities: tuple[str, ...], num_beams: int, seq_len: int, **extra):
    if kind == "lstm":
        return MultimodalBeamLSTM(num_beams=num_beams, modalities=modalities, **extra)
    if kind == "gated":
        main = tuple(m for m in modalities if m != "image")
        return GatedFusionBeamModel(num_beams=num_beams, main_modalities=main, max_seq_len=seq_len, **extra)
    return MultimodalBeamTransformer(num_beams=num_beams, modalities=modalities, max_seq_len=seq_len, **extra)


def model_extras(kind: str, modalities: tuple[str, ...], dataset, recipe: str = "v1", strip_dim: int = 64) -> dict:
    """Constructor arguments a config needs beyond (kind, modalities): input sizes read off the
    dataset, plus the v2 recipe's architecture switches. Every script that builds or reloads a
    model goes through this, so training and rescoring cannot drift apart."""
    extra = {}
    if "image" in modalities:  # (n, strips, dim): 16x512 ResNet strips, or 1x64 camera log-probs
        extra.update(image_width_bins=dataset.image_features.shape[1], image_feature_dim=dataset.image_features.shape[2])
    if "gps" in modalities:
        extra["gps_dim"] = dataset.gps_features.shape[1]
    if recipe == "v2":
        extra["token_norm"] = True
        extra.update({"norm_first": True} if kind in ("transformer", "gated") else {"strip_dim": strip_dim})
    return extra


def score(logits: torch.Tensor, targets: torch.Tensor, powers: torch.Tensor) -> dict:
    acc = topk_accuracy(logits, targets, ks=(1, 3, 5))
    return {
        "top1": acc[1],
        "top3": acc[3],
        "top5": acc[5],
        "dba": distance_based_accuracy(logits, targets),
        "power_ratio": power_ratio(logits, powers),
        "rsrp_diff_db": rsrp_difference_db(logits, powers).mean().item(),
        "within_1db": within_db_rate(logits, powers, margin_db=1.0),
    }


def fit_linear_baseline(history: torch.Tensor, targets: torch.Tensor, num_beams: int, horizon: int) -> int:
    """Choose the constant-velocity baseline's fit length on TRAINING windows only.

    Returns the `fit_steps` (1..seq_len) with the best training top-1; 1 means the
    best constant-velocity guess is plain persistence.
    """
    best_k, best_acc = 1, -1.0
    for k in range(1, history.size(1) + 1):
        logits = linear_extrapolation_logits(history, num_beams, horizon, k)
        acc = (logits.argmax(dim=1) == targets).float().mean().item()
        if acc > best_acc:
            best_k, best_acc = k, acc
    return best_k


def initial_image_suffix(args) -> str:
    """Image-feature suffix to build a dataset with: the run's --image-suffix, else fold 0's per-fold file.

    Scenarios cross-fitted from scratch (S32-S34) have only the per-fold camera files, no base
    ResNet features, so the dataset must not try to open the base file first."""
    if getattr(args, "image_suffix", ""):
        return args.image_suffix
    per_fold = getattr(args, "image_suffix_per_fold", "")
    return f"{per_fold}0" if per_fold else ""
