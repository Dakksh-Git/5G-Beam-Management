import hydra
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from beammgmt.data.deepmimo import DeepMIMOBeamDataset
from beammgmt.data.deepsense6g import DeepSense6GBeamDataset
from beammgmt.data.splitting import split_dataset
from beammgmt.data.synthetic import SyntheticBeamDataset
from beammgmt.eval.metrics import distance_based_accuracy, persistence_logits, topk_accuracy
from beammgmt.models.lstm import BeamLSTM
from beammgmt.models.multimodal import MultimodalBeamTransformer
from beammgmt.models.transformer import BeamTransformer
from beammgmt.train.trainer import Trainer
from beammgmt.utils.seed import set_seed


def build_dataset(cfg: DictConfig):
    if cfg.data.name == "synthetic":
        return SyntheticBeamDataset(
            num_beams=cfg.data.num_beams,
            seq_len=cfg.data.seq_len,
            num_sequences=cfg.data.num_sequences,
            walk_std=cfg.data.walk_std,
            momentum=cfg.data.momentum,
            seed=cfg.data.seed,
        )
    if cfg.data.name == "deepmimo":
        return DeepMIMOBeamDataset(
            scenario_name=cfg.data.scenario_name,
            scenarios_dir=cfg.data.scenarios_dir,
            tx_sets=list(cfg.data.tx_sets),
            rx_set=cfg.data.rx_set,
            num_beams=cfg.data.num_beams,
            num_bs_antennas=cfg.data.num_bs_antennas,
            seq_len=cfg.data.seq_len,
            num_rows=cfg.data.num_rows,
        )
    if cfg.data.name == "deepsense6g":
        return DeepSense6GBeamDataset(
            scenario_dir=cfg.data.scenario_dir,
            csv_name=cfg.data.csv_name,
            num_beams=cfg.data.num_beams,
            seq_len=cfg.data.seq_len,
            horizon=cfg.data.horizon,
            # beam history is always loaded: the persistence baseline needs it
            modalities=("beam", *(m for m in cfg.model.get("modalities", []) if m != "beam")),
            image_width_bins=cfg.data.image_width_bins,
            cache_dir=cfg.data.cache_dir,
        )
    raise ValueError(f"Unknown data.name '{cfg.data.name}'")


def report_persistence_baseline(val_loader: DataLoader, num_beams: int) -> None:
    """Print what "repeat the last beam" scores on val -- the floor every model must clear."""
    batches = list(val_loader)
    history = torch.cat([h["beam"] if isinstance(h, dict) else h for h, _ in batches])
    targets = torch.cat([t for _, t in batches])
    logits = persistence_logits(history, num_beams)
    acc = topk_accuracy(logits, targets, ks=(1, 3))
    dba = distance_based_accuracy(logits, targets)
    print(f"persistence baseline ({len(targets)} val sequences) | top1 {acc[1]:.4f} | top3 {acc[3]:.4f} | dba {dba:.4f}")


def build_model(cfg: DictConfig):
    num_beams = cfg.data.num_beams
    if cfg.model.name == "lstm":
        return BeamLSTM(
            num_beams=num_beams,
            embed_dim=cfg.model.embed_dim,
            hidden_dim=cfg.model.hidden_dim,
            num_layers=cfg.model.num_layers,
            dropout=cfg.model.dropout,
        )
    if cfg.model.name == "transformer":
        return BeamTransformer(
            num_beams=num_beams,
            embed_dim=cfg.model.embed_dim,
            num_heads=cfg.model.num_heads,
            num_layers=cfg.model.num_layers,
            ff_dim=cfg.model.ff_dim,
            dropout=cfg.model.dropout,
            max_seq_len=cfg.data.seq_len,
        )
    if cfg.model.name == "multimodal":
        return MultimodalBeamTransformer(
            num_beams=num_beams,
            modalities=tuple(cfg.model.modalities),
            embed_dim=cfg.model.embed_dim,
            num_heads=cfg.model.num_heads,
            num_layers=cfg.model.num_layers,
            ff_dim=cfg.model.ff_dim,
            dropout=cfg.model.dropout,
            max_seq_len=cfg.data.seq_len,
            image_width_bins=cfg.data.get("image_width_bins", 16),
        )
    raise ValueError(f"Unknown model.name '{cfg.model.name}'")


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    set_seed(cfg.train.seed)

    dataset = build_dataset(cfg)
    train_set, val_set = split_dataset(dataset, cfg.data.val_split, cfg.train.seed)

    train_loader = DataLoader(train_set, batch_size=cfg.data.batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=cfg.data.batch_size, shuffle=False, pin_memory=True)

    report_persistence_baseline(val_loader, cfg.data.num_beams)

    model = build_model(cfg)
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
        run_name=cfg.run_name,
    )
    final = trainer.fit(cfg.train.num_epochs)
    print(
        f"final | top1 {final['top1_acc']:.4f} | top3 {final['top3_acc']:.4f} "
        f"| top5 {final['top5_acc']:.4f} | dba {final['dba']:.4f} | val_loss {final['loss']:.4f}"
    )


if __name__ == "__main__":
    main()
