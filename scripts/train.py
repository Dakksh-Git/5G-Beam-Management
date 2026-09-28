import hydra
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, random_split

from beammgmt.data.deepmimo import DeepMIMOBeamDataset
from beammgmt.data.synthetic import SyntheticBeamDataset
from beammgmt.models.lstm import BeamLSTM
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
            tx_set=cfg.data.tx_set,
            rx_set=cfg.data.rx_set,
            num_beams=cfg.data.num_beams,
            num_bs_antennas=cfg.data.num_bs_antennas,
            seq_len=cfg.data.seq_len,
            num_rows=cfg.data.num_rows,
        )
    raise ValueError(f"Unknown data.name '{cfg.data.name}'")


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
    raise ValueError(f"Unknown model.name '{cfg.model.name}'")


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    set_seed(cfg.train.seed)

    dataset = build_dataset(cfg)
    val_size = int(len(dataset) * cfg.data.val_split)
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(
        dataset, [train_size, val_size], generator=torch.Generator().manual_seed(cfg.train.seed)
    )

    train_loader = DataLoader(train_set, batch_size=cfg.data.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=cfg.data.batch_size, shuffle=False)

    model = build_model(cfg)
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
        run_name=cfg.run_name,
    )
    trainer.fit(cfg.train.num_epochs)


if __name__ == "__main__":
    main()
