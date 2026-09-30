from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from beammgmt.eval.metrics import distance_based_accuracy, topk_accuracy


def _to_device(inputs, device: str):
    """Model inputs are a beam-history tensor, or a dict of per-modality tensors."""
    if isinstance(inputs, dict):
        return {name: value.to(device, non_blocking=True) for name, value in inputs.items()}
    return inputs.to(device, non_blocking=True)


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        log_dir: str | Path = "outputs/logs",
        checkpoint_dir: str | Path = "outputs/checkpoints",
        run_name: str = "run",
        verbose: bool = True,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device

        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.criterion = nn.CrossEntropyLoss()

        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(Path(log_dir) / run_name))
        self.run_name = run_name
        self.verbose = verbose
        self.best_val_top1 = 0.0

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        batches = tqdm(self.train_loader, desc=f"train epoch {epoch}", leave=False, disable=not self.verbose)
        for history, target in batches:
            history = _to_device(history, self.device)
            target = target.to(self.device, non_blocking=True)

            self.optimizer.zero_grad()
            logits = self.model(history)
            loss = self.criterion(logits, target)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * target.size(0)

        avg_loss = total_loss / len(self.train_loader.dataset)
        self.writer.add_scalar("train/loss", avg_loss, epoch)
        return avg_loss

    @torch.no_grad()
    def predict(self, loader) -> tuple[torch.Tensor, torch.Tensor]:
        """(logits, targets) over a loader, in loader order."""
        self.model.eval()
        all_logits, all_targets = [], []
        for history, target in loader:
            history = _to_device(history, self.device)
            target = target.to(self.device, non_blocking=True)
            all_logits.append(self.model(history))
            all_targets.append(target)
        return torch.cat(all_logits), torch.cat(all_targets)

    @torch.no_grad()
    def evaluate(self, epoch: int) -> dict:
        logits, targets = self.predict(self.val_loader)

        acc = topk_accuracy(logits, targets, ks=(1, 3, 5))
        dba = distance_based_accuracy(logits, targets)
        val_loss = self.criterion(logits, targets).item()

        metrics = {"loss": val_loss, "dba": dba, **{f"top{k}_acc": v for k, v in acc.items()}}
        for name, value in metrics.items():
            self.writer.add_scalar(f"val/{name}", value, epoch)

        if acc[1] > self.best_val_top1:
            self.best_val_top1 = acc[1]
            self.save_checkpoint("best.pt")

        return metrics

    def fit(self, num_epochs: int) -> dict:
        """Train for num_epochs; returns the last epoch's val metrics (no best-epoch picking)."""
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=num_epochs)
        for epoch in range(1, num_epochs + 1):
            train_loss = self.train_epoch(epoch)
            val_metrics = self.evaluate(epoch)
            self.writer.add_scalar("train/lr", scheduler.get_last_lr()[0], epoch)
            if self.verbose:
                print(
                    f"epoch {epoch:3d} | train_loss {train_loss:.4f} | val_loss {val_metrics['loss']:.4f} "
                    f"| top1 {val_metrics['top1_acc']:.4f} | top3 {val_metrics['top3_acc']:.4f} "
                    f"| dba {val_metrics['dba']:.4f}"
                )
            scheduler.step()
        self.save_checkpoint("last.pt")
        return val_metrics

    def save_checkpoint(self, filename: str):
        torch.save(self.model.state_dict(), self.checkpoint_dir / f"{self.run_name}_{filename}")
