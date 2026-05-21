"""
SimCLR training loop with NT-Xent (InfoNCE) contrastive loss.
"""

import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

class NTXentLoss(nn.Module):
    """
    Normalized Temperature-scaled Cross-Entropy loss.

    Given a batch of 2N projections (N positive pairs), each sample's
    positive is its augmented counterpart; all other 2(N-1) samples are
    treated as negatives.
    """

    def __init__(self, temperature: float = 0.5):
        super().__init__()
        self.temperature = temperature

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        n = z1.size(0)
        z = torch.cat([z1, z2], dim=0)  # (2N, D)
        z = F.normalize(z, dim=1)

        sim = torch.mm(z, z.t()) / self.temperature  # (2N, 2N)

        # mask out self-similarity on the diagonal
        mask = torch.eye(2 * n, dtype=torch.bool, device=z.device)
        sim.masked_fill_(mask, float("-inf"))

        # positive indices: (i, i+N) and (i+N, i)
        labels = torch.cat(
            [torch.arange(n, 2 * n, device=z.device), torch.arange(n, device=z.device)]
        )

        loss = F.cross_entropy(sim, labels)
        return loss


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class SimCLRTrainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        temperature: float = 0.5,
        device: str = "auto",
        checkpoint_dir: str = "checkpoints",
    ):
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = NTXentLoss(temperature=temperature)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.history = {"train_loss": [], "val_loss": []}

    # ------------------------------------------------------------------

    def _run_epoch(self, loader: DataLoader, train: bool) -> float:
        self.model.train(train)
        total_loss = 0.0
        n_batches = 0

        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for views in tqdm(loader, desc="train" if train else "val", leave=False):
                v1, v2 = views
                v1, v2 = v1.to(self.device), v2.to(self.device)

                _, z1 = self.model(v1)
                _, z2 = self.model(v2)
                loss = self.criterion(z1, z2)

                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

                total_loss += loss.item()
                n_batches += 1

        return total_loss / max(n_batches, 1)

    def train(self, epochs: int = 100, save_every: int = 10) -> dict:
        print(f"Training on {self.device} for {epochs} epochs")
        best_loss = float("inf")

        for epoch in range(1, epochs + 1):
            train_loss = self._run_epoch(self.train_loader, train=True)
            self.history["train_loss"].append(train_loss)

            val_loss = None
            if self.val_loader is not None:
                val_loss = self._run_epoch(self.val_loader, train=False)
                self.history["val_loss"].append(val_loss)

            msg = f"Epoch {epoch:4d}/{epochs}  train={train_loss:.4f}"
            if val_loss is not None:
                msg += f"  val={val_loss:.4f}"
            print(msg)

            # save best checkpoint
            current = val_loss if val_loss is not None else train_loss
            if current < best_loss:
                best_loss = current
                self._save(epoch, suffix="best")

            if epoch % save_every == 0:
                self._save(epoch)

        return self.history

    def _save(self, epoch: int, suffix: str = "") -> None:
        name = f"simclr_epoch{epoch:04d}{'_' + suffix if suffix else ''}.pt"
        path = self.checkpoint_dir / name
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "history": self.history,
            },
            path,
        )
        print(f"  Saved checkpoint → {path}")

    def load_checkpoint(self, path: str) -> int:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.history = ckpt.get("history", self.history)
        return ckpt["epoch"]
