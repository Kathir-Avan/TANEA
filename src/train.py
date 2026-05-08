"""
train.py
========
Full training pipeline for TANEA.

Supports two modes:
  1. standard   — one-shot training with the best EA config
  2. sliding    — temporal sliding-window retraining (temporal adaptation)

Time-decay weighting: recent samples in a window get higher loss weight.

Author : TANEA Project (Meta ML Engineering Style)
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
import matplotlib.pyplot as plt
from typing import Optional

from src.model import TANEAModel, ModelConfig


# ──────────────────────────────────────────────
# Loss with temporal decay weighting
# ──────────────────────────────────────────────
class TimeDecayLoss(nn.Module):
    """
    Cross-entropy loss where more recent samples receive higher weight.
    Weights follow an exponential decay from the oldest to newest sample.

    decay_factor close to 1 → nearly uniform
    decay_factor close to 0 → heavily favour recent
    """

    def __init__(self, decay_factor: float = 0.95, n_classes: int = 5):
        super().__init__()
        self.decay_factor = decay_factor
        self.ce = nn.CrossEntropyLoss(reduction="none")

    def forward(
        self,
        logits:  torch.Tensor,
        targets: torch.Tensor,
        indices: Optional[torch.Tensor] = None,
        n_total: int = 1,
    ) -> torch.Tensor:
        per_sample = self.ce(logits, targets)          # (B,)
        if indices is not None:
            # older index → smaller weight
            weights = torch.pow(
                torch.full_like(per_sample, self.decay_factor),
                (n_total - indices.float()) / n_total,
            )
            per_sample = per_sample * weights
        return per_sample.mean()


# ──────────────────────────────────────────────
# Core trainer
# ──────────────────────────────────────────────
class Trainer:
    """
    Wraps model training loop, checkpointing, and logging.

    Parameters
    ----------
    config       : ModelConfig (from EA or default)
    data         : dict from data_loader.load_sequences()
    n_epochs     : training epochs
    patience     : early stopping patience
    device       : 'cpu' | 'cuda'
    model_dir    : directory to save checkpoints
    use_time_decay: enable temporal-weighted loss
    decay_factor : decay param for TimeDecayLoss
    """

    def __init__(
        self,
        config:         ModelConfig,
        data:           dict,
        n_epochs:       int   = 30,
        patience:       int   = 7,
        device:         str   = "cpu",
        model_dir:      str   = "models",
        use_time_decay: bool  = True,
        decay_factor:   float = 0.97,
    ):
        self.config         = config
        self.data           = data
        self.n_epochs       = n_epochs
        self.patience       = patience
        self.device         = torch.device(device)
        self.model_dir      = model_dir
        self.use_time_decay = use_time_decay
        self.decay_factor   = decay_factor
        os.makedirs(model_dir, exist_ok=True)

        self.model = TANEAModel(
            n_features  = data["n_features"],
            hidden_size = config.hidden_size,
            num_layers  = config.num_layers,
            n_classes   = data["n_classes"],
            dropout     = config.dropout,
        ).to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.lr,
            weight_decay=1e-4,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=n_epochs
        )

        if use_time_decay:
            self.criterion = TimeDecayLoss(decay_factor, n_classes=data["n_classes"])
        else:
            self.criterion = nn.CrossEntropyLoss()

        # History
        self.train_losses: list = []
        self.val_losses:   list = []
        self.train_accs:   list = []
        self.val_accs:     list = []

    # ── DataLoaders
    def _make_loader(self, X, y, indices=None, shuffle=True):
        Xt = torch.FloatTensor(X)
        yt = torch.LongTensor(y)
        if indices is not None:
            idx_t = torch.LongTensor(indices)
            ds = TensorDataset(Xt, yt, idx_t)
        else:
            ds = TensorDataset(Xt, yt)
        bs = min(self.config.batch_size, len(Xt))
        return DataLoader(ds, batch_size=bs, shuffle=shuffle)

    # ── Single epoch
    def _run_epoch(self, loader, train=True):
        self.model.train(train)
        total_loss, correct, total = 0.0, 0, 0
        n_total = len(self.data["X_train"])

        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for batch in loader:
                if len(batch) == 3:
                    xb, yb, idxb = batch
                    xb, yb, idxb = xb.to(self.device), yb.to(self.device), idxb.to(self.device)
                else:
                    xb, yb = batch
                    xb, yb = xb.to(self.device), yb.to(self.device)
                    idxb = None

                logits, _ = self.model(xb)

                if self.use_time_decay and train and idxb is not None:
                    loss = self.criterion(logits, yb, idxb, n_total)
                else:
                    if self.use_time_decay:
                        loss = self.criterion(logits, yb)
                    else:
                        loss = self.criterion(logits, yb)

                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()

                total_loss += loss.item() * xb.size(0)
                preds = logits.argmax(dim=1)
                correct += (preds == yb).sum().item()
                total   += xb.size(0)

        return total_loss / total, correct / total

    # ── Full training
    def train(self) -> dict:
        X_train, y_train = self.data["X_train"], self.data["y_train"]
        X_val,   y_val   = self.data["X_val"],   self.data["y_val"]

        indices = np.arange(len(X_train))
        train_loader = self._make_loader(X_train, y_train, indices, shuffle=True)
        val_loader   = self._make_loader(X_val,   y_val,   shuffle=False)

        best_val_loss = float("inf")
        stale = 0
        best_ckpt = os.path.join(self.model_dir, "best_model.pt")

        print(f"\n[Trainer] Training for {self.n_epochs} epochs  |  {self.model.count_parameters():,} params")
        print(f"          Config: {self.config}\n")

        for epoch in range(1, self.n_epochs + 1):
            t0 = time.time()
            tr_loss, tr_acc = self._run_epoch(train_loader, train=True)
            vl_loss, vl_acc = self._run_epoch(val_loader,   train=False)
            self.scheduler.step()

            self.train_losses.append(tr_loss)
            self.val_losses.append(vl_loss)
            self.train_accs.append(tr_acc)
            self.val_accs.append(vl_acc)

            # Early stopping
            if vl_loss < best_val_loss:
                best_val_loss = vl_loss
                stale = 0
                torch.save(self.model.state_dict(), best_ckpt)
            else:
                stale += 1

            elapsed = time.time() - t0
            print(
                f"  Epoch {epoch:03d}/{self.n_epochs}  "
                f"train_loss={tr_loss:.4f}  train_acc={tr_acc:.4f}  "
                f"val_loss={vl_loss:.4f}  val_acc={vl_acc:.4f}  "
                f"({elapsed:.1f}s)"
            )

            if stale >= self.patience:
                print(f"  [EarlyStopping] No improvement for {self.patience} epochs. Stopping.")
                break

        # Reload best weights
        self.model.load_state_dict(torch.load(best_ckpt, map_location=self.device))
        print(f"\n[Trainer] Best model saved → {best_ckpt}")

        return {
            "train_losses": self.train_losses,
            "val_losses":   self.val_losses,
            "train_accs":   self.train_accs,
            "val_accs":     self.val_accs,
        }

    # ──────────────────────────────────────────
    # Sliding-window temporal adaptation
    # ──────────────────────────────────────────
    def sliding_window_retrain(
        self,
        window_size: int = 400,
        stride:      int = 100,
        epochs_per_window: int = 5,
    ) -> list:
        """
        Simulate arriving data stream:
        - Cut training set into windows
        - Retrain / fine-tune on each window
        - Newer windows get full weight; older windows decay

        Returns list of per-window val accuracies.
        """
        X_all = self.data["X_train"]
        y_all = self.data["y_train"]
        n = len(X_all)
        X_val, y_val = self.data["X_val"], self.data["y_val"]
        val_loader = self._make_loader(X_val, y_val, shuffle=False)

        window_accs = []
        windows = list(range(0, n - window_size + 1, stride))
        print(f"\n[SlidingWindow] {len(windows)} windows  |  size={window_size}  stride={stride}")

        for w_idx, start in enumerate(windows):
            end = start + window_size
            Xw = X_all[start:end]
            yw = y_all[start:end]
            idx_w = np.arange(start, end)

            loader_w = self._make_loader(Xw, yw, idx_w, shuffle=True)

            self.model.train()
            for _ in range(epochs_per_window):
                for batch in loader_w:
                    xb, yb, idxb = batch
                    xb, yb, idxb = xb.to(self.device), yb.to(self.device), idxb.to(self.device)
                    logits, _ = self.model(xb)
                    loss = self.criterion(logits, yb, idxb, n)
                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()

            _, vacc = self._run_epoch(val_loader, train=False)
            window_accs.append(vacc)
            print(f"  Window {w_idx+1:03d}/{len(windows)}  samples=[{start}:{end}]  val_acc={vacc:.4f}")

        return window_accs

    # ──────────────────────────────────────────
    # Plotting
    # ──────────────────────────────────────────
    def plot_history(self, save_path: str = "results/training_history.png"):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle("TANEA — Training History", fontsize=14, fontweight="bold")

        epochs = range(1, len(self.train_losses) + 1)

        axes[0].plot(epochs, self.train_losses, label="Train Loss", color="#e74c3c")
        axes[0].plot(epochs, self.val_losses,   label="Val Loss",   color="#3498db")
        axes[0].set_title("Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(epochs, self.train_accs, label="Train Acc", color="#e74c3c")
        axes[1].plot(epochs, self.val_accs,   label="Val Acc",   color="#3498db")
        axes[1].set_title("Accuracy")
        axes[1].set_xlabel("Epoch")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[Trainer] Training history plot → {save_path}")
