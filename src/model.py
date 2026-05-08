"""
model.py
========
Temporal Adaptive Neural Network — LSTM-based classifier.

Architecture:
  Input (B, T, F)
  → Bidirectional LSTM stack
  → Temporal Attention (self-attention over time axis)
  → Dropout + FC head
  → Softmax / Sigmoid output

The model is designed to be weight-serialisable so the Evolutionary
Algorithm can encode / decode parameters as flat numpy vectors.

Author : TANEA Project (Meta ML Engineering Style)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional


# ──────────────────────────────────────────────
# Temporal Self-Attention
# ──────────────────────────────────────────────
class TemporalAttention(nn.Module):
    """
    Additive (Bahdanau-style) attention over the time dimension.
    Produces a context vector c = Σ α_t * h_t.
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        self.attn = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, lstm_out: torch.Tensor) -> torch.Tensor:
        # lstm_out : (B, T, H)
        scores = self.attn(lstm_out).squeeze(-1)          # (B, T)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)  # (B, T, 1)
        context = (lstm_out * weights).sum(dim=1)         # (B, H)
        return context, weights.squeeze(-1)


# ──────────────────────────────────────────────
# Main Model
# ──────────────────────────────────────────────
class TANEAModel(nn.Module):
    """
    Temporal Adaptive Neural Evolutionary Algorithm — base model.

    Parameters
    ----------
    n_features    : number of input features per timestep
    hidden_size   : LSTM hidden units per direction
    num_layers    : stacked LSTM layers
    n_classes     : output classes (2 = binary, 5 = multi-class)
    dropout       : dropout probability
    bidirectional : use BiLSTM
    """

    def __init__(
        self,
        n_features:    int   = 5,
        hidden_size:   int   = 64,
        num_layers:    int   = 2,
        n_classes:     int   = 5,
        dropout:       float = 0.3,
        bidirectional: bool  = True,
    ):
        super().__init__()
        self.hidden_size   = hidden_size
        self.num_layers    = num_layers
        self.bidirectional = bidirectional
        self.n_classes     = n_classes
        self.n_features    = n_features

        directions = 2 if bidirectional else 1

        # ── Input projection (normalises varying feature scales further)
        self.input_proj = nn.Linear(n_features, n_features)

        # ── LSTM backbone
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        lstm_out_dim = hidden_size * directions

        # ── Temporal attention
        self.attention = TemporalAttention(lstm_out_dim)

        # ── Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(lstm_out_dim),
            nn.Dropout(dropout),
            nn.Linear(lstm_out_dim, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(hidden_size, n_classes),
        )

    # ── Forward pass
    def forward(self, x: torch.Tensor):
        # x: (B, T, F)
        x = self.input_proj(x)                      # (B, T, F)
        lstm_out, _ = self.lstm(x)                  # (B, T, H*dirs)
        context, attn_weights = self.attention(lstm_out)  # (B, H*dirs)
        logits = self.classifier(context)           # (B, n_classes)
        return logits, attn_weights

    # ──────────────────────────────────────────
    # Weight encoding / decoding for EA
    # ──────────────────────────────────────────
    def get_weights_flat(self) -> np.ndarray:
        """Return all trainable parameters as a single flat numpy array."""
        params = []
        for p in self.parameters():
            params.append(p.data.cpu().numpy().ravel())
        return np.concatenate(params)

    def set_weights_flat(self, flat: np.ndarray) -> None:
        """Load a flat numpy array back into the model's parameters."""
        offset = 0
        for p in self.parameters():
            size = p.numel()
            chunk = flat[offset: offset + size]
            p.data.copy_(torch.from_numpy(chunk.reshape(p.shape)).float())
            offset += size

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ──────────────────────────────────────────────
# Hyperparameter container
# ──────────────────────────────────────────────
class ModelConfig:
    """Mutable hyperparameter bag — evolved by the Genetic Algorithm."""

    # EA search bounds
    BOUNDS = {
        "hidden_size":  (32, 256),
        "num_layers":   (1, 4),
        "dropout":      (0.1, 0.5),
        "lr":           (1e-4, 1e-2),
        "batch_size":   (16, 128),
    }

    def __init__(
        self,
        hidden_size: int   = 64,
        num_layers:  int   = 2,
        dropout:     float = 0.3,
        lr:          float = 1e-3,
        batch_size:  int   = 32,
    ):
        self.hidden_size = int(hidden_size)
        self.num_layers  = int(num_layers)
        self.dropout     = float(dropout)
        self.lr          = float(lr)
        self.batch_size  = int(batch_size)

    def to_vector(self) -> np.ndarray:
        """Encode config as float vector for DEAP."""
        return np.array([
            self.hidden_size,
            self.num_layers,
            self.dropout,
            self.lr,
            self.batch_size,
        ], dtype=np.float64)

    @classmethod
    def from_vector(cls, v: np.ndarray) -> "ModelConfig":
        lo, hi = cls.BOUNDS["hidden_size"]
        hidden = int(np.clip(round(v[0]), lo, hi))
        lo, hi = cls.BOUNDS["num_layers"]
        layers = int(np.clip(round(v[1]), lo, hi))
        lo, hi = cls.BOUNDS["dropout"]
        drop   = float(np.clip(v[2], lo, hi))
        lo, hi = cls.BOUNDS["lr"]
        lr     = float(np.clip(v[3], lo, hi))
        lo, hi = cls.BOUNDS["batch_size"]
        bs     = int(np.clip(round(v[4]), lo, hi))
        return cls(hidden_size=hidden, num_layers=layers, dropout=drop, lr=lr, batch_size=bs)

    def __repr__(self):
        return (
            f"ModelConfig(hidden={self.hidden_size}, layers={self.num_layers}, "
            f"dropout={self.dropout:.3f}, lr={self.lr:.5f}, bs={self.batch_size})"
        )
