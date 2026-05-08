"""
evaluate.py
===========
Comprehensive evaluation of a trained TANEA model.

Produces:
  - Accuracy, Precision, Recall, F1 (macro + per-class)
  - Confusion matrix plot
  - Sample prediction printout
  - Prediction result plot

Author : TANEA Project (Meta ML Engineering Style)
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
)

from src.model import TANEAModel


# ──────────────────────────────────────────────
# Evaluator
# ──────────────────────────────────────────────
class Evaluator:
    def __init__(
        self,
        model:       TANEAModel,
        data:        dict,
        device:      str = "cpu",
        results_dir: str = "results",
    ):
        self.model       = model.to(torch.device(device))
        self.data        = data
        self.device      = torch.device(device)
        self.results_dir = results_dir
        self.class_names = list(data["class_names"].values())
        os.makedirs(results_dir, exist_ok=True)

    # ── Run inference
    def predict(self, X: np.ndarray):
        self.model.eval()
        with torch.no_grad():
            Xt = torch.FloatTensor(X).to(self.device)
            logits, attn = self.model(Xt)
            probs  = torch.softmax(logits, dim=1).cpu().numpy()
            preds  = logits.argmax(dim=1).cpu().numpy()
        return preds, probs, attn.cpu().numpy()

    # ── Full test-set evaluation
    def evaluate(self) -> dict:
        X_test = self.data["X_test"]
        y_test = self.data["y_test"]

        preds, probs, _ = self.predict(X_test)

        acc = accuracy_score(y_test, preds)
        f1  = f1_score(y_test, preds, average="macro", zero_division=0)
        report = classification_report(
            y_test, preds,
            target_names=self.class_names,
            zero_division=0,
        )

        print("\n" + "="*60)
        print("  TANEA — Evaluation Results")
        print("="*60)
        print(f"  Test Accuracy : {acc:.4f}")
        print(f"  F1 (macro)    : {f1:.4f}")
        print("\n" + report)
        print("="*60 + "\n")

        return dict(accuracy=acc, f1_macro=f1, report=report, preds=preds, probs=probs)

    # ── Confusion matrix
    def plot_confusion_matrix(self, y_true, y_pred, save_path: str = None):
        if save_path is None:
            save_path = os.path.join(self.results_dir, "confusion_matrix.png")

        cm = confusion_matrix(y_true, y_pred)
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle("TANEA — Confusion Matrix", fontsize=14, fontweight="bold")

        for ax, data, fmt, title in zip(
            axes,
            [cm, cm_norm],
            ["d", ".2f"],
            ["Counts", "Normalised"],
        ):
            sns.heatmap(
                data,
                annot=True,
                fmt=fmt,
                xticklabels=self.class_names,
                yticklabels=self.class_names,
                cmap="Blues",
                ax=ax,
                linewidths=0.5,
            )
            ax.set_title(title)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[Evaluator] Confusion matrix → {save_path}")

    # ── Prediction result visualisation
    def plot_predictions(self, n_samples: int = 10, save_path: str = None):
        if save_path is None:
            save_path = os.path.join(self.results_dir, "prediction_results.png")

        X_test = self.data["X_test"][:n_samples]
        y_test = self.data["y_test"][:n_samples]
        preds, probs, _ = self.predict(X_test)

        feature_names = ["HR", "SpO2", "Temp", "RR", "SBP"]
        n_features = X_test.shape[2]
        fig, axes = plt.subplots(n_samples, 1, figsize=(14, n_samples * 2))
        if n_samples == 1:
            axes = [axes]

        fig.suptitle("TANEA — Sample Predictions", fontsize=14, fontweight="bold")
        colors = ["#2ecc71", "#e74c3c", "#9b59b6", "#e67e22", "#3498db"]

        for i, ax in enumerate(axes):
            for f in range(n_features):
                ax.plot(X_test[i, :, f], alpha=0.6, linewidth=1.2, label=feature_names[f])

            true_label  = self.class_names[y_test[i]]
            pred_label  = self.class_names[preds[i]]
            confidence  = probs[i][preds[i]] * 100
            correct     = y_test[i] == preds[i]

            color = "#2ecc71" if correct else "#e74c3c"
            ax.set_title(
                f"True: {true_label}  |  Pred: {pred_label}  ({confidence:.1f}%)",
                fontsize=9,
                color=color,
                fontweight="bold",
            )
            ax.set_ylabel("Normalised value", fontsize=7)
            ax.grid(True, alpha=0.2)
            if i == 0:
                ax.legend(loc="upper right", fontsize=7, ncol=5)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[Evaluator] Prediction results → {save_path}")

    # ── Print sample predictions (console)
    def print_sample_predictions(self, n: int = 10):
        X = self.data["X_test"][:n]
        y = self.data["y_test"][:n]
        preds, probs, _ = self.predict(X)

        feature_names = ["heart_rate", "spo2", "body_temp", "resp_rate", "systolic_bp"]

        print("\n" + "─"*70)
        print("  TANEA — Sample Predictions")
        print("─"*70)
        print(f"  {'#':<4} {'True':<20} {'Predicted':<20} {'Conf':>6}  {'OK'}")
        print("─"*70)

        for i in range(n):
            true  = self.class_names[y[i]]
            pred  = self.class_names[preds[i]]
            conf  = probs[i][preds[i]] * 100
            ok    = "✓" if y[i] == preds[i] else "✗"
            print(f"  {i+1:<4} {true:<20} {pred:<20} {conf:>5.1f}%  {ok}")

            # Show last timestep vitals
            last = X[i, -1, :]
            vitals = "  " + "  ".join(
                f"{feature_names[j][:4]}={last[j]:.2f}" for j in range(len(last))
            )
            print(vitals)

        print("─"*70 + "\n")
