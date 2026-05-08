"""
run.py
======
Entry point for the full TANEA pipeline:

  1. Generate / load dataset
  2. Run Genetic Algorithm to find best hyperparameters
  3. Train final model with best config + temporal decay loss
  4. Sliding-window temporal adaptation
  5. Full evaluation + plots
  6. Sample predictions

Usage:
  python run.py                       # full pipeline
  python run.py --skip-ea             # skip EA, use default config
  python run.py --epochs 20           # custom epoch count
  python run.py --task binary         # binary classification

Author : TANEA Project (Meta ML Engineering Style)
"""

import argparse
import os
import sys
import torch
import numpy as np

# ── Make src importable when run from project root
sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader  import generate_dataset, load_sequences
from src.model        import TANEAModel, ModelConfig
from src.evolutionary import GeneticOptimizer
from src.train        import Trainer
from src.evaluate     import Evaluator


# ──────────────────────────────────────────────
# CLI arguments
# ──────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="TANEA — Temporal Adaptive Neural Evolutionary Algorithm")
    p.add_argument("--task",       choices=["binary", "multiclass"], default="multiclass")
    p.add_argument("--samples",    type=int,   default=2000,  help="number of synthetic samples")
    p.add_argument("--timesteps",  type=int,   default=50,    help="time-steps per sequence")
    p.add_argument("--epochs",     type=int,   default=30,    help="training epochs")
    p.add_argument("--ea-pop",     type=int,   default=8,     help="EA population size")
    p.add_argument("--ea-gen",     type=int,   default=4,     help="EA generations")
    p.add_argument("--ea-epochs",  type=int,   default=5,     help="quick-train epochs per fitness call")
    p.add_argument("--skip-ea",    action="store_true",        help="skip EA, use default config")
    p.add_argument("--sliding",    action="store_true",        help="run sliding-window adaptation")
    p.add_argument("--device",     default="cpu",              help="cpu | cuda")
    return p.parse_args()


# ──────────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────────
def main():
    args = parse_args()

    print("\n" + "="*65)
    print("  TANEA — Temporal Adaptive Neural Evolutionary Algorithm")
    print("  Meta ML Engineering Style  |  Production Pipeline")
    print("="*65 + "\n")

    # ── 1. Data
    csv_path = "data/dataset.csv"
    if not os.path.exists(csv_path):
        print("[Pipeline] Generating synthetic dataset …")
        generate_dataset(n_samples=args.samples, time_steps=args.timesteps)
    else:
        print(f"[Pipeline] Found existing dataset at {csv_path}")

    print("[Pipeline] Loading sequences …")
    data = load_sequences(
        csv_path   = csv_path,
        time_steps = args.timesteps,
        task       = args.task,
    )

    # ── 2. Evolutionary Algorithm
    if args.skip_ea:
        print("\n[Pipeline] Skipping EA — using default ModelConfig")
        best_config = ModelConfig()
    else:
        ea = GeneticOptimizer(
            pop_size    = args.ea_pop,
            n_gen       = args.ea_gen,
            eval_epochs = args.ea_epochs,
            device      = args.device,
        )
        best_config = ea.evolve(data)

        # Plot EA convergence
        import matplotlib.pyplot as plt
        log = ea.get_evolution_log()
        gens = [r["gen"] for r in log]
        maxf = [r["max"] for r in log]
        avgf = [r["avg"] for r in log]
        plt.figure(figsize=(8, 4))
        plt.plot(gens, maxf, "o-", label="Max F1", color="#e74c3c")
        plt.plot(gens, avgf, "s--", label="Avg F1", color="#3498db")
        plt.title("Evolutionary Algorithm — F1 Convergence")
        plt.xlabel("Generation")
        plt.ylabel("Val F1 Macro")
        plt.legend()
        plt.grid(True, alpha=0.3)
        os.makedirs("results", exist_ok=True)
        plt.savefig("results/ea_convergence.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("[Pipeline] EA convergence plot → results/ea_convergence.png")

    # ── 3. Full training
    print("\n[Pipeline] Training final model …")
    trainer = Trainer(
        config         = best_config,
        data           = data,
        n_epochs       = args.epochs,
        patience       = 8,
        device         = args.device,
        use_time_decay = True,
        decay_factor   = 0.97,
    )
    history = trainer.train()
    trainer.plot_history()

    # ── 4. Optional sliding-window adaptation
    if args.sliding:
        print("\n[Pipeline] Running sliding-window temporal adaptation …")
        window_accs = trainer.sliding_window_retrain(
            window_size=300, stride=100, epochs_per_window=3
        )
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 4))
        plt.plot(window_accs, "o-", color="#9b59b6")
        plt.title("Sliding Window Adaptation — Val Accuracy per Window")
        plt.xlabel("Window index")
        plt.ylabel("Val Accuracy")
        plt.grid(True, alpha=0.3)
        plt.savefig("results/sliding_window.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("[Pipeline] Sliding-window plot → results/sliding_window.png")

    # ── 5. Evaluation
    print("\n[Pipeline] Evaluating model …")
    evaluator = Evaluator(
        model   = trainer.model,
        data    = data,
        device  = args.device,
    )
    results = evaluator.evaluate()
    evaluator.plot_confusion_matrix(data["y_test"], results["preds"])
    evaluator.plot_predictions(n_samples=8)

    # ── 6. Sample predictions (console)
    evaluator.print_sample_predictions(n=10)

    print("\n[Pipeline] All done! Files saved to results/ and models/")
    print("="*65 + "\n")


if __name__ == "__main__":
    main()
