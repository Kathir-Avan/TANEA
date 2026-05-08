"""
evolutionary.py
===============
Genetic Algorithm (via DEAP) that evolves ModelConfig hyperparameters.

Encoding  : each individual = float vector [hidden_size, num_layers,
                               dropout, lr, batch_size]
Fitness   : validation F1-macro after K epochs of quick training
Operators : SBX crossover + polynomial mutation + tournament selection

Author : TANEA Project (Meta ML Engineering Style)
"""

import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from deap import base, creator, tools, algorithms
from typing import Tuple, List

from src.model import TANEAModel, ModelConfig

# ──────────────────────────────────────────────
# Setup DEAP fitness / individual types
# ──────────────────────────────────────────────
# (guard against re-registration in interactive sessions)
if not hasattr(creator, "FitnessMax"):
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
if not hasattr(creator, "Individual"):
    creator.create("Individual", list, fitness=creator.FitnessMax)


# ──────────────────────────────────────────────
# Helper: quick training + eval
# ──────────────────────────────────────────────
def _quick_train_eval(
    config: ModelConfig,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_classes: int,
    n_features: int,
    time_steps: int,
    n_epochs: int = 5,
    device: str = "cpu",
) -> float:
    """
    Train a fresh model with given config for n_epochs and return val F1.
    Intentionally lightweight — used only for fitness evaluation.
    """
    from sklearn.metrics import f1_score

    model = TANEAModel(
        n_features=n_features,
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        n_classes=n_classes,
        dropout=config.dropout,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    criterion = nn.CrossEntropyLoss()

    # ── DataLoader
    Xt = torch.FloatTensor(X_train).to(device)
    yt = torch.LongTensor(y_train).to(device)
    ds = TensorDataset(Xt, yt)
    # cap batch_size to available samples
    bs = min(config.batch_size, len(Xt))
    loader = DataLoader(ds, batch_size=bs, shuffle=True)

    model.train()
    for _ in range(n_epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            logits, _ = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

    # ── Evaluate on validation
    model.eval()
    with torch.no_grad():
        Xv = torch.FloatTensor(X_val).to(device)
        logits, _ = model(Xv)
        preds = logits.argmax(dim=1).cpu().numpy()

    f1 = f1_score(y_val, preds, average="macro", zero_division=0)
    return f1


# ──────────────────────────────────────────────
# Evolutionary Engine
# ──────────────────────────────────────────────
class GeneticOptimizer:
    """
    Evolves ModelConfig hyperparameters using a real-valued GA.

    Parameters
    ----------
    pop_size    : population size per generation
    n_gen       : number of generations
    cx_prob     : crossover probability
    mut_prob    : mutation probability
    eval_epochs : gradient descent epochs per fitness call
    """

    GENE_BOUNDS = list(ModelConfig.BOUNDS.values())  # [(lo,hi), ...]

    def __init__(
        self,
        pop_size:    int   = 10,
        n_gen:       int   = 5,
        cx_prob:     float = 0.6,
        mut_prob:    float = 0.3,
        eval_epochs: int   = 5,
        device:      str   = "cpu",
        seed:        int   = 42,
    ):
        self.pop_size    = pop_size
        self.n_gen       = n_gen
        self.cx_prob     = cx_prob
        self.mut_prob    = mut_prob
        self.eval_epochs = eval_epochs
        self.device      = device
        random.seed(seed)
        np.random.seed(seed)

        self._build_toolbox()
        self.hall_of_fame  = tools.HallOfFame(1)
        self.logbook       = tools.Logbook()
        self.best_config_  = None

    # ── DEAP toolbox
    def _build_toolbox(self):
        tb = base.Toolbox()

        # Gene initialiser: uniform sample within bounds
        def _rand_gene(lo, hi):
            return random.uniform(lo, hi)

        def _init_individual():
            return creator.Individual(
                [_rand_gene(lo, hi) for (lo, hi) in self.GENE_BOUNDS]
            )

        tb.register("individual", _init_individual)
        tb.register("population", tools.initRepeat, list, tb.individual)

        # Operators
        tb.register(
            "mate",
            tools.cxSimulatedBinaryBounded,
            eta=20,
            low=[b[0] for b in self.GENE_BOUNDS],
            up=[b[1] for b in self.GENE_BOUNDS],
        )
        tb.register(
            "mutate",
            tools.mutPolynomialBounded,
            eta=20,
            low=[b[0] for b in self.GENE_BOUNDS],
            up=[b[1] for b in self.GENE_BOUNDS],
            indpb=0.3,
        )
        tb.register("select", tools.selTournament, tournsize=3)

        self.toolbox = tb

    # ── Fitness function (injected after data is available)
    def _make_evaluate(self, data: dict):
        def evaluate(individual) -> Tuple[float]:
            config = ModelConfig.from_vector(np.array(individual))
            f1 = _quick_train_eval(
                config          = config,
                X_train         = data["X_train"],
                y_train         = data["y_train"],
                X_val           = data["X_val"],
                y_val           = data["y_val"],
                n_classes       = data["n_classes"],
                n_features      = data["n_features"],
                time_steps      = data["time_steps"],
                n_epochs        = self.eval_epochs,
                device          = self.device,
            )
            return (f1,)
        return evaluate

    # ── Main evolution loop
    def evolve(self, data: dict) -> ModelConfig:
        """
        Run the genetic algorithm and return the best ModelConfig found.

        Parameters
        ----------
        data : dict returned by data_loader.load_sequences()
        """
        self.toolbox.register("evaluate", self._make_evaluate(data))

        population = self.toolbox.population(n=self.pop_size)
        stats = tools.Statistics(lambda ind: ind.fitness.values[0])
        stats.register("avg", np.mean)
        stats.register("max", np.max)
        stats.register("min", np.min)

        print(f"\n[EA] Starting evolution: pop={self.pop_size}  gen={self.n_gen}")
        print(f"     Fitness = Val F1-Macro after {self.eval_epochs} epochs\n")

        for gen in range(self.n_gen):
            # ── Evaluate individuals with invalid fitness
            invalid = [ind for ind in population if not ind.fitness.valid]
            fitnesses = list(map(self.toolbox.evaluate, invalid))
            for ind, fit in zip(invalid, fitnesses):
                ind.fitness.values = fit

            # ── Update hall of fame
            self.hall_of_fame.update(population)

            # ── Gather stats
            record = stats.compile(population)
            self.logbook.record(gen=gen, **record)
            best_ind = self.hall_of_fame[0]
            best_cfg = ModelConfig.from_vector(np.array(best_ind))
            print(
                f"  Gen {gen+1:02d}/{self.n_gen}  "
                f"avg_f1={record['avg']:.4f}  max_f1={record['max']:.4f}  "
                f"best={best_cfg}"
            )

            if gen == self.n_gen - 1:
                break

            # ── Selection + reproduction
            offspring = self.toolbox.select(population, len(population))
            offspring = list(map(self.toolbox.clone, offspring))

            for child1, child2 in zip(offspring[::2], offspring[1::2]):
                if random.random() < self.cx_prob:
                    self.toolbox.mate(child1, child2)
                    del child1.fitness.values
                    del child2.fitness.values

            for mutant in offspring:
                if random.random() < self.mut_prob:
                    self.toolbox.mutate(mutant)
                    del mutant.fitness.values

            population[:] = offspring

        best_vec  = np.array(self.hall_of_fame[0])
        self.best_config_ = ModelConfig.from_vector(best_vec)
        print(f"\n[EA] Best config found: {self.best_config_}")
        print(f"[EA] Best Val F1 = {self.hall_of_fame[0].fitness.values[0]:.4f}\n")
        return self.best_config_

    def get_evolution_log(self) -> List[dict]:
        return [dict(gen=r["gen"], avg=r["avg"], max=r["max"], min=r["min"])
                for r in self.logbook]
