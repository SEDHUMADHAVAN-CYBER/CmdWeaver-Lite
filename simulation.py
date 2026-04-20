

"""
CmdWeaver-Lite: GP + Page-Hinkley Adaptive SIEM Rule Evolution
Implements genetic programming for rule evolution with drift detection.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Optional, Dict, Callable
from dataclasses import dataclass, field
from collections import deque
import random
import copy

# DEAP for Genetic Programming (optional)
try:
    from deap import base, creator, tools, gp, algorithms
    DEAP_AVAILABLE = True
except ImportError:
    DEAP_AVAILABLE = False

from log_generator import SyntheticLogGenerator, FEATURE_NAMES
from page_hinkley import MultiFeaturePageHinkley


# =============================================================================
# SIEM Rule Representation
# =============================================================================

@dataclass
class SIEMRule:
    """
    A SIEM rule chromosome with 12 genes.

    Genes encode: [threshold_type, operator, value_range, weight,
                  window_size, baseline_lookback, feature_ids...]
    """
    genes: np.ndarray  # 12 genes
    fitness: float = 0.0
    created_gen: int = 0

    def __post_init__(self):
        if len(self.genes) != 12:
            raise ValueError(f"Rule must have 12 genes, got {len(self.genes)}")

    def interpret(self) -> dict:
        """Interpret the chromosome as rule parameters."""
        return {
            "threshold_type": int(self.genes[0] % 3),  # 0: static, 1: percentile, 2: adaptive
            "operator": ">" if self.genes[1] % 2 == 0 else "<",
            "value_range": float(self.genes[2]),
            "weight": float(self.genes[3]) / 100.0,  # Normalize to [0, 1]
            "window_size": int(abs(self.genes[4]) % 100 + 10),  # [10, 109]
            "baseline_lookback": int(abs(self.genes[5]) % 1000 + 100),  # [100, 1099]
            "feature_weights": np.abs(self.genes[6:12]) / 100.0,
        }

    def evaluate(self, features: np.ndarray) -> float:
        """
        Evaluate this rule against feature values.

        Returns:
            Anomaly score [0, 1]
        """
        params = self.interpret()
        weights = params["feature_weights"]

        # Weighted sum of feature values (simplified thresholding)
        if len(features) >= len(weights):
            weighted_sum = np.sum(features[:len(weights)] * weights)
            # Normalize by max expected value
            normalized = np.tanh(weighted_sum / 50.0)
            return normalized
        return 0.0


# =============================================================================
# GP Population and Evolution
# =============================================================================

class RulePopulation:
    """
    Manages a population of SIEM rules using genetic algorithms.
    """

    def __init__(
        self,
        population_size: int = 20,
        tournament_size: int = 3,
        crossover_prob: float = 0.85,
        mutation_prob: float = 0.02,
        elitism_count: int = 2,
        random_seed: Optional[int] = None,
    ):
        """
        Initialize the GP population.

        Args:
            population_size: N=20 rule chromosomes
            tournament_size: k=3 for tournament selection
            crossover_prob: Pc=0.85
            mutation_prob: Pm=0.02 per gene
            elitism_count: Top 2 chromosomes preserved
        """
        self.population_size = population_size
        self.tournament_size = tournament_size
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.elitism_count = elitism_count

        self.rng = random.Random(random_seed)
        np.random.seed(random_seed if random_seed else 0)

        # Current population
        self.population: List[SIEMRule] = []
        self.generation = 0

        # History
        self.fitness_history: List[float] = []
        self.best_individuals: List[SIEMRule] = []

        self._init_population()

    def _init_population(self):
        """Initialize random population."""
        self.population = []
        for i in range(self.population_size):
            # Random genes in range [-100, 100]
            genes = np.random.uniform(-100, 100, 12)
            rule = SIEMRule(genes=genes, created_gen=0)
            self.population.append(rule)

    def _tournament_select(self) -> SIEMRule:
        """Select individual using tournament selection."""
        contestants = self.rng.sample(self.population, self.tournament_size)
        return max(contestants, key=lambda x: x.fitness)

    def _crossover(
        self,
        parent1: SIEMRule,
        parent2: SIEMRule,
    ) -> Tuple[SIEMRule, SIEMRule]:
        """
        Two-point crossover between two parents.
        """
        if self.rng.random() > self.crossover_prob:
            return copy.deepcopy(parent1), copy.deepcopy(parent2)

        # Two-point crossover
        points = sorted(self.rng.sample(range(12), 2))
        p1, p2 = points

        child1_genes = np.concatenate([
            parent1.genes[:p1],
            parent2.genes[p1:p2],
            parent1.genes[p2:],
        ])
        child2_genes = np.concatenate([
            parent2.genes[:p1],
            parent1.genes[p1:p2],
            parent2.genes[p2:],
        ])

        child1 = SIEMRule(genes=child1_genes, created_gen=self.generation)
        child2 = SIEMRule(genes=child2_genes, created_gen=self.generation)

        return child1, child2

    def _mutate(self, individual: SIEMRule) -> SIEMRule:
        """
        Bit-flip mutation (perturb gene values).
        """
        genes = individual.genes.copy()

        for i in range(len(genes)):
            if self.rng.random() < self.mutation_prob:
                # Perturb gene value
                genes[i] += self.rng.gauss(0, 20)
                genes[i] = np.clip(genes[i], -100, 100)

        return SIEMRule(genes=genes, created_gen=self.generation)

    def evaluate_population(
        self,
        X: np.ndarray,
        y: np.ndarray,
        complexity_penalty: float = 0.01,
    ):
        """
        Evaluate fitness of all individuals.

        Fitness: F = TPR * (1 - FPR) * complexity_penalty
        """
        for rule in self.population:
            # Predict using this rule
            scores = np.array([rule.evaluate(x) for x in X])

            # Binary prediction (threshold at 0.5)
            predictions = (scores > 0.5).astype(int)

            # Compute TPR and FPR
            tp = np.sum((predictions == 1) & (y == 1))
            fp = np.sum((predictions == 1) & (y == 0))
            tn = np.sum((predictions == 0) & (y == 0))
            fn = np.sum((predictions == 0) & (y == 1))

            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

            # Complexity penalty (favor simpler rules)
            gene_variance = np.var(rule.genes)
            complexity = np.exp(-complexity_penalty * gene_variance)

            # Fitness function
            rule.fitness = tpr * (1 - fpr) * complexity

    def evolve(self) -> SIEMRule:
        """
        Evolve one generation.

        Returns:
            Best individual of new generation
        """
        # Sort by fitness (descending)
        sorted_pop = sorted(self.population, key=lambda x: x.fitness, reverse=True)

        # Elitism: preserve top individuals
        new_population = [copy.deepcopy(ind) for ind in sorted_pop[:self.elitism_count]]

        # Generate offspring
        while len(new_population) < self.population_size:
            parent1 = self._tournament_select()
            parent2 = self._tournament_select()

            child1, child2 = self._crossover(parent1, parent2)
            child1 = self._mutate(child1)
            child2 = self._mutate(child2)

            new_population.append(child1)
            if len(new_population) < self.population_size:
                new_population.append(child2)

        self.population = new_population
        self.generation += 1

        # Track best fitness
        best = max(self.population, key=lambda x: x.fitness)
        self.fitness_history.append(best.fitness)
        self.best_individuals.append(copy.deepcopy(best))

        return best

    def inject_random_immigrants(self, count: int = 3):
        """Inject random immigrants to maintain diversity."""
        for i in range(count):
            genes = np.random.uniform(-100, 100, 12)
            self.population[-(i+1)] = SIEMRule(genes=genes, created_gen=self.generation)

    def get_best_rule(self) -> SIEMRule:
        """Get the best rule from current population."""
        return max(self.population, key=lambda x: x.fitness)


# =============================================================================
# Main Simulation Class
# =============================================================================

class GPDriftSimulation:
    """
    Main simulation combining GP rule evolution with Page-Hinkley drift detection.
    """

    def __init__(
        self,
        population_size: int = 20,
        ph_lambda: float = 50.0,
        ph_delta: float = 0.005,
        generation_interval: int = 500,  # events
        evaluation_window: int = 10000,
        convergence_patience: int = 5,
        random_seed: Optional[int] = None,
    ):
        """
        Initialize the simulation.

        Args:
            population_size: GP population size
            ph_lambda: Page-Hinkley alert threshold
            ph_delta: Page-Hinkley min cusum delta
            generation_interval: GP evolves every N events
            evaluation_window: Sliding window size for evaluation
            convergence_patience: Gens without improvement to trigger immigrants
        """
        self.population_size = population_size
        self.ph_lambda = ph_lambda
        self.ph_delta = ph_delta
        self.generation_interval = generation_interval
        self.evaluation_window = evaluation_window
        self.convergence_patience = convergence_patience
        self.random_seed = random_seed

        # Components
        self.gp = RulePopulation(
            population_size=population_size,
            random_seed=random_seed,
        )
        self.ph_detector = MultiFeaturePageHinkley(
            n_features=12,
            lambda_threshold=ph_lambda,
            min_cusum_delta=ph_delta,
            feature_names=FEATURE_NAMES[:12],
        )

        # Evaluation buffer
        self.X_buffer: deque = deque(maxlen=evaluation_window)
        self.y_buffer: deque = deque(maxlen=evaluation_window)

        # Metrics tracking
        self.metrics_history: List[dict] = []
        self.event_count = 0
        self.generation = 0

        # Convergence tracking
        self.best_fitness_history: List[float] = []
        self.gens_without_improvement = 0

    def update(self, features: np.ndarray, is_anomaly: bool) -> dict:
        """
        Process a new event.

        Args:
            features: Feature vector
            is_anomaly: True if this is actually an anomaly

        Returns:
            Dictionary with current state
        """
        self.event_count += 1

        # Update buffers
        self.X_buffer.append(features)
        self.y_buffer.append(int(is_anomaly))

        # Update Page-Hinkley detector
        drifted_features = self.ph_detector.update(features)

        # Trigger GP re-initialization for drifted features
        if drifted_features:
            self._handle_drift(drifted_features)

        # Evolve GP every generation_interval events
        if self.event_count % self.generation_interval == 0:
            if len(self.X_buffer) >= 1000:  # Need enough data
                self._evolve_generation()

        # Compute current metrics
        metrics = self._compute_metrics(features, is_anomaly)
        self.metrics_history.append(metrics)

        return {
            "event_id": self.event_count,
            "generation": self.generation,
            "metrics": metrics,
            "drift_detected": len(drifted_features) > 0,
            "drifted_features": drifted_features,
        }

    def _handle_drift(self, drifted_features: List[int]):
        """Handle drift detection by re-initializing affected rules."""
        # Inject random immigrants to explore new regions
        self.gp.inject_random_immigrants(count=min(3, len(drifted_features) + 1))

        # Reset PH for drifted features
        for feat_idx in drifted_features:
            self.ph_detector.reset_feature(feat_idx)

    def _evolve_generation(self):
        """Evolve one generation of GP."""
        X = np.array(list(self.X_buffer))
        y = np.array(list(self.y_buffer))

        # 5-fold cross-validation on sliding window
        n_splits = min(5, len(X) // 1000)
        if n_splits < 2:
            n_splits = 2

        fold_size = len(X) // n_splits
        all_fitnesses = []

        for fold in range(n_splits):
            # Simple split
            start = fold * fold_size
            end = start + fold_size

            X_fold = X[start:end]
            y_fold = y[start:end]

            self.gp.evaluate_population(X_fold, y_fold)
            best = self.gp.get_best_rule()
            all_fitnesses.append(best.fitness)

        # Use mean fitness across folds
        mean_fitness = np.mean(all_fitnesses)
        self.best_fitness_history.append(mean_fitness)

        # Check convergence
        if len(self.best_fitness_history) > 1:
            if mean_fitness <= self.best_fitness_history[-2] * 1.001:
                self.gens_without_improvement += 1
            else:
                self.gens_without_improvement = 0

        # Inject immigrants if converged
        if self.gens_without_improvement >= self.convergence_patience:
            self.gp.inject_random_immigrants(count=5)
            self.gens_without_improvement = 0

        # Evolve
        best = self.gp.evolve()
        self.generation = self.gp.generation

    def _compute_metrics(self, features: np.ndarray, is_anomaly: bool) -> dict:
        """Compute detection metrics for current state."""
        best_rule = self.gp.get_best_rule()
        score = best_rule.evaluate(features)

        prediction = score > 0.5
        actual = is_anomaly

        return {
            "score": float(score),
            "prediction": bool(prediction),
            "actual": bool(actual),
            "best_rule_fitness": float(best_rule.fitness),
        }

    def predict(self, features: np.ndarray) -> Tuple[bool, float]:
        """
        Predict if features represent an anomaly.

        Returns:
            (is_anomaly, confidence_score)
        """
        best_rule = self.gp.get_best_rule()
        score = best_rule.evaluate(features)
        return score > 0.5, score

    def get_summary(self) -> dict:
        """Get summary of simulation."""
        return {
            "total_events": self.event_count,
            "generations_evolved": self.generation,
            "fitness_history": self.best_fitness_history,
            "ph_stats": self.ph_detector.get_stats(),
        }


def run_gp_simulation(
    n_events: int = 100_000,
    random_seed: int = 42,
    verbose: bool = True,
) -> dict:
    """
    Run a full GP + Page-Hinkley simulation.

    Args:
        n_events: Number of events to simulate
        random_seed: Random seed for reproducibility
        verbose: Print progress

    Returns:
        Dictionary with results and metrics
    """
    # Initialize
    sim = GPDriftSimulation(random_seed=random_seed)
    log_gen = SyntheticLogGenerator(random_seed=random_seed)

    # Tracking
    all_predictions = []
    all_actuals = []
    all_scores = []
    drift_events = []

    if verbose:
        print(f"Running GP + Page-Hinkley simulation...")
        print(f"  Events: {n_events}")
        print(f"  Random seed: {random_seed}")

    # Run simulation
    for features, is_anomaly, event_id in log_gen.generate_stream(n_events=n_events):
        result = sim.update(features, is_anomaly)

        all_predictions.append(result["metrics"]["prediction"])
        all_actuals.append(result["metrics"]["actual"])
        all_scores.append(result["metrics"]["score"])

        if result["drift_detected"]:
            drift_events.append({
                "event_id": event_id,
                "features": result["drifted_features"],
            })

        if verbose and event_id % 10000 == 0:
            print(f"  Processed {event_id}/{n_events} events, gen {result['generation']}")

    # Compute final metrics
    y_pred = np.array(all_predictions)
    y_true = np.array(all_actuals)

    tp = np.sum((y_pred == True) & (y_true == True))
    fp = np.sum((y_pred == True) & (y_true == False))
    tn = np.sum((y_pred == False) & (y_true == False))
    fn = np.sum((y_pred == False) & (y_true == True))

    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = 2 * precision * tpr / (precision + tpr) if (precision + tpr) > 0 else 0.0

    # MCC (use float64 to prevent overflow)
    tp_f = float(tp)
    tn_f = float(tn)
    fp_f = float(fp)
    fn_f = float(fn)
    mcc_num = (tp_f * tn_f - fp_f * fn_f)
    mcc_den = np.sqrt(max(0.0, (tp_f + fp_f) * (tp_f + fn_f) * (tn_f + fp_f) * (tn_f + fn_f)))
    mcc = mcc_num / mcc_den if mcc_den > 0 else 0.0

    if verbose:
        print(f"\nResults:")
        print(f"  TPR: {tpr:.4f}")
        print(f"  FPR: {fpr:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  F1: {f1:.4f}")
        print(f"  MCC: {mcc:.4f}")
        print(f"  Drift events detected: {len(drift_events)}")

    return {
        "tpr": tpr,
        "fpr": fpr,
        "precision": precision,
        "f1": f1,
        "mcc": mcc,
        "predictions": y_pred,
        "actuals": y_true,
        "scores": np.array(all_scores),
        "drift_events": drift_events,
        "fitness_history": sim.best_fitness_history,
        "summary": sim.get_summary(),
    }


if __name__ == "__main__":
    # Test the simulation
    results = run_gp_simulation(n_events=5000, random_seed=42, verbose=True)
    print("\n\nFinal summary:")
    print(f"  Fitness history length: {len(results['fitness_history'])}")
