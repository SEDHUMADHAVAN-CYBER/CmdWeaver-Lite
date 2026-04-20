"""
Synthetic SIEM Log Generator for CmdWeaver-Lite
Generates command-line audit logs with drift injection and anomaly patterns.
"""

import numpy as np
import pandas as pd
from typing import Iterator, Optional, List, Tuple
from dataclasses import dataclass
import random


@dataclass
class DriftEvent:
    """Represents a drift event at a specific generation."""
    generation: int
    affected_features: List[int]
    magnitude: float  # sigma shift
    duration: int  # how many events the drift lasts


FEATURE_NAMES = [
    "exec_rate",
    "pipe_depth",
    "arg_entropy",
    "unique_cmds_per_min",
    "priv_esc_ratio",
    "network_touch_rate",
    "session_duration",
    "sudo_count",
    "env_var_mutations",
    "child_proc_depth",
    "file_write_rate",
    "dns_lookup_rate",
]


class SyntheticLogGenerator:
    """
    Generates synthetic command-line audit logs with configurable drift.

    Base distribution: Poisson(lambda=12) for exec_rate
    Drift injection: Gaussian shift (+2.5 sigma) at specified generations
    Anomalies: 3% APT-like patterns
    Noise: 12% label noise
    """

    def __init__(
        self,
        random_seed: Optional[int] = None,
        base_lambda: float = 12.0,
        anomaly_rate: float = 0.03,
        label_noise: float = 0.12,
        n_features: int = 12,
    ):
        self.random_seed = random_seed
        self.base_lambda = base_lambda
        self.anomaly_rate = anomaly_rate
        self.label_noise = label_noise
        self.n_features = n_features

        # Initialize RNG
        self.rng = np.random.RandomState(random_seed)

        # Feature distributions (Poisson-like with different lambdas)
        self.feature_lambdas = [
            12.0,   # exec_rate
            3.0,    # pipe_depth
            4.5,    # arg_entropy
            8.0,    # unique_cmds_per_min
            0.5,    # priv_esc_ratio (low rate)
            2.0,    # network_touch_rate
            30.0,   # session_duration
            1.0,    # sudo_count
            0.8,    # env_var_mutations
            2.5,    # child_proc_depth
            5.0,    # file_write_rate
            3.0,    # dns_lookup_rate
        ][:n_features]

        # Feature std deviations (for drift)
        self.feature_stds = [
            3.5,    # exec_rate
            1.2,    # pipe_depth
            1.8,    # arg_entropy
            2.5,    # unique_cmds_per_min
            0.3,    # priv_esc_ratio
            1.0,    # network_touch_rate
            10.0,   # session_duration
            0.8,    # sudo_count
            0.5,    # env_var_mutations
            1.0,    # child_proc_depth
            2.0,    # file_write_rate
            1.5,    # dns_lookup_rate
        ][:n_features]

        # Current drift state per feature
        self.drift_active = [False] * n_features
        self.drift_magnitude = [0.0] * n_features
        self.generation = 0

        # Event counter for drift injection
        self.event_count = 0

    def set_drift_schedule(self, drift_events: List[DriftEvent]):
        """Set the drift events to inject during generation."""
        self.drift_events = drift_events
        self.drift_event_map = {}
        for event in drift_events:
            if event.generation not in self.drift_event_map:
                self.drift_event_map[event.generation] = []
            self.drift_event_map[event.generation].append(event)

    def _check_drift_triggers(self, generation: int):
        """Check and apply drift events for the current generation."""
        if generation in self.drift_event_map:
            for event in self.drift_event_map[generation]:
                for feat_idx in event.affected_features:
                    if 0 <= feat_idx < self.n_features:
                        self.drift_active[feat_idx] = True
                        self.drift_magnitude[feat_idx] = event.magnitude

        # Deactivate drifts after their duration
        for event in getattr(self, 'drift_events', []):
            if generation >= event.generation + event.duration:
                for feat_idx in event.affected_features:
                    if 0 <= feat_idx < self.n_features:
                        self.drift_active[feat_idx] = False
                        self.drift_magnitude[feat_idx] = 0.0

    def _generate_normal_session(self) -> np.ndarray:
        """Generate a normal (benign) command session."""
        features = []
        for i, lam in enumerate(self.feature_lambdas):
            # Poisson-like distribution (using normal approximation for continuous)
            value = self.rng.poisson(lam)

            # Apply drift if active
            if self.drift_active[i]:
                shift = self.drift_magnitude[i] * self.feature_stds[i]
                value += shift

            features.append(float(value))
        return np.array(features)

    def _generate_anomalous_session(self) -> np.ndarray:
        """Generate an APT-like anomalous session."""
        # Anomalies show elevated values in specific features
        features = []
        for i, lam in enumerate(self.feature_lambdas):
            # Higher values for suspicious features
            if i in [0, 1, 4, 5, 7, 9, 10]:  # exec, pipe, priv_esc, network, sudo, child, file_write
                value = self.rng.poisson(lam * 3.0)  # 3x normal rate
            else:
                value = self.rng.poisson(lam)
            features.append(float(value))
        return np.array(features)

    def generate_event(self) -> Tuple[np.ndarray, bool, int]:
        """
        Generate a single event.

        Returns:
            (features, is_anomaly, event_id)
        """
        self._check_drift_triggers(self.generation)

        # Determine if this is an anomaly
        is_anomaly = self.rng.random() < self.anomaly_rate

        # Generate features
        if is_anomaly:
            features = self._generate_anomalous_session()
        else:
            features = self._generate_normal_session()

        # Apply label noise (flip labels randomly)
        if self.rng.random() < self.label_noise:
            is_anomaly = not is_anomaly

        event_id = self.event_count
        self.event_count += 1

        # Increment generation every 500 events
        if self.event_count % 500 == 0:
            self.generation += 1

        return features, is_anomaly, event_id

    def generate_stream(
        self,
        n_events: int = 100_000,
        drift_generations: Optional[List[int]] = None,
    ) -> Iterator[Tuple[np.ndarray, bool, int]]:
        """
        Generate a stream of events.

        Args:
            n_events: Total number of events to generate
            drift_generations: List of generations where drift occurs

        Yields:
            (features, is_anomaly, event_id) tuples
        """
        # Default drift schedule if not provided
        if drift_generations is None:
            drift_generations = [20, 45, 70]

        # Create drift events
        drift_events = []
        for gen in drift_generations:
            # Each drift affects 2-4 random features
            n_affected = self.rng.randint(2, 5)
            affected = self.rng.choice(self.n_features, n_affected, replace=False).tolist()
            drift_events.append(DriftEvent(
                generation=gen,
                affected_features=affected,
                magnitude=2.5,  # 2.5 sigma shift
                duration=100,   # Drift lasts 100 generations
            ))

        self.set_drift_schedule(drift_events)

        for _ in range(n_events):
            yield self.generate_event()

    def generate_batch(
        self,
        n_events: int = 100_000,
        drift_generations: Optional[List[int]] = None,
    ) -> pd.DataFrame:
        """
        Generate a batch of events as a DataFrame.

        Returns:
            DataFrame with columns for each feature + is_anomaly + event_id
        """
        data = []
        for features, is_anomaly, event_id in self.generate_stream(n_events, drift_generations):
            row = {name: features[i] for i, name in enumerate(FEATURE_NAMES)}
            row["is_anomaly"] = is_anomaly
            row["event_id"] = event_id
            row["generation"] = self.generation
            data.append(row)

        return pd.DataFrame(data)

    def get_current_drift_state(self) -> dict:
        """Get current drift state for all features."""
        return {
            "generation": self.generation,
            "event_count": self.event_count,
            "active_drifts": [
                {
                    "feature": FEATURE_NAMES[i],
                    "active": self.drift_active[i],
                    "magnitude": self.drift_magnitude[i],
                }
                for i in range(self.n_features)
            ],
        }


def create_synthetic_dataset(
    n_events: int = 100_000,
    random_seed: int = 42,
    save_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Create a synthetic dataset with standard drift schedule.

    Args:
        n_events: Number of events to generate
        random_seed: Random seed for reproducibility
        save_path: Optional path to save CSV

    Returns:
        DataFrame with generated events
    """
    generator = SyntheticLogGenerator(random_seed=random_seed)
    df = generator.generate_batch(n_events=n_events)

    if save_path:
        df.to_csv(save_path, index=False)
        print(f"Saved {len(df)} events to {save_path}")

    return df


if __name__ == "__main__":
    # Test the generator
    print("Testing Synthetic Log Generator...")

    gen = SyntheticLogGenerator(random_seed=42)
    df = gen.generate_batch(n_events=5000)

    print(f"\nGenerated {len(df)} events")
    print(f"Features: {list(df.columns)}")
    print(f"\nAnomaly rate: {df['is_anomaly'].mean():.3f}")
    print(f"\nFeature statistics:")
    print(df[FEATURE_NAMES].describe())

    # Test drift injection
    print("\n\nTesting drift injection...")
    gen2 = SyntheticLogGenerator(random_seed=123)

    # Manual drift schedule
    drift_events = [
        DriftEvent(generation=2, affected_features=[0, 3], magnitude=2.5, duration=10),
    ]
    gen2.set_drift_schedule(drift_events)

    # Generate events
    samples = []
    for i, (features, is_anomaly, event_id) in enumerate(gen2.generate_stream(n_events=3000)):
        samples.append({
            "event_id": event_id,
            "generation": gen2.generation,
            "exec_rate": features[0],
            "unique_cmds": features[3],
        })

    df_samples = pd.DataFrame(samples)
    print("\nGeneration vs exec_rate (should see increase at gen 2):")
    print(df_samples.groupby("generation")["exec_rate"].mean())
