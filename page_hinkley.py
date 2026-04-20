"""
Page-Hinkley Drift Detection for CmdWeaver-Lite
Implements the Page-Hinkley test for online change detection.
"""

import numpy as np
from typing import Optional, List, Callable
from collections import deque


class PageHinkleyTest:
    """
    Page-Hinkley test for detecting changes in the mean of a sequence.

    The test computes a cumulative sum of deviations from the reference mean
    minus a small delta (min_cusum). An alarm is triggered when this sum
    exceeds a threshold lambda.

    PH statistic: M_t = sum(x_i - mu_0 - delta) for i=1..t
    """

    def __init__(
        self,
        lambda_threshold: float = 50.0,
        min_cusum_delta: float = 0.005,
        reference_window: int = 1000,
        auto_reset: bool = True,
    ):
        """
        Initialize the Page-Hinkley test.

        Args:
            lambda_threshold: Alert threshold (default 50)
            min_cusum_delta: Minimum cumulative sum delta (default 0.005)
            reference_window: Window size for estimating reference mean
            auto_reset: Whether to auto-reset after drift detection
        """
        self.lambda_threshold = lambda_threshold
        self.min_cusum_delta = min_cusum_delta
        self.reference_window = reference_window
        self.auto_reset = auto_reset

        # State variables
        self.reference_mean: Optional[float] = None
        self.cusum = 0.0
        self.n_samples = 0
        self.values_buffer: deque = deque(maxlen=reference_window)

        # Detection history
        self.drift_detected = False
        self.drift_timestamps: List[int] = []
        self.cusum_history: List[float] = []

    def update(self, value: float) -> bool:
        """
        Update the test with a new observation.

        Args:
            value: The observed value

        Returns:
            True if drift is detected, False otherwise
        """
        self.n_samples += 1
        self.values_buffer.append(value)

        # Initialize reference mean with first window of data
        if self.reference_mean is None and len(self.values_buffer) >= self.reference_window:
            self.reference_mean = np.mean(list(self.values_buffer))

        # Can't compute PH until we have reference mean
        if self.reference_mean is None:
            self.cusum_history.append(0.0)
            return False

        # Update cumulative sum
        deviation = value - self.reference_mean - self.min_cusum_delta
        self.cusum += deviation
        self.cusum_history.append(self.cusum)

        # Check for drift
        if abs(self.cusum) > self.lambda_threshold:
            self.drift_detected = True
            self.drift_timestamps.append(self.n_samples)

            if self.auto_reset:
                self.reset()

            return True

        return False

    def reset(self):
        """Reset the test state."""
        if len(self.values_buffer) > 0:
            self.reference_mean = np.mean(list(self.values_buffer))
        self.cusum = 0.0
        self.drift_detected = False

    def get_cusum(self) -> float:
        """Get current cumulative sum value."""
        return self.cusum

    def get_stats(self) -> dict:
        """Get current test statistics."""
        return {
            "n_samples": self.n_samples,
            "reference_mean": self.reference_mean,
            "cusum": self.cusum,
            "drift_detected": self.drift_detected,
            "drift_count": len(self.drift_timestamps),
            "drift_timestamps": self.drift_timestamps.copy(),
        }


class MultiFeaturePageHinkley:
    """
    Page-Hinkley tests for multiple features simultaneously.
    """

    def __init__(
        self,
        n_features: int,
        lambda_threshold: float = 50.0,
        min_cusum_delta: float = 0.005,
        reference_window: int = 1000,
        feature_names: Optional[List[str]] = None,
    ):
        """
        Initialize multi-feature PH tests.

        Args:
            n_features: Number of features to monitor
            lambda_threshold: Alert threshold for all features
            min_cusum_delta: Minimum cumulative sum delta
            reference_window: Window size for estimating reference mean
            feature_names: Optional names for features
        """
        self.n_features = n_features
        self.feature_names = feature_names or [f"feature_{i}" for i in range(n_features)]

        # Create a PH test for each feature
        self.tests = [
            PageHinkleyTest(
                lambda_threshold=lambda_threshold,
                min_cusum_delta=min_cusum_delta,
                reference_window=reference_window,
                auto_reset=True,
            )
            for _ in range(n_features)
        ]

        # Track which features have drifted
        self.drifted_features: set = set()

    def update(self, features: np.ndarray) -> List[int]:
        """
        Update all PH tests with new feature values.

        Args:
            features: Array of feature values

        Returns:
            List of feature indices where drift was detected
        """
        drifted = []
        for i, (test, value) in enumerate(zip(self.tests, features)):
            if test.update(value):
                drifted.append(i)
                self.drifted_features.add(i)
        return drifted

    def reset_feature(self, feature_idx: int):
        """Reset the PH test for a specific feature."""
        if 0 <= feature_idx < self.n_features:
            self.tests[feature_idx].reset()
            self.drifted_features.discard(feature_idx)

    def reset_all(self):
        """Reset all PH tests."""
        for test in self.tests:
            test.reset()
        self.drifted_features.clear()

    def get_cusum_values(self) -> np.ndarray:
        """Get current cumulative sum values for all features."""
        return np.array([test.get_cusum() for test in self.tests])

    def get_drifted_features(self) -> List[int]:
        """Get list of features that have detected drift."""
        return list(self.drifted_features)

    def get_stats(self) -> dict:
        """Get statistics for all features."""
        return {
            "feature_stats": [
                {
                    "name": self.feature_names[i],
                    "test": self.tests[i].get_stats(),
                }
                for i in range(self.n_features)
            ],
            "drifted_features": self.get_drifted_features(),
        }


class AdaptiveWindowPH:
    """
    Page-Hinkley with adaptive window size based on recent variance.
    """

    def __init__(
        self,
        base_lambda: float = 50.0,
        min_cusum_delta: float = 0.005,
        base_window: int = 1000,
        variance_factor: float = 2.0,
    ):
        """
        Initialize adaptive window PH test.

        Args:
            base_lambda: Base alert threshold
            min_cusum_delta: Minimum cumulative sum delta
            base_window: Base reference window size
            variance_factor: Factor to multiply lambda by based on variance
        """
        self.base_lambda = base_lambda
        self.min_cusum_delta = min_cusum_delta
        self.base_window = base_window
        self.variance_factor = variance_factor

        # State
        self.reference_mean: Optional[float] = None
        self.cusum = 0.0
        self.n_samples = 0
        self.values_buffer: deque = deque(maxlen=base_window * 2)
        self.drift_timestamps: List[int] = []

        # Adaptive threshold
        self.current_lambda = base_lambda

    def update(self, value: float) -> bool:
        """Update the test with a new observation."""
        self.n_samples += 1
        self.values_buffer.append(value)

        # Initialize reference mean
        if self.reference_mean is None and len(self.values_buffer) >= self.base_window:
            self._update_reference()

        if self.reference_mean is None:
            return False

        # Update cumulative sum
        deviation = value - self.reference_mean - self.min_cusum_delta
        self.cusum += deviation

        # Adaptive threshold based on recent variance
        if len(self.values_buffer) >= self.base_window:
            recent_values = list(self.values_buffer)[-self.base_window:]
            variance = np.var(recent_values)
            self.current_lambda = self.base_lambda * (1 + self.variance_factor * np.sqrt(variance))

        # Check for drift
        if abs(self.cusum) > self.current_lambda:
            self.drift_timestamps.append(self.n_samples)
            self.reset()
            return True

        return False

    def _update_reference(self):
        """Update reference mean and reset cusum."""
        if len(self.values_buffer) >= self.base_window:
            self.reference_mean = np.mean(list(self.values_buffer)[-self.base_window:])
            self.cusum = 0.0

    def reset(self):
        """Reset the test."""
        self._update_reference()
        self.cusum = 0.0


if __name__ == "__main__":
    # Test the Page-Hinkley implementation
    print("Testing Page-Hinkley Drift Detection...")

    # Create test data with drift
    np.random.seed(42)

    # Normal data
    normal_data = np.random.normal(0, 1, 500)
    # Drifted data (shifted mean)
    drifted_data = np.random.normal(3, 1, 500)
    # Back to normal
    final_data = np.random.normal(0, 1, 500)

    data = np.concatenate([normal_data, drifted_data, final_data])

    # Test single PH
    ph = PageHinkleyTest(lambda_threshold=30.0, min_cusum_delta=0.1)
    detections = []

    for i, val in enumerate(data):
        if ph.update(val):
            detections.append(i)

    print(f"\nSingle Feature PH Test:")
    print(f"  Drift detected at indices: {detections}")
    print(f"  Expected around index 500 (where mean shifts from 0 to 3)")
    print(f"  Stats: {ph.get_stats()}")

    # Test multi-feature PH
    print("\n\nMulti-Feature PH Test:")
    multi_ph = MultiFeaturePageHinkley(
        n_features=3,
        lambda_threshold=30.0,
        min_cusum_delta=0.1,
    )

    # Generate 3 features, only feature 1 drifts
    feat1 = np.random.normal(0, 1, 1000)
    feat2 = np.concatenate([np.random.normal(0, 1, 500), np.random.normal(5, 1, 500)])
    feat3 = np.random.normal(0, 1, 1000)

    for i in range(1000):
        features = np.array([feat1[i], feat2[i], feat3[i]])
        drifted = multi_ph.update(features)
        if drifted:
            print(f"  Drift detected at {i} for features: {drifted}")

    print(f"\nFinal stats: {multi_ph.get_stats()}")
