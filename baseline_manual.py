"""
CmdWeaver-Lite: Manual Rule Tuning Baseline
Simulates security analysts manually tuning SIEM rules with 72h MTTR.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from collections import deque

from log_generator import SyntheticLogGenerator, FEATURE_NAMES


@dataclass
class ManualRule:
    """
    A manually tuned SIEM rule.

    Unlike GP rules, these have static thresholds updated by analysts.
    """
    feature_idx: int
    threshold: float
    operator: str = ">"
    last_updated: int = 0  # Event count when last updated
    update_count: int = 0

    def evaluate(self, features: np.ndarray) -> bool:
        """Evaluate if features trigger this rule."""
        if self.feature_idx >= len(features):
            return False

        value = features[self.feature_idx]
        if self.operator == ">":
            return value > self.threshold
        else:
            return value < self.threshold


class ManualTuningBaseline:
    """
    Simulates manual rule tuning by security analysts.

    Behavior:
    - Rules are static thresholds
    - Update cadence: weekly scheduled + ad-hoc incident response
    - MTTR: 72 hours after drift onset
    - Update cost: 2h review + 4h testing + 1h deployment = 7h total
    - Detection rate decays linearly after drift (-0.03/day)
    - Recovery restores rate to 88% ± 3%
    """

    def __init__(
        self,
        n_features: int = 12,
        mttr_hours: float = 72.0,
        events_per_hour: float = 500.0,  # Assumption for conversion
        update_cost_hours: float = 7.0,
        base_detection_rate: float = 0.88,
        degradation_slope: float = 0.03,  # per day
        fp_budget: int = 50,  # max false positives per day
        random_seed: Optional[int] = None,
    ):
        """
        Initialize manual tuning baseline.

        Args:
            n_features: Number of features to monitor
            mttr_hours: Mean time to repair (hours after drift)
            events_per_hour: For converting hours to events
            update_cost_hours: Total analyst hours per update
            base_detection_rate: Detection rate after recovery (88%)
            degradation_slope: Daily degradation rate during drift
            fp_budget: Max false positives tolerated before escalation
        """
        self.n_features = n_features
        self.mttr_hours = mttr_hours
        self.events_per_hour = events_per_hour
        self.mttr_events = int(mttr_hours * events_per_hour)
        self.update_cost_hours = update_cost_hours
        self.base_detection_rate = base_detection_rate
        self.degradation_slope = degradation_slope
        self.fp_budget = fp_budget

        self.rng = np.random.RandomState(random_seed)

        # Current rules (one per feature)
        self.rules: List[ManualRule] = []
        self._init_rules()

        # State tracking
        self.event_count = 0
        self.total_updates = 0
        self.total_analyst_hours = 0.0

        # Drift detection (simplified - analysts notice after delay)
        self.pending_drift_events: Dict[int, int] = {}  # feature_idx -> drift_start_event
        self.current_detection_rate = base_detection_rate

        # Metrics tracking
        self.metrics_history: List[dict] = []
        self.update_history: List[dict] = []

    def _init_rules(self):
        """Initialize static rules with baseline thresholds."""
        # Use feature lambdas from log generator as baseline
        base_thresholds = [12.0, 3.0, 4.5, 8.0, 0.5, 2.0, 30.0, 1.0, 0.8, 2.5, 5.0, 3.0]

        self.rules = []
        for i in range(min(self.n_features, len(base_thresholds))):
            # Add some variance to each rule
            threshold = base_thresholds[i] * self.rng.uniform(0.9, 1.1)
            rule = ManualRule(
                feature_idx=i,
                threshold=threshold,
                operator=">",
                last_updated=0,
            )
            self.rules.append(rule)

    def _compute_current_detection_rate(self) -> float:
        """
        Compute current detection rate based on pending drifts.

        Detection rate degrades linearly after drift onset until MTTR.
        """
        min_rate = self.base_detection_rate * 0.5  # Floor at 50%

        # Check if any drift is pending recovery
        if not self.pending_drift_events:
            return self.base_detection_rate

        # Find the most recent drift
        latest_drift_start = max(self.pending_drift_events.values())
        events_since_drift = self.event_count - latest_drift_start

        # Convert to days
        days_since_drift = events_since_drift / (self.events_per_hour * 24)

        # Degradation: linear decay from base rate
        degraded_rate = self.base_detection_rate - (self.degradation_slope * days_since_drift)

        # Check if MTTR reached - then recover
        if events_since_drift >= self.mttr_events:
            self._recover_from_drift()
            return self.base_detection_rate

        return max(degraded_rate, min_rate)

    def _recover_from_drift(self):
        """Simulate analyst intervention to fix rules."""
        # Update affected rules
        for feature_idx in self.pending_drift_events:
            if feature_idx < len(self.rules):
                # Adjust threshold
                current_threshold = self.rules[feature_idx].threshold
                # Shift threshold by ±20%
                adjustment = self.rng.uniform(0.8, 1.2)
                self.rules[feature_idx].threshold = current_threshold * adjustment
                self.rules[feature_idx].last_updated = self.event_count
                self.rules[feature_idx].update_count += 1

        # Track update cost
        self.total_updates += 1
        self.total_analyst_hours += self.update_cost_hours

        self.update_history.append({
            "event_id": self.event_count,
            "features_updated": list(self.pending_drift_events.keys()),
            "analyst_hours": self.update_cost_hours,
        })

        # Clear pending drifts
        self.pending_drift_events.clear()

    def inject_drift(self, affected_features: List[int]):
        """
        Inject a drift event that analysts will eventually notice.

        Args:
            affected_features: Feature indices that drifted
        """
        for feat_idx in affected_features:
            if feat_idx not in self.pending_drift_events:
                self.pending_drift_events[feat_idx] = self.event_count

    def update(self, features: np.ndarray, is_anomaly: bool) -> dict:
        """
        Process a new event.

        Args:
            features: Feature vector
            is_anomaly: True if this is actually an anomaly

        Returns:
            Dictionary with predictions and metrics
        """
        self.event_count += 1

        # Update detection rate based on any pending drifts
        self.current_detection_rate = self._compute_current_detection_rate()

        # Predict using rules
        triggered_rules = [rule.evaluate(features) for rule in self.rules]
        any_triggered = any(triggered_rules)

        # Apply detection rate degradation
        if is_anomaly and self.rng.random() > self.current_detection_rate:
            # Missed detection due to drift
            any_triggered = False

        # Track false positives
        fp_count = 0
        if any_triggered and not is_anomaly:
            fp_count = 1

        metrics = {
            "prediction": any_triggered,
            "actual": is_anomaly,
            "detection_rate": self.current_detection_rate,
            "triggered_rules": triggered_rules.count(True),
            "false_positive": fp_count,
        }

        self.metrics_history.append(metrics)

        return {
            "event_id": self.event_count,
            "prediction": any_triggered,
            "metrics": metrics,
            "pending_drifts": len(self.pending_drift_events),
        }

    def predict(self, features: np.ndarray) -> bool:
        """Predict if features represent an anomaly."""
        result = self.update(features, False)
        return result["prediction"]

    def get_summary(self) -> dict:
        """Get summary of baseline performance."""
        return {
            "total_events": self.event_count,
            "total_updates": self.total_updates,
            "total_analyst_hours": self.total_analyst_hours,
            "avg_analyst_hours_per_week": (self.total_analyst_hours / self.event_count) * 100_000 / 168,
            "update_history": self.update_history,
        }


def run_manual_baseline(
    n_events: int = 100_000,
    drift_generations: Optional[List[int]] = None,
    random_seed: int = 42,
    verbose: bool = True,
) -> dict:
    """
    Run manual tuning baseline simulation.

    Args:
        n_events: Number of events to simulate
        drift_generations: Generations where drift occurs
        random_seed: Random seed for reproducibility
        verbose: Print progress

    Returns:
        Dictionary with results
    """
    # Initialize
    baseline = ManualTuningBaseline(random_seed=random_seed)
    log_gen = SyntheticLogGenerator(random_seed=random_seed)

    # Drift schedule (generations -> events)
    if drift_generations is None:
        drift_generations = [20, 45, 70]

    drift_events = []
    for gen in drift_generations:
        # Each drift affects 2-4 features
        n_affected = np.random.RandomState(random_seed + gen).randint(2, 5)
        affected = np.random.RandomState(random_seed + gen).choice(
            12, n_affected, replace=False
        ).tolist()
        event_id = gen * 500  # 500 events per generation
        drift_events.append({
            "generation": gen,
            "event_id": event_id,
            "affected_features": affected,
        })

    # Tracking
    all_predictions = []
    all_actuals = []
    detection_rates = []

    if verbose:
        print(f"Running Manual Tuning Baseline...")
        print(f"  Events: {n_events}")
        print(f"  MTTR: {baseline.mttr_hours}h ({baseline.mttr_events} events)")
        print(f"  Drift schedule: {drift_generations}")

    # Run simulation
    current_drift_idx = 0

    for features, is_anomaly, event_id in log_gen.generate_stream(n_events=n_events):
        # Check for drift injection
        if current_drift_idx < len(drift_events):
            if event_id >= drift_events[current_drift_idx]["event_id"]:
                drift = drift_events[current_drift_idx]
                baseline.inject_drift(drift["affected_features"])
                if verbose:
                    print(f"  Drift injected at event {event_id}, features {drift['affected_features']}")
                current_drift_idx += 1

        result = baseline.update(features, is_anomaly)

        all_predictions.append(result["prediction"])
        all_actuals.append(is_anomaly)
        detection_rates.append(result["metrics"]["detection_rate"])

        if verbose and event_id % 10000 == 0:
            print(f"  Processed {event_id}/{n_events} events, detection rate: {result['metrics']['detection_rate']:.2%}")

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

    summary = baseline.get_summary()

    if verbose:
        print(f"\nResults:")
        print(f"  TPR: {tpr:.4f}")
        print(f"  FPR: {fpr:.4f}")
        print(f"  F1: {f1:.4f}")
        print(f"  MCC: {mcc:.4f}")
        print(f"  Total analyst hours: {summary['total_analyst_hours']:.1f}")
        print(f"  Total rule updates: {summary['total_updates']}")

    return {
        "tpr": tpr,
        "fpr": fpr,
        "precision": precision,
        "f1": f1,
        "mcc": mcc,
        "predictions": y_pred,
        "actuals": y_true,
        "detection_rates": np.array(detection_rates),
        "summary": summary,
    }


if __name__ == "__main__":
    # Test the manual baseline
    results = run_manual_baseline(n_events=5000, random_seed=42, verbose=True)
    print("\n\nFinal summary:")
    print(f"  Analyst hours: {results['summary']['total_analyst_hours']:.1f}")
