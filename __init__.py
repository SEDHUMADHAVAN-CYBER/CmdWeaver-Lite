"""
CmdWeaver-Lite: Adaptive Threshold Evolution
Research simulation comparing GP + Page-Hinkley vs Manual Rule Tuning.

Usage:
    python -m cmdweaver_lite.run --mode full --trials 30 --events 100000
    streamlit run dashboard.py
"""

__version__ = "1.0.0"
__author__ = "CmdWeaver Research"

from .log_generator import SyntheticLogGenerator, FEATURE_NAMES, create_synthetic_dataset
from .page_hinkley import PageHinkleyTest, MultiFeaturePageHinkley
from .simulation import GPDriftSimulation, run_gp_simulation, RulePopulation, SIEMRule
from .baseline_manual import ManualTuningBaseline, run_manual_baseline
from .evaluate import StatisticalComparator, TrialResult

__all__ = [
    "SyntheticLogGenerator",
    "FEATURE_NAMES",
    "create_synthetic_dataset",
    "PageHinkleyTest",
    "MultiFeaturePageHinkley",
    "GPDriftSimulation",
    "run_gp_simulation",
    "RulePopulation",
    "SIEMRule",
    "ManualTuningBaseline",
    "run_manual_baseline",
    "StatisticalComparator",
    "TrialResult",
]
