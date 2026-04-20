#!/usr/bin/env python3
"""
CmdWeaver-Lite: Quick Runner Script

Usage:
    python run.py --mode quick       # 5 trials, 10k events
    python run.py --mode full        # 30 trials, 100k events
    python run.py --dashboard        # Launch Streamlit dashboard
    python run.py --test             # Run unit tests
"""

import argparse
import sys
import subprocess

from simulation import run_gp_simulation
from baseline_manual import run_manual_baseline
from evaluate import StatisticalComparator


def run_quick_test():
    """Run a quick test of all components."""
    print("=" * 60)
    print("CmdWeaver-Lite Quick Test")
    print("=" * 60)
    print()

    # Test log generator
    print("Testing Log Generator...")
    from log_generator import create_synthetic_dataset
    df = create_synthetic_dataset(n_events=1000, random_seed=42)
    print(f"  [OK] Generated {len(df)} events with {len(df.columns)} features")

    # Test Page-Hinkley
    print("\nTesting Page-Hinkley...")
    from page_hinkley import MultiFeaturePageHinkley
    ph = MultiFeaturePageHinkley(n_features=12)
    import numpy as np
    for i in range(100):
        drifted = ph.update(np.random.normal(0, 1, 12))
    print(f"  [OK] PH detector initialized and updated")

    # Test GP simulation
    print("\nTesting GP Simulation...")
    gp_result = run_gp_simulation(n_events=1000, random_seed=42, verbose=False)
    print(f"  [OK] GP TPR: {gp_result['tpr']:.3f}, F1: {gp_result['f1']:.3f}")

    # Test manual baseline
    print("\nTesting Manual Baseline...")
    manual_result = run_manual_baseline(n_events=1000, random_seed=42, verbose=False)
    print(f"  [OK] Manual TPR: {manual_result['tpr']:.3f}, F1: {manual_result['f1']:.3f}")

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)


def run_quick_evaluation():
    """Run quick evaluation (5 trials, 10k events)."""
    print("=" * 60)
    print("CmdWeaver-Lite Quick Evaluation")
    print("=" * 60)
    print()

    comparator = StatisticalComparator(n_trials=5, n_events=10_000)
    comparator.run_comparison(verbose=True)
    comparator.plot_results()
    comparator.save_results()
    comparator.generate_report()

    print("\nQuick evaluation complete!")


def run_full_evaluation():
    """Run full evaluation (30 trials, 100k events)."""
    print("=" * 60)
    print("CmdWeaver-Lite Full Evaluation")
    print("=" * 60)
    print()
    print("This will take approximately 30-60 minutes...")
    print()

    comparator = StatisticalComparator(n_trials=30, n_events=100_000)
    comparator.run_comparison(verbose=True)
    comparator.plot_results()
    comparator.save_results()
    comparator.generate_report()

    print("\nFull evaluation complete!")


def launch_dashboard():
    """Launch Streamlit dashboard."""
    print("Launching Streamlit dashboard...")
    subprocess.run([sys.executable, "-m", "streamlit", "run", "dashboard.py"])


def main():
    parser = argparse.ArgumentParser(
        description="CmdWeaver-Lite: Adaptive Threshold Evolution",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py --test          # Quick sanity check
  python run.py --mode quick    # 5 trials, 10k events (fast)
  python run.py --mode full     # 30 trials, 100k events (comprehensive)
  python run.py --dashboard     # Launch live dashboard
        """
    )

    parser.add_argument(
        "--mode",
        choices=["quick", "full"],
        help="Evaluation mode: quick (5 trials) or full (30 trials)",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run quick test of all components",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Launch Streamlit dashboard",
    )

    args = parser.parse_args()

    if args.test:
        run_quick_test()
    elif args.dashboard:
        launch_dashboard()
    elif args.mode == "quick":
        run_quick_evaluation()
    elif args.mode == "full":
        run_full_evaluation()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
