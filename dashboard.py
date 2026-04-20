"""
CmdWeaver-Lite: Streamlit Dashboard
Live monitoring for GP + Page-Hinkley drift detection.
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import deque
import time

from simulation import GPDriftSimulation
from baseline_manual import ManualTuningBaseline
from log_generator import SyntheticLogGenerator, FEATURE_NAMES


# Page configuration
st.set_page_config(
    page_title="CmdWeaver-Lite Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def init_session_state():
    """Initialize Streamlit session state."""
    if 'simulation_running' not in st.session_state:
        st.session_state.simulation_running = False
    if 'gp_sim' not in st.session_state:
        st.session_state.gp_sim = None
    if 'manual_sim' not in st.session_state:
        st.session_state.manual_sim = None
    if 'log_gen' not in st.session_state:
        st.session_state.log_gen = None
    if 'metrics_history' not in st.session_state:
        st.session_state.metrics_history = []
    if 'event_count' not in st.session_state:
        st.session_state.event_count = 0
    if 'drift_events' not in st.session_state:
        st.session_state.drift_events = []


def run_simulation_step():
    """Execute one simulation step."""
    if not st.session_state.simulation_running:
        return

    # Get next event
    features, is_anomaly, event_id = next(st.session_state.log_gen)

    # Update simulations
    gp_result = st.session_state.gp_sim.update(features, is_anomaly)
    manual_result = st.session_state.manual_sim.update(features, is_anomaly)

    # Track metrics
    st.session_state.metrics_history.append({
        'event_id': event_id,
        'is_anomaly': is_anomaly,
        'gp_prediction': gp_result['metrics']['prediction'],
        'manual_prediction': manual_result['prediction'],
        'gp_score': gp_result['metrics']['score'],
        'manual_detection_rate': manual_result['metrics']['detection_rate'],
        'gp_fitness': gp_result['metrics']['best_rule_fitness'],
        'drift_detected': gp_result['drift_detected'],
    })

    st.session_state.event_count = event_id

    # Track drift events
    if gp_result['drift_detected']:
        st.session_state.drift_events.append({
            'event_id': event_id,
            'features': gp_result['drifted_features'],
        })


def create_sidebar():
    """Create sidebar controls."""
    st.sidebar.title("Configuration")

    # Simulation parameters
    st.sidebar.subheader("Simulation Parameters")
    n_events = st.sidebar.slider("Total Events", 1000, 50000, 10000, step=1000)
    random_seed = st.sidebar.number_input("Random Seed", 0, 9999, 42)

    # GP parameters
    st.sidebar.subheader("GP Parameters")
    pop_size = st.sidebar.slider("Population Size", 10, 50, 20)
    gen_interval = st.sidebar.slider("Generation Interval", 100, 2000, 500)

    # PH parameters
    st.sidebar.subheader("Page-Hinkley Parameters")
    ph_lambda = st.sidebar.slider("Lambda Threshold", 10, 100, 50)
    ph_delta = st.sidebar.slider("Min CUSUM Delta", 0.001, 0.01, 0.005, step=0.001)

    # Manual baseline parameters
    st.sidebar.subheader("Manual Baseline")
    mttr_hours = st.sidebar.slider("MTTR (hours)", 24, 168, 72)
    degradation = st.sidebar.slider("Degradation Slope", 0.01, 0.1, 0.03)

    # Control buttons
    st.sidebar.subheader("Controls")
    col1, col2 = st.sidebar.columns(2)

    with col1:
        if st.button("Start"):
            init_session_state()
            st.session_state.simulation_running = True

            # Initialize simulations
            st.session_state.gp_sim = GPDriftSimulation(
                population_size=pop_size,
                ph_lambda=ph_lambda,
                ph_delta=ph_delta,
                generation_interval=gen_interval,
                random_seed=random_seed,
            )
            st.session_state.manual_sim = ManualTuningBaseline(
                mttr_hours=mttr_hours,
                degradation_slope=degradation,
                random_seed=random_seed,
            )

            # Initialize log generator
            gen = SyntheticLogGenerator(random_seed=random_seed)
            st.session_state.log_gen = gen.generate_stream(n_events=n_events)

    with col2:
        if st.button("Stop"):
            st.session_state.simulation_running = False

    return {
        'n_events': n_events,
        'random_seed': random_seed,
        'pop_size': pop_size,
        'gen_interval': gen_interval,
        'ph_lambda': ph_lambda,
        'ph_delta': ph_delta,
        'mttr_hours': mttr_hours,
        'degradation': degradation,
    }


def render_header():
    """Render dashboard header."""
    st.title("CmdWeaver-Lite Dashboard")
    st.markdown("""
    Real-time monitoring of **Genetic Programming + Page-Hinkley Drift Detection**
    vs **Manual Rule Tuning** for adaptive SIEM rule evolution.
    """)


def render_status_cards():
    """Render status metric cards."""
    if not st.session_state.metrics_history:
        return

    cols = st.columns(4)

    # Latest metrics
    latest = st.session_state.metrics_history[-1]

    with cols[0]:
        st.metric(
            label="Events Processed",
            value=f"{st.session_state.event_count:,}",
            delta=f"{(st.session_state.event_count / 500):.0f} gens"
        )

    with cols[1]:
        drift_count = len(st.session_state.drift_events)
        st.metric(
            label="Drift Events Detected",
            value=drift_count,
            delta="Active" if drift_count > 0 else "None"
        )

    with cols[2]:
        st.metric(
            label="GP Best Fitness",
            value=f"{latest['gp_fitness']:.4f}"
        )

    with cols[3]:
        st.metric(
            label="Manual Detection Rate",
            value=f"{latest['manual_detection_rate']:.1%}"
        )


def render_charts():
    """Render main charts."""
    if len(st.session_state.metrics_history) < 10:
        st.info("Run simulation to see charts...")
        return

    # Convert to DataFrame
    df = pd.DataFrame(st.session_state.metrics_history)

    # Create tabs
    tab1, tab2, tab3 = st.tabs(["Detection Rate Comparison", "GP Fitness", "Drift Timeline"])

    with tab1:
        st.subheader("Detection Rate: GP vs Manual")

        # Sample for performance
        sample_interval = max(1, len(df) // 500)
        df_sample = df.iloc[::sample_interval]

        fig, ax = plt.subplots(figsize=(12, 6))

        # GP predictions (converted to detection rate window)
        window = min(100, len(df_sample) // 10)
        if window > 0:
            gp_rate = df_sample['gp_prediction'].rolling(window=window, min_periods=1).mean()
            manual_rate = df_sample['manual_detection_rate']

            ax.plot(df_sample['event_id'], gp_rate, 'g-', label='GP + PH', linewidth=2)
            ax.plot(df_sample['event_id'], manual_rate, 'r-', label='Manual', linewidth=2, alpha=0.7)

        ax.set_xlabel('Event ID')
        ax.set_ylabel('Detection Rate')
        ax.set_title('Real-time Detection Rate Comparison')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.1)

        st.pyplot(fig)

    with tab2:
        st.subheader("GP Fitness Convergence")

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(df['event_id'], df['gp_fitness'], 'b-', linewidth=2)
        ax.set_xlabel('Event ID')
        ax.set_ylabel('Best Rule Fitness')
        ax.set_title('GP Fitness Over Time')
        ax.grid(True, alpha=0.3)

        st.pyplot(fig)

    with tab3:
        st.subheader("Drift Event Timeline")

        if st.session_state.drift_events:
            drift_df = pd.DataFrame(st.session_state.drift_events)
            st.dataframe(drift_df)

            # Visualize drift points
            fig, ax = plt.subplots(figsize=(12, 6))

            # Plot GP scores
            ax.plot(df['event_id'], df['gp_score'], 'b-', alpha=0.5, label='GP Anomaly Score')

            # Mark drift events
            for drift in st.session_state.drift_events:
                ax.axvline(x=drift['event_id'], color='red', linestyle='--', alpha=0.7)

            ax.set_xlabel('Event ID')
            ax.set_ylabel('Anomaly Score')
            ax.set_title('Drift Detection Events')
            ax.legend()
            ax.grid(True, alpha=0.3)

            st.pyplot(fig)
        else:
            st.info("No drift events detected yet.")


def render_feature_monitoring():
    """Render feature-level monitoring."""
    st.subheader("Feature-Level Page-Hinkley Status")

    if st.session_state.gp_sim:
        ph_stats = st.session_state.gp_sim.ph_detector.get_stats()

        # Create columns for features
        cols = st.columns(3)

        for idx, feat_stat in enumerate(ph_stats['feature_stats'][:9]):
            with cols[idx % 3]:
                name = feat_stat['name']
                cusum = feat_stat['test']['cusum']
                is_drift = feat_stat['test']['drift_detected']

                # Color based on drift status
                color = "🔴" if is_drift else "🟢"

                st.markdown(f"""
                **{color} {name}**
                - CUSUM: {cusum:.2f}
                - Drift: {'Yes' if is_drift else 'No'}
                """)


def render_comparison_table():
    """Render live comparison table."""
    if len(st.session_state.metrics_history) < 2:
        return

    st.subheader("Live Metrics Comparison")

    df = pd.DataFrame(st.session_state.metrics_history)

    # Compute cumulative metrics
    y_true = df['is_anomaly'].values
    y_pred_gp = df['gp_prediction'].values
    y_pred_manual = df['manual_prediction'].values

    def compute_metrics(y_true, y_pred):
        tp = np.sum((y_pred == True) & (y_true == True))
        fp = np.sum((y_pred == True) & (y_true == False))
        tn = np.sum((y_pred == False) & (y_true == False))
        fn = np.sum((y_pred == False) & (y_true == True))

        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        f1 = 2 * precision * tpr / (precision + tpr) if (precision + tpr) > 0 else 0

        return {'TPR': tpr, 'FPR': fpr, 'Precision': precision, 'F1': f1}

    gp_metrics = compute_metrics(y_true, y_pred_gp)
    manual_metrics = compute_metrics(y_true, y_pred_manual)

    comparison_df = pd.DataFrame({
        'Metric': list(gp_metrics.keys()),
        'GP + PH': [f"{v:.4f}" for v in gp_metrics.values()],
        'Manual': [f"{v:.4f}" for v in manual_metrics.values()],
    })

    st.table(comparison_df)


def main():
    """Main dashboard entry point."""
    init_session_state()

    render_header()
    config = create_sidebar()

    # Auto-run simulation steps if running
    if st.session_state.simulation_running:
        progress_bar = st.progress(0)
        status_text = st.empty()

        # Run batch of steps
        batch_size = min(100, config['n_events'] - st.session_state.event_count)

        for i in range(batch_size):
            try:
                run_simulation_step()
            except StopIteration:
                st.session_state.simulation_running = False
                break

        # Update progress
        progress = st.session_state.event_count / config['n_events']
        progress_bar.progress(min(progress, 1.0))
        status_text.text(f"Processing... {st.session_state.event_count}/{config['n_events']} events")

        # Auto-refresh
        time.sleep(0.1)
        st.rerun()

    # Render content
    render_status_cards()
    render_charts()
    render_comparison_table()
    render_feature_monitoring()

    # Instructions
    st.markdown("---")
    st.markdown("""
    ### How to Use
    1. Configure parameters in the sidebar
    2. Click **Start** to begin simulation
    3. Watch real-time metrics update
    4. Compare GP vs Manual tuning performance
    5. Observe drift detection events

    ### About
    This dashboard simulates:
    - **Group A**: Genetic Programming + Page-Hinkley Drift Detection
    - **Group B**: Manual Rule Tuning (72h MTTR)

    The simulation demonstrates how GP automatically adapts to behavioral drift
    while manual tuning requires analyst intervention.
    """)


if __name__ == "__main__":
    main()
