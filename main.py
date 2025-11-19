import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict

# Assuming bandit_core.py is in the same directory
from app.bandit_core import (
    LinUCB,
    LinTS,
    initialize_true_theta,
    generate_context_and_reward,
    get_reward,
    get_current_theta_star,
    NUM_ARMS,
    CONTEXT_DIM,
    CHANGEPOINT,
)

# --- Global Settings for the Simulation ---
TOTAL_STEPS = 10000
NUM_RUNS = 10


def run_simulation(
    agents: Dict[str, LinUCB | LinTS], total_steps: int
) -> Dict[str, np.ndarray]:
    """Executes a single simulation run and returns cumulative regrets."""

    results = {name: np.zeros(total_steps) for name in agents.keys()}
    total_regret = {name: 0 for name in agents.keys()}

    # Initialize Environment Theta* (with the drift event pre-calculated)
    theta_star_initial = initialize_true_theta()
    theta_star_drifted = initialize_true_theta()
    theta_star_drifted[2] += 0.8  # Introduce a significant drift in the 3rd feature

    for t in range(1, total_steps + 1):
        current_theta_star = get_current_theta_star(
            t, theta_star_initial, theta_star_drifted
        )
        all_arm_contexts, expected_probabilities = generate_context_and_reward(
            t, current_theta_star
        )

        optimal_reward_prob = np.max(expected_probabilities)

        for name, agent in agents.items():
            # Get the arm recommendation
            chosen_arm = agent.select_arm(all_arm_contexts)

            x_t_chosen = all_arm_contexts[chosen_arm]
            chosen_reward_prob = expected_probabilities[chosen_arm]

            # Get and update with the reward
            reward = get_reward(chosen_reward_prob)
            agent.update(chosen_arm, x_t_chosen, reward)

            # Track Regret
            regret_t = optimal_reward_prob - chosen_reward_prob
            total_regret[name] += regret_t
            results[name][t - 1] = total_regret[name]

    return results


def run_multi_run_simulation():
    """Runs the simulation multiple times and averages the results."""
    all_run_data = {"LinUCB": [], "LinTS": [], "EWR-LinUCB": [], "EWR-LinTS": []}

    progress_bar = st.progress(0)

    # Run multiple simulations
    for i in range(NUM_RUNS):
        # Define all four agents for a single run
        agents = {
            "LinUCB": LinUCB(NUM_ARMS, CONTEXT_DIM, alpha=0.5, gamma=1.0),
            "LinTS": LinTS(NUM_ARMS, CONTEXT_DIM, gamma=1.0),
            "EWR-LinUCB": LinUCB(NUM_ARMS, CONTEXT_DIM, alpha=0.5, gamma=0.999),
            "EWR-LinTS": LinTS(NUM_ARMS, CONTEXT_DIM, gamma=0.999),
        }

        run_results = run_simulation(agents, TOTAL_STEPS)

        for key in all_run_data.keys():
            all_run_data[key].append(run_results[key])

        progress_bar.progress((i + 1) / NUM_RUNS)

    # Calculate the mean cumulative regret across all runs
    mean_regret_data = {key: np.mean(val, axis=0) for key, val in all_run_data.items()}

    # Store the final models (from the last run) for the explainability section
    final_models = agents

    return mean_regret_data, final_models


# --- Visualization Functions ---


def plot_regret(df_regret: pd.DataFrame):
    """Plots the Mean Cumulative Regret."""
    st.header("1. Competitive Benchmarking: Mean Cumulative Regret")
    st.markdown(
        f"Comparison of Frequentist (UCB) and Bayesian (TS) algorithms, with and without Exponentially Weighted Regression (EWR). **Drift point at t={CHANGEPOINT}**."
    )

    fig, ax = plt.subplots(figsize=(12, 6))
    df_regret.plot(ax=ax, linewidth=2)
    ax.axvline(CHANGEPOINT, color="red", linestyle="--", label="Drift Point")
    ax.set_title(f"Mean Cumulative Regret (n={NUM_RUNS})", fontsize=16)
    ax.set_xlabel("Time Step (t)")
    ax.set_ylabel("Cumulative Regret")
    ax.legend(loc="upper left")
    ax.grid(True, linestyle=":", alpha=0.6)
    st.pyplot(fig)
    #


def display_weights_and_uncertainty(model: LinUCB | LinTS, name: str):
    """Displays the final learned weight vector and uncertainty for one model."""
    st.subheader(f"Model Weights: {name}")

    # Use the first arm's parameters as a representative example
    A_a = model.A[0]
    b_a = model.b[0]

    try:
        A_inv_a = np.linalg.inv(A_a)
        theta_hat = np.dot(A_inv_a, b_a)
        # Uncertainty is the variance (diagonal elements of A_inv)
        uncertainty = np.diag(A_inv_a)

        # Feature names for explainability
        feature_names = [
            "Bias (Intercept)",
            "User: Feature 1",
            "User: Feature 2",
            "User: Feature 3",
            "Arm: Feature 1",
            "Arm: Feature 2",
            "Arm: Feature 3",
            "Arm: Feature 4",
        ]

        df_weights = pd.DataFrame(
            {
                "Feature": feature_names,
                "Index": list(range(CONTEXT_DIM)),
                "Learned Weight (θ̂)": theta_hat,
                "Uncertainty (Var)": uncertainty,
            }
        )

        # Style the dataframe for better visualization
        st.dataframe(
            df_weights.style.background_gradient(
                subset=["Learned Weight (θ̂)"], cmap="coolwarm"
            ).format({"Learned Weight (θ̂)": "{:.4f}", "Uncertainty (Var)": "{:.4f}"}),
            use_container_width=True,
            hide_index=True,
        )

    except np.linalg.LinAlgError:
        st.warning(
            "Could not calculate final weights (Singular Matrix Error). Run simulation again."
        )


# --- Streamlit App Initialization ---

st.set_page_config(layout="wide", page_title="Contextual Bandit MLOps Dashboard")


def main():
    st.title("Contextual Bandit Learning Dashboard")
    st.markdown(
        "Analyzing the performance and internal state of LinUCB and LinTS algorithms."
    )

    if "regret_data" not in st.session_state:
        st.session_state.regret_data = None
        st.session_state.final_models = None

    if st.button(f"Run {NUM_RUNS} Simulations (Total Steps: {TOTAL_STEPS})"):
        with st.spinner("Running complex simulations and averaging results..."):
            regret_data, final_models = run_multi_run_simulation()
            st.session_state.regret_data = regret_data
            st.session_state.final_models = final_models
        st.success(f"Simulation complete! Mean results from {NUM_RUNS} runs are ready.")

    if st.session_state.regret_data is not None:
        # --- Section 1: Regret Plot ---
        df_regret = pd.DataFrame(st.session_state.regret_data)
        plot_regret(df_regret)

        # --- Section 2: Final Regret Table ---
        st.header("2. Final Cumulative Regret Metrics")
        final_regrets = {
            key: val[-1] for key, val in st.session_state.regret_data.items()
        }
        data = {
            "Algorithm": list(final_regrets.keys()),
            "Final Regret": [f"{r:.2f}" for r in final_regrets.values()],
            "Approach": [
                "Frequentist",
                "Bayesian",
                "Frequentist (EWR)",
                "Bayesian (EWR)",
            ],
            "Forgetting Factor (γ)": [1.0, 1.0, 0.999, 0.999],
        }
        df_metrics = pd.DataFrame(data).sort_values(by="Final Regret")
        st.dataframe(df_metrics, hide_index=True, use_container_width=True)

        st.markdown("---")

        # --- Section 3: Weights and Explainability (The Hyperplane) ---
        st.header("3. Model Explainability: Final Learned Weights (θ̂)")
        st.markdown(
            "The weights (θ̂) represent the hyperplane. Positive weights increase the reward prediction; negative weights decrease it. Uncertainty (Variance) indicates how much data the model has collected for that feature."
        )

        # Display the best-performing and the EWR variant
        col1, col2 = st.columns(2)

        with col1:
            display_weights_and_uncertainty(
                st.session_state.final_models["EWR-LinUCB"], "EWR-LinUCB (Recommended)"
            )

        with col2:
            display_weights_and_uncertainty(
                st.session_state.final_models["LinTS"], "LinTS (Standard)"
            )


if __name__ == "__main__":
    main()
