import numpy as np
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal

# app.py (Part 1 - Initialization and Environment Setup)

# Global simulation parameters (same as before)
NUM_ARMS = 5
CONTEXT_DIM = 8
CHANGEPOINT = 5000
TOTAL_STEPS = 10000
NUM_RUNS = 10

# Environment simulation functions (generate_context_and_reward, get_current_theta_star, etc.
# from your previous steps should be included here)

# --- Environment functions (simplified for brevity, assume they are included) ---


def initialize_true_theta():
    return np.random.uniform(-0.5, 0.5, size=CONTEXT_DIM)


def generate_context_and_reward(t, true_theta):
    # This is a placeholder; use your full context generation logic here
    user_features = np.random.rand(3)
    arm_features = np.random.rand(4)
    all_arm_contexts = []
    expected_probabilities = []

    for a in range(NUM_ARMS):
        x_t_a = np.concatenate([[1], user_features, arm_features])
        all_arm_contexts.append(x_t_a)
        linear_predictor = np.dot(true_theta, x_t_a)
        probability = 1 / (1 + np.exp(-linear_predictor))
        expected_probabilities.append(probability)

    return all_arm_contexts, expected_probabilities


def get_reward(probability):
    return np.random.binomial(1, probability)


# --- Single Simulation Run (Modified to use the BanditModel class) ---


def run_simulation(agents, total_steps):
    # Store results for all four models
    results = {name: np.zeros(total_steps) for name in agents.keys()}
    total_regret = {name: 0 for name in agents.keys()}

    # Initialize Environment Theta* (with the drift event pre-calculated)
    theta_star_initial = initialize_true_theta()
    theta_star_drifted = (
        initialize_true_theta()
    )  # Re-initialize the drift for a clean simulation
    theta_star_drifted[2] += 0.8  # Example drift

    def get_current_theta_star(t):
        return theta_star_drifted if t >= CHANGEPOINT else theta_star_initial

    for t in range(1, total_steps + 1):
        current_theta_star = get_current_theta_star(t)
        all_arm_contexts, expected_probabilities = generate_context_and_reward(
            t, current_theta_star
        )

        optimal_reward_prob = np.max(expected_probabilities)

        for name, agent in agents.items():
            # 3.1 /get_action: Get the arm recommendation
            chosen_arm = agent.get_action(all_arm_contexts)

            x_t_chosen = all_arm_contexts[chosen_arm]
            chosen_reward_prob = expected_probabilities[chosen_arm]

            # 3.1 /send_reward: Get and update with the reward
            reward = get_reward(chosen_reward_prob)
            agent.update(
                chosen_arm, x_t_chosen, reward
            )  # This implements the Continuous Learning Loop

            # Track Regret
            regret_t = optimal_reward_prob - chosen_reward_prob
            total_regret[name] += regret_t
            results[name][t - 1] = total_regret[name]

    return results


# --- Streamlit Frontend ---

st.set_page_config(layout="wide", page_title="Contextual Bandit MLOps Simulator")


def run_mlops_simulator():
    st.title("🚀 Phase 3: Contextual Bandit MLOps Deployment")
    st.markdown("""
    This dashboard simulates the **Continuous Learning Loop** of a Contextual Bandit Microservice, comparing two core algorithms (LinTS, LinUCB) and a non-stationary mitigation strategy (EWR).
    ---
    """)

    # Initialize agents only once, using Streamlit's session state
    if "regret_data" not in st.session_state:
        st.session_state.regret_data = None
    if "runs_complete" not in st.session_state:
        st.session_state.runs_complete = 0

    if st.button(f"Run {NUM_RUNS} Simulations (Total Steps: {TOTAL_STEPS})"):
        st.session_state.runs_complete = 0

        # Initialize lists to store results from all runs
        all_run_data = {"LinTS": [], "LinUCB": [], "EWR-LinTS": [], "EWR-LinUCB": []}

        progress_bar = st.progress(0)

        # Run multiple simulations
        for i in range(NUM_RUNS):
            # Define all four agents for a single run
            agents = {
                "LinTS": BanditModel(NUM_ARMS, CONTEXT_DIM, is_ts=True, gamma=1.0),
                "LinUCB": BanditModel(NUM_ARMS, CONTEXT_DIM, is_ts=False, gamma=1.0),
                "EWR-LinTS": BanditModel(
                    NUM_ARMS, CONTEXT_DIM, is_ts=True, gamma=0.999
                ),  # EWR with a small discount
                "EWR-LinUCB": BanditModel(
                    NUM_ARMS, CONTEXT_DIM, is_ts=False, gamma=0.999
                ),
            }

            # Execute the simulation
            run_results = run_simulation(agents, TOTAL_STEPS)

            for key in all_run_data.keys():
                all_run_data[key].append(run_results[key])

            progress_bar.progress((i + 1) / NUM_RUNS)
            st.session_state.runs_complete = i + 1

        # Calculate the mean cumulative regret across all runs
        st.session_state.regret_data = {
            key: np.mean(val, axis=0) for key, val in all_run_data.items()
        }

        st.success(f"Simulation complete! Mean results from {NUM_RUNS} runs are ready.")

    if st.session_state.regret_data is not None:
        # --- Section A: Competitive Benchmarking (Regret Plot) ---

        st.header("1. Mean Cumulative Regret Comparison")
        st.markdown(
            f"**Non-Stationarity Drift** occurred at **t={CHANGEPOINT}** (visible as the dashed red line)."
        )

        df_regret = pd.DataFrame(st.session_state.regret_data)

        fig, ax = plt.subplots(figsize=(10, 5))
        df_regret.plot(ax=ax, linewidth=2)
        ax.axvline(CHANGEPOINT, color="red", linestyle="--", label="Drift Point")
        ax.set_title(f"Mean Cumulative Regret (n={NUM_RUNS})", fontsize=16)
        ax.set_xlabel("Time Step (t)")
        ax.set_ylabel("Cumulative Regret")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper left")
        st.pyplot(fig)

        # --- Section B: Key Comparison Table ---

        st.header("2. Final Performance Metrics")

        final_regrets = {
            key: val[-1] for key, val in st.session_state.regret_data.items()
        }

        data = {
            "Algorithm": list(final_regrets.keys()),
            "Final Cumulative Regret": [f"{r:.2f}" for r in final_regrets.values()],
            "Approach": [
                "Bayesian",
                "Frequentist",
                "Bayesian (EWR)",
                "Frequentist (EWR)",
            ],
            "Non-Stationarity Mitigation": ["No", "No", "Yes", "Yes"],
        }
        df_metrics = pd.DataFrame(data)
        st.dataframe(
            df_metrics.sort_values(by="Final Cumulative Regret"),
            hide_index=True,
            use_container_width=True,
        )

        st.markdown("---")

        # --- Section C: MLOps Architecture Description ---

        st.header("3. MLOps System Architecture")
        st.markdown("""
        The `BanditModel` class in this application acts as the persistent, online-learning microservice.
        
        * **`/get_action`:** This is implemented by the `agent.get_action(context)` call, which queries the latest $\hat{\theta}$ and $A$ matrices to return a recommended arm.
        * **`/send_reward`:** This is implemented by the `agent.update(arm, context, reward)` call, which **modifies the state of the model ($\mathbf{A}$ and $\mathbf{b}$ matrices) in memory**, simulating the **continuous online learning loop** (3.3).
        * **Containerization (3.2):** The entire application (Python dependencies + `app.py`) is designed to be packaged via a simple **Dockerfile** (e.g., `FROM python:3.11-slim` and `CMD streamlit run app.py`), making it ready for deployment to Kubernetes or AWS.
        """)


if __name__ == "__main__":
    run_mlops_simulator()
