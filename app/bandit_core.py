import numpy as np
from typing import List, Tuple

# --- Global Simulation Parameters ---
NUM_ARMS = 5
CONTEXT_DIM = 8
CHANGEPOINT = 5000
LAMBDA_REG = 5.0  # Increased lambda for EWR stability

# --- Environment Functions ---


def initialize_true_theta() -> np.ndarray:
    """Initializes the true weight vector (theta_star)."""
    return np.random.uniform(-0.5, 0.5, size=CONTEXT_DIM)


def get_current_theta_star(
    t: int, initial_theta: np.ndarray, drifted_theta: np.ndarray
) -> np.ndarray:
    """Handles the non-stationary drift."""
    return drifted_theta if t >= CHANGEPOINT else initial_theta


def generate_context_and_reward(
    t: int, true_theta: np.ndarray
) -> Tuple[List[np.ndarray], List[float]]:
    """Generates context vectors and optimal probabilities."""
    # Context vector structure: [1 (bias), 3 (user features), 4 (arm-specific features)]
    user_features = np.random.rand(3)

    all_arm_contexts = []
    expected_probabilities = []

    for _ in range(NUM_ARMS):
        # Example: Arm features could represent topic categories
        arm_features = np.random.rand(4)
        x_t_a = np.concatenate([[1], user_features, arm_features])
        all_arm_contexts.append(x_t_a)

        # Calculate expected reward (using logistic function for probability)
        linear_predictor = np.dot(true_theta, x_t_a)
        probability = 1 / (1 + np.exp(-linear_predictor))
        expected_probabilities.append(probability)

    return all_arm_contexts, expected_probabilities


def get_reward(probability: float) -> int:
    """Generates a binary reward (1 or 0) based on the probability."""
    return np.random.binomial(1, probability)


# --- Base Contextual Bandit Class (Handles EWR and State) ---


class BaseContextualBandit:
    def __init__(self, num_arms, context_dim, lambda_reg=LAMBDA_REG, gamma=1.0):
        self.num_arms = num_arms
        self.context_dim = context_dim
        self.lambda_reg = lambda_reg
        self.gamma = gamma
        self.I = np.eye(context_dim)

        # A_a is initialized with regularization
        self.A = [self.lambda_reg * self.I.copy() for _ in range(num_arms)]
        self.b = [np.zeros(context_dim) for _ in range(num_arms)]

        # State tracking (optional, but useful for debugging)
        self.t = 0
        self.total_reward = 0

    def select_arm(self, all_arm_contexts: List[np.ndarray]) -> int:
        """Abstract method for arm selection."""
        raise NotImplementedError

    def update(self, chosen_arm: int, x_t_chosen: np.ndarray, reward: int):
        """Updates the model state (A and b) using EWR logic."""

        # 1. Apply Forgetting (Discounting)
        self.A[chosen_arm] *= self.gamma
        self.b[chosen_arm] *= self.gamma

        # 2. Add new data
        self.A[chosen_arm] += np.outer(x_t_chosen, x_t_chosen)
        self.b[chosen_arm] += np.multiply(x_t_chosen, reward)

        # 3. Re-add the discounted regularization (Fix for singular matrix)
        # This ensures the lambda*I term remains constant and stable.
        if self.gamma < 1.0:
            self.A[chosen_arm] += (1 - self.gamma) * self.lambda_reg * self.I

        self.t += 1
        self.total_reward += reward


# --- LinUCB Implementation ---


class LinUCB(BaseContextualBandit):
    def __init__(self, num_arms, context_dim, alpha=0.5, **kwargs):
        super().__init__(num_arms, context_dim, **kwargs)
        self.alpha = alpha

    def select_arm(self, all_arm_contexts: List[np.ndarray]) -> int:
        ucb_scores = np.zeros(self.num_arms)

        for a in range(self.num_arms):
            x_t_a = all_arm_contexts[a]
            A_a = self.A[a]
            b_a = self.b[a]

            try:
                # 1. Calculate the MLE (Mean Estimate)
                A_inv_a = np.linalg.inv(A_a)
                theta_hat_a = np.dot(A_inv_a, b_a)

                # 2. Calculate Mean Reward
                mean_reward = np.dot(theta_hat_a, x_t_a)

                # 3. Calculate Uncertainty Bonus (UCB)
                variance = np.dot(x_t_a, np.dot(A_inv_a, x_t_a))
                uncertainty_bonus = self.alpha * np.sqrt(variance)

                ucb_scores[a] = mean_reward + uncertainty_bonus

            except np.linalg.LinAlgError:
                # Fallback: Treat as high uncertainty and choose randomly
                ucb_scores[a] = 1e5

        return int(np.argmax(ucb_scores))


# --- LinTS Implementation ---


class LinTS(BaseContextualBandit):
    def __init__(self, num_arms, context_dim, **kwargs):
        super().__init__(num_arms, context_dim, **kwargs)

    def select_arm(self, all_arm_contexts: List[np.ndarray]) -> int:
        predicted_scores = np.zeros(self.num_arms)

        for a in range(self.num_arms):
            x_t_a = all_arm_contexts[a]
            A_a = self.A[a]
            b_a = self.b[a]

            try:
                # Calculate Posterior Parameters
                A_inv_a = np.linalg.inv(A_a)
                theta_hat_a = np.dot(A_inv_a, b_a)

                # --- Numerical Stability Fix for LinTS ---
                # 1. Ensure Symmetry (V must be symmetric)
                V_a = (A_inv_a + A_inv_a.T) * 0.5
                # 2. Add Jitter to the diagonal to ensure Positive Definiteness
                V_a_jittered = V_a + 1e-6 * self.I

                # Sample theta_tilde from the stabilized Multivariate Gaussian
                theta_tilde_a = np.random.multivariate_normal(theta_hat_a, V_a_jittered)

            except (np.linalg.LinAlgError, ValueError):
                # Fallback: if V_a is unstable, use the mean (MLE)
                theta_tilde_a = theta_hat_a = (
                    np.dot(np.linalg.inv(A_a), b_a)
                    if np.linalg.det(A_a) != 0
                    else np.zeros(self.context_dim)
                )

            # Predict Reward using the Sampled theta_tilde
            predicted_scores[a] = np.dot(theta_tilde_a, x_t_a)

        return int(np.argmax(predicted_scores))
