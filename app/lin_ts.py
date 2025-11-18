import numpy as np


class LinTS:
    def __init__(self, num_arms, context_dim, lambda_reg=1.0, gamma=1.0):
        self.num_arms = num_arms
        self.context_dim = context_dim
        self.lambda_reg = lambda_reg
        self.gamma = gamma

        # A_a: d x d matrix, initialized with regularization
        self.A = [self.lambda_reg * np.eye(context_dim) for _ in range(num_arms)]

        # b_a: d vector, sum of r_t * x_t
        self.b = [np.zeros(context_dim) for _ in range(num_arms)]

        # Store the identity matrix for efficiency
        self.I = np.eye(context_dim)

    def select_arm(self, all_arm_contexts):
        predicted_scores = np.zeros(self.num_arms)

        for a in range(self.num_arms):
            x_t_a = all_arm_contexts[a]

            A_a = self.A[a]
            b_a = self.b[a]

            try:
                # Calculate A_inv (the covariance matrix V_a)
                A_inv_a = np.linalg.inv(A_a)
                # Mean vector (mu) of the posterior: theta_hat
                theta_hat_a = np.dot(A_inv_a, b_a)
            except np.linalg.LinAlgError:
                # Fallback if A_a is singular (should be rare with our fix)
                A_inv_a = np.eye(self.context_dim) / self.lambda_reg
                theta_hat_a = np.zeros(self.context_dim)

            # To prevent 'covariance is not symmetric positive-semidefinite' warning,
            # we must stabilize the covariance matrix (V_a) before sampling.

            try:
                # Ensure Symmetry (due to floating point errors)
                V_a = (A_inv_a + A_inv_a.T) * 0.5

                # Add Jitter (a tiny positive value) to the diagonal
                # This ensures the matrix is Positive Definite.
                V_a_jittered = V_a + 1e-6 * self.I

                # Sample theta_tilde from the *stabilized* Multivariate Gaussian
                theta_tilde_a = np.random.multivariate_normal(theta_hat_a, V_a_jittered)

            except np.linalg.LinAlgError:
                # Final fallback: if V_a is *still* numerically unstable, just use the mean
                theta_tilde_a = theta_hat_a

            # Predict Reward using the Sampled theta_tilde
            predicted_scores[a] = np.dot(theta_tilde_a, x_t_a)

        # Select the arm with the highest predicted score
        return np.argmax(predicted_scores)

    def update(self, chosen_arm, x_t_chosen, reward):
        # Apply Forgetting (Discounting) to data matrices
        self.A[chosen_arm] *= self.gamma
        self.b[chosen_arm] *= self.gamma

        # Add new data
        self.A[chosen_arm] += np.outer(x_t_chosen, x_t_chosen)
        self.b[chosen_arm] += reward * x_t_chosen

        # Re-add the discounted regularization
        # This ensures the lambda*I term remains constant and never decays to zero.
        self.A[chosen_arm] += (1 - self.gamma) * self.lambda_reg * self.I
