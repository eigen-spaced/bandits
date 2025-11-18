import numpy as np

class LinUCB:
    def __init__(self, num_arms, context_dim, alpha=0.5, lambda_reg=1.0, gamma=1.0):
        self.num_arms = num_arms
        self.context_dim = context_dim
        self.alpha = alpha
        self.gamma = gamma
        self.lambda_reg = lambda_reg
        
        # Initialize A and b to ZEROS, not lambda*I
        self.A = [np.zeros((context_dim, context_dim)) for _ in range(num_arms)]
        self.b = [np.zeros(context_dim) for _ in range(num_arms)]
        
        # Store theta_hats for convenience
        self.theta_hats = [np.zeros(context_dim) for _ in range(num_arms)]

    def select_arm(self, all_arm_contexts):
        ucb_scores = np.zeros(self.num_arms)
        
        # Create the constant identity matrix ONCE
        I = np.eye(self.context_dim)

        for a in range(self.num_arms):
            x_t_a = all_arm_contexts[a]
            
            # Re-create the *full* regularized matrix A
            # A_total = (Decaying Data) + (Constant Regularization)
            A_regularized = self.A[a] + self.lambda_reg * I
            
            # Use A_regularized for all calculations
            try:
                # Solve (A_data + lambda*I) * theta = b_data
                self.theta_hats[a] = np.linalg.solve(A_regularized, self.b[a])
                A_inv_a = np.linalg.inv(A_regularized)
            except np.linalg.LinAlgError:
                # Fallback if still singular (e.g., lambda is 0)
                self.theta_hats[a] = np.zeros(self.context_dim)
                A_inv_a = np.eye(self.context_dim) / self.lambda_reg

            # LinUCB Score Calculation
            mean_reward = np.dot(self.theta_hats[a], x_t_a)
            variance = np.dot(x_t_a, np.dot(A_inv_a, x_t_a))
            uncertainty_bonus = self.alpha * np.sqrt(variance)
            ucb_scores[a] = mean_reward + uncertainty_bonus
            
            # LinTS Score Calculation (if you adapt this class)
            # mean_vec = self.theta_hats[a]
            # cov_matrix = A_inv_a
            # theta_tilde = np.random.multivariate_normal(mean_vec, cov_matrix)
            # scores[a] = np.dot(theta_tilde, x_t_a)

        return np.argmax(ucb_scores) 

    def update(self, chosen_arm, x_t_chosen, reward):
        # 2. Apply discount ONLY to the data matrices
        self.A[chosen_arm] *= self.gamma
        self.b[chosen_arm] *= self.gamma

        # Add new data
        self.A[chosen_arm] += np.outer(x_t_chosen, x_t_chosen)
        self.b[chosen_arm] += reward * x_t_chosen
