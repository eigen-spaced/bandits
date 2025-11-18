import numpy as np

from lin_ts import LinTS
from lin_ucb import LinUCB
# The BanditModel now serves as a factory and container for the specific algorithm.

class BanditModel:
    def __init__(self, num_arms, context_dim, is_ts=False, alpha=0.5, lambda_reg=1.0, gamma=1.0):
        self.num_arms = num_arms
        self.context_dim = context_dim
        self.is_ts = is_ts
        self.gamma = gamma

        # Instantiate the correct specialized algorithm class
        if is_ts:
            # Note: LinTS needs lambda_reg and gamma for its fixes
            self.algorithm = LinTS(num_arms, context_dim, lambda_reg=lambda_reg, gamma=gamma)
            self.name = "LinTS"
        else:
            # Note: LinUCB needs all parameters
            self.algorithm = LinUCB(num_arms, context_dim, alpha=alpha, lambda_reg=lambda_reg, gamma=gamma)
            self.name = "LinUCB"

    # 3.1 /get_action equivalent: Delegates call to the specialized class
    def get_action(self, all_arm_contexts):
        return self.algorithm.select_arm(all_arm_contexts)

    # 3.1 /send_reward equivalent: Delegates call to the specialized class
    def update(self, chosen_arm, x_t_chosen, reward):
        # The update function is complex, but we call the simplified version
        # of the specialized class here.
        self.algorithm.update(chosen_arm, x_t_chosen, reward)

    # Helper function to get the true reward probability (for simulation only)
    def get_reward_prob(self, x_t_chosen, true_theta):
        linear_predictor = np.dot(true_theta, x_t_chosen)
        return 1 / (1 + np.exp(-linear_predictor))
