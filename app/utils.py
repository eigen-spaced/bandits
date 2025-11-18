import numpy as np

def initialise_true_theta(context_dim):
    # True weights are unknown to the agent. They define the env
    return np.random.uniform(-0.5, 0.5, size=context_dim)

def introduce_drift(theta, changepoint):
    """ Simulate Non-Stationarity
        Abruptly change the weight of one feature
    """
    new_theta = theta.copy()
    new_theta[2] += 0.8
    print(f"Changed event at t={changepoint}: theta* has drifted")

    return new_theta

def generate_context_and_reward(true_theta, num_arms):
    """ Generate User Features (Fixed per step, regardless of arm) """
    user_features = np.array([
        np.random.randint(0, 2),    # User_Type: New (0) or Returning (1)
        np.random.uniform(1, 24),   # Time_of_Day: 1.0 to 24.0
        np.random.randint(0, 2)     # Device: Mobile (0) or Desktop (1)
    ])

    all_arm_contexts = []

    for a in range(num_arms):
        # Arm features: [Topic_P, Topic_T, Topic_S, Recency (1-7)]
        arm_features = np.zeros(4)

        # One-Hot Encoding for Topic (assign one topic per arm)
        # For a simple simulation, we'll just cycle the topics
        topic_idx = a % 3
        arm_features[topic_idx] = 1

        # Recency (simulated e.g., low for recent, high for old)
        arm_features[3] = np.random.uniform(1, 7)

        # Combining our arm and feature vectors into a full Context
        # Vector x_t for arm 'a'
        # x_t = [Bias (1), User_Featuers, Arm_Features]
        x_t_a = np.concatenate([[1], user_features, arm_features])
        all_arm_contexts.append(x_t_a)

    # Calculate expected probability (P(r=1)) for each arm
    # True reward is based on the inner product: theta*^T * x_t_a
    expected_probabilities = []
    for x_t_a in all_arm_contexts:
        # P = Sigmoid(theta*^T * x_t)
        linear_predictor = np.dot(true_theta, x_t_a)
        probability = 1 / (1 + np.exp(-linear_predictor))
        expected_probabilities.append(probability)

    return all_arm_contexts, expected_probabilities
