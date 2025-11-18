import numpy as np

true_rates = [0.15, 0.32, 0.54, 0.25, 0,10]
n_arms = len(true_rates)

n_round = 1000

alpha = np.ones(n_arms)  # successes + 1
beta = np.ones(n_arms)   # failures + 1

def pull_arm(arm):
    return np.random.rand() < true_rates[arm]

def main():
    print("Hello from content-rec-bandits!")
    print(np.random.beta(1, 1))


if __name__ == "__main__":
    main()
