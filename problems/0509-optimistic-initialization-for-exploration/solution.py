import numpy as np

def optimistic_greedy_bandit(
    true_rewards: list,
    initial_q: float,
    n_steps: int,
    step_size: float
) -> tuple:
    """
    Simulate a greedy bandit agent with optimistic initialization.
    
    Args:
        true_rewards: List of true deterministic rewards for each arm
        initial_q: Optimistic initial Q-value for all arms
        n_steps: Number of steps to simulate
        step_size: Constant step-size (alpha) for Q-value updates
    
    Returns:
        Tuple of (Q_values, action_counts) where Q_values is a list of
        floats rounded to 4 decimal places, and action_counts is a list of ints.
    """
    true_rewards = np.array(true_rewards)
    initial_q = np.ones_like(true_rewards) * initial_q
    actions = np.zeros_like(true_rewards)

    q_estimates = initial_q

    for _ in range(n_steps):
        selected_action = np.argmax(q_estimates)
        actions[selected_action] += 1

        reward = true_rewards[selected_action]
        q_estimates[selected_action] += step_size * (reward - q_estimates[selected_action])

    return (q_estimates.tolist(), actions.tolist())
