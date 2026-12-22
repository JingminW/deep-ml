import numpy as np

def compute_group_relative_advantage(rewards: list[float]) -> list[float]:
    """
    Compute the Group Relative Advantage for GRPO.
    
    For each reward r_i in a group, compute:
    A_i = (r_i - mean(rewards)) / std(rewards)
    
    If all rewards are identical (std=0), return zeros.
    
    Args:
        rewards: List of rewards for a group of outputs from the same prompt
        
    Returns:
        List of normalized advantages
    """
    rewards = np.array(rewards)
    mean, std = np.mean(rewards), np.std(rewards)
    if np.isclose(std, 0.0):
        return np.zeros_like(rewards).tolist()
    advantages = (rewards - mean) / std

    return advantages.tolist()