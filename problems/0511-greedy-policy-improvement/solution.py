from collections import defaultdict

def greedy_policy_improvement(V: dict, transitions: dict, gamma: float) -> tuple:
    """
    Perform greedy policy improvement given a value function and MDP model.
    
    Args:
        V: dict mapping state -> float (state-value function)
        transitions: dict mapping (state, action) -> list of (probability, next_state, reward)
        gamma: float, discount factor
    
    Returns:
        tuple: (policy, Q)
            policy: dict mapping state -> best action
            Q: dict mapping (state, action) -> float
    """
    Q_values = defaultdict(float)
    for state_action, next_info in transitions.items():
        state, action = state_action
        for prob, next_state, reward in next_info:
            Q_values[(state, action)] += prob * (reward + gamma * V[next_state])

    policy = {}
    max_value = {}
    for state_action, value in Q_values.items():
        state, action = state_action

        if state not in policy.keys():
            policy[state] = action
            max_value[state] = value
            continue
        
        if value > max_value[state]:
            policy[state] = action
            max_value[state] = value

    return (policy, Q_values)
        