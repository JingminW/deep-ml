import numpy as np

def cliff_walking_comparison(num_episodes=500, alpha=0.5, gamma=1.0, epsilon=0.1, seed=42):
    """
    Run SARSA and Q-Learning on the Cliff Walking gridworld.
    
    Args:
        num_episodes: int, number of training episodes per algorithm
        alpha: float, learning rate
        gamma: float, discount factor
        epsilon: float, exploration rate for epsilon-greedy
        seed: int, random seed for reproducibility
    
    Returns:
        tuple: (sarsa_avg_reward, qlearning_avg_reward) rounded to 1 decimal
    """
    directions = {
        0: (-1, 0),  # Up
        1: (1, 0),   # Down
        2: (0, -1),  # Left
        3: (0, 1)    # Right
    }

    start = (3, 0)
    goal = (3, 11)

    def step(state, action):
        row, col = state
        dr, dc = directions[action]

        new_row = row + dr
        new_col = col + dc

        # Boundary: stay in the same state
        if not (0 <= new_row < 4 and 0 <= new_col < 12):
            return state, -1, False

        # Cliff: return to start
        if new_row == 3 and 1 <= new_col <= 10:
            return start, -100, False

        # Normal transition or goal
        next_state = (new_row, new_col)
        done = next_state == goal

        return next_state, -1, done

    def epsilon_greedy(Q, state, rng):
        if rng.random() < epsilon:
            return rng.randint(4)
        return np.argmax(Q[state])

    def train(algorithm):
        Q = np.zeros((4, 12, 4))
        rng = np.random.RandomState(seed)

        episode_rewards = []

        for _ in range(num_episodes):
            state = start
            total_reward = 0

            # SARSA selects its first action before the loop
            if algorithm == "sarsa":
                action = epsilon_greedy(Q, state, rng)

            for _ in range(1000):

                # Q-learning selects its behavior action here
                if algorithm == "qlearning":
                    action = epsilon_greedy(Q, state, rng)

                next_state, reward, done = step(state, action)
                total_reward += reward

                if done:
                    target = reward

                elif algorithm == "sarsa":
                    next_action = epsilon_greedy(Q, next_state, rng)
                    target = reward + gamma * Q[next_state][next_action]

                else:
                    target = reward + gamma * np.max(Q[next_state])

                # TD update
                Q[state][action] += alpha * (
                    target - Q[state][action]
                )

                if done:
                    break

                state = next_state

                # SARSA carries forward the chosen action
                if algorithm == "sarsa":
                    action = next_action

            episode_rewards.append(total_reward)

        return np.mean(episode_rewards)

    sarsa_mean = train("sarsa")
    qlearning_mean = train("qlearning")

    return (
        round(float(sarsa_mean), 1),
        round(float(qlearning_mean), 1)
    )


                



