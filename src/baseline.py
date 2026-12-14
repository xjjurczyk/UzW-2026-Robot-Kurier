import json
import os
import random
import numpy as np
from src.env import CourierEnv


class RandomAgent:
    def __init__(self, action_space_size, seed=None):
        self.action_space_size = action_space_size
        self.rng = random.Random(seed)

    def select_action(self, state):
        return self.rng.randrange(self.action_space_size)


def evaluate_baseline(episodes=100, seed=42):
    env = CourierEnv(seed=seed)
    agent = RandomAgent(env.action_space_size, seed=seed)

    returns = []
    steps_list = []
    outcomes = {
        "success": 0,
        "out_of_energy": 0,
        "trap": 0,
    }

    for _ in range(episodes):
        state = env.reset()
        done = False
        total_reward = 0
        steps = 0

        while not done:
            action = agent.select_action(state)
            state, reward, done, info = env.step(action)
            total_reward += reward
            steps += 1

        returns.append(total_reward)
        steps_list.append(steps)
        result = info["result"]
        if result in outcomes:
            outcomes[result] += 1

    summary = {
        "agent": "RandomAgent",
        "episodes": episodes,
        "seed": seed,
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_steps": float(np.mean(steps_list)),
        "success_rate": outcomes["success"] / episodes,
        "outcomes": outcomes,
    }

    os.makedirs("results", exist_ok=True)
    with open("results/baseline_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    results = evaluate_baseline(episodes=100, seed=42)
    print(json.dumps(results, indent=2))