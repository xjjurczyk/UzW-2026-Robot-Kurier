import json
import os
import random
import numpy as np
from src.env import CourierEnv


class QLearningAgent:
    def __init__(
        self,
        width,
        height,
        max_energy,
        action_space_size,
        alpha=0.1,
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        seed=None,
    ):
        self.action_space_size = action_space_size
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = random.Random(seed)
        self.q_table = np.zeros(
            (width, height, max_energy + 1, 2, action_space_size),
            dtype=float,
        )

    def select_action(self, state, training=True):
        if training and self.rng.random() < self.epsilon:
            return self.rng.randrange(self.action_space_size)
        x, y, energy, has_package = state
        q_values = self.q_table[x, y, energy, has_package]
        max_q = np.max(q_values)
        best_actions = np.flatnonzero(q_values == max_q)
        return int(self.rng.choice(best_actions.tolist()))

    def update(self, state, action, reward, next_state, done):
        x, y, energy, has_package = state
        nx, ny, next_energy, next_has_package = next_state
        best_next = 0.0 if done else float(np.max(self.q_table[nx, ny, next_energy, next_has_package]))
        current_q = self.q_table[x, y, energy, has_package, action]
        self.q_table[x, y, energy, has_package, action] = current_q + self.alpha * (
            reward + self.gamma * best_next - current_q
        )

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train_and_evaluate(episodes=3000, eval_episodes=100, max_steps=200, seed=42):
    env = CourierEnv(seed=seed)
    agent = QLearningAgent(
        width=env.width,
        height=env.height,
        max_energy=env.max_energy,
        action_space_size=env.action_space_size,
        seed=seed,
    )

    train_returns = []

    for _ in range(episodes):
        state = env.reset()
        done = False
        total_reward = 0
        steps = 0

        while not done and steps < max_steps:
            action = agent.select_action(state, training=True)
            next_state, reward, done, _ = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            steps += 1

        agent.decay_epsilon()
        train_returns.append(total_reward)

    eval_returns = []
    eval_steps = []
    outcomes = {
        "success": 0,
        "out_of_energy": 0,
        "trap": 0,
        "timeout": 0,
    }

    for _ in range(eval_episodes):
        state = env.reset()
        done = False
        total_reward = 0
        steps = 0
        info = {"result": "timeout"}

        while not done and steps < max_steps:
            action = agent.select_action(state, training=False)
            state, reward, done, info = env.step(action)
            total_reward += reward
            steps += 1

        eval_returns.append(total_reward)
        eval_steps.append(steps)
        result = info["result"] if done else "timeout"
        if result in outcomes:
            outcomes[result] += 1

    summary = {
        "agent": "QLearningAgent",
        "train_episodes": episodes,
        "eval_episodes": eval_episodes,
        "seed": seed,
        "alpha": agent.alpha,
        "gamma": agent.gamma,
        "epsilon_min": agent.epsilon_min,
        "epsilon_decay": agent.epsilon_decay,
        "mean_return": float(np.mean(eval_returns)),
        "std_return": float(np.std(eval_returns)),
        "mean_steps": float(np.mean(eval_steps)),
        "success_rate": outcomes["success"] / eval_episodes,
        "outcomes": outcomes,
    }

    os.makedirs("results", exist_ok=True)
    with open("results/q_learning_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    results = train_and_evaluate()
    print(json.dumps(results, indent=2))
