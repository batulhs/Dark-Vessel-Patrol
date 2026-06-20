"""
rl/qlearning.py
---------------
Tabular Q-learning agent (epsilon-greedy, off-policy) for the single-agent
interdiction patrol. Mirrors the structure of a standard grid-world Q-learner
but with save/load so policies are versionable MLOps artifacts.
"""
from __future__ import annotations

import pickle
from collections import defaultdict

import numpy as np


class QLearningAgent:
    def __init__(
        self,
        n_actions: int,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.999,
        seed: int | None = 0,
    ):
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)
        # Q[state] -> np.array of length n_actions
        self.Q: dict = defaultdict(lambda: np.zeros(self.n_actions))

    def act(self, state, greedy: bool = False) -> int:
        if (not greedy) and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        q = self.Q[state]
        # Random tie-break among maximal actions to avoid directional bias.
        best = np.flatnonzero(q == q.max())
        return int(self.rng.choice(best))

    def update(self, s, a, r, s_next, done: bool):
        target = r if done else r + self.gamma * self.Q[s_next].max()
        self.Q[s][a] += self.alpha * (target - self.Q[s][a])

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # --- MLOps artifact I/O ------------------------------------------- #
    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(
                {"Q": {k: v for k, v in self.Q.items()},
                 "n_actions": self.n_actions,
                 "gamma": self.gamma},
                f,
            )

    @classmethod
    def load(cls, path: str) -> "QLearningAgent":
        with open(path, "rb") as f:
            blob = pickle.load(f)
        agent = cls(n_actions=blob["n_actions"], gamma=blob.get("gamma", 0.95))
        agent.Q = defaultdict(lambda: np.zeros(agent.n_actions))
        agent.Q.update(blob["Q"])
        agent.epsilon = 0.0
        return agent

    def coverage(self, total_states: int) -> float:
        """Fraction of visited (non-zero) states -- a convergence proxy."""
        nonzero = sum(1 for v in self.Q.values() if np.any(v != 0))
        return nonzero / max(total_states, 1)
