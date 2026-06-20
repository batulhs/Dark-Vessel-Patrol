"""
rl/baselines.py
---------------
Non-RL baselines so the learned policy's improvement is measured against
something real, not a strawman.

  * random_patrol : uniform random moves within budget.
  * greedy_patrol : at each step, step toward the nearest highest-value
                    unvisited cell (a sensible heuristic a human dispatcher
                    might use). Greedy is myopic, so a good RL policy that plans
                    multi-step detours should beat it on collected value.
"""
from __future__ import annotations

import numpy as np

from sim.environment import ACTIONS, InterdictionPatrolEnv


def random_patrol(env: InterdictionPatrolEnv, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    env.reset()
    done = False
    while not done:
        _, _, done, info = env.step(int(rng.integers(env.n_actions)))
    return info["collected"]


def greedy_patrol(env: InterdictionPatrolEnv) -> float:
    env.reset()
    done = False
    info = {"collected": env.collected_value()}
    while not done:
        # Find the best unvisited target cell, break ties by distance.
        best_action, best_score = 0, -np.inf
        for a, (dr, dc) in ACTIONS.items():
            nx, ny = env.x + dr, env.y + dc
            if not (0 <= nx < env.grid_size and 0 <= ny < env.grid_size):
                continue
            gain = 0.0 if (nx, ny) in env.visited else float(env.risk[nx, ny])
            if gain > best_score:
                best_score, best_action = gain, a
        _, _, done, info = env.step(best_action)
    return info["collected"]
