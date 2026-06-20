"""
sim/environment.py
------------------
Single-agent "interdiction patrol" environment (the de-risked v1).

A patrol vessel starts at port and has a fixed fuel/step budget to sweep the
marine protected area, trying to traverse the cells most likely to contain
illegal fishing (high interdiction value). This is an ORIENTEERING problem:
collect as much value as possible within a budget. Unlike plain shortest-path
routing, the optimal patrol detours through hotspots, so a learned policy can
beat naive baselines.

State  : (x, y, steps_left)         -- position + remaining budget
Action : 0=up, 1=down, 2=left, 3=right
Reward : + interdiction value of a newly-entered cell  (one-time pickup)
         - STEP_COST per move (time/fuel)
         - BOUNDARY_PENALTY for moving into a wall (agent stays put)

Modelling note
--------------
Interdiction value is a ONE-TIME pickup per episode (you don't re-catch the same
vessel by sailing over the same water twice). We track visited cells in the
environment. The Q-table is indexed by (x, y, steps_left); the visited set is an
episode-local part of the true state that we approximate out of the table, a
standard and well-behaved simplification for small grids.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from data.risk_map import build_risk_map

State = Tuple[int, int, int]

# Reward shaping constants.
INTERDICTION_SCALE = 10.0   # weight on collected risk value
STEP_COST = 1.0             # per-move time/fuel cost
BOUNDARY_PENALTY = 2.0      # discourage bumping the MPA boundary

ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}  # (drow, dcol)
ACTION_NAMES = {0: "up", 1: "down", 2: "left", 3: "right"}


class InterdictionPatrolEnv:
    def __init__(
        self,
        grid_size: int = 8,
        max_steps: int = 20,
        start: Tuple[int, int] = (0, 0),
        risk_map: np.ndarray | None = None,
        mode: str = "hotspots",
        seed: int | None = 42,
    ):
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.start = start
        self.risk = (
            build_risk_map(grid_size=grid_size, seed=seed, mode=mode)
            if risk_map is None
            else risk_map
        )
        assert self.risk.shape == (grid_size, grid_size), "risk map shape mismatch"
        self.reset()

    # ------------------------------------------------------------------ #
    def reset(self) -> State:
        self.x, self.y = self.start
        self.steps_left = self.max_steps
        self.visited = {self.start}
        self.route = [self.start]
        return self._state()

    def _state(self) -> State:
        return (self.x, self.y, self.steps_left)

    @property
    def n_actions(self) -> int:
        return len(ACTIONS)

    def states(self):
        """Enumerate all reachable states (for Q-table sizing / coverage stats)."""
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                for s in range(self.max_steps + 1):
                    yield (x, y, s)

    # ------------------------------------------------------------------ #
    def step(self, action: int):
        """Apply an action. Returns (next_state, reward, done, info)."""
        dr, dc = ACTIONS[action]
        nx, ny = self.x + dr, self.y + dc

        reward = -STEP_COST
        if not (0 <= nx < self.grid_size and 0 <= ny < self.grid_size):
            # Invalid move: stay put, pay a boundary penalty.
            reward -= BOUNDARY_PENALTY
            nx, ny = self.x, self.y
        else:
            self.x, self.y = nx, ny
            if (nx, ny) not in self.visited:
                reward += INTERDICTION_SCALE * float(self.risk[nx, ny])
                self.visited.add((nx, ny))

        self.steps_left -= 1
        self.route.append((self.x, self.y))
        done = self.steps_left <= 0
        info = {"collected": self.collected_value(), "coverage": len(self.visited)}
        return self._state(), reward, done, info

    # ------------------------------------------------------------------ #
    def collected_value(self) -> float:
        """Total raw interdiction value collected so far this episode."""
        return float(sum(self.risk[x, y] for (x, y) in self.visited))

    def total_available(self) -> float:
        return float(self.risk.sum())
