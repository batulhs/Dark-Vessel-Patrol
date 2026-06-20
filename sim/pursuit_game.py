"""
sim/pursuit_game.py
-------------------
Two-agent, zero-sum Markov game: PATROL vs. EVADER (illegal fisher).

This is the "creative core" of the project and the part that is theoretically
clean. Rather than patrolling a *static* hand-drawn risk map, the patrol learns
against an EVADER that itself learns where to fish -- it wants cells the patrol
rarely covers. The stable patrol strategy that emerges is an approximation of
the game's equilibrium (the same object Green Security Games solve with a linear
program), but obtained through self-play.

Markov game definition
-----------------------
State   : (px, py, ex, ey)  -- joint positions of patrol and evader
Actions : 5 each -- 0=up 1=down 2=left 3=right 4=stay (simultaneous move)
Reward  : zero-sum, from the PATROL's perspective:
            +CAPTURE_BONUS and episode ends if both occupy the same cell
            -fishing_value[evader_cell]  otherwise (the evader extracted catch)
          The evader receives the negation.
Horizon : capture, or max_steps.

Because the game is zero-sum we store a single reward (patrol's); the evader's is
its negative. This is exactly the setting Littman (1994) introduced minimax-Q
for.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from data.risk_map import build_risk_map

JointState = Tuple[int, int, int, int]

CAPTURE_BONUS = 10.0
FISHING_SCALE = 1.0

# 5 actions: 4 moves + stay.
GAME_ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1), 4: (0, 0)}
GAME_ACTION_NAMES = {0: "up", 1: "down", 2: "left", 3: "right", 4: "stay"}


class PursuitGame:
    def __init__(
        self,
        grid_size: int = 6,
        max_steps: int = 25,
        fishing_value: np.ndarray | None = None,
        patrol_start: Tuple[int, int] = (0, 0),
        evader_start: Tuple[int, int] | None = None,
        capture_radius: int = 1,
        seed: int | None = 7,
    ):
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.capture_radius = capture_radius
        self.fishing_value = (
            build_risk_map(grid_size=grid_size, seed=seed)
            if fishing_value is None
            else fishing_value
        )
        self.patrol_start = patrol_start
        self.evader_start = evader_start or (grid_size - 1, grid_size - 1)
        self.reset()

    @property
    def n_actions(self) -> int:
        return len(GAME_ACTIONS)

    def reset(self) -> JointState:
        self.px, self.py = self.patrol_start
        self.ex, self.ey = self.evader_start
        self.steps_left = self.max_steps
        self.patrol_route = [(self.px, self.py)]
        self.evader_route = [(self.ex, self.ey)]
        return self._state()

    def _state(self) -> JointState:
        return (self.px, self.py, self.ex, self.ey)

    def _move(self, x, y, action):
        dr, dc = GAME_ACTIONS[action]
        nx, ny = x + dr, y + dc
        if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
            return nx, ny
        return x, y  # clamp at boundary

    def step(self, patrol_action: int, evader_action: int):
        """Both agents move simultaneously. Returns (next_state, patrol_reward, done, info)."""
        self.px, self.py = self._move(self.px, self.py, patrol_action)
        self.ex, self.ey = self._move(self.ex, self.ey, evader_action)
        self.steps_left -= 1
        self.patrol_route.append((self.px, self.py))
        self.evader_route.append((self.ex, self.ey))

        captured = (abs(self.px - self.ex) + abs(self.py - self.ey)) <= self.capture_radius
        if captured:
            reward = CAPTURE_BONUS
            done = True
        else:
            reward = -FISHING_SCALE * float(self.fishing_value[self.ex, self.ey])
            done = self.steps_left <= 0
        info = {"captured": captured, "steps_left": self.steps_left}
        return self._state(), reward, done, info

    def states(self):
        g = self.grid_size
        for px in range(g):
            for py in range(g):
                for ex in range(g):
                    for ey in range(g):
                        yield (px, py, ex, ey)
