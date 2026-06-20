"""
rl/minimax_q.py
---------------
Minimax-Q learning for the zero-sum PursuitGame (Littman, 1994).

Standard Q-learning bootstraps with max_a Q(s', a). In a two-player zero-sum
game that is wrong: the opponent will not let you take the best-case action.
Minimax-Q replaces the max with the value of the *matrix game* defined by
Q(s', ., .), i.e. the patrol plays a mixed strategy that maximises its
worst-case (minimax) return against the evader:

    V(s') = max_{pi in Delta(A_p)}  min_{a_e}  sum_{a_p} pi(a_p) Q(s', a_p, a_e)

That inner maximin is a linear program. We solve it with scipy's HiGHS solver.

Q is stored as Q[state] -> (n_actions x n_actions) array, indexed
[patrol_action, evader_action]. The same Q serves both players because the game
is zero-sum: the evader simply minimises the patrol's Q.
"""
from __future__ import annotations

import pickle
from collections import defaultdict

import numpy as np
from scipy.optimize import linprog


def solve_matrix_game(Q: np.ndarray):
    """
    Maximiser's value and optimal mixed strategy for a zero-sum matrix game.

    Q has shape (m, n): rows = maximiser (patrol) actions, cols = minimiser
    (evader) actions. Returns (value, pi) where pi is a length-m distribution.

    LP (variables x = [v, pi_0..pi_{m-1}]):
        maximise v
        s.t.  for every evader column j:  sum_i pi_i Q[i, j]  >=  v
              sum_i pi_i = 1,   pi_i >= 0,   v free
    linprog minimises, so we minimise -v and flip the column constraints to <=.
    """
    m, n = Q.shape
    # Shift Q to be strictly positive so the game value is positive (helps the
    # numerics and keeps the LP well-posed); we subtract the shift back at the end.
    shift = Q.min() - 1.0
    Qs = Q - shift

    c = np.zeros(m + 1)
    c[0] = -1.0  # minimise -v  ==  maximise v

    # v - sum_i pi_i Qs[i, j] <= 0   for each column j
    A_ub = np.zeros((n, m + 1))
    A_ub[:, 0] = 1.0
    for j in range(n):
        A_ub[j, 1:] = -Qs[:, j]
    b_ub = np.zeros(n)

    A_eq = np.zeros((1, m + 1))
    A_eq[0, 1:] = 1.0
    b_eq = np.array([1.0])

    bounds = [(None, None)] + [(0.0, 1.0)] * m
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method="highs")
    if not res.success:
        # Fallback: pure maximin over rows (assume worst-case column).
        row_worst = Qs.min(axis=1)
        i = int(row_worst.argmax())
        pi = np.zeros(m)
        pi[i] = 1.0
        return float(row_worst[i] + shift), pi

    v = res.x[0] + shift
    pi = np.clip(res.x[1:], 0, None)
    s = pi.sum()
    pi = pi / s if s > 0 else np.ones(m) / m
    return float(v), pi


class MinimaxQAgent:
    def __init__(
        self,
        n_actions: int,
        alpha: float = 0.2,
        alpha_min: float = 0.01,
        alpha_decay: float = 0.9999,
        gamma: float = 0.9,
        epsilon: float = 0.2,
        epsilon_min: float = 0.02,
        epsilon_decay: float = 0.9999,
        seed: int | None = 0,
    ):
        self.n = n_actions
        self.alpha = alpha
        self.alpha_min = alpha_min
        self.alpha_decay = alpha_decay
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)
        self.Q: dict = defaultdict(lambda: np.zeros((self.n, self.n)))
        self.V: dict = defaultdict(float)
        self.pi: dict = {}  # state -> patrol mixed strategy (cached)

    # --- policy ------------------------------------------------------- #
    def strategy(self, state) -> np.ndarray:
        if state not in self.pi:
            _, pi = solve_matrix_game(self.Q[state])
            self.pi[state] = pi
        return self.pi[state]

    def act_patrol(self, state, greedy: bool = False) -> int:
        if (not greedy) and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n))
        return int(self.rng.choice(self.n, p=self.strategy(state)))

    def act_evader(self, state, greedy: bool = False) -> int:
        # The evader minimises the patrol's Q. Given the patrol's mixed strategy
        # pi, the evader's best response is the column minimising pi^T Q[:, j].
        if (not greedy) and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n))
        pi = self.strategy(state)
        col_values = pi @ self.Q[state]      # length-n vector over evader actions
        best = np.flatnonzero(col_values == col_values.min())
        return int(self.rng.choice(best))

    # --- learning ----------------------------------------------------- #
    def update(self, s, a_p, a_e, r, s_next, done: bool):
        v_next = 0.0 if done else self.V_of(s_next)
        target = r + self.gamma * v_next
        self.Q[s][a_p, a_e] += self.alpha * (target - self.Q[s][a_p, a_e])
        # Recompute this state's game value + strategy after the update.
        v, pi = solve_matrix_game(self.Q[s])
        self.V[s] = v
        self.pi[s] = pi

    def V_of(self, state) -> float:
        if state not in self.V:
            v, pi = solve_matrix_game(self.Q[state])
            self.V[state] = v
            self.pi[state] = pi
        return self.V[state]

    def decay(self):
        self.alpha = max(self.alpha_min, self.alpha * self.alpha_decay)
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # --- artifact I/O ------------------------------------------------- #
    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(
                {"Q": {k: v for k, v in self.Q.items()},
                 "n_actions": self.n, "gamma": self.gamma},
                f,
            )

    @classmethod
    def load(cls, path: str) -> "MinimaxQAgent":
        with open(path, "rb") as f:
            blob = pickle.load(f)
        agent = cls(n_actions=blob["n_actions"], gamma=blob.get("gamma", 0.9))
        agent.Q = defaultdict(lambda: np.zeros((agent.n, agent.n)))
        agent.Q.update(blob["Q"])
        agent.epsilon = 0.0
        return agent
