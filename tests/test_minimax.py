import numpy as np
from rl.minimax_q import solve_matrix_game, MinimaxQAgent


def test_matching_pennies_value_is_zero():
    # Matching pennies: value 0, optimal strategy uniform (0.5, 0.5).
    Q = np.array([[1.0, -1.0], [-1.0, 1.0]])
    v, pi = solve_matrix_game(Q)
    assert abs(v) < 1e-6
    assert np.allclose(pi, [0.5, 0.5], atol=1e-3)


def test_dominant_row_strategy():
    # Row 0 dominates row 1 for the maximiser -> pi puts all mass on row 0.
    Q = np.array([[2.0, 3.0], [0.0, 1.0]])
    v, pi = solve_matrix_game(Q)
    assert pi[0] > 0.99
    assert abs(v - 2.0) < 1e-6  # worst case of row 0 is its min, =2


def test_minimax_update_runs():
    agent = MinimaxQAgent(n_actions=5)
    s, s2 = (0, 0, 5, 5), (0, 1, 5, 5)
    agent.update(s, 3, 4, r=-0.5, s_next=s2, done=False)
    assert s in agent.Q
    assert agent.Q[s][3, 4] != 0.0
