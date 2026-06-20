import numpy as np
from sim.environment import InterdictionPatrolEnv


def test_reset_returns_valid_state():
    env = InterdictionPatrolEnv(grid_size=8, max_steps=20)
    s = env.reset()
    assert s == (0, 0, 20)
    assert env.risk.shape == (8, 8)


def test_risk_map_normalised():
    env = InterdictionPatrolEnv(grid_size=8)
    assert 0.0 <= env.risk.min() and env.risk.max() <= 1.0 + 1e-9


def test_boundary_penalty_keeps_agent_in_grid():
    env = InterdictionPatrolEnv(grid_size=8, max_steps=20)
    env.reset()
    # action 0 = up from (0,0) is invalid -> stay, with penalty
    (x, y, _), r, _, _ = env.step(0)
    assert (x, y) == (0, 0)
    assert r < 0


def test_budget_terminates_episode():
    env = InterdictionPatrolEnv(grid_size=8, max_steps=3)
    env.reset()
    done = False
    steps = 0
    while not done:
        _, _, done, _ = env.step(3)  # move right
        steps += 1
    assert steps == 3


def test_interdiction_value_collected_once():
    env = InterdictionPatrolEnv(grid_size=8, max_steps=20)
    env.reset()
    _, r1, _, _ = env.step(3)   # enter a new cell -> may gain value
    # step back and forth; re-entering visited cells yields no value bonus
    env.step(2)
    _, r2, _, _ = env.step(3)   # re-enter an already-visited cell
    assert r2 <= 0.0 + 1e-9     # only step/boundary costs, no new pickup
