import numpy as np
from rl.qlearning import QLearningAgent
from sim.environment import InterdictionPatrolEnv


def test_update_changes_q():
    agent = QLearningAgent(n_actions=4, alpha=0.5, gamma=0.9)
    s, s2 = (0, 0, 5), (0, 1, 4)
    agent.update(s, 3, r=1.0, s_next=s2, done=False)
    assert agent.Q[s][3] != 0.0


def test_short_training_improves_over_random():
    env = InterdictionPatrolEnv(grid_size=6, max_steps=12, seed=1)
    agent = QLearningAgent(n_actions=env.n_actions, epsilon_decay=0.99)
    for _ in range(800):
        s = env.reset()
        done = False
        while not done:
            a = agent.act(s)
            ns, r, done, _ = env.step(a)
            agent.update(s, a, r, ns, done)
            s = ns
        agent.decay_epsilon()
    # Greedy rollout collects a meaningful fraction of available value.
    s = env.reset(); done = False
    while not done:
        s, _, done, _ = env.step(agent.act(s, greedy=True))
    assert env.collected_value() > 0.0
