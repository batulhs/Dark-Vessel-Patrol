"""
visualize.py
------------
Render the dark-vessel risk map and overlay the learned patrol route. Saves a
PNG to experiments/plots/. Run after train.py.

Usage:
    python visualize.py
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")  # headless / server-safe
import matplotlib.pyplot as plt
import numpy as np
import yaml

from rl.qlearning import QLearningAgent
from sim.environment import InterdictionPatrolEnv

PLOT_DIR = "experiments/plots"
POLICY = "experiments/policies/policy_v2_final.pkl"


def main():
    with open("configs/qlearning.yaml") as f:
        cfg = yaml.safe_load(f)
    os.makedirs(PLOT_DIR, exist_ok=True)

    env = InterdictionPatrolEnv(
        grid_size=cfg["env"]["grid_size"],
        max_steps=cfg["env"]["max_steps"],
        start=tuple(cfg["env"]["start"]),
        mode=cfg["env"].get("mode", "hotspots"),
        seed=cfg["env"]["seed"],
    )

    if not os.path.exists(POLICY):
        raise SystemExit(f"No trained policy at {POLICY}. Run `python train.py` first.")
    agent = QLearningAgent.load(POLICY)

    # Greedy rollout to get the route.
    state = env.reset()
    done = False
    while not done:
        state, _, done, _ = env.step(agent.act(state, greedy=True))
    route = np.array(env.route)

    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(env.risk, cmap="magma", origin="upper")
    ax.plot(route[:, 1], route[:, 0], "-o", color="cyan", lw=2, ms=5,
            label="RL patrol route")
    ax.plot(route[0, 1], route[0, 0], "s", color="lime", ms=12, label="port")
    ax.set_title("Dark-vessel risk map + learned interdiction patrol")
    ax.legend(loc="upper right")
    fig.colorbar(im, ax=ax, label="IUU interdiction value")
    out = os.path.join(PLOT_DIR, "patrol_route.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"saved {out}  (collected value = {env.collected_value():.3f})")


if __name__ == "__main__":
    main()
