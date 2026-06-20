"""
train.py
--------
Train the single-agent interdiction patrol with tabular Q-learning, track the
run in MLflow, checkpoint policies, and log a CSV training curve.

Usage:
    python train.py
    python train.py --episodes 2000 --config configs/qlearning.yaml
"""
from __future__ import annotations

import argparse
import csv
import os

import mlflow
import numpy as np
import yaml

from rl.baselines import greedy_patrol, random_patrol
from rl.qlearning import QLearningAgent
from sim.environment import InterdictionPatrolEnv

POLICY_DIR = "experiments/policies"
LOG_DIR = "experiments/logs"


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def evaluate(env: InterdictionPatrolEnv, agent: QLearningAgent) -> dict:
    """Greedy rollout of the current policy."""
    state = env.reset()
    done = False
    info = {"collected": env.collected_value(), "coverage": 1}
    while not done:
        a = agent.act(state, greedy=True)
        state, _, done, info = env.step(a)
    return {"collected": info["collected"], "coverage": info["coverage"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/qlearning.yaml")
    ap.add_argument("--episodes", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.episodes:
        cfg["train"]["episodes"] = args.episodes

    os.makedirs(POLICY_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    env = InterdictionPatrolEnv(
        grid_size=cfg["env"]["grid_size"],
        max_steps=cfg["env"]["max_steps"],
        start=tuple(cfg["env"]["start"]),
        mode=cfg["env"].get("mode", "hotspots"),
        seed=cfg["env"]["seed"],
    )
    agent = QLearningAgent(n_actions=env.n_actions, **cfg["agent"])

    episodes = cfg["train"]["episodes"]
    log_every = cfg["train"]["log_every"]
    eval_every = cfg["train"]["eval_every"]
    checkpoint_episode = cfg["train"].get("checkpoint_episode", episodes // 2)
    total_states = sum(1 for _ in env.states())

    mlflow.set_experiment("dark-vessel-patrol-qlearning")
    csv_path = os.path.join(LOG_DIR, "qlearning_training_log.csv")

    with mlflow.start_run(), open(csv_path, "w", newline="") as csvf:
        mlflow.log_params({**cfg["agent"], **cfg["env"], "episodes": episodes})
        writer = csv.writer(csvf)
        writer.writerow(["episode", "reward", "collected", "epsilon"])

        for ep in range(1, episodes + 1):
            state = env.reset()
            done, ep_reward = False, 0.0
            while not done:
                a = agent.act(state)
                next_state, r, done, _ = env.step(a)
                agent.update(state, a, r, next_state, done)
                state = next_state
                ep_reward += r
            agent.decay_epsilon()

            if ep % log_every == 0:
                ev = evaluate(env, agent)
                writer.writerow([ep, round(ep_reward, 3),
                                 round(ev["collected"], 4), round(agent.epsilon, 4)])
                mlflow.log_metric("episode_reward", ep_reward, step=ep)
                mlflow.log_metric("greedy_collected", ev["collected"], step=ep)
                mlflow.log_metric("epsilon", agent.epsilon, step=ep)

            if ep == checkpoint_episode:
                agent.save(os.path.join(POLICY_DIR, "policy_v1.pkl"))

        # Final policy + baselines.
        final_path = os.path.join(POLICY_DIR, "policy_v2_final.pkl")
        agent.save(final_path)

        rl_value = evaluate(env, agent)["collected"]
        rnd = random_patrol(InterdictionPatrolEnv(
            grid_size=cfg["env"]["grid_size"], max_steps=cfg["env"]["max_steps"],
            start=tuple(cfg["env"]["start"]), mode=cfg["env"].get("mode","hotspots"), seed=cfg["env"]["seed"]))
        grd = greedy_patrol(InterdictionPatrolEnv(
            grid_size=cfg["env"]["grid_size"], max_steps=cfg["env"]["max_steps"],
            start=tuple(cfg["env"]["start"]), mode=cfg["env"].get("mode","hotspots"), seed=cfg["env"]["seed"]))
        coverage = agent.coverage(total_states)

        improvement = 100.0 * (rl_value - grd) / grd if grd > 0 else float("nan")
        mlflow.log_metrics({
            "rl_collected": rl_value,
            "greedy_collected": grd,
            "random_collected": rnd,
            "improvement_vs_greedy_pct": improvement,
            "qtable_coverage": coverage,
        })
        mlflow.log_artifact(final_path)
        mlflow.log_artifact(csv_path)

        print("\n==== Single-agent patrol results ====")
        print(f"RL collected value     : {rl_value:.3f}")
        print(f"Greedy baseline        : {grd:.3f}")
        print(f"Random baseline        : {rnd:.3f}")
        print(f"Improvement vs greedy  : {improvement:+.1f}%")
        print(f"Q-table coverage       : {coverage*100:.1f}%  ({total_states} states)")
        print(f"Final policy           : {final_path}")


if __name__ == "__main__":
    main()
