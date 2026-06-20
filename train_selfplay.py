"""
train_selfplay.py
-----------------
Train the PATROL vs. EVADER zero-sum game with minimax-Q self-play. Both agents
share one Q-table (the game is zero-sum); the patrol maximises, the evader
minimises. We track capture rate against a best-responding evader as the headline
metric and log everything to MLflow.

Usage:
    python train_selfplay.py
    python train_selfplay.py --episodes 1500 --config configs/minimax.yaml
"""
from __future__ import annotations

import argparse
import csv
import os

import mlflow
import yaml

from rl.minimax_q import MinimaxQAgent
from sim.pursuit_game import PursuitGame

POLICY_DIR = "experiments/policies"
LOG_DIR = "experiments/logs"


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def make_env(cfg) -> PursuitGame:
    return PursuitGame(
        grid_size=cfg["env"]["grid_size"],
        max_steps=cfg["env"]["max_steps"],
        patrol_start=tuple(cfg["env"]["patrol_start"]),
        evader_start=tuple(cfg["env"]["evader_start"]),
        capture_radius=cfg["env"].get("capture_radius", 1),
        seed=cfg["env"]["seed"],
    )


def _manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def heuristic_evader_action(env: PursuitGame, flee_weight: float = 2.0) -> int:
    """A fixed, interpretable opponent: forage for fishing value while fleeing
    the patrol. Picks the move maximising fishing_value(next) + w * distance to
    the patrol after moving. Used as a common opponent so the three patrol
    controllers are compared fairly against the same evader."""
    from sim.pursuit_game import GAME_ACTIONS
    best_a, best_score = 4, -1e9
    for a, (dr, dc) in GAME_ACTIONS.items():
        nx, ny = env._move(env.ex, env.ey, a)
        score = float(env.fishing_value[nx, ny]) + flee_weight * _manhattan((nx, ny), (env.px, env.py))
        if score > best_score:
            best_score, best_a = score, a
    return best_a


def chase_patrol_action(env: PursuitGame) -> int:
    """Naive patrol baseline: greedily reduce Manhattan distance to the evader."""
    from sim.pursuit_game import GAME_ACTIONS
    best_a, best_d = 4, 1e9
    for a, (dr, dc) in GAME_ACTIONS.items():
        nx, ny = env._move(env.px, env.py, a)
        d = _manhattan((nx, ny), (env.ex, env.ey))
        if d < best_d:
            best_d, best_a = d, a
    return best_a


def evaluate_patrols(cfg, agent: MinimaxQAgent, n_games: int) -> dict:
    """Compare patrol controllers against the SAME fixed heuristic evader.
    Reports capture rate and the evader's mean fishing yield (lower = patrol
    suppresses illegal fishing better)."""
    import numpy as np
    rng = np.random.default_rng(123)
    results = {}
    for name in ("minimax", "chase", "random"):
        caps, yields = 0, []
        for _ in range(n_games):
            env = make_env(cfg)
            state = env.reset()
            done, yld = False, 0.0
            while not done:
                if name == "minimax":
                    a_p = agent.act_patrol(state, greedy=True)
                elif name == "chase":
                    a_p = chase_patrol_action(env)
                else:
                    a_p = int(rng.integers(env.n_actions))
                a_e = heuristic_evader_action(env)
                state, r, done, info = env.step(a_p, a_e)
                if info["captured"]:
                    caps += 1
                    break
                yld += float(env.fishing_value[env.ex, env.ey])
            yields.append(yld)
        results[name] = {"capture_rate": caps / n_games,
                         "evader_yield": float(np.mean(yields))}
    return results


def eval_capture_rate(env: PursuitGame, agent: MinimaxQAgent, n_games: int) -> float:
    """Capture rate of the minimax patrol against the learned best-responding
    evader -- the self-play equilibrium number."""
    captures = 0
    for _ in range(n_games):
        state = env.reset()
        done = False
        while not done:
            a_p = agent.act_patrol(state, greedy=True)
            a_e = agent.act_evader(state, greedy=True)
            state, _, done, info = env.step(a_p, a_e)
            if info["captured"]:
                captures += 1
                break
    return captures / n_games


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/minimax.yaml")
    ap.add_argument("--episodes", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.episodes:
        cfg["train"]["episodes"] = args.episodes

    os.makedirs(POLICY_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    env = make_env(cfg)
    agent = MinimaxQAgent(n_actions=env.n_actions, **cfg["agent"])

    episodes = cfg["train"]["episodes"]
    log_every = cfg["train"]["log_every"]
    eval_every = cfg["train"]["eval_every"]
    eval_games = cfg["train"]["eval_episodes"]

    mlflow.set_experiment("dark-vessel-patrol-minimaxq")
    csv_path = os.path.join(LOG_DIR, "minimaxq_training_log.csv")

    with mlflow.start_run(), open(csv_path, "w", newline="") as csvf:
        mlflow.log_params({**cfg["agent"], **cfg["env"], "episodes": episodes})
        writer = csv.writer(csvf)
        writer.writerow(["episode", "patrol_return", "alpha", "epsilon", "capture_rate"])

        for ep in range(1, episodes + 1):
            state = env.reset()
            done, ep_return = False, 0.0
            while not done:
                a_p = agent.act_patrol(state)
                a_e = agent.act_evader(state)
                next_state, r, done, _ = env.step(a_p, a_e)
                agent.update(state, a_p, a_e, r, next_state, done)
                state = next_state
                ep_return += r
            agent.decay()

            if ep % log_every == 0:
                cr = (eval_capture_rate(env, agent, max(50, eval_games // 4))
                      if ep % eval_every == 0 else "")
                writer.writerow([ep, round(ep_return, 3), round(agent.alpha, 4),
                                 round(agent.epsilon, 4), cr])
                mlflow.log_metric("patrol_return", ep_return, step=ep)
                if cr != "":
                    mlflow.log_metric("capture_rate", cr, step=ep)

        final_path = os.path.join(POLICY_DIR, "minimax_policy_final.pkl")
        agent.save(final_path)

        final_cr = eval_capture_rate(env, agent, eval_games)
        cmp = evaluate_patrols(cfg, agent, eval_games)
        mlflow.log_metric("final_capture_rate_vs_learned_evader", final_cr)
        for name, m in cmp.items():
            mlflow.log_metric(f"{name}_capture_rate", m["capture_rate"])
            mlflow.log_metric(f"{name}_evader_yield", m["evader_yield"])
        mlflow.log_artifact(final_path)
        mlflow.log_artifact(csv_path)

        mm, ch, rd = cmp["minimax"], cmp["chase"], cmp["random"]
        yield_drop = 100.0 * (rd["evader_yield"] - mm["evader_yield"]) / rd["evader_yield"] \
            if rd["evader_yield"] > 0 else float("nan")

        print("\n==== Self-play (minimax-Q) results ====")
        print(f"Capture rate vs learned best-responding evader : {final_cr*100:.1f}%")
        print(f"Distinct game states learned                   : {len(agent.Q)}")
        print("\nAgainst a common fixed (forage-and-flee) evader:")
        print(f"  {'controller':<10} {'capture%':>9} {'evader_yield':>13}")
        for name, m in (("minimax", mm), ("chase", ch), ("random", rd)):
            print(f"  {name:<10} {m['capture_rate']*100:>8.1f}% {m['evader_yield']:>13.3f}")
        print(f"\nMinimax patrol cuts evader fishing yield by {yield_drop:.1f}% vs a random patrol.")
        print(f"Final policy                                   : {final_path}")


if __name__ == "__main__":
    main()
