"""
api/app.py
----------
FastAPI service for the dark-vessel patrol.

Endpoints
---------
GET  /                 health check
GET  /patrol/route     greedy interdiction-patrol route from the single-agent policy
POST /game/next-move   minimax-Q recommended (mixed) patrol action in the pursuit
                       game, given patrol + evader positions

Policies are loaded lazily from experiments/policies/. If a policy file is
missing, the endpoint returns a clear 503 telling you to train first.

Run:
    python -m uvicorn api.app:app --reload --port 8000
    # open http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import os

import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from rl.minimax_q import MinimaxQAgent
from rl.qlearning import QLearningAgent
from sim.environment import ACTION_NAMES, InterdictionPatrolEnv
from sim.pursuit_game import GAME_ACTION_NAMES, PursuitGame

app = FastAPI(title="Dark-Vessel Patrol API", version="1.0.0")

SINGLE_POLICY = "experiments/policies/policy_v2_final.pkl"
GAME_POLICY = "experiments/policies/minimax_policy_final.pkl"

_cache: dict = {}


def _cfg(path):
    with open(path) as f:
        return yaml.safe_load(f)


def get_single():
    if "single" not in _cache:
        if not os.path.exists(SINGLE_POLICY):
            raise HTTPException(503, "Single-agent policy not found. Run `python train.py`.")
        cfg = _cfg("configs/qlearning.yaml")
        env = InterdictionPatrolEnv(
            grid_size=cfg["env"]["grid_size"], max_steps=cfg["env"]["max_steps"],
            start=tuple(cfg["env"]["start"]), mode=cfg["env"].get("mode","hotspots"), seed=cfg["env"]["seed"])
        _cache["single"] = (env, QLearningAgent.load(SINGLE_POLICY))
    return _cache["single"]


def get_game():
    if "game" not in _cache:
        if not os.path.exists(GAME_POLICY):
            raise HTTPException(503, "Minimax policy not found. Run `python train_selfplay.py`.")
        cfg = _cfg("configs/minimax.yaml")
        env = PursuitGame(
            grid_size=cfg["env"]["grid_size"], max_steps=cfg["env"]["max_steps"],
            patrol_start=tuple(cfg["env"]["patrol_start"]),
            evader_start=tuple(cfg["env"]["evader_start"]), seed=cfg["env"]["seed"])
        _cache["game"] = (env, MinimaxQAgent.load(GAME_POLICY))
    return _cache["game"]


@app.get("/")
def health():
    return {"status": "ok", "service": "dark-vessel-patrol",
            "single_policy": os.path.exists(SINGLE_POLICY),
            "game_policy": os.path.exists(GAME_POLICY)}


@app.get("/patrol/route")
def patrol_route():
    env, agent = get_single()
    state = env.reset()
    done = False
    while not done:
        state, _, done, _ = env.step(agent.act(state, greedy=True))
    return {
        "route": [list(p) for p in env.route],
        "steps": len(env.route) - 1,
        "collected_interdiction_value": round(env.collected_value(), 4),
        "total_available_value": round(env.total_available(), 4),
        "coverage_fraction": round(env.collected_value() / env.total_available(), 4),
    }


class GameState(BaseModel):
    patrol_x: int
    patrol_y: int
    evader_x: int
    evader_y: int


@app.post("/game/next-move")
def next_move(s: GameState):
    env, agent = get_game()
    g = env.grid_size
    for v in (s.patrol_x, s.patrol_y, s.evader_x, s.evader_y):
        if not (0 <= v < g):
            raise HTTPException(400, f"coordinates must be in [0, {g-1}]")
    state = (s.patrol_x, s.patrol_y, s.evader_x, s.evader_y)
    pi = agent.strategy(state)
    best = int(pi.argmax())
    return {
        "recommended_action": GAME_ACTION_NAMES[best],
        "mixed_strategy": {GAME_ACTION_NAMES[i]: round(float(p), 3) for i, p in enumerate(pi)},
        "state_value": round(agent.V_of(state), 4),
    }
