# Dark-Vessel Patrol

**Reinforcement learning for intercepting illegal fishing — with a production-style MLOps spine.**

A patrol agent learns where to sail in a marine protected area (MPA) to intercept
"dark vessels" — boats that switch off their AIS transponders to fish illegally.
The project ships two RL formulations and the full engineering wrapper a real
deployment would need (experiment tracking, tests, CI, containerisation, a serving API).

> **SDG 14 — Life Below Water.** Illegal, unreported and unregulated (IUU) fishing
> is a major driver of marine ecosystem collapse. Enforcement budgets are tiny
> relative to the ocean, so *where you patrol* is the whole game.

---

## What this demonstrates

| Layer | What it shows |
| --- | --- |
| **Single-agent RL** | Tabular Q-learning plans multi-step interdiction routes that beat a myopic greedy dispatcher by **+156%**. |
| **Adversarial RL (the interesting part)** | **Minimax-Q self-play** (Littman, 1994) learns an equilibrium patrol against an evader that learns to dodge it — and is provably **less exploitable** than naive patrols. |
| **MLOps** | MLflow tracking, a pytest suite (16 tests), GitHub Actions CI, a Dockerised FastAPI service, and a documented git branching workflow. |

The headline résumé claim, grounded in the numbers below:

> Built a self-play RL patrol agent (minimax-Q) that learns interception routes
> against an adaptive illegal-fishing evader; cut the evader's worst-case catch
> by ~60% and held **99% worst-case capture** where a naive chase patrol is driven
> to **0%**. Shipped as a Dockerised FastAPI service with MLflow tracking, pytest,
> and GitHub Actions CI.

---

## Results

All numbers below are produced by the scripts in this repo with the shipped configs
and fixed seeds, so they reproduce exactly.

### 1. Single-agent interdiction patrol (`train.py`)

8×8 grid, 22-step fuel budget, bimodal "decoy" risk map, 8000 episodes.

| Patrol | Interdiction value collected | vs greedy |
| --- | ---: | ---: |
| **Q-learning (ours)** | **4.603** | — |
| Greedy (nearest-value) | 1.797 | **+156.2%** |
| Random | 0.339 | — |

Q-table coverage 62.6% (1472 states). **Why greedy loses:** the map has a small
"decoy" hotspot next to port and a richer cluster in the far corner, separated by
flat "dead water." A greedy dispatcher commits to the decoy and stalls — there is
no local gradient to follow across the valley. The learned policy plans over the
whole budget, taps the decoy, then commits to the rich corner.

![patrol route](experiments/plots/patrol_route.png)

### 2. Self-play pursuit game (`train_selfplay.py`)

5×5 arena, interception on adjacency, 4000 self-play episodes.

- **Capture rate vs the co-trained best-responding evader: 78.5%** (517 game states learned).

Against a common fixed *forage-and-flee* evader:

| Patrol controller | Capture rate | Evader fishing yield |
| --- | ---: | ---: |
| **Minimax-Q (ours)** | **100.0%** | **3.618** |
| Chase (close the distance) | 0.0% | 7.596 |
| Random | 2.5% | 8.812 |

Minimax cuts the evader's yield **58.9%** vs a random patrol.

### 3. Exploitability — the honest, game-theoretic test (`evaluate_exploitability.py`)

Average performance against one opponent is a weak metric in adversarial settings.
The real question is the **worst case**: train an evader that *best-responds* to each
fixed patrol, then measure.

| Patrol | Worst-case capture rate | Exploitable evader yield |
| --- | ---: | ---: |
| **Minimax-Q (ours)** | **99.3%** | **5.924** |
| Chase | 0.0% | 15.792 |
| Static | 0.0% | 16.210 |

![exploitability](experiments/plots/exploitability.png)

**Reading it:** a best-responding evader drives the naive chase and static patrols
to **zero** captures — they look fine until someone games them. The minimax policy
keeps a bounded worst case (~99% capture, a third of the exploitable yield). That
robustness is exactly what minimax-Q is *for*, and it is the part that does not show
up if you only report average reward.

---

## How it works

### Single-agent (orienteering)
- **State** `(x, y, steps_left)`, **actions** up/down/left/right.
- **Reward** = `+interdiction_value` of a newly entered cell (one-time pickup)
  `− step_cost` `− boundary_penalty`. It is an orienteering problem: collect the
  most value within a budget, which rewards planning over greed.

### Self-play (zero-sum Markov game)
- **State** `(patrol_x, patrol_y, evader_x, evader_y)`, **5 actions** each (4 moves + stay),
  simultaneous moves.
- **Reward** (zero-sum, patrol's view): `+capture_bonus` on interception (Manhattan ≤ 1),
  else `−fishing_value` at the evader's cell. The evader gets the negation.
- **Minimax-Q** replaces standard Q-learning's `max_a Q(s', a)` with the value of the
  *matrix game* `Q(s', ·, ·)`, i.e. the patrol's best worst-case mixed strategy:

  `V(s') = max_{π ∈ Δ(A_p)} min_{a_e} Σ_{a_p} π(a_p) Q(s', a_p, a_e)`

  That inner maximin is a linear program, solved per update with SciPy's HiGHS solver
  (`rl/minimax_q.py::solve_matrix_game`). Reference: M. Littman, *Markov games as a
  framework for multi-agent reinforcement learning*, ICML 1994.

### Data
The risk/fishing-value map is **synthetic** (`data/risk_map.py`) so the project runs
fully offline. It mimics the spatial structure of real data: activity concentrates in
a few hotspots, often hugging the MPA boundary where enforcement is thin. To use real
data, query the **Global Fishing Watch** AIS / "dark event" API, bin events into the
same N×N grid, normalise to [0, 1], and every downstream component works unchanged
(see the docstring in `data/risk_map.py`).

---

## Project structure

```
dark-vessel-patrol/
├── data/risk_map.py            # synthetic GFW-style risk map (hotspots / decoy modes)
├── sim/
│   ├── environment.py          # single-agent interdiction patrol (orienteering)
│   └── pursuit_game.py         # two-agent zero-sum Markov game
├── rl/
│   ├── qlearning.py            # tabular Q-learning agent
│   ├── minimax_q.py            # minimax-Q + LP matrix-game solver
│   └── baselines.py            # random / greedy patrols
├── train.py                    # single-agent training + MLflow
├── train_selfplay.py           # minimax-Q self-play + MLflow
├── evaluate_exploitability.py  # worst-case robustness analysis + MLflow
├── visualize.py                # risk map + learned route plot
├── api/app.py                  # FastAPI serving (route + minimax next-move)
├── tests/                      # 16 pytest tests
├── configs/                    # qlearning.yaml, minimax.yaml
├── .github/workflows/ci.yml    # test + smoke-train on every push/PR
├── docs/GIT_WORKFLOW.md        # branching strategy
├── Dockerfile
└── requirements.txt
```

---

## Quickstart

Requires Python 3.11+. Commands shown for **macOS (zsh)** and **Linux (bash)**.

```bash
# 1. Environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Train the single-agent patrol (~30s) -> prints the +156% result
python train.py

# 3. Plot the learned route -> experiments/plots/patrol_route.png
python visualize.py

# 4. Train the minimax-Q self-play patrol (~2 min on a laptop)
python train_selfplay.py

# 5. Worst-case robustness analysis -> experiments/plots/exploitability.png
python evaluate_exploitability.py

# 6. Run the test suite
python -m pytest tests/ -v
```

### Inspect experiments in MLflow

Every run logs params, metrics and artifacts. Launch the UI:

```bash
mlflow ui            # then open http://127.0.0.1:5000
```

You will see three experiments: `dark-vessel-patrol-qlearning`,
`-minimaxq`, and `-exploitability`.

### Serve the model

```bash
python -m uvicorn api.app:app --reload --port 8000
# open the interactive docs at http://127.0.0.1:8000/docs
```

| Endpoint | What it returns |
| --- | --- |
| `GET /` | health + which policies are loaded |
| `GET /patrol/route` | greedy interdiction route from the single-agent policy |
| `POST /game/next-move` | minimax mixed strategy for the patrol, given both positions |

Example:

```bash
curl -X POST http://127.0.0.1:8000/game/next-move \
  -H "Content-Type: application/json" \
  -d '{"patrol_x":0,"patrol_y":0,"evader_x":4,"evader_y":4}'
# -> {"recommended_action":"right","mixed_strategy":{...},"state_value":-1.02}
```

### Docker

```bash
docker build -t dark-vessel-patrol .
docker run -p 8000:8000 dark-vessel-patrol          # serves the API
docker run dark-vessel-patrol python train.py        # or train inside the container
```

---

## Configuration

Hyperparameters live in `configs/*.yaml` — nothing is hard-coded. Override episode
counts from the CLI, e.g. `python train.py --episodes 2000`. The single-agent map mode
(`hotspots` vs `decoy`) is set in `configs/qlearning.yaml`.

## Git workflow

`main` (protected) ← `develop` ← `feature/*`, with `experiment/*` branches for sweeps
and MLflow runs tagged by branch + SHA. Full details in
[`docs/GIT_WORKFLOW.md`](docs/GIT_WORKFLOW.md).

## Honest limitations

- The grids are small and tabular; this is a *method* demonstration, not a fielded
  system. Scaling to a real MPA needs function approximation (DQN / deep minimax-Q).
- The risk map is synthetic. The real-data path (Global Fishing Watch) is documented
  but not wired up — it is the natural v2.
- Greedy is a genuinely strong single-agent baseline here (it is *not* the risk-blind
  shortest path); the +156% win comes specifically from the decoy-map structure, which
  the README states plainly rather than hiding behind a weak baseline.

## Roadmap

1. Ingest real Global Fishing Watch dark-event data over a chosen MPA.
2. Replace tabular tables with neural function approximation for larger grids.
3. Add a drift monitor on the AIS risk field and a model registry stage-transition.
4. Multi-patrol coordination (team minimax / mean-field).

## License & data attribution

Code is provided for educational/portfolio use. Real deployments should attribute
Global Fishing Watch data per its terms.
