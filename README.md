# 🏴‍☠️ Pirate Treasure Escape — A Reinforcement Learning Adventure

A five-room, progressively harder reinforcement-learning escape room built with
Streamlit. Every room trains and evaluates a **real** RL agent (no synthetic
curves, no hard-coded paths, no precomputed "results") using an algorithm one
step more advanced than the room before it: Dynamic Programming → SARSA →
Q-Learning → DQN → PPO.

## Table of contents

1. [Project overview](#1-project-overview)
2. [The pirate's story](#2-the-pirates-story)
3. [Screenshots](#3-screenshots)
4. [Architecture](#4-architecture)
5. [Installation](#5-installation)
6. [Running locally](#6-running-locally)
7. [Deploying on Streamlit Community Cloud](#7-deploying-on-streamlit-community-cloud)
8. [Room-by-room reference](#8-room-by-room-reference)
9. [Algorithms](#9-algorithms)
10. [Hyperparameters](#10-hyperparameters)
11. [Training and evaluation process](#11-training-and-evaluation-process)
12. [Controlled experiments (Research Lab)](#12-controlled-experiments-research-lab)
13. [Measured results](#13-measured-results)
14. [Algorithm comparison table](#14-algorithm-comparison-table)
15. [Reproducibility and seeds](#15-reproducibility-and-seeds)
16. [Limitations](#16-limitations)
17. [Future work](#17-future-work)
18. [Division of work](#18-division-of-work)
19. [Demo video](#19-demo-video)
20. [Links](#20-links)
21. [Defending the code orally](#21-defending-the-code-orally)

---

## 1. Project overview

Pirate Treasure Escape is a Streamlit application implementing five
self-contained reinforcement-learning environments ("rooms"), each paired
with a different algorithm and its own control deck, live training-progress
panel, episode replay system, and evaluation/comparison tools. A shared
"Research Lab" (Captain's Analysis Deck) runs six controlled experiments
across the rooms. See `PROJECT_STATUS.md` for the milestone-by-milestone
build log and `REQUIREMENTS_AUDIT.md` for a requirement-by-requirement
compliance audit.

## 2. The pirate's story

A pirate is shipwrecked on a forgotten archipelago. To find the treasure and
get home, they must escape five increasingly uncertain places:

1. **Frozen Treasure Cave** — an old, fully-known map of a slippery ice cave.
2. **Lost Jungle Island** — no map; snakes and swamps must be learned by trial and error.
3. **Cursed Treasure Cave** — the map is still unknown, and now a ghost pirate hunts you.
4. **Escape by Ship** — the grid disappears; the ship moves continuously through open water.
5. **Pirate Sea Escape** — a brand-new, partially-visible sea is generated every voyage.

Each room reduces what the agent is told in advance and increases how much it
must learn from experience, which is why the algorithm changes room to room.

## 3. Screenshots

> **Instructions for whoever finalizes this README:** run the app locally
> (`streamlit run app.py`), navigate to each page below, take a screenshot,
> save it under `assets/screenshots/`, and replace the placeholder line with
> `![Alt text](assets/screenshots/filename.png)`.

- Landing page: `assets/screenshots/landing.png` (placeholder — not yet added)
- Room 1 (Frozen Treasure Cave): `assets/screenshots/room1.png` (placeholder)
- Room 2 (Lost Jungle Island): `assets/screenshots/room2.png` (placeholder)
- Room 3 (Cursed Treasure Cave): `assets/screenshots/room3.png` (placeholder)
- Room 4 (Escape by Ship): `assets/screenshots/room4.png` (placeholder)
- Room 5 (Pirate Sea Escape): `assets/screenshots/room5.png` (placeholder)
- Research Lab: `assets/screenshots/research_lab.png` (placeholder)

## 4. Architecture

```
pirate_treasure_escape/
├── app.py                    # Streamlit entry point; page routing only
├── config/                   # Global constants + per-room hyperparameter dataclasses
├── environments/             # BaseEnvironment + 5 room environments (NO Streamlit imports)
├── agents/                   # BaseAgent + DP / SARSA / Q-Learning / DQN / PPO (NO Streamlit imports)
├── training/                 # Episode/step runners, evaluator, metrics (NO Streamlit imports)
├── experiments/              # 6 controlled-experiment modules + experiment_runner persistence
├── visualization/            # Pirate theme, grid renderer, continuous renderer, Plotly charts
├── ui/                       # Streamlit-only: navigation, shared controls, progress/replay panels,
│                              # experiment panel, research lab page, and one room_pages/room_N.py per room
├── persistence/              # Result/episode/checkpoint storage under results/ saved_episodes/ models/
└── tests/                    # pytest suite (unit tests per room + agent + persistence + app smoke tests)
```

The separation is deliberate and enforced by convention: `environments/`,
`agents/`, `training/` and `experiments/` never import `streamlit`, so every
algorithm can be (and is) unit-tested without a browser or a running app.
Only `visualization/` and `ui/` depend on Streamlit/Plotly/Matplotlib.

## 5. Installation

Requires Python 3.11+ (developed and tested on Python 3.13).

```bash
cd pirate_treasure_escape
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

No GPU, database, or external API is required. Training runs entirely on CPU.

## 6. Running locally

```bash
streamlit run app.py
```

Open the URL Streamlit prints (typically `http://localhost:8501`). Use the
sidebar's **Unlock all rooms (academic review)** checkbox to access any room
directly without completing the previous ones.

## 7. Deploying on Streamlit Community Cloud

1. Push this repository to GitHub (the `results/`, `saved_episodes/` and
   `models/` directories are gitignored except for `.gitkeep` placeholders —
   they are recreated automatically at runtime).
2. On [share.streamlit.io](https://share.streamlit.io), create a new app
   pointing at this repo, branch, and `pirate_treasure_escape/app.py` as the
   entry point.
3. No secrets or environment variables are required.

_Deployed app URL: to be updated after deployment._

## 8. Room-by-room reference

Every room follows the same environment API
(`environments/base_environment.py`): `reset(seed)`, `step(action)` →
`(next_state, reward, terminated, truncated, info)`, `get_state()`,
`is_terminal()`, `get_valid_actions()`, `render_state()`. `terminated` is
used **only** for the room's single true exit/harbor; hazards apply a
penalty (and usually reset position) but never end the episode; `truncated`
is used only for the step-limit cutoff.

### Room 1 — Frozen Treasure Cave

| | |
|---|---|
| Algorithm | Value Iteration / Policy Iteration (Dynamic Programming) |
| State space | `(row, column, collected_coins_mask)` on a fixed 10×10 grid |
| Action space | `0=Up, 1=Down, 2=Left, 3=Right` |
| Transition model | **Known.** Normal cell: intended direction, prob. 1.0. Ice cell: intended direction prob. `1-slip_prob` (default 0.70), each perpendicular direction `slip_prob/2` (default 0.15 each). Wall/rock: stays in place. |
| Reward | Exit `+100` (terminal) · ice trap `-8` · unclaimed coin `+5` · invalid move `-2` · otherwise `-1`. (Standalone per event — see the reward-convention note in `environments/frozen_cave.py`.) |
| Terminal state | Reaching the exit only. |
| File / tests | `environments/frozen_cave.py`, `agents/dynamic_programming.py` / `tests/test_room_1.py` |

### Room 2 — Lost Jungle Island

| | |
|---|---|
| Algorithm | SARSA (on-policy TD control) |
| State space | `(row, column, has_key)` — `has_key` marks the one-time shortcut |
| Action space | `0=Up, 1=Down, 2=Left, 3=Right` |
| Transition model | **Unknown to the agent.** Swamp cells slip the same way Room 1's ice does (configurable `slip_prob`, default 0.20); no rocks in this room. |
| Reward | Exit `+100` (terminal) · snake `-25` (resets to start, not terminal) · unclaimed shortcut `+8` (once) · bridge `0` · swamp `-4` · invalid `-2` · otherwise `-1` |
| Terminal state | Reaching the exit only. |
| File / tests | `environments/jungle_island.py`, `agents/sarsa.py` / `tests/test_room_2.py` |

### Room 3 — Cursed Treasure Cave

| | |
|---|---|
| Algorithm | Q-Learning (off-policy TD control) |
| State space | `(pirate_row, pirate_col, ghost_row, ghost_col, collected_diamonds_mask)` |
| Action space | `0=Up, 1=Down, 2=Left, 3=Right` |
| Transition model | **Unknown to the agent.** No slip; the ghost moves randomly / chases / mixes the two, at a configurable speed. Step order: pirate moves (resolves trap/diamond/shortcut/exit) → ghost moves → collision check (covers the "swap" edge case) → reward/state. |
| Reward | Exit `+100` (terminal) · ghost collision `-35` (resets to start, not terminal) · trap `-20` (resets to start, not terminal) · unclaimed diamond `+12` · risky shortcut `+4` (every visit) · invalid `-2` · otherwise `-1` |
| Terminal state | Reaching the exit only. |
| File / tests | `environments/cursed_cave.py`, `agents/q_learning.py` / `tests/test_room_3.py` |

### Room 4 — Escape by Ship

| | |
|---|---|
| Algorithm | Deep Q-Network (DQN) |
| State space | `[x, y, vx, vy]` — `x, y` continuous in `[0, 10]` metres, `vx, vy ∈ {-1, 0, 1}` m/s |
| Action space | 9 actions, each SETTING the velocity vector to one of `{-1,0,1} × {-1,0,1}` |
| Transition model | **Unknown to the agent** (physics simulated at `dt=0.02s`: `x += vx·dt`, `y += vy·dt`), plus a constant sea-current drift and bounded wind turbulence inside a mid-area band. |
| Reward | Harbor `+100` (terminal) · rock `-40` (resets to start, not terminal) · leaving the area `-30` (resets to start, not terminal) · otherwise `-0.02` time cost `+` optional `±0.2` progress shaping |
| Terminal state | Reaching the harbor only. |
| File / tests | `environments/ship_escape.py`, `agents/dqn.py` / `tests/test_room_4.py` |

### Room 5 — Pirate Sea Escape

| | |
|---|---|
| Algorithm | Proximal Policy Optimization (PPO) |
| State space | `[ship_x, ship_y, ship_vx, ship_vy]` + up to `max_visible_obstacles` nearest obstacles within `observation_range` (centre-to-centre), each encoded as `[active, rel_x, rel_y, dist, one-hot type(4), rel_vx, rel_vy]`, zero-padded |
| Action space | `0=keep velocity, 1..8=set velocity to one of the 8 compass directions` |
| Transition model | **Unknown, and randomized every episode**: obstacle count/position/type, ship start, harbor, and sea current are all regenerated per episode (feasibility-checked via BFS, retried on failure). |
| Reward | Harbor `+200` (terminal) · obstacle collision `-50` (resets to start, not terminal) · leaving the area `-30` (resets to start, not terminal) · dangerous proximity `-2.5` · one-time safe-avoidance `+0.5` per genuine near-miss · otherwise `-0.02` time cost `+` optional `±0.3` progress shaping |
| Terminal state | Reaching the harbor only. |
| File / tests | `environments/pirate_sea.py`, `agents/ppo.py` / `tests/test_room_5.py` |

## 9. Algorithms

| Room | Algorithm | Key property |
|---|---|---|
| 1 | Value Iteration / Policy Iteration | Model-based; solves the Bellman equation directly using the KNOWN transition model — no environment sampling. |
| 2 | SARSA | On-policy: `Q[s,a] += α(r + γQ[s',a'] − Q[s,a])` where `a'` is the action the behaviour policy ACTUALLY takes next. |
| 3 | Q-Learning | Off-policy: `Q[s,a] += α(r + γ·max_a' Q[s',a'] − Q[s,a])` — bootstraps off the greedy action regardless of what is actually taken next. |
| 4 | DQN | Off-policy, function approximation: a neural network approximates Q(s,a); trained with experience replay and a periodically-synced (hard update) target network. Three ablation variants are implemented (`vanilla`, `replay_only`, `full`). |
| 5 | PPO | On-policy, policy-gradient, actor-critic: a stochastic policy and a value function are trained together with a clipped surrogate objective, GAE advantages, an entropy bonus, and multiple epochs over mini-batches per rollout. |

## 10. Hyperparameters

Every user-controllable hyperparameter is defined with a safe default, a
valid range, and a help tooltip directly in each room's control deck (see
`ui/common_controls.py`'s `param_slider`/`param_int_slider`/`param_select`
helpers, and `config/room_configs.py` for the default dataclasses). A few
representative examples, spanning every room:

- **gamma** (all rooms): importance of future reward relative to immediate reward.
- **alpha** (Rooms 2–3): tabular TD learning-rate step size.
- **epsilon / epsilon decay** (Rooms 2–4): exploration probability and its decay schedule.
- **PPO clip range** (Room 5): limits how far a single policy update can move.
- **GAE lambda** (Room 5): bias/variance tradeoff for advantage estimation.
- **target update frequency** (Room 4): gradient steps between hard syncs of the DQN target network.
- **observation range** (Room 5): maximum centre-to-centre distance at which an obstacle becomes visible.

The full set, room by room, is listed below.

### Optimal Solution Parameters

The tables below list the shipped **default** value of every user-controllable
parameter for every room, exactly as defined in `config/room_configs.py` and
mirrored by each room's control-deck sliders in `ui/room_pages/room_N.py`.
These are the values each room is validated against out of the box, and the
starting point for any further tuning.

#### Room 1 — Frozen Treasure Cave (Value / Policy Iteration)

| Parameter | Default | Range |
|---|---|---|
| Algorithm | Value Iteration | Value Iteration / Policy Iteration |
| Discount factor (gamma) | 0.95 | 0.5 – 0.999 |
| Convergence threshold (theta) | 1e-4 | 1e-6 – 1e-2 |
| Max iterations | 500 | 10 – 1000 |
| Slip probability | 0.30 | 0.0 – 0.9 |
| Number of coins | 3 | 0 – 4 |
| Seed | 42 | 0 – 9999 |

#### Room 2 — Lost Jungle Island (SARSA)

| Parameter | Default | Range |
|---|---|---|
| Learning rate (alpha) | 0.15 | 0.01 – 1.0 |
| Discount factor (gamma) | 0.95 | 0.5 – 0.999 |
| Exploration schedule | Decaying epsilon | Decaying / Constant |
| Epsilon start | 1.0 | 0.0 – 1.0 |
| Epsilon minimum | 0.05 | 0.0 – 0.5 |
| Epsilon decay | 0.995 | 0.90 – 0.9999 |
| Swamp slip probability | 0.20 | 0.0 – 0.9 |
| Number of training episodes | 2000 | 100 – 10000 |
| Max steps per episode | 200 | fixed (not user-adjustable) |
| Seed | 42 | 0 – 9999 |

#### Room 3 — Cursed Treasure Cave (Q-Learning)

| Parameter | Default | Range |
|---|---|---|
| Learning rate (alpha) | 0.15 | 0.1 – 1.0 |
| Discount factor (gamma) | 0.95 | 0.5 – 0.999 |
| Epsilon start | 1.0 | 0.0 – 1.0 |
| Epsilon minimum | 0.05 | 0.0 – 0.5 |
| Epsilon decay | 0.995 | 0.90 – 0.9999 |
| Number of training episodes | 3000 | 100 – 15000 |
| Ghost behaviour | Mixed | Mixed only — see note below |
| Ghost chase probability | 0.6 | 0.4 – 0.75 |
| Ghost speed | 1.0 | 1.0 – 1.5 (narrows dynamically with chase probability) |
| Number of traps | 6 | 0 – 8 |
| Number of diamonds | 3 | 0 – 4 |
| Max steps per episode | 250 | fixed (not user-adjustable) |
| Seed | 42 | 0 – 9999 |

Note: "Random" and "Chase" ghost behaviors are still fully supported by
`environments/cursed_cave.py`, but hidden from the Room 3 UI — they were
measured to make training unreliable across the whole ghost-speed range (see
`ui/room_pages/room_3.py`).

#### Room 4 — Escape by Ship (DQN)

| Parameter | Default | Range |
|---|---|---|
| DQN variant | Full (replay + target network) | Full / Replay only / Vanilla |
| Learning rate | 1e-3 | 1e-4 – 5e-3 |
| Discount factor (gamma) | 0.98 | 0.8 – 0.999 |
| Batch size | 64 | 8 – 256 |
| Replay buffer size | 20000 | 500 – 50000 |
| Target update frequency | 200 | 10 – 1000 |
| Epsilon start | 1.0 | 0.0 – 1.0 |
| Epsilon minimum | 0.05 | 0.0 – 0.5 |
| Epsilon decay | 0.995 | 0.90 – 0.9999 |
| Hidden layer size | 64 | 16 – 256 |
| Number of training episodes | 800 | 50 – 3000 |
| Sea current strength | 0.15 | 0.0 – 0.5 |
| Wind strength | 0.10 | 0.0 – 0.5 |
| Max steps per episode | 700 | 100 – 1200 |
| Progress reward shaping | On | On / Off |
| Seed | 42 | 0 – 9999 |

#### Room 5 — Pirate Sea Escape (PPO)

| Parameter | Default | Range |
|---|---|---|
| Learning rate | 3e-4 | 1e-5 – 3e-3 |
| Discount factor (gamma) | 0.99 | 0.9 – 0.999 |
| GAE lambda | 0.95 | 0.8 – 1.0 |
| PPO clip range | 0.2 | 0.05 – 0.4 |
| Entropy coefficient | 0.01 | 0.0 – 0.05 |
| Value loss coefficient | 0.5 | 0.1 – 1.0 |
| Mini-batch size | 64 | 16 – 512 |
| Rollout length | 2048 | 256 – 4096 |
| Epochs per update | 4 | 1 – 10 |
| Observation range | 4.0 m | 1.0 – 10.0 m |
| Max visible obstacles | 5 | 1 – 10 |
| Number of obstacles | 6 | 0 – 15 |
| Obstacle speed | 0.0 m/s | 0.0 – 1.0 m/s |
| Ship speed multiplier | 2.0× | 0.5 – 3.0× |
| Environment randomness level | 1.0 | 0.0 – 2.0 |
| Number of PPO updates | 150 | 10 – 1000 |
| Max steps per episode | 550 | 100 – 750 |
| Progress reward shaping | On | On / Off |
| Seed | 42 | 0 – 9999 |

## 11. Training and evaluation process

Every learning room supports Train / Pause / Reset / Evaluate / Run-Learned-
Policy / Replay / Export, backed by session-state-persisted agents/environments
so Streamlit's rerun-on-every-interaction model doesn't restart training
accidentally:

- **Tabular rooms (1–3)** train in chunks of episodes (or DP iterations) per
  click, with representative episodes snapshotted at ~5%/50%/100% of the
  training budget for replay.
- **Continuous rooms (4–5)** train in chunks of environment steps (Room 4) or
  one full rollout+update per few clicks (Room 5), since a single episode can
  be hundreds of steps long; the in-progress episode/rollout persists across
  clicks.
- **Evaluation always freezes the policy**: no learning updates happen, and
  action selection is greedy/deterministic unless a caller explicitly asks
  for exploration (`training/evaluator.py::evaluate_policy`). Evaluation
  metrics are always kept in a separate `EvaluationMetrics` object — never
  merged into the training-time `TrainingMetrics` history.
- **Replay always plays back a stored `EpisodeRecord`** (`persistence/episode_store.py`)
  — it never re-simulates a new stochastic episode.

## 12. Controlled experiments (Research Lab)

The "Captain's Analysis Deck" (`ui/research_lab.py`) runs six experiments,
each backed by a real-training `experiments/*.py` module and saved via
`experiments/experiment_runner.py` (config, seed, timestamp, raw metrics,
summary metrics, and a conclusion derived from the measured numbers):

1. **Value Iteration vs Policy Iteration** (`dp_comparison.py`) — convergence time/iterations, value-function difference, effect of slip probability.
2. **Exploration schedule** (`exploration_comparison.py`) — decaying vs constant epsilon SARSA.
3. **SARSA vs Q-Learning** (`sarsa_vs_qlearning.py`) — identical dangerous cave/ghost configuration.
4. **DQN ablation** (`dqn_ablation.py`) — vanilla / replay-only / replay+target.
5. **Observation range** (`observation_range.py`) — one trained PPO policy evaluated at 1/2/4/6/10 metres.
6. **Reward shaping** (`reward_shaping.py`) — terminal-only vs shaped reward on Room 4's DQN.

## 13. Measured results

To be updated after the final controlled experiment run. The Research Lab's
default per-click budgets are intentionally modest (to keep each button
under roughly a minute); a rigorous final pass should increase the episode/
update sliders and re-run each experiment, then paste the resulting
`summary_metrics` and conclusions here. **No numbers are pre-filled — do not
report a target value as an achieved result.** The spec's target criteria to
compare against once measured:

- Rooms 1–3: ≥90% success over 100 evaluation episodes.
- Room 4: ≥85% success on test configurations.
- Room 5: ≥80% success on held-out randomized maps.

## 14. Algorithm comparison table

| Algorithm | Model | On/off-policy | Function approximation | Room |
|---|---|---|---|---|
| Value Iteration / Policy Iteration | Known | n/a (planning) | No (tabular) | 1 |
| SARSA | Unknown | On-policy | No (tabular) | 2 |
| Q-Learning | Unknown | Off-policy | No (tabular) | 3 |
| DQN | Unknown | Off-policy | Yes (neural network) | 4 |
| PPO | Unknown | On-policy | Yes (neural network) | 5 |

## 15. Reproducibility and seeds

Every room exposes a **seed** control. `env.reset(seed=...)` always
reseeds that environment's internal RNG, so an identical seed reproduces an
identical episode (map generation included, for Room 5) — this is directly
unit-tested for every room (`test_reset_with_same_seed_is_reproducible` /
`test_reset_with_same_seed_reproduces_the_same_map`). Every saved run
(`persistence/result_store.py::RunResult`) stores its exact hyperparameters,
map configuration and seed alongside its metrics, so a run can be inspected
or its configuration reused later (a full one-click "Reproduce Run" UI
action is listed under Future Work).

## 16. Limitations

- The Research Lab's default experiment budgets are modest for interactive
  use (see section 13); a fully rigorous run requires increasing the
  sliders and accepting a longer wait.
- Room 4/5's ≥85%/≥80% success targets have not been certified over a full,
  long training run inside this development session — see section 13.
- A rare, transient, self-healing Streamlit frontend rendering artifact can
  briefly appear right after navigating to a page (confirmed harmless via
  direct DOM inspection and the full automated test suite) — see
  `PROJECT_STATUS.md`'s Milestone 8 entry for the full investigation.
- Room 5's observation-range experiment evaluates (does not retrain) one
  policy at each range, which is the cheaper of the two spec-permitted
  interpretations.

## 17. Future work

- Migrate page routing from session-state branching to Streamlit's native
  `st.Page`/`st.navigation` multipage API, which would likely eliminate the
  transient rendering artifact noted above.
- Add a one-click "Reproduce Run" button that reloads a saved run's exact
  configuration into a room's control deck.
- Cache/persist Research Lab experiment results across sessions with a
  comparison table spanning multiple historical runs.
- Extend Room 5's dynamic-obstacle movement (currently simple wall-bounce)
  to more varied enemy-ship/monster behaviour patterns.

## 18. Division of work

_To be filled in by the team before submission._

| Name | Contribution |
|---|---|
| | |

## 19. Demo video

_Placeholder — add a short (2–5 minute) screen-recording link here before submission._

## 20. Links

- GitHub repository: _to be updated_
- Deployed app (Streamlit Community Cloud): _to be updated_

## 21. Defending the code orally

Suggested walkthrough order for an oral defense, from simplest to most
advanced:

1. **`environments/base_environment.py`** — explain the shared `step()` contract
   and the terminated/truncated/hazard-reset convention every room follows.
2. **`environments/frozen_cave.py` + `agents/dynamic_programming.py`** — show
   `transition_model()` (the known model) and how `ValueIterationAgent.step_iteration()`
   performs one Bellman sweep; contrast with `PolicyIterationAgent`'s
   evaluate-then-improve loop.
3. **`agents/sarsa.py` vs `agents/q_learning.py`** — put the two `update()`
   methods side by side; this is the single most important code comparison
   in the whole project (on-policy vs off-policy bootstrap target), and is
   directly unit-tested in `tests/test_room_2.py` /
   `tests/test_room_3.py`.
4. **`environments/cursed_cave.py`** — the documented step order (agent moves
   → ghost moves → collision check) and how the "swap" edge case is handled.
5. **`agents/dqn.py`** — `compute_td_target()` (terminal masking), the replay
   buffer, and how the `variant` flag turns the ablation study on/off.
6. **`agents/ppo.py`** — `RolloutBuffer.compute_gae()` and the clipped
   surrogate objective in `PPOAgent.update()`.
7. **`training/evaluator.py`** — how the SAME evaluation routine works for
   every algorithm (tabular or neural) via the shared `BaseAgent` interface.
8. **`ui/room_pages/room_2.py`** (or any room page) — how Streamlit's
   rerun-per-interaction model is handled safely via `st.session_state`
   (chunked training, Pause/Resume/Reset).
