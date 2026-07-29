"""Step-based, resumable DQN training loop.

Room 4's episodes can be hundreds of steps long (dt=0.02s over a 10x10m
area), so training cannot be chunked "one episode per Streamlit click" the
way the tabular rooms are -- a single episode might not even finish within a
responsive UI click. Instead this module runs a bounded NUMBER OF
ENVIRONMENT STEPS per call and persists the in-progress episode (current
state, accumulated reward/length) in the caller-supplied ``train_state``
dict across calls, so Pause/Resume/repeated-Train-clicks all work correctly
even mid-episode.
"""

from __future__ import annotations

from typing import Any, Dict, List

from agents.dqn import DQNAgent
from environments.ship_escape import ShipEscapeEnv


def run_dqn_training_chunk(
    env: ShipEscapeEnv, agent: DQNAgent, train_state: Dict[str, Any], n_steps: int
) -> Dict[str, List[Any]]:
    if train_state.get("current_state") is None:
        seed = train_state.get("seed_counter", 1000)
        train_state["current_state"] = env.reset(seed=seed)
        train_state["seed_counter"] = seed + 1
        train_state["episode_reward"] = 0.0
        train_state["episode_length"] = 0

    completed_episodes: List[Dict[str, Any]] = []
    losses: List[float] = []
    state = train_state["current_state"]

    for _ in range(n_steps):
        action = agent.select_action(state, explore=True)
        result = env.step(action)
        agent.store_transition(state, action, result.reward, result.next_state, result.terminated)
        loss = agent.train_step()
        if loss is not None:
            losses.append(loss)

        train_state["episode_reward"] += result.reward
        train_state["episode_length"] += 1
        state = result.next_state

        if result.terminated or result.truncated:
            agent.decay_epsilon()
            completed_episodes.append({
                "total_reward": train_state["episode_reward"],
                "steps": train_state["episode_length"],
                "terminated": result.terminated,
                "truncated": result.truncated,
                "rock_collisions": env.rock_collisions,
                "boundary_exits": env.boundary_exits,
                "epsilon": agent.epsilon,
                "loss": agent.last_loss,
                "avg_q": agent.last_avg_q,
            })
            seed = train_state["seed_counter"]
            state = env.reset(seed=seed)
            train_state["seed_counter"] = seed + 1
            train_state["episode_reward"] = 0.0
            train_state["episode_length"] = 0

    train_state["current_state"] = state
    return {"completed_episodes": completed_episodes, "losses": losses}
