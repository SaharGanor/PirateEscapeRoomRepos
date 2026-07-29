"""Resumable PPO rollout collection + update, one "Train" click = one update.

Each call collects exactly ``rollout_length`` environment steps (persisting
an in-progress episode across calls via ``train_state``, just like
``dqn_trainer.py``), then performs one full PPO update (GAE + clipped
surrogate objective over ``num_epochs`` epochs of mini-batches) using the
just-collected on-policy rollout.
"""

from __future__ import annotations

from typing import Any, Dict, List

from agents.ppo import PPOAgent, RolloutBuffer
from environments.pirate_sea import PirateSeaEnv


def run_ppo_update(
    env: PirateSeaEnv, agent: PPOAgent, train_state: Dict[str, Any], rollout_length: int
) -> Dict[str, Any]:
    if train_state.get("current_obs") is None:
        seed = train_state.get("seed_counter", 2000)
        train_state["current_obs"] = env.reset(seed=seed)
        train_state["seed_counter"] = seed + 1
        train_state["episode_reward"] = 0.0
        train_state["episode_length"] = 0

    buffer = RolloutBuffer()
    obs = train_state["current_obs"]
    completed_episodes: List[Dict[str, Any]] = []

    for _ in range(rollout_length):
        action, log_prob, value = agent.act_with_value(obs, explore=True)
        result = env.step(action)
        buffer.add(obs, action, log_prob, result.reward, value, result.terminated)

        train_state["episode_reward"] += result.reward
        train_state["episode_length"] += 1
        obs = result.next_state

        if result.terminated or result.truncated:
            completed_episodes.append({
                "total_reward": train_state["episode_reward"],
                "steps": train_state["episode_length"],
                "terminated": result.terminated,
                "truncated": result.truncated,
                "collisions": env.collisions,
                "boundary_exits": env.boundary_exits,
            })
            seed = train_state["seed_counter"]
            obs = env.reset(seed=seed)
            train_state["seed_counter"] = seed + 1
            train_state["episode_reward"] = 0.0
            train_state["episode_length"] = 0

    _, _, last_value = agent.act_with_value(obs, explore=False)
    update_metrics = agent.update(buffer, last_value)
    train_state["current_obs"] = obs

    return {"completed_episodes": completed_episodes, "update_metrics": update_metrics}
