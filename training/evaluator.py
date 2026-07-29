"""Shared policy-evaluation routine used by every room.

Evaluation ALWAYS freezes the agent (no learning updates are ever called
here) and defaults to greedy/deterministic action selection. Exploration
during evaluation is only used if a caller explicitly passes
``explore=True`` -- never a silent default (spec section 6 / section 22).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agents.base_agent import BaseAgent
from environments.base_environment import BaseEnvironment
from training.metrics import EvaluationMetrics


def evaluate_policy(
    env: BaseEnvironment,
    agent: BaseAgent,
    num_episodes: int,
    base_seed: int,
    explore: bool = False,
) -> EvaluationMetrics:
    """Run ``num_episodes`` full episodes of ``agent`` acting in ``env`` with
    learning disabled, and return aggregate + per-episode statistics.

    Each episode uses seed ``base_seed + i`` so the evaluation set is fixed
    and reproducible across runs.
    """
    rewards, lengths, successes = [], [], []
    safety_counts: dict[str, int] = {}

    for i in range(num_episodes):
        state = env.reset(seed=base_seed + i)
        total_reward = 0.0
        steps = 0
        terminated = False
        truncated = False
        while not terminated and not truncated:
            action = agent.select_action(state, explore=explore)
            result = env.step(action)
            total_reward += result.reward
            steps += 1
            hazard = result.info.get("hazard") if result.info else None
            if hazard:
                safety_counts[hazard] = safety_counts.get(hazard, 0) + 1
            state = result.next_state
            terminated, truncated = result.terminated, result.truncated

        rewards.append(total_reward)
        lengths.append(steps)
        successes.append(bool(terminated))

    return EvaluationMetrics(
        num_episodes=num_episodes,
        success_rate=float(np.mean(successes)) if successes else 0.0,
        mean_reward=float(np.mean(rewards)) if rewards else 0.0,
        std_reward=float(np.std(rewards)) if rewards else 0.0,
        mean_steps=float(np.mean(lengths)) if lengths else 0.0,
        used_exploration=explore,
        safety_metrics={k: float(v) for k, v in safety_counts.items()},
        per_episode_reward=rewards,
        per_episode_length=lengths,
        per_episode_success=successes,
    )


def collect_episode(
    env: BaseEnvironment,
    agent: BaseAgent,
    seed: int,
    explore: bool = False,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Run one episode and return every field an ``EpisodeRecord`` needs.

    Used both by evaluation-time "run learned policy" visualizations and by
    the training loop when it decides to snapshot an episode for replay.
    """
    state = env.reset(seed=seed)
    states = [state]
    actions: list[Any] = []
    rewards: list[float] = []
    cumulative_rewards: list[float] = []
    action_values: list[dict[str, float] | None] = []
    hazard_events: list[dict[str, Any]] = []
    infos: list[dict[str, Any]] = []

    total = 0.0
    terminated = False
    truncated = False
    step_idx = 0
    while not terminated and not truncated:
        if max_steps is not None and step_idx >= max_steps:
            break
        try:
            action_values.append(agent.get_action_values(state))
        except Exception:
            action_values.append(None)
        action = agent.select_action(state, explore=explore)
        result = env.step(action)
        total += result.reward

        actions.append(action)
        rewards.append(result.reward)
        cumulative_rewards.append(total)
        states.append(result.next_state)
        infos.append(dict(result.info) if result.info else {})
        if result.info and result.info.get("hazard"):
            hazard_events.append({"step": step_idx, "hazard": result.info["hazard"]})

        state = result.next_state
        terminated, truncated = result.terminated, result.truncated
        step_idx += 1

    return {
        "initial_state": states[0],
        "states": states,
        "actions": actions,
        "rewards": rewards,
        "cumulative_rewards": cumulative_rewards,
        "terminated": terminated,
        "truncated": truncated,
        "length": len(actions),
        "action_values": action_values,
        "hazard_events": hazard_events,
        "infos": infos,
    }
