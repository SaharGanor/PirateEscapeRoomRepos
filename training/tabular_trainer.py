"""Episode runners for tabular TD-control agents (SARSA in Room 2,
Q-Learning in Room 3). Kept separate from the Streamlit UI so the exact same
function that trains also gets exercised by the test suite.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from agents.q_learning import QLearningAgent
from agents.sarsa import SARSAAgent
from environments.base_environment import BaseEnvironment


def run_sarsa_episode(
    env: BaseEnvironment,
    agent: SARSAAgent,
    max_steps: int,
    train: bool = True,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Run exactly one episode of genuine on-policy SARSA.

    When ``train`` is True, the agent's Q-table is updated after every step
    using the action ACTUALLY chosen for the next state (on-policy), and
    epsilon decays once at the end of the episode. When ``train`` is False
    (used for periodic "watch the current policy" snapshots), no learning
    happens and actions are still epsilon-greedy so the snapshot reflects
    real training-time behaviour -- true greedy evaluation is a separate
    step done via ``training/evaluator.py`` with ``explore=False``.
    """
    state = env.reset(seed=seed)
    action = agent.select_action(state, explore=train)
    total_reward = 0.0
    steps = 0
    td_errors = []
    terminated = truncated = False

    while not terminated and not truncated and steps < max_steps:
        result = env.step(action)
        next_state = result.next_state
        next_action = agent.select_action(next_state, explore=train)

        if train:
            td_error = agent.update(state, action, result.reward, next_state, next_action, result.terminated)
            td_errors.append(td_error)

        total_reward += result.reward
        steps += 1
        state, action = next_state, next_action
        terminated, truncated = result.terminated, result.truncated

    if train:
        agent.decay_epsilon()

    return {
        "total_reward": total_reward,
        "steps": steps,
        "terminated": terminated,
        "truncated": truncated,
        "mean_abs_td_error": float(np.mean(np.abs(td_errors))) if td_errors else 0.0,
        "epsilon": agent.epsilon,
        "snake_encounters": getattr(env, "snake_encounters", 0),
        "swamp_entries": getattr(env, "swamp_entries", 0),
        "shortcut_used": getattr(env, "shortcut_used", False),
    }


def run_qlearning_episode(
    env: BaseEnvironment,
    agent: QLearningAgent,
    max_steps: int,
    train: bool = True,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Run exactly one episode of genuine off-policy Q-Learning.

    The Bellman target always bootstraps off ``max_a Q[next_state, a]``,
    independent of which action the epsilon-greedy behaviour policy would
    actually pick next -- the defining off-policy property, in contrast to
    ``run_sarsa_episode``.
    """
    state = env.reset(seed=seed)
    total_reward = 0.0
    steps = 0
    td_errors = []
    terminated = truncated = False

    while not terminated and not truncated and steps < max_steps:
        action = agent.select_action(state, explore=train)
        result = env.step(action)

        if train:
            td_error = agent.update(state, action, result.reward, result.next_state, result.terminated)
            td_errors.append(td_error)

        total_reward += result.reward
        steps += 1
        state = result.next_state
        terminated, truncated = result.terminated, result.truncated

    if train:
        agent.decay_epsilon()

    return {
        "total_reward": total_reward,
        "steps": steps,
        "terminated": terminated,
        "truncated": truncated,
        "mean_abs_td_error": float(np.mean(np.abs(td_errors))) if td_errors else 0.0,
        "epsilon": agent.epsilon,
        "ghost_collisions": getattr(env, "ghost_collisions", 0),
        "traps_triggered": getattr(env, "traps_triggered", 0),
        "diamonds_collected": getattr(env, "diamonds_collected", 0),
        "shortcut_uses": getattr(env, "shortcut_uses", 0),
    }
