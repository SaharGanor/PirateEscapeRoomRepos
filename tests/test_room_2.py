"""Tests for Room 2 -- Lost Jungle Island (environment + SARSA)."""

from __future__ import annotations

import numpy as np
import pytest

from agents.sarsa import SARSAAgent
from environments.jungle_island import ACTION_NAMES, DOWN, JungleIslandEnv, RIGHT, UP
from training.tabular_trainer import run_sarsa_episode


def make_env(slip_prob=0.0, max_steps=200):
    return JungleIslandEnv(slip_prob=slip_prob, max_steps=max_steps)


def test_smoke_instantiate_and_run_a_few_steps():
    env = make_env()
    state = env.reset(seed=1)
    assert state == (0, 0, 0)
    for _ in range(5):
        result = env.step(RIGHT)
        assert isinstance(result.reward, float)
        if result.terminated:
            break


def test_snake_encounter_resets_to_start_but_is_not_terminal():
    env = make_env(slip_prob=0.0)
    env.reset(seed=0)
    # Walk directly onto a known snake cell (2, 2): go Down twice, Right twice.
    env.step(DOWN)
    env.step(DOWN)
    result = env.step(RIGHT)  # now at (2,1)
    result = env.step(RIGHT)  # attempt to enter (2,2), a snake cell
    assert result.info.get("hazard") == "snake"
    assert result.terminated is False
    assert env.get_state()[:2] == env.start
    assert result.reward == -25.0
    assert env.snake_encounters == 1


def test_exit_is_the_only_terminal_state():
    env = make_env(slip_prob=0.0)
    env.reset(seed=0)
    # Column 0 (all the way down) then row 9 (all the way right) is hazard-free
    # in this layout, so it is a safe, deterministic route to the exit.
    reached_exit = False
    for _ in range(9):
        result = env.step(DOWN)
        assert not result.terminated
    for _ in range(9):
        result = env.step(RIGHT)
        if result.terminated:
            reached_exit = True
    assert reached_exit
    assert env.get_state()[:2] == env.exit


def test_shortcut_bonus_given_exactly_once():
    env = make_env(slip_prob=0.0)
    state = env.reset(seed=0)
    shortcut_r, shortcut_c = env.shortcut
    # Force the agent next to the shortcut manually via direct field access
    # (test-only shortcut to avoid depending on a long specific action path).
    env.row, env.col = shortcut_r, shortcut_c - 1
    result = env.step(RIGHT)
    assert result.reward == 8.0
    assert env.has_key == 1
    # Re-entering the shortcut tile now gives the plain step reward, not +8 again.
    env.row, env.col = shortcut_r, shortcut_c - 1
    result2 = env.step(RIGHT)
    assert result2.reward != 8.0


def test_sarsa_update_uses_the_next_action_actually_selected():
    """This is the defining property of on-policy SARSA: the bootstrap term
    must use Q[next_state, next_action] for the SPECIFIC next_action passed
    in, not max_a Q[next_state, a]."""
    agent = SARSAAgent(n_actions=4, alpha=0.5, gamma=0.9, epsilon_start=0.0, seed=0)
    s, a, r, s2 = (0, 0, 0), 1, -1.0, (0, 1, 0)
    agent.Q[s2][:] = [10.0, 1.0, 1.0, 1.0]  # action 0 is the max, but we pick action 2
    chosen_next_action = 2
    agent.update(s, a, r, s2, chosen_next_action, terminated=False)
    expected = 0.0 + 0.5 * (r + 0.9 * agent.Q[s2][chosen_next_action] - 0.0)
    assert agent.Q[s][a] == pytest.approx(expected)
    # Confirm it did NOT use the greedy max (that would be Q-Learning's rule).
    wrong_expected = 0.0 + 0.5 * (r + 0.9 * 10.0 - 0.0)
    assert agent.Q[s][a] != pytest.approx(wrong_expected)


def test_epsilon_decay_modes():
    agent_decay = SARSAAgent(epsilon_start=1.0, epsilon_min=0.05, epsilon_decay=0.9, epsilon_mode="decaying", seed=0)
    agent_const = SARSAAgent(epsilon_start=1.0, epsilon_min=0.05, epsilon_decay=0.9, epsilon_mode="constant", seed=0)
    for _ in range(10):
        agent_decay.decay_epsilon()
        agent_const.decay_epsilon()
    assert agent_decay.epsilon < 1.0
    assert agent_const.epsilon == 1.0


def test_greedy_evaluation_is_deterministic_and_reproducible():
    env = make_env(slip_prob=0.0)
    agent = SARSAAgent(seed=0)
    for _ in range(200):
        run_sarsa_episode(env, agent, max_steps=100, train=True, seed=0)

    # Two greedy rollouts with the same seed must produce identical traces.
    def rollout():
        state = env.reset(seed=123)
        states = [state]
        for _ in range(100):
            action = agent.select_action(state, explore=False)
            result = env.step(action)
            state = result.next_state
            states.append(state)
            if result.terminated or result.truncated:
                break
        return states

    trace_1 = rollout()
    trace_2 = rollout()
    assert trace_1 == trace_2


def test_reset_with_same_seed_is_reproducible():
    env1 = make_env(slip_prob=0.3)
    env2 = make_env(slip_prob=0.3)
    env1.reset(seed=7)
    env2.reset(seed=7)
    actions = [UP, RIGHT, DOWN, RIGHT, UP, DOWN, RIGHT, RIGHT]
    trace1 = [env1.step(a).as_tuple() for a in actions]
    trace2 = [env2.step(a).as_tuple() for a in actions]
    assert trace1 == trace2
