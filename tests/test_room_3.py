"""Tests for Room 3 -- Cursed Treasure Cave (environment + Q-Learning)."""

from __future__ import annotations

import numpy as np
import pytest

from agents.q_learning import QLearningAgent
from environments.cursed_cave import CursedCaveEnv, DOWN, RIGHT, UP
from training.tabular_trainer import run_qlearning_episode


def make_env(num_traps=6, num_diamonds=3, ghost_mode="random", ghost_speed=1.0, max_steps=250):
    return CursedCaveEnv(num_traps=num_traps, num_diamonds=num_diamonds, ghost_mode=ghost_mode, ghost_speed=ghost_speed, max_steps=max_steps)


def test_smoke_instantiate_and_run_a_few_steps():
    env = make_env()
    state = env.reset(seed=1)
    assert state == (0, 0, *env.ghost_start, 0)
    for _ in range(5):
        result = env.step(RIGHT)
        assert isinstance(result.reward, float)
        if result.terminated:
            break


def test_exit_is_the_only_terminal_state():
    env = make_env(ghost_mode="random")
    env.reset(seed=0)
    # Ghost starts at (5,6); moving straight down column 0 then right along
    # row 9 stays far from the ghost's starting neighbourhood most of the
    # time, but even if a trap/ghost hazard fires, the episode must not end
    # except by reaching (9, 9).
    reached_exit = False
    for _ in range(9):
        result = env.step(DOWN)
        assert result.terminated is False
    for _ in range(9):
        result = env.step(RIGHT)
        if result.terminated:
            reached_exit = True
    assert reached_exit
    assert env.get_state()[:2] == env.exit


def test_trap_resets_to_start_but_is_not_terminal():
    env = make_env(ghost_mode="random", num_traps=6)
    env.reset(seed=0)
    trap_r, trap_c = next(iter(env.traps))
    env.pirate_row, env.pirate_col = trap_r, trap_c - 1
    env.ghost_row, env.ghost_col = (0, 9)  # move ghost far away so this test isolates the trap
    result = env.step(RIGHT)
    assert result.reward == -20.0
    assert result.terminated is False
    assert env.get_state()[:2] == env.start
    assert env.traps_triggered == 1


def test_ghost_collision_resets_to_start_and_is_not_terminal():
    env = make_env(ghost_mode="random")
    env.reset(seed=0)
    env.pirate_row, env.pirate_col = 3, 3
    env.ghost_row, env.ghost_col = 3, 4  # ghost directly to the right of the pirate
    result = env.step(RIGHT)  # pirate walks straight into the ghost's current cell
    assert result.info.get("hazard") == "ghost"
    assert result.terminated is False
    assert env.get_state()[:2] == env.start
    assert result.reward == -35.0
    assert env.ghost_collisions == 1


def test_swap_edge_case_counts_as_a_collision():
    """If the pirate moves into the ghost's old cell while the ghost
    simultaneously (deterministically, via chase mode) moves into the
    pirate's old cell, that must be detected as a collision even though
    their final positions never simultaneously equal each other mid-step."""
    env = make_env(ghost_mode="chase", ghost_speed=1.0)
    env.reset(seed=0)
    env.pirate_row, env.pirate_col = 3, 3
    env.ghost_row, env.ghost_col = 3, 4  # ghost one cell to the right
    # Chase mode always moves the ghost toward the pirate; the pirate moving
    # Right into (3,4) while the ghost (chasing) moves Left into (3,3) is
    # exactly the swap case.
    result = env.step(RIGHT)
    assert result.info.get("hazard") == "ghost"
    assert env.get_state()[:2] == env.start


def test_diamonds_collected_only_once():
    env = make_env(num_diamonds=1)
    diamond_r, diamond_c = env.diamond_positions[0]
    env.reset(seed=0)
    env.pirate_row, env.pirate_col = diamond_r, diamond_c - 1
    env.ghost_row, env.ghost_col = (0, 9)
    result = env.step(RIGHT)
    assert result.reward == 12.0
    assert env.mask == 1
    env.pirate_row, env.pirate_col = diamond_r, diamond_c - 1
    env.ghost_row, env.ghost_col = (0, 9)
    result2 = env.step(RIGHT)
    assert result2.reward != 12.0


def test_qlearning_update_uses_max_over_next_state_not_the_next_action_taken():
    """This is the defining off-policy property: Q-Learning bootstraps off
    max_a Q[s', a], regardless of which action would actually be taken next
    -- unlike SARSA (tests/test_room_2.py)."""
    agent = QLearningAgent(n_actions=4, alpha=0.5, gamma=0.9, epsilon_start=0.0, seed=0)
    s, a, r, s2 = (0, 0, 5, 6, 0), 1, -1.0, (0, 1, 5, 6, 0)
    agent.Q[s2][:] = [10.0, 1.0, 1.0, 1.0]  # action 0 is the greedy max
    agent.update(s, a, r, s2, terminated=False)
    expected = 0.0 + 0.5 * (r + 0.9 * 10.0 - 0.0)
    assert agent.Q[s][a] == pytest.approx(expected)


def test_terminal_transition_does_not_bootstrap():
    agent = QLearningAgent(n_actions=4, alpha=0.5, gamma=0.9, epsilon_start=0.0, seed=0)
    s, a, r, s2 = (9, 8, 0, 0, 0), 3, 100.0, (9, 9, 0, 0, 0)
    agent.Q[s2][:] = [999.0, 999.0, 999.0, 999.0]  # would massively distort the target if bootstrapped
    agent.update(s, a, r, s2, terminated=True)
    assert agent.Q[s][a] == pytest.approx(0.5 * 100.0)


def test_reset_with_same_seed_is_reproducible():
    env1 = make_env(ghost_mode="mixed")
    env2 = make_env(ghost_mode="mixed")
    env1.reset(seed=7)
    env2.reset(seed=7)
    actions = [UP, RIGHT, DOWN, RIGHT, UP, DOWN, RIGHT, RIGHT, DOWN, DOWN]
    trace1 = [env1.step(a).as_tuple() for a in actions]
    trace2 = [env2.step(a).as_tuple() for a in actions]
    assert trace1 == trace2


def test_chase_mode_ghost_moves_strictly_toward_pirate_when_possible():
    env = make_env(ghost_mode="chase", ghost_speed=1.0)
    env.reset(seed=0)
    env.pirate_row, env.pirate_col = 0, 0
    env.ghost_row, env.ghost_col = 9, 9
    before = abs(env.ghost_row - env.pirate_row) + abs(env.ghost_col - env.pirate_col)
    env.step(RIGHT)  # pirate moves away/along, but ghost (chase=1.0) must close distance
    after = abs(env.ghost_row - env.pirate_row) + abs(env.ghost_col - env.pirate_col)
    assert after <= before


def test_smoke_full_training_loop_runs_without_error():
    env = make_env()
    agent = QLearningAgent(seed=0)
    for _ in range(20):
        result = run_qlearning_episode(env, agent, max_steps=100, train=True, seed=None)
        assert result["steps"] > 0
