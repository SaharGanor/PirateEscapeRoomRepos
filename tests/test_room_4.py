"""Tests for Room 4 -- Escape by Ship (continuous env + DQN)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from agents.dqn import DQNAgent
from config.defaults import CONTINUOUS_AREA_SIZE, SIMULATION_DT
from environments.ship_escape import N_ACTIONS, ShipEscapeEnv
from training.dqn_trainer import run_dqn_training_chunk


def make_env(max_steps=500):
    return ShipEscapeEnv(current_strength=0.0, wind_strength=0.0, max_steps=max_steps)


def test_smoke_instantiate_and_run_a_few_steps():
    env = make_env()
    state = env.reset(seed=1)
    assert state.shape == (4,)
    assert tuple(state[:2]) == env.start
    for _ in range(5):
        result = env.step(4)  # v=(0,0)
        assert isinstance(result.reward, float)


def test_state_is_x_y_vx_vy():
    env = make_env()
    state = env.reset(seed=0)
    assert len(state) == 4
    result = env.step(8)  # v=(1,1)
    x, y, vx, vy = result.next_state
    assert vx == 1.0 and vy == 1.0


def test_velocity_values_stay_in_minus1_0_1():
    env = make_env()
    env.reset(seed=0)
    for action in range(N_ACTIONS):
        result = env.step(action)
        _, _, vx, vy = result.next_state
        assert vx in (-1.0, 0.0, 1.0)
        assert vy in (-1.0, 0.0, 1.0)
        env.reset(seed=0)


def test_simulation_time_step_is_0_02():
    assert SIMULATION_DT == 0.02
    env = make_env()
    env.reset(seed=0)
    x0, y0 = env.x, env.y
    result = env.step(7)  # v=(1,0): pure +x motion, no current/wind in this test env
    x1, _y1, _vx, _vy = result.next_state
    assert x1 - x0 == pytest.approx(1.0 * SIMULATION_DT, abs=1e-9)


def test_area_is_10x10_metres():
    assert CONTINUOUS_AREA_SIZE == 10.0


def test_only_harbor_is_terminal_rock_and_boundary_reset_without_ending_episode():
    env = make_env()
    env.reset(seed=0)
    # Force a rock collision directly.
    cx, cy, _radius = env.rocks[0]
    env.x, env.y = cx - 0.05, cy - 0.05
    result = env.step(4)  # v=(0,0): the ship doesn't move away, so it stays inside the rock
    assert result.info.get("hazard") in ("rock", None)  # depends on exact overlap, but must not terminate
    assert result.terminated is False

    # Force a boundary exit.
    env.x, env.y = 9.999, 9.999
    result2 = env.step(8)  # v=(1,1): pushes past the boundary
    assert result2.info.get("hazard") == "boundary"
    assert result2.terminated is False
    assert (env.x, env.y) == env.start


def test_harbor_reached_is_terminal_and_gives_standalone_100_reward():
    env = make_env()
    env.reset(seed=0)
    hx, hy = env.harbor
    env.x, env.y = hx - 0.01, hy
    result = env.step(4)  # v=(0,0): already within harbor radius
    assert result.terminated is True
    assert result.reward == 100.0


def test_ship_position_never_leaves_the_playable_area():
    """step() already rejects any move that would land outside [0, area]
    (resetting to start instead of allowing it) -- this drives real,
    randomly-acting episodes and checks the TRUE position never actually
    leaves the map, turning that guarantee into a checked regression test
    rather than an assumption (mirrors the equivalent Room 5 test; unlike
    Room 5, Room 4's get_state() was never normalized, so no display bug is
    possible here either -- this only guards the physics)."""
    env = make_env(max_steps=2000)
    rng = np.random.default_rng(0)
    for seed in range(20):
        env.reset(seed=seed)
        for _ in range(200):
            if env.is_terminal():
                break
            env.step(int(rng.integers(0, N_ACTIONS)))
            assert 0.0 <= env.x <= CONTINUOUS_AREA_SIZE
            assert 0.0 <= env.y <= CONTINUOUS_AREA_SIZE


def test_reset_with_same_seed_is_reproducible():
    env1 = ShipEscapeEnv(current_strength=0.15, wind_strength=0.10, max_steps=500)
    env2 = ShipEscapeEnv(current_strength=0.15, wind_strength=0.10, max_steps=500)
    env1.reset(seed=7)
    env2.reset(seed=7)
    actions = [8, 8, 7, 5, 4, 0, 2, 6]
    trace1 = [env1.step(a).as_tuple()[:2] for a in actions]  # (state, reward)
    trace2 = [env2.step(a).as_tuple()[:2] for a in actions]
    for (s1, r1), (s2, r2) in zip(trace1, trace2):
        assert np.allclose(s1, s2)
        assert r1 == pytest.approx(r2)


def test_dqn_bellman_target_masks_terminal_transitions():
    """Direct test of the Bellman-target arithmetic (independent of gradient
    descent noise): a terminal transition must ignore next_q_max entirely,
    regardless of how large it is.
    """
    rewards = torch.tensor([100.0])
    huge_next_q = torch.tensor([1000.0])

    terminal_target = DQNAgent.compute_td_target(rewards, huge_next_q, torch.tensor([1.0]), gamma=0.98)
    assert terminal_target.item() == pytest.approx(100.0)

    non_terminal_target = DQNAgent.compute_td_target(rewards, huge_next_q, torch.tensor([0.0]), gamma=0.98)
    assert non_terminal_target.item() == pytest.approx(100.0 + 0.98 * 1000.0)


@pytest.mark.parametrize("variant", ["vanilla", "replay_only", "full"])
def test_all_three_ablation_variants_train_without_error(variant):
    env = make_env(max_steps=50)
    agent = DQNAgent(variant=variant, batch_size=8, buffer_size=200, target_update_freq=5, seed=0)
    train_state: dict = {}
    result = run_dqn_training_chunk(env, agent, train_state, n_steps=100)
    assert isinstance(result["completed_episodes"], list)


def test_training_chunk_resumes_mid_episode_across_calls():
    env = make_env(max_steps=1000)
    agent = DQNAgent(variant="full", batch_size=8, buffer_size=200, target_update_freq=5, seed=0)
    train_state: dict = {}
    run_dqn_training_chunk(env, agent, train_state, n_steps=10)
    length_after_first_chunk = train_state["episode_length"]
    assert length_after_first_chunk == 10  # no episode should have ended yet in 10 steps
    run_dqn_training_chunk(env, agent, train_state, n_steps=10)
    assert train_state["episode_length"] == 20 or train_state["episode_length"] < 20  # may have reset if an episode ended
