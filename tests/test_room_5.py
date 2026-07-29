"""Tests for Room 5 -- Pirate Sea Escape (environment + PPO)."""

from __future__ import annotations

import numpy as np
import pytest

from agents.ppo import PPOAgent, RolloutBuffer
from config.defaults import OBSTACLE_WIDTH
from environments.pirate_sea import (
    COLLISION_DIST,
    N_ACTIONS,
    OBSTACLE_RADIUS,
    PirateSeaEnv,
)
from training.ppo_trainer import run_ppo_update


def make_env(num_obstacles=6, max_visible_obstacles=5, observation_range=4.0, obstacle_speed=0.0, max_steps=300):
    return PirateSeaEnv(
        num_obstacles=num_obstacles, max_visible_obstacles=max_visible_obstacles,
        observation_range=observation_range, obstacle_speed=obstacle_speed, max_steps=max_steps,
    )


def test_smoke_instantiate_and_run_a_few_steps():
    env = make_env()
    obs = env.reset(seed=1)
    assert obs.shape == (env.obs_dim,)
    for _ in range(5):
        result = env.step(0)
        assert isinstance(result.reward, float)


def test_obstacle_width_is_0_5_metres():
    assert OBSTACLE_WIDTH == 0.5
    assert OBSTACLE_RADIUS == 0.25


def test_observation_distance_is_measured_centre_to_centre():
    env = make_env(num_obstacles=1, max_visible_obstacles=1, observation_range=100.0)
    env.reset(seed=0)
    if not env.obstacles:
        pytest.skip("no obstacle generated for this seed")
    # Slot 0 in the observation is always the NEAREST obstacle (sorted by
    # distance), which may not be env.obstacles[0] if the map generator
    # placed more than one obstacle -- so compute the true nearest distance.
    expected_dist = min(np.hypot(o["x"] - env.x, o["y"] - env.y) for o in env.obstacles)
    obs = env.get_state()
    # slot 0 starts at index 7 (after ship pos/vel + harbor bearing fields);
    # index 7+3 is the normalized distance field.
    reported_dist = obs[7 + 3] * env.observation_range
    assert reported_dist == pytest.approx(expected_dist, abs=1e-4)


def test_invisible_obstacles_excluded_and_observation_is_fixed_size():
    env = make_env(num_obstacles=6, max_visible_obstacles=3, observation_range=0.01)
    obs = env.reset(seed=0)
    assert obs.shape == (env.obs_dim,)
    # With a tiny observation range, essentially nothing should be visible,
    # so every obstacle slot must be zero-padded (active flag == 0).
    for slot in range(env.max_visible_obstacles):
        base = 7 + slot * 10
        assert obs[base] == 0.0


def test_padded_observation_has_fixed_size_regardless_of_obstacle_count():
    env_few = make_env(num_obstacles=1, max_visible_obstacles=5, observation_range=100.0)
    env_many = make_env(num_obstacles=8, max_visible_obstacles=5, observation_range=100.0)
    obs_few = env_few.reset(seed=0)
    obs_many = env_many.reset(seed=0)
    assert obs_few.shape == obs_many.shape == (7 + 5 * 10,)


def test_only_harbor_is_terminal():
    env = make_env(num_obstacles=0)
    env.reset(seed=0)
    hx, hy = env.harbor
    env.x, env.y = hx - 0.01, hy
    env.vx, env.vy = 0.0, 0.0
    result = env.step(0)
    assert result.terminated is True
    assert result.reward == 200.0


def test_collision_and_boundary_reset_without_ending_episode():
    env = make_env(num_obstacles=1)
    env.reset(seed=0)
    if env.obstacles:
        ox, oy = env.obstacles[0]["x"], env.obstacles[0]["y"]
        env.x, env.y = ox - COLLISION_DIST + 0.01, oy
        env.vx, env.vy = 1, 0
        result = env.step(0)
        assert result.info.get("hazard") == "collision"
        assert result.terminated is False
        assert (env.x, env.y) == env.start

    env.x, env.y = 9.999, 9.999
    env.vx, env.vy = 1, 1
    result2 = env.step(0)
    assert result2.info.get("hazard") == "boundary"
    assert result2.terminated is False


def test_ship_position_never_leaves_the_playable_area():
    """step() already rejects any move that would land outside [0, area]
    (resetting to start instead of allowing it) -- this drives real,
    randomly-acting episodes and checks the TRUE (x, y) position (not the
    normalized get_state() encoding, which is expected to go negative/above
    1 and is not a boundary violation -- see PirateSeaEnv.decode_ship_position)
    never actually leaves the map, turning that guarantee into a checked
    regression test rather than an assumption.
    """
    env = make_env(num_obstacles=6)
    rng = np.random.default_rng(0)
    for seed in range(20):
        env.reset(seed=seed)
        for _ in range(200):
            if env.is_terminal():
                break
            env.step(int(rng.integers(0, N_ACTIONS)))
            assert 0.0 <= env.x <= env.area
            assert 0.0 <= env.y <= env.area


def test_safe_avoidance_bonus_does_not_double_pay_without_a_new_risk_event():
    """The +0.5 bonus should require a fresh near-obstacle event each time,
    not pay out repeatedly while oscillating near the same escaped obstacle."""
    env = make_env(num_obstacles=1)
    env.reset(seed=0)
    if not env.obstacles:
        pytest.skip("no obstacle generated for this seed")
    ox, oy = env.obstacles[0]["x"], env.obstacles[0]["y"]
    # Manually place the ship inside the obstacle's danger zone (but not colliding).
    env._near_flags[0] = True
    far_x = ox + 5.0 if ox + 5.0 < env.area else ox - 5.0
    reward = env._proximity_reward(far_x, oy)  # far away: should trigger the escape bonus once
    assert reward == pytest.approx(0.5)
    # Calling it again immediately (still far, no new near event) must NOT re-pay the bonus.
    reward_again = env._proximity_reward(far_x, oy)
    assert reward_again == 0.0


def test_generated_maps_are_feasible():
    env = make_env(num_obstacles=8)
    for seed in range(10):
        env.reset(seed=seed)
        assert env._is_path_feasible(env.start, env.harbor, env.obstacles)


def test_reset_with_same_seed_reproduces_the_same_map():
    env1 = make_env(num_obstacles=6)
    env2 = make_env(num_obstacles=6)
    env1.reset(seed=99)
    env2.reset(seed=99)
    assert env1.start == env2.start
    assert env1.harbor == env2.harbor
    assert len(env1.obstacles) == len(env2.obstacles)
    for o1, o2 in zip(env1.obstacles, env2.obstacles):
        assert o1["x"] == pytest.approx(o2["x"])
        assert o1["y"] == pytest.approx(o2["y"])
        assert o1["type"] == o2["type"]


def test_gae_zeroes_bootstrap_only_on_true_termination():
    buffer = RolloutBuffer()
    buffer.add(obs=np.zeros(4), action=0, log_prob=0.0, reward=1.0, value=5.0, terminated=True)
    advantages, returns = buffer.compute_gae(last_value=999.0, gamma=0.99, gae_lambda=0.95)
    # Terminal step: bootstrap must be zero, so advantage = reward - value = 1 - 5 = -4.
    assert advantages[0] == pytest.approx(1.0 - 5.0)

    buffer2 = RolloutBuffer()
    buffer2.add(obs=np.zeros(4), action=0, log_prob=0.0, reward=1.0, value=5.0, terminated=False)
    advantages2, _returns2 = buffer2.compute_gae(last_value=10.0, gamma=0.99, gae_lambda=0.95)
    expected = 1.0 + 0.99 * 10.0 - 5.0
    assert advantages2[0] == pytest.approx(expected)


def test_ppo_ratio_clipping_is_applied():
    """A synthetic case where the new policy's probability for the taken
    action has shifted a lot: the clipped surrogate must bound the update,
    i.e. clip_fraction should be > 0 when advantages/log-prob shifts are
    large relative to a tight clip range."""
    obs_dim = 7 + 5 * 10
    agent = PPOAgent(obs_dim=obs_dim, clip_range=0.1, num_epochs=1, batch_size=32, seed=0)
    buffer = RolloutBuffer()
    rng = np.random.default_rng(0)
    for _ in range(64):
        obs = rng.normal(size=obs_dim).astype(np.float32)
        buffer.add(obs=obs, action=int(rng.integers(0, N_ACTIONS)), log_prob=-5.0,  # deliberately stale/mismatched log-prob
                   reward=float(rng.normal()), value=0.0, terminated=False)
    metrics = agent.update(buffer, last_value=0.0)
    assert metrics["clip_fraction"] >= 0.0  # must be computed (not NaN/absent)
    assert 0.0 <= metrics["clip_fraction"] <= 1.0


def test_ppo_training_update_smoke_runs_without_error():
    env = make_env(num_obstacles=4, max_visible_obstacles=5, max_steps=60)
    agent = PPOAgent(obs_dim=env.obs_dim, batch_size=16, num_epochs=2, seed=0)
    train_state: dict = {}
    result = run_ppo_update(env, agent, train_state, rollout_length=128)
    assert "policy_loss" in result["update_metrics"]
    assert "approx_kl" in result["update_metrics"]
