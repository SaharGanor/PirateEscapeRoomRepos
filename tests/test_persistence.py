"""Tests for the persistence layer (results, episodes) added in Milestone 1."""

from __future__ import annotations

import os
import shutil

from config.defaults import RESULTS_DIR, SAVED_EPISODES_DIR
from persistence.episode_store import EpisodeRecord, list_episodes, load_episode, save_episode
from persistence.result_store import RunResult, list_runs, new_run_id
from training.metrics import EvaluationMetrics, TrainingMetrics

TEST_RUN_PREFIX = "test_room_persistence"


def _cleanup(run_id: str) -> None:
    for base in (RESULTS_DIR, SAVED_EPISODES_DIR):
        path = os.path.join(base, run_id)
        if os.path.isdir(path):
            shutil.rmtree(path)


def test_training_metrics_moving_average_and_success_rate():
    metrics = TrainingMetrics()
    for i in range(10):
        metrics.add_episode(episode=i, reward=float(i), length=10 + i, success=(i % 2 == 0), epsilon=1.0 - i * 0.1)
    ma = metrics.moving_average(window=5)
    assert len(ma) > 0
    success_rate = metrics.rolling_success_rate(window=5)
    assert 0.0 <= success_rate[-1] <= 1.0


def test_run_result_save_and_load_roundtrip():
    run_id = new_run_id("room_1", "value_iteration")
    assert run_id.startswith("room_1_value_iteration_")
    try:
        metrics = TrainingMetrics()
        metrics.add_episode(episode=0, reward=-5.0, length=12, success=True)
        run = RunResult(
            run_id=run_id,
            room="room_1",
            algorithm="value_iteration",
            hyperparameters={"gamma": 0.95, "theta": 1e-4},
            map_config={"grid_size": 10},
            seed=42,
            start_time="2026-01-01T00:00:00Z",
            end_time="2026-01-01T00:01:00Z",
            training_metrics=metrics,
            evaluation_metrics=EvaluationMetrics(num_episodes=5, success_rate=1.0, mean_reward=90.0, mean_steps=12),
        )
        run.save()
        assert run_id in list_runs()

        loaded = RunResult.load(run_id)
        assert loaded.room == "room_1"
        assert loaded.hyperparameters["gamma"] == 0.95
        assert loaded.training_metrics is not None
        assert loaded.training_metrics.reward == [-5.0]

        zip_bytes = run.export_zip_bytes()
        assert len(zip_bytes) > 0
    finally:
        _cleanup(run_id)


def test_episode_record_save_and_load_roundtrip():
    run_id = f"{TEST_RUN_PREFIX}_episode"
    try:
        record = EpisodeRecord(
            episode_number=3,
            seed=7,
            stage="early",
            initial_state=(0, 0),
            states=[(0, 0), (0, 1), (1, 1)],
            actions=[3, 1],
            rewards=[-1.0, 100.0],
            cumulative_rewards=[-1.0, 99.0],
            terminated=True,
            truncated=False,
            length=2,
            epsilon=0.9,
            action_values=[{"Up": 0.1, "Down": 0.2}, None],
        )
        path = save_episode(run_id, record)
        assert os.path.exists(path)
        assert path in list_episodes(run_id)

        loaded = load_episode(path)
        assert loaded.episode_number == 3
        assert loaded.states == [[0, 0], [0, 1], [1, 1]] or loaded.states == [(0, 0), (0, 1), (1, 1)]
        assert loaded.terminated is True
        assert loaded.truncated is False
    finally:
        _cleanup(run_id)
