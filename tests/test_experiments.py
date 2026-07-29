"""Smoke tests for the Research Lab's six controlled experiments.

Uses small episode/update budgets so the suite stays fast -- these tests
verify the experiments RUN end-to-end and save a real result, not that
they reach any particular performance target (that's what the Research
Lab UI itself is for, with realistic budgets).
"""

from __future__ import annotations

import shutil

from experiments import (
    dp_comparison,
    dqn_ablation,
    exploration_comparison,
    observation_range,
    reward_shaping,
    sarsa_vs_qlearning,
)
from experiments.experiment_runner import EXPERIMENTS_DIR, ExperimentResult


def _cleanup(experiment_id: str) -> None:
    import os
    path = os.path.join(EXPERIMENTS_DIR, experiment_id)
    if os.path.isdir(path):
        shutil.rmtree(path)


def test_dp_comparison_runs_and_saves():
    result = dp_comparison.run(slip_probs=[0.0, 0.3], max_iterations=200)
    try:
        assert result.conclusion
        assert "mean_vi_iterations" in result.summary_metrics
        reloaded = ExperimentResult.load(result.experiment_id)
        assert reloaded.name == result.name
    finally:
        _cleanup(result.experiment_id)


def test_exploration_comparison_runs_and_saves():
    result = exploration_comparison.run(num_episodes=30, max_steps=60)
    try:
        assert result.conclusion
        assert "decaying_success_rate" in result.summary_metrics
    finally:
        _cleanup(result.experiment_id)


def test_sarsa_vs_qlearning_runs_and_saves():
    result = sarsa_vs_qlearning.run(num_episodes=30, max_steps=60)
    try:
        assert result.conclusion
        assert "sarsa_success_rate" in result.summary_metrics
        assert "q_success_rate" in result.summary_metrics
    finally:
        _cleanup(result.experiment_id)


def test_dqn_ablation_runs_and_saves():
    result = dqn_ablation.run(num_episodes=5, max_steps=30)
    try:
        assert result.conclusion
        assert set(result.summary_metrics.keys()) == {"vanilla", "replay_only", "full"}
    finally:
        _cleanup(result.experiment_id)


def test_observation_range_runs_and_saves():
    result = observation_range.run(num_updates=2, rollout_length=128, ranges=[1.0, 10.0], max_steps=30)
    try:
        assert result.conclusion
        assert "1.0" in result.summary_metrics and "10.0" in result.summary_metrics
    finally:
        _cleanup(result.experiment_id)


def test_reward_shaping_runs_and_saves():
    result = reward_shaping.run(num_episodes=5, max_steps=30)
    try:
        assert result.conclusion
        assert "shaped_success_rate" in result.summary_metrics
        assert "unshaped_success_rate" in result.summary_metrics
    finally:
        _cleanup(result.experiment_id)
