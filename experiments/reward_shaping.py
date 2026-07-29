"""Experiment 6 -- Reward shaping (Room 4, DQN).

Trains DQN with terminal-reward-only versus terminal-reward-plus-progress-
shaping, using identical other hyperparameters, and measures convergence
speed, final policy quality, success and collisions.
"""

from __future__ import annotations

import numpy as np

from agents.dqn import DQNAgent
from environments.ship_escape import ShipEscapeEnv
from experiments.experiment_runner import ExperimentResult, new_experiment_id
from training.dqn_trainer import run_dqn_training_chunk
from training.evaluator import evaluate_policy
from training.metrics import TrainingMetrics


def _train_one(reward_shaping: bool, num_episodes: int, max_steps: int, seed: int, **agent_kwargs):
    env = ShipEscapeEnv(current_strength=0.15, wind_strength=0.10, max_steps=max_steps, reward_shaping=reward_shaping)
    agent = DQNAgent(variant="full", seed=seed, **agent_kwargs)
    metrics = TrainingMetrics()
    train_state: dict = {}
    steps_done = 0
    safety_cap = num_episodes * max_steps * 3
    while len(metrics.episode) < num_episodes and steps_done < safety_cap:
        chunk = run_dqn_training_chunk(env, agent, train_state, n_steps=1000)
        steps_done += 1000
        for ep in chunk["completed_episodes"]:
            metrics.add_episode(len(metrics.episode) + 1, ep["total_reward"], ep["steps"], ep["terminated"],
                                 epsilon=ep["epsilon"])
    eval_metrics = evaluate_policy(env, agent, num_episodes=30, base_seed=9500, explore=False)
    return metrics, eval_metrics


def run(
    num_episodes: int = 150,
    max_steps: int = 200,
    hidden_size: int = 64,
    seed: int = 42,
) -> ExperimentResult:
    shaped_metrics, shaped_eval = _train_one(True, num_episodes, max_steps, seed, hidden_size=hidden_size)
    unshaped_metrics, unshaped_eval = _train_one(False, num_episodes, max_steps, seed, hidden_size=hidden_size)

    shaped_ma = shaped_metrics.moving_average(window=30)
    unshaped_ma = unshaped_metrics.moving_average(window=30)
    shaped_first_positive = next((i for i, v in enumerate(shaped_ma) if v > -5), None)
    unshaped_first_positive = next((i for i, v in enumerate(unshaped_ma) if v > -5), None)

    faster = "shaped" if (shaped_first_positive is not None and (unshaped_first_positive is None or shaped_first_positive < unshaped_first_positive)) else "terminal-only"

    conclusion = (
        f"Terminal-reward-only training reached success rate {unshaped_eval.success_rate*100:.1f}% "
        f"(mean reward {unshaped_eval.mean_reward:.2f}, collisions {unshaped_eval.safety_metrics.get('rock', 0.0):.1f}); "
        f"progress-shaped training reached {shaped_eval.success_rate*100:.1f}% "
        f"(mean reward {shaped_eval.mean_reward:.2f}, collisions {shaped_eval.safety_metrics.get('rock', 0.0):.1f}), "
        f"both after {num_episodes} episodes. The {faster} variant's moving-average reward crossed -5 earlier in "
        f"training, suggesting {'faster' if faster == 'shaped' else 'comparable or slower'} convergence with shaping "
        f"in this specific run."
    )

    result = ExperimentResult(
        experiment_id=new_experiment_id("exp6_reward_shaping"),
        name="Reward Shaping Comparison (Room 4, DQN)",
        config={"num_episodes": num_episodes, "max_steps": max_steps, "hidden_size": hidden_size},
        seed=seed,
        raw_metrics={"shaped_reward": shaped_metrics.reward, "unshaped_reward": unshaped_metrics.reward},
        summary_metrics={
            "shaped_success_rate": shaped_eval.success_rate, "unshaped_success_rate": unshaped_eval.success_rate,
            "shaped_mean_reward": shaped_eval.mean_reward, "unshaped_mean_reward": unshaped_eval.mean_reward,
            "shaped_collisions": shaped_eval.safety_metrics.get("rock", 0.0),
            "unshaped_collisions": unshaped_eval.safety_metrics.get("rock", 0.0),
        },
        conclusion=conclusion,
    )
    result.save()
    return result
