"""Experiment 4 -- DQN component ablation (Room 4).

Trains the three genuine variants -- no replay/no target, replay only, and
replay+target -- with identical other hyperparameters, and reports training
stability (reward variance), final success rate and collisions as measured.
"""

from __future__ import annotations

import numpy as np

from agents.dqn import DQNAgent
from environments.ship_escape import ShipEscapeEnv
from experiments.experiment_runner import ExperimentResult, new_experiment_id
from training.dqn_trainer import run_dqn_training_chunk
from training.evaluator import evaluate_policy
from training.metrics import TrainingMetrics

VARIANTS = ("vanilla", "replay_only", "full")


def run(
    num_episodes: int = 150,
    max_steps: int = 200,
    hidden_size: int = 64,
    learning_rate: float = 1e-3,
    gamma: float = 0.98,
    batch_size: int = 64,
    buffer_size: int = 20000,
    target_update_freq: int = 200,
    current_strength: float = 0.15,
    wind_strength: float = 0.10,
    seed: int = 42,
) -> ExperimentResult:
    per_variant = {}
    for variant in VARIANTS:
        env = ShipEscapeEnv(current_strength=current_strength, wind_strength=wind_strength, max_steps=max_steps)
        agent = DQNAgent(variant=variant, hidden_size=hidden_size, learning_rate=learning_rate, gamma=gamma,
                          batch_size=batch_size, buffer_size=buffer_size, target_update_freq=target_update_freq, seed=seed)
        metrics = TrainingMetrics()
        train_state: dict = {}
        safety_cap = num_episodes * max_steps * 3
        steps_done = 0
        while len(metrics.episode) < num_episodes and steps_done < safety_cap:
            chunk = run_dqn_training_chunk(env, agent, train_state, n_steps=1000)
            steps_done += 1000
            for ep in chunk["completed_episodes"]:
                metrics.add_episode(len(metrics.episode) + 1, ep["total_reward"], ep["steps"], ep["terminated"],
                                     epsilon=ep["epsilon"], loss=ep["loss"] if ep["loss"] is not None else float("nan"))
        eval_metrics = evaluate_policy(env, agent, num_episodes=30, base_seed=9500, explore=False)
        reward_variance = float(np.var(metrics.reward[-50:])) if len(metrics.reward) >= 10 else float("nan")
        per_variant[variant] = {
            "reward": metrics.reward, "success_rate": eval_metrics.success_rate,
            "mean_reward": eval_metrics.mean_reward, "mean_steps": eval_metrics.mean_steps,
            "last_50_reward_variance": reward_variance,
        }

    most_stable = min(VARIANTS, key=lambda v: per_variant[v]["last_50_reward_variance"] if not np.isnan(per_variant[v]["last_50_reward_variance"]) else float("inf"))
    best_success = max(VARIANTS, key=lambda v: per_variant[v]["success_rate"])

    conclusion = (
        f"After {num_episodes} training episodes each (identical other hyperparameters): "
        + ", ".join(f"{v}: success={per_variant[v]['success_rate']*100:.1f}%, "
                     f"last-50-episode reward variance={per_variant[v]['last_50_reward_variance']:.2f}" for v in VARIANTS)
        + f". The most stable variant (lowest late-training reward variance) in this run was '{most_stable}'; "
        f"the highest evaluated success rate was achieved by '{best_success}'. This is the measured outcome for "
        f"this configuration and episode budget, not a general claim."
    )

    result = ExperimentResult(
        experiment_id=new_experiment_id("exp4_dqn_ablation"),
        name="DQN Component Ablation (Room 4)",
        config={"num_episodes": num_episodes, "max_steps": max_steps, "hidden_size": hidden_size,
                "learning_rate": learning_rate, "gamma": gamma, "batch_size": batch_size,
                "buffer_size": buffer_size, "target_update_freq": target_update_freq,
                "current_strength": current_strength, "wind_strength": wind_strength},
        seed=seed,
        raw_metrics={v: per_variant[v]["reward"] for v in VARIANTS},
        summary_metrics={v: {k: val for k, val in per_variant[v].items() if k != "reward"} for v in VARIANTS},
        conclusion=conclusion,
    )
    result.save()
    return result
