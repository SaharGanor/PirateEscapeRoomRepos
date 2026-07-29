"""Experiment 5 -- Observation range (Room 5, PPO).

Trains one PPO agent, then evaluates the SAME trained policy at several
observation ranges (1/2/4/6/10m) to see how much of the ocean the agent
needs to see to perform well and to generalize -- reporting the measured
effect rather than assuming "bigger is better".
"""

from __future__ import annotations

from typing import List

from agents.ppo import PPOAgent
from environments.pirate_sea import PirateSeaEnv
from experiments.experiment_runner import ExperimentResult, new_experiment_id
from training.evaluator import evaluate_policy
from training.ppo_trainer import run_ppo_update

DEFAULT_RANGES = (1.0, 2.0, 4.0, 6.0, 10.0)


def run(
    train_observation_range: float = 4.0,
    ranges: List[float] = list(DEFAULT_RANGES),
    num_updates: int = 40,
    rollout_length: int = 1024,
    num_obstacles: int = 6,
    max_visible_obstacles: int = 5,
    max_steps: int = 200,
    seed: int = 42,
) -> ExperimentResult:
    train_env = PirateSeaEnv(num_obstacles=num_obstacles, max_visible_obstacles=max_visible_obstacles,
                              observation_range=train_observation_range, max_steps=max_steps)
    agent = PPOAgent(obs_dim=train_env.obs_dim, seed=seed)
    train_state: dict = {}
    for _ in range(num_updates):
        run_ppo_update(train_env, agent, train_state, rollout_length=rollout_length)

    per_range = {}
    for r in ranges:
        eval_env = PirateSeaEnv(num_obstacles=num_obstacles, max_visible_obstacles=max_visible_obstacles,
                                 observation_range=r, max_steps=max_steps)
        eval_metrics = evaluate_policy(eval_env, agent, num_episodes=30, base_seed=8000, explore=False)
        per_range[str(r)] = {
            "success_rate": eval_metrics.success_rate, "mean_reward": eval_metrics.mean_reward,
            "mean_steps": eval_metrics.mean_steps, "collisions": eval_metrics.safety_metrics.get("collision", 0.0),
        }

    best_range = max(ranges, key=lambda r: per_range[str(r)]["success_rate"])
    worst_range = min(ranges, key=lambda r: per_range[str(r)]["success_rate"])

    conclusion = (
        f"Trained one PPO policy at observation range {train_observation_range}m for {num_updates} updates, then "
        f"evaluated the SAME frozen policy at ranges {list(ranges)}. Best measured success rate was "
        f"{per_range[str(best_range)]['success_rate']*100:.1f}% at {best_range}m; worst was "
        f"{per_range[str(worst_range)]['success_rate']*100:.1f}% at {worst_range}m. "
        + ("A larger observation range performed best in this run, but this is a measured result for this "
           "configuration, not a general rule -- a range far outside the one trained on can still degrade "
           "performance if the observation distribution shifts too much from training."
           if best_range == max(ranges) else
           "Notably, the largest range did NOT give the best measured result here -- confirming the spec's "
           "warning not to assume larger observation range is always better.")
    )

    result = ExperimentResult(
        experiment_id=new_experiment_id("exp5_observation_range"),
        name="Observation-Range Experiment (Room 5, PPO)",
        config={"train_observation_range": train_observation_range, "ranges": list(ranges), "num_updates": num_updates,
                "rollout_length": rollout_length, "num_obstacles": num_obstacles,
                "max_visible_obstacles": max_visible_obstacles, "max_steps": max_steps},
        seed=seed,
        raw_metrics={},
        summary_metrics=per_range,
        conclusion=conclusion,
    )
    result.save()
    return result
