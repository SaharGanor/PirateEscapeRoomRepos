"""Experiment 2 -- Exploration schedule comparison (Room 2, SARSA).

Trains two SARSA agents from scratch on an identical Lost Jungle Island map
and seed -- one with decaying epsilon, one with constant epsilon -- and
measures learning speed, final success, route safety (snake encounters) and
policy stability.
"""

from __future__ import annotations

import numpy as np

from agents.sarsa import SARSAAgent
from environments.jungle_island import ACTION_NAMES, JungleIslandEnv
from experiments.experiment_runner import ExperimentResult, new_experiment_id
from training.evaluator import evaluate_policy
from training.metrics import TrainingMetrics
from training.tabular_trainer import run_sarsa_episode


def _train(mode: str, eps_start: float, eps_min: float, eps_decay: float, alpha: float, gamma: float,
           slip_prob: float, num_episodes: int, max_steps: int, seed: int):
    env = JungleIslandEnv(slip_prob=slip_prob, max_steps=max_steps)
    agent = SARSAAgent(n_actions=4, alpha=alpha, gamma=gamma, epsilon_start=eps_start, epsilon_min=eps_min,
                        epsilon_decay=eps_decay, epsilon_mode=mode, seed=seed, action_names=ACTION_NAMES)
    metrics = TrainingMetrics()
    for i in range(num_episodes):
        res = run_sarsa_episode(env, agent, max_steps=max_steps, train=True, seed=None)
        metrics.add_episode(i, res["total_reward"], res["steps"], res["terminated"], agent.epsilon,
                             snake_encounters=res["snake_encounters"])
    eval_metrics = evaluate_policy(env, agent, num_episodes=100, base_seed=9000, explore=False)
    return metrics, eval_metrics


def run(
    alpha: float = 0.15,
    gamma: float = 0.95,
    slip_prob: float = 0.20,
    num_episodes: int = 1500,
    max_steps: int = 200,
    seed: int = 42,
) -> ExperimentResult:
    decaying_metrics, decaying_eval = _train("decaying", 1.0, 0.05, 0.995, alpha, gamma, slip_prob, num_episodes, max_steps, seed)
    constant_metrics, constant_eval = _train("constant", 0.3, 0.3, 1.0, alpha, gamma, slip_prob, num_episodes, max_steps, seed)

    decaying_ma = decaying_metrics.moving_average(window=100)
    constant_ma = constant_metrics.moving_average(window=100)
    decaying_first_good = next((i for i, v in enumerate(decaying_ma) if v > 50), None)
    constant_first_good = next((i for i, v in enumerate(constant_ma) if v > 50), None)

    faster = "decaying epsilon" if (decaying_first_good is not None and (constant_first_good is None or decaying_first_good < constant_first_good)) else "constant epsilon"

    conclusion = (
        f"Decaying epsilon reached a 100-episode moving-average reward above 50 at episode "
        f"{decaying_first_good if decaying_first_good is not None else 'never'}; constant epsilon reached it at "
        f"episode {constant_first_good if constant_first_good is not None else 'never'} -- {faster} learned faster "
        f"in this run. Evaluated greedily over 100 episodes: decaying epsilon had success rate "
        f"{decaying_eval.success_rate*100:.1f}% with {decaying_eval.safety_metrics.get('snake', 0.0):.1f} mean snake "
        f"encounters; constant epsilon had success rate {constant_eval.success_rate*100:.1f}% with "
        f"{constant_eval.safety_metrics.get('snake', 0.0):.1f} mean snake encounters."
    )

    result = ExperimentResult(
        experiment_id=new_experiment_id("exp2_exploration_comparison"),
        name="Exploration Schedule Comparison (Room 2, SARSA)",
        config={"alpha": alpha, "gamma": gamma, "slip_prob": slip_prob, "num_episodes": num_episodes, "max_steps": max_steps},
        seed=seed,
        raw_metrics={
            "decaying_reward": decaying_metrics.reward, "constant_reward": constant_metrics.reward,
            "decaying_moving_avg": decaying_ma.tolist(), "constant_moving_avg": constant_ma.tolist(),
        },
        summary_metrics={
            "decaying_success_rate": decaying_eval.success_rate, "constant_success_rate": constant_eval.success_rate,
            "decaying_mean_reward": decaying_eval.mean_reward, "constant_mean_reward": constant_eval.mean_reward,
            "decaying_snake_encounters": decaying_eval.safety_metrics.get("snake", 0.0),
            "constant_snake_encounters": constant_eval.safety_metrics.get("snake", 0.0),
        },
        conclusion=conclusion,
    )
    result.save()
    return result
