"""Experiment 3 -- SARSA vs Q-Learning on an identical dangerous cave (Room 3).

Trains both algorithms from scratch with matching map, seed, episode
budget and exploration schedule, then reports safe-vs-risky behaviour as
MEASURED (never assumed) by this run.
"""

from __future__ import annotations

from agents.q_learning import QLearningAgent
from agents.sarsa import SARSAAgent
from environments.cursed_cave import ACTION_NAMES, CursedCaveEnv
from experiments.experiment_runner import ExperimentResult, new_experiment_id
from training.evaluator import evaluate_policy
from training.metrics import TrainingMetrics
from training.tabular_trainer import run_qlearning_episode, run_sarsa_episode


def run(
    alpha: float = 0.15,
    gamma: float = 0.95,
    num_episodes: int = 2000,
    ghost_mode: str = "mixed",
    ghost_speed: float = 1.0,
    ghost_chase_prob: float = 0.6,
    num_traps: int = 6,
    num_diamonds: int = 3,
    max_steps: int = 250,
    seed: int = 42,
) -> ExperimentResult:
    sarsa_env = CursedCaveEnv(num_traps=num_traps, num_diamonds=num_diamonds, ghost_mode=ghost_mode, ghost_speed=ghost_speed, ghost_chase_prob=ghost_chase_prob, max_steps=max_steps)
    sarsa_agent = SARSAAgent(n_actions=4, alpha=alpha, gamma=gamma, seed=seed, action_names=ACTION_NAMES)
    sarsa_metrics = TrainingMetrics()
    for i in range(num_episodes):
        res = run_sarsa_episode(sarsa_env, sarsa_agent, max_steps=max_steps, train=True, seed=None)
        sarsa_metrics.add_episode(i, res["total_reward"], res["steps"], res["terminated"], sarsa_agent.epsilon)
    sarsa_eval = evaluate_policy(sarsa_env, sarsa_agent, num_episodes=100, base_seed=9000, explore=False)

    q_env = CursedCaveEnv(num_traps=num_traps, num_diamonds=num_diamonds, ghost_mode=ghost_mode, ghost_speed=ghost_speed, ghost_chase_prob=ghost_chase_prob, max_steps=max_steps)
    q_agent = QLearningAgent(n_actions=4, alpha=alpha, gamma=gamma, seed=seed, action_names=ACTION_NAMES)
    q_metrics = TrainingMetrics()
    for i in range(num_episodes):
        res = run_qlearning_episode(q_env, q_agent, max_steps=max_steps, train=True, seed=None)
        q_metrics.add_episode(i, res["total_reward"], res["steps"], res["terminated"], q_agent.epsilon)
    q_eval = evaluate_policy(q_env, q_agent, num_episodes=100, base_seed=9000, explore=False)

    sarsa_ghost = sarsa_eval.safety_metrics.get("ghost", 0.0)
    q_ghost = q_eval.safety_metrics.get("ghost", 0.0)
    safer = "SARSA" if sarsa_ghost < q_ghost else ("Q-Learning" if q_ghost < sarsa_ghost else "neither (tied)")
    shorter = "SARSA" if sarsa_eval.mean_steps < q_eval.mean_steps else ("Q-Learning" if q_eval.mean_steps < sarsa_eval.mean_steps else "neither (tied)")

    conclusion = (
        f"Evaluated greedily over 100 episodes on the identical cave/ghost configuration: SARSA had "
        f"{sarsa_ghost:.2f} mean ghost collisions and {sarsa_eval.mean_steps:.1f} mean steps "
        f"(success {sarsa_eval.success_rate*100:.1f}%); Q-Learning had {q_ghost:.2f} mean ghost collisions and "
        f"{q_eval.mean_steps:.1f} mean steps (success {q_eval.success_rate*100:.1f}%). In this run, {safer} had "
        f"fewer ghost collisions and {shorter} took the shorter route on average -- this is the measured result "
        f"for this configuration, not an assumption; the spec's expectation (SARSA safer, Q-Learning more direct) "
        f"may not hold for every hyperparameter/map combination."
    )

    result = ExperimentResult(
        experiment_id=new_experiment_id("exp3_sarsa_vs_qlearning"),
        name="SARSA vs Q-Learning (Room 3, identical dangerous cave)",
        config={"alpha": alpha, "gamma": gamma, "num_episodes": num_episodes, "ghost_mode": ghost_mode,
                "ghost_speed": ghost_speed, "ghost_chase_prob": ghost_chase_prob, "num_traps": num_traps,
                "num_diamonds": num_diamonds, "max_steps": max_steps},
        seed=seed,
        raw_metrics={"sarsa_reward": sarsa_metrics.reward, "q_reward": q_metrics.reward},
        summary_metrics={
            "sarsa_success_rate": sarsa_eval.success_rate, "q_success_rate": q_eval.success_rate,
            "sarsa_mean_steps": sarsa_eval.mean_steps, "q_mean_steps": q_eval.mean_steps,
            "sarsa_ghost_collisions": sarsa_ghost, "q_ghost_collisions": q_ghost,
        },
        conclusion=conclusion,
    )
    result.save()
    return result
