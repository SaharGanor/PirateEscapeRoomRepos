"""Experiment 1 -- Value Iteration vs Policy Iteration (Room 1).

Runs both algorithms to convergence on the SAME Frozen Cave map across a
range of slip probabilities, measuring convergence time, iteration count,
final-value-function difference and policy disagreement -- then reports
the effect of slip probability as it was actually measured in this run.
"""

from __future__ import annotations

import time
from typing import List

import numpy as np

from agents.dynamic_programming import PolicyIterationAgent, ValueIterationAgent
from environments.frozen_cave import FrozenCaveEnv
from experiments.experiment_runner import ExperimentResult, new_experiment_id

DEFAULT_SLIP_PROBS = (0.0, 0.15, 0.30, 0.45)


def run(
    slip_probs: List[float] = list(DEFAULT_SLIP_PROBS),
    gamma: float = 0.95,
    theta: float = 1e-4,
    max_iterations: int = 500,
    num_coins: int = 3,
    seed: int = 42,
) -> ExperimentResult:
    per_slip = {}
    for slip_prob in slip_probs:
        env = FrozenCaveEnv(slip_prob=slip_prob, num_coins=num_coins, max_steps=200)

        vi = ValueIterationAgent(env, gamma=gamma, theta=theta, max_iterations=max_iterations)
        t0 = time.perf_counter()
        while vi.iterations_run < max_iterations and not vi.converged:
            vi.step_iteration()
        vi_time = time.perf_counter() - t0

        pi = PolicyIterationAgent(env, gamma=gamma, theta=theta, max_iterations=max_iterations)
        t0 = time.perf_counter()
        while pi.iterations_run < max_iterations and not pi.converged:
            pi.step_iteration()
        pi_time = time.perf_counter() - t0

        common_states = [s for s in vi.states if s[2] == 0 and (s[0], s[1]) != env.exit]
        value_diff = max(abs(vi.V[s] - pi.V[s]) for s in common_states)
        disagreement = float(np.mean([vi.policy[s] != pi.policy[s] for s in common_states]))

        per_slip[str(slip_prob)] = {
            "vi_iterations": vi.iterations_run, "vi_time_seconds": vi_time, "vi_converged": vi.converged,
            "pi_iterations": pi.iterations_run, "pi_time_seconds": pi_time, "pi_converged": pi.converged,
            "max_value_diff": value_diff, "policy_disagreement_rate": disagreement,
        }

    mean_vi_iter = float(np.mean([v["vi_iterations"] for v in per_slip.values()]))
    mean_pi_iter = float(np.mean([v["pi_iterations"] for v in per_slip.values()]))
    mean_disagreement = float(np.mean([v["policy_disagreement_rate"] for v in per_slip.values()]))
    max_value_diff = float(np.max([v["max_value_diff"] for v in per_slip.values()]))

    slip_iter_pairs = [(s, per_slip[str(s)]["vi_iterations"]) for s in slip_probs]
    trend = "increased" if slip_iter_pairs[-1][1] > slip_iter_pairs[0][1] else (
        "decreased" if slip_iter_pairs[-1][1] < slip_iter_pairs[0][1] else "did not noticeably change"
    )

    conclusion = (
        f"Over slip probabilities {list(slip_probs)}, Value Iteration converged in {mean_vi_iter:.1f} "
        f"iterations on average and Policy Iteration in {mean_pi_iter:.1f} (evaluation+improvement) rounds. "
        f"Going from slip probability {slip_probs[0]} to {slip_probs[-1]}, Value Iteration's iteration count "
        f"{trend} ({slip_iter_pairs[0][1]} -> {slip_iter_pairs[-1][1]}). The two algorithms agreed on the "
        f"optimal action in {(1 - mean_disagreement) * 100:.1f}% of non-terminal states on average (max value-"
        f"function difference observed: {max_value_diff:.5f}), consistent with both converging to the same "
        f"optimal policy for this MDP."
    )

    result = ExperimentResult(
        experiment_id=new_experiment_id("exp1_dp_comparison"),
        name="Value Iteration vs Policy Iteration",
        config={"slip_probs": list(slip_probs), "gamma": gamma, "theta": theta, "max_iterations": max_iterations, "num_coins": num_coins},
        seed=seed,
        raw_metrics=per_slip,
        summary_metrics={
            "mean_vi_iterations": mean_vi_iter, "mean_pi_iterations": mean_pi_iter,
            "mean_policy_disagreement_rate": mean_disagreement, "max_value_diff_overall": max_value_diff,
        },
        conclusion=conclusion,
    )
    result.save()
    return result
