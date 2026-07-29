"""Room 1 -- Dynamic Programming agents: Value Iteration and Policy Iteration.

Both agents operate on the environment's fully known model
(``env.all_states()`` / ``env.transition_model(state, action)``); neither one
ever calls ``env.step`` or samples anything. This is the defining property of
model-based Dynamic Programming versus the sample-based methods in Rooms 2-3.

Both expose a ``step_iteration()`` method that performs exactly ONE
iteration and returns a scalar delta, so the Streamlit UI can call it in a
loop and update a progress bar / chart after each iteration without
blocking (spec section 7: real-time, incremental training progress).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from agents.base_agent import BaseAgent
from environments.frozen_cave import ACTION_NAMES, FrozenCaveEnv

State = Tuple[int, int, int]


def _is_terminal_state(env: FrozenCaveEnv, state: State) -> bool:
    return (state[0], state[1]) == env.exit


class _TabularModelBasedAgent(BaseAgent):
    """Shared plumbing for Value Iteration and Policy Iteration."""

    def __init__(self, env: FrozenCaveEnv, gamma: float = 0.95, theta: float = 1e-4, max_iterations: int = 500):
        self.env = env
        self.gamma = gamma
        self.theta = theta
        self.max_iterations = max_iterations
        self.states: List[State] = env.all_states()
        self.V: Dict[State, float] = {s: 0.0 for s in self.states}
        self.policy: Dict[State, int] = {s: 0 for s in self.states}
        self.iterations_run: int = 0
        self.converged: bool = False
        self.delta_history: List[float] = []
        self.runtime_seconds: float = 0.0

    def _action_values(self, state: State, V: Dict[State, float]) -> Dict[int, float]:
        q = {}
        for action in self.env.get_valid_actions(state):
            total = 0.0
            for prob, next_state, reward, terminated in self.env.transition_model(state, action):
                bootstrap = 0.0 if terminated else self.gamma * V[next_state]
                total += prob * (reward + bootstrap)
            q[action] = total
        return q

    def select_action(self, state: State, explore: bool = True) -> int:
        # Dynamic Programming yields a single deterministic optimal policy;
        # there is no exploration concept once the model has been solved.
        return self.policy.get(state, 0)

    def get_action_values(self, state: State) -> Dict[str, float]:
        q = self._action_values(state, self.V)
        return {ACTION_NAMES[a]: v for a, v in q.items()}

    def save(self, path: str) -> None:
        rows = np.array([s[0] for s in self.states], dtype=np.int32)
        cols = np.array([s[1] for s in self.states], dtype=np.int32)
        masks = np.array([s[2] for s in self.states], dtype=np.int32)
        values = np.array([self.V[s] for s in self.states], dtype=np.float64)
        actions = np.array([self.policy[s] for s in self.states], dtype=np.int32)
        np.savez(path, rows=rows, cols=cols, masks=masks, values=values, actions=actions)

    def load(self, path: str) -> None:
        data = np.load(path)
        for r, c, m, v, a in zip(data["rows"], data["cols"], data["masks"], data["values"], data["actions"]):
            state = (int(r), int(c), int(m))
            self.V[state] = float(v)
            self.policy[state] = int(a)


class ValueIterationAgent(_TabularModelBasedAgent):
    """Classic synchronous Value Iteration:
    V(s) <- max_a sum_s' P(s'|s,a) [R(s,a,s') + gamma * V(s') * (not terminal)]
    """

    name = "Value Iteration"

    def step_iteration(self) -> float:
        new_V = dict(self.V)
        max_delta = 0.0
        for state in self.states:
            if _is_terminal_state(self.env, state):
                new_V[state] = 0.0
                continue
            q = self._action_values(state, self.V)
            best_action = max(q, key=q.get)
            best_value = q[best_action]
            max_delta = max(max_delta, abs(best_value - self.V[state]))
            new_V[state] = best_value
            self.policy[state] = best_action
        self.V = new_V
        self.iterations_run += 1
        self.delta_history.append(max_delta)
        if max_delta < self.theta:
            self.converged = True
        return max_delta


class PolicyIterationAgent(_TabularModelBasedAgent):
    """Classic Policy Iteration: iterative policy evaluation of the CURRENT
    policy until its value function converges, followed by one greedy policy
    improvement step. One call to ``step_iteration`` performs exactly one
    such (evaluation, improvement) round.
    """

    name = "Policy Iteration"

    def __init__(self, *args, eval_max_iterations: int = 1000, **kwargs):
        super().__init__(*args, **kwargs)
        self.eval_max_iterations = eval_max_iterations
        # Start from an arbitrary but fixed policy (always "Right") so the
        # first improvement step has something concrete to evaluate.
        self.policy = {s: 3 for s in self.states}

    def _policy_evaluation(self) -> float:
        last_delta = 0.0
        for _ in range(self.eval_max_iterations):
            new_V = dict(self.V)
            delta = 0.0
            for state in self.states:
                if _is_terminal_state(self.env, state):
                    new_V[state] = 0.0
                    continue
                action = self.policy[state]
                total = 0.0
                for prob, next_state, reward, terminated in self.env.transition_model(state, action):
                    bootstrap = 0.0 if terminated else self.gamma * self.V[next_state]
                    total += prob * (reward + bootstrap)
                delta = max(delta, abs(total - self.V[state]))
                new_V[state] = total
            self.V = new_V
            last_delta = delta
            if delta < self.theta:
                break
        return last_delta

    def step_iteration(self) -> float:
        eval_delta = self._policy_evaluation()

        policy_stable = True
        for state in self.states:
            if _is_terminal_state(self.env, state):
                continue
            q = self._action_values(state, self.V)
            best_action = max(q, key=q.get)
            if best_action != self.policy[state]:
                policy_stable = False
            self.policy[state] = best_action

        self.iterations_run += 1
        self.delta_history.append(eval_delta)
        self.converged = policy_stable
        return eval_delta
