"""Room 3 -- Q-Learning: genuine off-policy TD control.

    Q[s, a] += alpha * (reward + gamma * max_a' Q[next_state, a'] - Q[s, a])

The bootstrap uses the GREEDY best next action regardless of which action
the behaviour policy would actually take next -- this is what makes
Q-Learning off-policy, in contrast to SARSA (Room 2 / ``agents/sarsa.py``)
which bootstraps off the action actually selected. The terminal mask is
applied correctly: a terminal transition never bootstraps (no `next_state`
value is added), matching the same rule used by DQN in Room 4.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Tuple

import numpy as np

from agents.base_agent import BaseAgent

State = Tuple[int, ...]


class QLearningAgent(BaseAgent):
    name = "Q-Learning"

    def __init__(
        self,
        n_actions: int = 4,
        alpha: float = 0.15,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        epsilon_mode: str = "decaying",
        seed: int = 42,
        action_names: Dict[int, str] | None = None,
    ) -> None:
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.epsilon_mode = epsilon_mode
        self.action_names = action_names or {i: str(i) for i in range(n_actions)}
        self.rng = np.random.default_rng(seed)
        self.Q: Dict[State, np.ndarray] = defaultdict(lambda: np.zeros(n_actions, dtype=np.float64))

    def select_action(self, state: State, explore: bool = True) -> int:
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))
        q = self.Q[state]
        best_value = q.max()
        best_actions = np.flatnonzero(q == best_value)
        if explore:
            return int(self.rng.choice(best_actions))
        return int(best_actions[0])  # deterministic tie-break for reproducible evaluation

    def update(self, state: State, action: int, reward: float, next_state: State, terminated: bool) -> float:
        """One genuine off-policy Q-Learning update. Returns the TD error."""
        current = self.Q[state][action]
        bootstrap = 0.0 if terminated else self.gamma * self.Q[next_state].max()
        td_target = reward + bootstrap
        td_error = td_target - current
        self.Q[state][action] = current + self.alpha * td_error
        return td_error

    def decay_epsilon(self) -> None:
        if self.epsilon_mode == "decaying":
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def get_action_values(self, state: State) -> Dict[str, float]:
        q = self.Q[state]
        return {self.action_names[a]: float(q[a]) for a in range(self.n_actions)}

    def save(self, path: str) -> None:
        states = list(self.Q.keys())
        state_arr = np.array(states, dtype=np.int32)
        q_values = np.array([self.Q[s] for s in states], dtype=np.float64)
        np.savez(path, states=state_arr, q_values=q_values, epsilon=self.epsilon)

    def load(self, path: str) -> None:
        data = np.load(path)
        for state_row, q in zip(data["states"], data["q_values"]):
            self.Q[tuple(int(x) for x in state_row)] = q.astype(np.float64)
        if "epsilon" in data:
            self.epsilon = float(data["epsilon"])
