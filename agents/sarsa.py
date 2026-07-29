"""Room 2 -- SARSA: genuine on-policy TD control.

    Q[s, a] += alpha * (reward + gamma * Q[next_state, next_action] - Q[s, a])

The critical property being demonstrated is that the update uses
``next_action`` -- the action ACTUALLY selected by the current
(epsilon-greedy) behaviour policy -- not the greedy max over the next
state's actions (that would be Q-Learning, Room 3). This is why SARSA can
learn to avoid a risky shortcut that an off-policy learner would happily
walk through: it accounts for its own exploratory mistakes.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Tuple

import numpy as np

from agents.base_agent import BaseAgent

State = Tuple[int, int, int]


class SARSAAgent(BaseAgent):
    name = "SARSA"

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
            # Break ties randomly during training (still governed by this
            # agent's own RNG, so a fixed seed reproduces the whole run).
            return int(self.rng.choice(best_actions))
        # Deterministic tie-break during evaluation: always the lowest
        # action index, so greedy evaluation is perfectly reproducible.
        return int(best_actions[0])

    def update(self, state: State, action: int, reward: float, next_state: State, next_action: int, terminated: bool) -> float:
        """One genuine SARSA update. Returns the TD error (useful for logging)."""
        current = self.Q[state][action]
        bootstrap = 0.0 if terminated else self.gamma * self.Q[next_state][next_action]
        td_target = reward + bootstrap
        td_error = td_target - current
        self.Q[state][action] = current + self.alpha * td_error
        return td_error

    def decay_epsilon(self) -> None:
        if self.epsilon_mode == "decaying":
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        # "constant" mode leaves self.epsilon untouched.

    def get_action_values(self, state: State) -> Dict[str, float]:
        q = self.Q[state]
        return {self.action_names[a]: float(q[a]) for a in range(self.n_actions)}

    def save(self, path: str) -> None:
        states = list(self.Q.keys())
        rows = np.array([s[0] for s in states], dtype=np.int32)
        cols = np.array([s[1] for s in states], dtype=np.int32)
        extra = np.array([s[2] if len(s) > 2 else 0 for s in states], dtype=np.int32)
        q_values = np.array([self.Q[s] for s in states], dtype=np.float64)
        np.savez(path, rows=rows, cols=cols, extra=extra, q_values=q_values, epsilon=self.epsilon)

    def load(self, path: str) -> None:
        data = np.load(path)
        for r, c, e, q in zip(data["rows"], data["cols"], data["extra"], data["q_values"]):
            self.Q[(int(r), int(c), int(e))] = q.astype(np.float64)
        if "epsilon" in data:
            self.epsilon = float(data["epsilon"])
