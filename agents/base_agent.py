"""Shared agent interface used by every algorithm in the project.

Tabular agents (Dynamic Programming, SARSA, Q-Learning) and function
approximation agents (DQN, PPO) all implement this interface so that the
training loops and evaluation code in ``training/`` can treat them
uniformly regardless of the underlying algorithm.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict


class BaseAgent(ABC):
    """Minimal contract shared by all agents.

    ``select_action`` must expose an ``explore`` flag so evaluation code can
    request purely greedy / deterministic behaviour (required by the
    "evaluate without exploration" rule in the spec).
    """

    #: Human readable algorithm name, e.g. "Value Iteration", "SARSA".
    name: str = "BaseAgent"

    @abstractmethod
    def select_action(self, state: Any, explore: bool = True) -> Any:
        """Return an action for ``state``.

        When ``explore`` is False the agent must act greedily /
        deterministically (no epsilon-greedy randomness, no stochastic policy
        sampling) so that policy evaluation is reproducible.
        """

    @abstractmethod
    def get_action_values(self, state: Any) -> Dict[str, float] | None:
        """Return a mapping from a human-readable action label to a scalar
        value (Q-value or action probability) for the given state, used by
        the replay/analysis UI to show "why" the agent chose an action.
        Return ``None`` if not applicable (e.g. a policy with no explicit
        per-action value, though all agents in this project expose one).
        """

    @abstractmethod
    def save(self, path: str) -> None:
        """Persist the learned parameters (Q-table or network weights)."""

    @abstractmethod
    def load(self, path: str) -> None:
        """Restore learned parameters previously written by ``save``."""
