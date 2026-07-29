"""Shared environment interface for every room in Pirate Treasure Escape.

All five room environments (Rooms 1-5) implement this interface so that the
training, evaluation, replay and UI code can treat them uniformly. The API is
intentionally close to the standard Gymnasium ``reset``/``step`` convention
because that convention is what students are taught in an RL course and is
easy to defend orally.

Design rules enforced across every environment (see project spec section 5):
  * ``terminated=True`` is used ONLY when the agent reaches the room's single
    true exit/harbor. Every room has exactly one terminal condition.
  * Hazards (traps, snakes, ghosts, rocks, obstacles, going out of bounds)
    apply a penalty and typically reset the agent to the start, but they set
    ``terminated=False``. They may set ``info["hazard"] = <name>``.
  * ``truncated=True`` is used ONLY for a step-limit cutoff. It is never a
    substitute terminal state.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

# A state can be a tuple of ints (tabular rooms) or a numpy array (continuous
# rooms). We keep the type loose (Any) at this shared-interface level and let
# each concrete environment document its exact state representation.
State = Any
Action = Any


@dataclass
class StepResult:
    """Container mirroring the Gymnasium ``step`` return tuple.

    Using a dataclass (instead of a bare tuple) makes call sites self
    documenting while still supporting ``next_state, reward, terminated,
    truncated, info = result.as_tuple()`` for code that wants the classic
    5-tuple.
    """

    next_state: State
    reward: float
    terminated: bool
    truncated: bool
    info: Dict[str, Any] = field(default_factory=dict)

    def as_tuple(self) -> Tuple[State, float, bool, bool, Dict[str, Any]]:
        return self.next_state, self.reward, self.terminated, self.truncated, self.info


class BaseEnvironment(ABC):
    """Abstract base class every room environment must implement."""

    #: Human readable room name, overridden by subclasses.
    name: str = "BaseEnvironment"

    #: Number of discrete actions available to the agent.
    n_actions: int = 0

    def __init__(self, max_steps: int = 200) -> None:
        self.max_steps = max_steps
        self.step_count: int = 0
        self._rng_seed: int | None = None

    # ------------------------------------------------------------------
    # Core API every environment must provide
    # ------------------------------------------------------------------
    @abstractmethod
    def reset(self, seed: int | None = None) -> State:
        """Reset the environment to a fresh episode and return the initial state.

        A concrete implementation must seed its internal RNG with ``seed``
        when provided so that episode generation is reproducible.
        """

    @abstractmethod
    def step(self, action: Action) -> StepResult:
        """Advance the environment by one time step given ``action``."""

    @abstractmethod
    def get_state(self) -> State:
        """Return the current state in the environment's documented format."""

    @abstractmethod
    def is_terminal(self) -> bool:
        """Whether the current state is the room's unique terminal state."""

    @abstractmethod
    def get_valid_actions(self, state: State | None = None) -> List[Action]:
        """Return the list of actions that are legal from ``state`` (or the
        current state if ``state`` is None). Every room defines all actions as
        selectable; "invalid" moves (into a wall/rock/boundary) are legal to
        attempt but are penalized and keep the agent in place -- they are not
        excluded from this list unless a room's spec says otherwise.
        """

    @abstractmethod
    def render_state(self) -> Dict[str, Any]:
        """Return a lightweight, renderer-agnostic description of the current
        state (positions, hazards, grid contents, etc.) that the
        ``visualization`` package turns into pixels. Keeping this separate
        from Streamlit is required by the project's separation-of-concerns
        rule.
        """

    # ------------------------------------------------------------------
    # Shared helpers available to every subclass
    # ------------------------------------------------------------------
    def is_truncated(self) -> bool:
        """Default step-limit truncation check shared by all rooms."""
        return self.step_count >= self.max_steps
