"""Room 2 -- Lost Jungle Island.

Unlike Room 1, the transition model here is NOT exposed to the agent: the
only way to learn is to call ``step`` and observe what happens, which is
exactly what makes SARSA (on-policy TD control) the right tool. The map is
hand-designed (not randomized) so it reliably contains two distinct route
families every time: a short but dangerous path through the middle (close to
snakes) and a longer bridge ring around the edges that is strictly safer
(and, thanks to bridges costing 0 instead of -1, not even much longer in
expected return).

Reward convention (same standalone rule as Room 1 -- see
``environments/frozen_cave.py`` module docstring): the reward for a step is
the single value tied to what actually happened. Priority when a cell could
match more than one category: exit > snake > unclaimed shortcut > bridge >
swamp > regular step.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from config.defaults import GRID_SIZE
from environments.base_environment import BaseEnvironment, StepResult

UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
ACTION_NAMES = {UP: "Up", DOWN: "Down", LEFT: "Left", RIGHT: "Right"}
ACTION_DELTAS = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}
PERPENDICULAR = {UP: (LEFT, RIGHT), DOWN: (LEFT, RIGHT), LEFT: (UP, DOWN), RIGHT: (UP, DOWN)}

REWARD_STEP = -1.0
REWARD_INVALID = -2.0
REWARD_SWAMP = -4.0
REWARD_SNAKE = -25.0
REWARD_BRIDGE = 0.0
REWARD_SHORTCUT = 8.0
REWARD_EXIT = 100.0

START = (0, 0)
EXIT = (9, 9)

# '.'=floor, '~'=swamp (slippery), 'B'=safe bridge. Snakes and the one-time
# shortcut are kept as separate overlays (like Room 1's traps/coins).
_LAYOUT = [
    "S.........",
    ".~~~~~~...",
    "..........",
    ".BBBBBBBB.",
    ".B......B.",
    ".B..K...B.",
    ".B......B.",
    ".BBBBBBBB.",
    "..........",
    ".........G",
][:GRID_SIZE]
# Guard against accidental layout edits breaking the fixed 10x10 shape.
assert len(_LAYOUT) == GRID_SIZE and all(len(row) == GRID_SIZE for row in _LAYOUT)

SNAKE_POSITIONS: Tuple[Tuple[int, int], ...] = ((2, 2), (2, 7), (8, 2), (8, 7))
SHORTCUT_POSITION: Tuple[int, int] = (5, 4)


class JungleIslandEnv(BaseEnvironment):
    """Room 2: unknown-model grid world with swamps, snakes, bridges, a shortcut."""

    name = "Lost Jungle Island"
    n_actions = 4

    def __init__(self, slip_prob: float = 0.20, max_steps: int = 200) -> None:
        super().__init__(max_steps=max_steps)
        assert 0.0 <= slip_prob <= 1.0
        self.slip_prob = slip_prob

        self.swamps = set()
        self.bridges = set()
        for r, row in enumerate(_LAYOUT):
            for c, ch in enumerate(row):
                if ch == "~":
                    self.swamps.add((r, c))
                elif ch == "B":
                    self.bridges.add((r, c))
        self.snakes = set(SNAKE_POSITIONS)
        self.shortcut = SHORTCUT_POSITION
        self.start = START
        self.exit = EXIT

        self._rng = np.random.default_rng()
        self.row, self.col = self.start
        self.has_key = 0
        self.step_count = 0
        self._last_hazard: str | None = None
        self._path: List[Tuple[int, int]] = [self.start]
        self.snake_encounters = 0
        self.swamp_entries = 0
        self.shortcut_used = False

    def reset(self, seed: int | None = None) -> Tuple[int, int, int]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self._rng_seed = seed
        self.row, self.col = self.start
        self.has_key = 0
        self.step_count = 0
        self._last_hazard = None
        self._path = [self.start]
        self.snake_encounters = 0
        self.swamp_entries = 0
        self.shortcut_used = False
        return self.get_state()

    def step(self, action: int) -> StepResult:
        assert not self.is_terminal(), "step() called after the episode already terminated"
        self.step_count += 1
        self._last_hazard = None

        actual_action = self._sample_actual_direction((self.row, self.col), action)
        nr, nc, reward, terminated, next_key = self._apply_action(self.row, self.col, self.has_key, actual_action)

        self.row, self.col, self.has_key = nr, nc, next_key
        self._path.append((self.row, self.col))
        truncated = (not terminated) and self.is_truncated()

        info: Dict[str, Any] = {"intended_action": action, "actual_action": actual_action}
        if self._last_hazard:
            info["hazard"] = self._last_hazard
        return StepResult(self.get_state(), reward, terminated, truncated, info)

    def get_state(self) -> Tuple[int, int, int]:
        return (self.row, self.col, self.has_key)

    def is_terminal(self) -> bool:
        return (self.row, self.col) == self.exit

    def get_valid_actions(self, state: Tuple[int, int, int] | None = None) -> List[int]:
        return [UP, DOWN, LEFT, RIGHT]

    def render_state(self) -> Dict[str, Any]:
        cell_types: Dict[Tuple[int, int], str] = {}
        for pos in self.swamps:
            cell_types[pos] = "swamp"
        for pos in self.bridges:
            cell_types[pos] = "bridge"
        for pos in self.snakes:
            cell_types[pos] = "snake"
        if not self.has_key:
            cell_types[self.shortcut] = "shortcut"
        cell_types[self.start] = "start"
        cell_types[self.exit] = "exit"

        return {
            "grid_size": GRID_SIZE,
            "cell_types": cell_types,
            "agent_pos": (self.row, self.col),
            "path": list(self._path),
            "start_pos": self.start,
            "exit_pos": self.exit,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _direction_outcomes(self, pos: Tuple[int, int], action: int) -> List[Tuple[float, int]]:
        if pos in self.swamps and self.slip_prob > 0:
            perp1, perp2 = PERPENDICULAR[action]
            return [
                (1.0 - self.slip_prob, action),
                (self.slip_prob / 2.0, perp1),
                (self.slip_prob / 2.0, perp2),
            ]
        return [(1.0, action)]

    def _sample_actual_direction(self, pos: Tuple[int, int], action: int) -> int:
        outcomes = self._direction_outcomes(pos, action)
        probs = [p for p, _ in outcomes]
        directions = [d for _, d in outcomes]
        idx = self._rng.choice(len(directions), p=probs)
        return int(directions[idx])

    def _apply_action(
        self, row: int, col: int, has_key: int, direction: int
    ) -> Tuple[int, int, float, bool, int]:
        dr, dc = ACTION_DELTAS[direction]
        nr, nc = row + dr, col + dc

        if not (0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE):
            self._last_hazard = None
            return row, col, REWARD_INVALID, False, has_key

        if (nr, nc) == self.exit:
            return nr, nc, REWARD_EXIT, True, has_key

        if (nr, nc) in self.snakes:
            self._last_hazard = "snake"
            self.snake_encounters += 1
            return self.start[0], self.start[1], REWARD_SNAKE, False, has_key

        if (nr, nc) == self.shortcut and not has_key:
            self.shortcut_used = True
            return nr, nc, REWARD_SHORTCUT, False, 1

        if (nr, nc) in self.bridges:
            return nr, nc, REWARD_BRIDGE, False, has_key

        if (nr, nc) in self.swamps:
            self._last_hazard = "swamp"
            self.swamp_entries += 1
            return nr, nc, REWARD_SWAMP, False, has_key

        return nr, nc, REWARD_STEP, False, has_key
