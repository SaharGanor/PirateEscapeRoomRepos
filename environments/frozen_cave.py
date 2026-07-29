"""Room 1 -- Frozen Treasure Cave.

A 10x10 grid whose full dynamics (including slip probabilities) are known in
advance -- the pirate has an old, accurate map. This is what makes Dynamic
Programming (Value Iteration / Policy Iteration) applicable: the agent never
needs to sample the environment, it can compute the optimal policy directly
from ``transition_model``.

Reward convention used by this environment (and, for consistency, by Rooms 2
and 3): the reward for a step is the single value tied to what actually
happened, not a sum of a "move cost" plus a "bonus". Landing on the exit
gives +100; landing on a trap gives -8; landing on an unclaimed coin gives
+5; being blocked by a wall/rock gives -2; anything else (including
re-entering an already-collected coin's tile) gives the plain -1 step cost.
When a cell could match more than one category (never happens on this room's
default map, but kept well-defined), the priority is: exit > trap > coin >
regular step.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from config.defaults import GRID_SIZE
from environments.base_environment import BaseEnvironment, StepResult

# Actions
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
ACTION_NAMES = {UP: "Up", DOWN: "Down", LEFT: "Left", RIGHT: "Right"}
ACTION_DELTAS = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}
# The two directions perpendicular to a given action, used for ice slipping.
PERPENDICULAR = {UP: (LEFT, RIGHT), DOWN: (LEFT, RIGHT), LEFT: (UP, DOWN), RIGHT: (UP, DOWN)}

# Rewards
REWARD_STEP = -1.0
REWARD_INVALID = -2.0
REWARD_COIN = 5.0
REWARD_TRAP = -8.0
REWARD_EXIT = 100.0

START = (0, 0)
EXIT = (9, 9)

# Fixed, hand-designed cave layout (the "old map"). '#'=rock, '~'=slippery ice,
# '.'=normal floor. Start and exit are handled separately from this terrain.
_LAYOUT = [
    "S..#~~....",
    ".#.#~~.#..",
    ".#..~~.#..",
    ".##.......",
    "....##....",
    ".#..##....",
    ".#........",
    "..#.#.~~#.",
    "....#.~~..",
    ".........G",
]

# Ice traps placed on otherwise-normal floor tiles.
TRAP_POSITIONS: Tuple[Tuple[int, int], ...] = ((5, 7), (7, 5))

# Candidate coin positions; the environment uses the first ``num_coins`` of
# these (kept small so the augmented state space stays practical for DP, per
# spec section 9).
COIN_CANDIDATES: Tuple[Tuple[int, int], ...] = ((2, 9), (7, 9), (4, 1), (0, 9))


class FrozenCaveEnv(BaseEnvironment):
    """Room 1: known-model grid world with slippery ice, rocks, coins, traps."""

    name = "Frozen Treasure Cave"
    n_actions = 4

    def __init__(
        self,
        slip_prob: float = 0.30,
        num_coins: int = 3,
        max_steps: int = 200,
    ) -> None:
        super().__init__(max_steps=max_steps)
        assert GRID_SIZE == 10, "Room 1 must use a 10x10 grid per the spec."
        assert 0.0 <= slip_prob <= 1.0
        assert 0 <= num_coins <= len(COIN_CANDIDATES)

        self.slip_prob = slip_prob
        self.num_coins = num_coins
        self.coin_positions: Tuple[Tuple[int, int], ...] = COIN_CANDIDATES[:num_coins]

        self.rocks = set()
        self.ice = set()
        for r, row in enumerate(_LAYOUT):
            for c, ch in enumerate(row):
                if ch == "#":
                    self.rocks.add((r, c))
                elif ch == "~":
                    self.ice.add((r, c))
        self.traps = set(TRAP_POSITIONS)
        self.start = START
        self.exit = EXIT

        self._rng = np.random.default_rng()
        self.row = self.start[0]
        self.col = self.start[1]
        self.collected_mask = 0
        self.step_count = 0
        self._last_hazard: str | None = None
        self._path: List[Tuple[int, int]] = [self.start]

    # ------------------------------------------------------------------
    # BaseEnvironment API
    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> Tuple[int, int, int]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self._rng_seed = seed
        self.row, self.col = self.start
        self.collected_mask = 0
        self.step_count = 0
        self._last_hazard = None
        self._path = [self.start]
        return self.get_state()

    def step(self, action: int) -> StepResult:
        assert not self.is_terminal(), "step() called after the episode already terminated"
        self.step_count += 1
        self._last_hazard = None

        actual_action = self._sample_actual_direction((self.row, self.col), action)
        next_row, next_col, reward, terminated, next_mask = self._apply_action(
            self.row, self.col, self.collected_mask, actual_action
        )

        self.row, self.col, self.collected_mask = next_row, next_col, next_mask
        self._path.append((self.row, self.col))
        truncated = (not terminated) and self.is_truncated()

        info: Dict[str, Any] = {"intended_action": action, "actual_action": actual_action}
        if self._last_hazard:
            info["hazard"] = self._last_hazard
        return StepResult(self.get_state(), reward, terminated, truncated, info)

    def get_state(self) -> Tuple[int, int, int]:
        return (self.row, self.col, self.collected_mask)

    def is_terminal(self) -> bool:
        return (self.row, self.col) == self.exit

    def get_valid_actions(self, state: Tuple[int, int, int] | None = None) -> List[int]:
        return [UP, DOWN, LEFT, RIGHT]

    def render_state(self) -> Dict[str, Any]:
        cell_types: Dict[Tuple[int, int], str] = {}
        for pos in self.rocks:
            cell_types[pos] = "rock"
        for pos in self.ice:
            cell_types[pos] = "ice"
        for pos in self.traps:
            cell_types[pos] = "trap"
        cell_types[self.start] = "start"
        cell_types[self.exit] = "exit"

        collected = set()
        for i, pos in enumerate(self.coin_positions):
            if self.collected_mask & (1 << i):
                collected.add(pos)
            elif pos not in cell_types:
                cell_types[pos] = "coin"

        return {
            "grid_size": GRID_SIZE,
            "cell_types": cell_types,
            "coin_positions": self.coin_positions,
            "collected_coins": collected,
            "agent_pos": (self.row, self.col),
            "path": list(self._path),
            "start_pos": self.start,
            "exit_pos": self.exit,
        }

    # ------------------------------------------------------------------
    # Known-model API used directly by Value Iteration / Policy Iteration
    # ------------------------------------------------------------------
    def all_states(self) -> List[Tuple[int, int, int]]:
        """Enumerate every reachable (non-rock) state, including every coin
        mask. This is the state space Dynamic Programming sweeps over.
        """
        states = []
        n_masks = 1 << self.num_coins
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                if (r, c) in self.rocks:
                    continue
                for mask in range(n_masks):
                    states.append((r, c, mask))
        return states

    def transition_model(
        self, state: Tuple[int, int, int], action: int
    ) -> List[Tuple[float, Tuple[int, int, int], float, bool]]:
        """Return the FULL distribution over outcomes: a list of
        ``(probability, next_state, reward, terminated)`` tuples that sum to
        probability 1.0. This is the "known model" Dynamic Programming
        relies on -- no sampling involved.
        """
        row, col, mask = state
        if (row, col) == self.exit:
            return [(1.0, state, 0.0, True)]

        outcomes = self._direction_outcomes((row, col), action)
        results = []
        for prob, direction in outcomes:
            nr, nc, reward, terminated, nmask = self._apply_action(row, col, mask, direction)
            results.append((prob, (nr, nc, nmask), reward, terminated))
        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _direction_outcomes(self, pos: Tuple[int, int], action: int) -> List[Tuple[float, int]]:
        """Probability distribution over which direction is ACTUALLY moved,
        given the intended ``action`` and whether ``pos`` is slippery ice.
        """
        if pos in self.ice and self.slip_prob > 0:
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
        self, row: int, col: int, mask: int, direction: int
    ) -> Tuple[int, int, float, bool, int]:
        """Deterministically apply ``direction`` (the ACTUAL direction moved,
        after any slip has already been resolved) from (row, col, mask).
        Returns (next_row, next_col, reward, terminated, next_mask).
        """
        dr, dc = ACTION_DELTAS[direction]
        nr, nc = row + dr, col + dc

        out_of_bounds = not (0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE)
        blocked = out_of_bounds or (not out_of_bounds and (nr, nc) in self.rocks)
        if blocked:
            self._last_hazard = None
            return row, col, REWARD_INVALID, False, mask

        if (nr, nc) == self.exit:
            return nr, nc, REWARD_EXIT, True, mask

        next_mask = mask
        if (nr, nc) in self.traps:
            self._last_hazard = "ice_trap"
            return nr, nc, REWARD_TRAP, False, next_mask
        if (nr, nc) in self.coin_positions:
            coin_idx = self.coin_positions.index((nr, nc))
            if not (mask & (1 << coin_idx)):
                next_mask = mask | (1 << coin_idx)
                return nr, nc, REWARD_COIN, False, next_mask
        return nr, nc, REWARD_STEP, False, next_mask
