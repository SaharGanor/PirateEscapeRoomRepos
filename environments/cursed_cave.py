"""Room 3 -- Cursed Treasure Cave.

Adds a DYNAMIC adversary (a ghost pirate) on top of Room 2's unknown-model
setting, and swaps SARSA for off-policy Q-Learning. There is no ice/swamp
slip mechanic in this room (the spec does not call for one); the only
source of stochasticity the agent must learn to handle is the ghost.

Documented step order (spec section 11):
  1. the pirate's action is applied to its own position (this also resolves
     any trap/diamond/shortcut/exit tile effect and, for a trap, resets the
     pirate to the start -- exactly like a real trap would);
  2. if the pirate reached the exit the episode ends immediately (the ghost
     does not get a chance to move on the terminal transition);
  3. otherwise the ghost moves (random / chase / mixed, at its configured
     speed);
  4. a collision is checked using BOTH the ordinary case (ghost's new cell
     equals the pirate's new cell) and the "swap" edge case (the pirate
     moved into the ghost's old cell while the ghost simultaneously moved
     into the pirate's old cell) -- a collision OVERRIDES whatever tile
     effect the pirate's move produced (e.g. a diamond pickup is voided if
     the ghost catches the pirate on the same step);
  5. the resulting reward and next state are returned.

Reward convention: same standalone rule as Rooms 1-2. Priority when more
than one thing could apply on a single step: exit > ghost collision > trap >
shortcut > diamond (first time) > regular step > invalid move.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from config.defaults import GRID_SIZE
from environments.base_environment import BaseEnvironment, StepResult

UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
ACTION_NAMES = {UP: "Up", DOWN: "Down", LEFT: "Left", RIGHT: "Right"}
ACTION_DELTAS = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}

REWARD_STEP = -1.0
REWARD_INVALID = -2.0
REWARD_DIAMOND = 12.0
REWARD_TRAP = -20.0
REWARD_GHOST = -35.0
REWARD_SHORTCUT = 4.0
REWARD_EXIT = 100.0

START = (0, 0)
EXIT = (9, 9)
GHOST_START = (5, 6)

# A central, ghost-patrolled zone: cutting through it is the "risky shortcut"
# (faster, but close to where the ghost roams). It is rewarded every visit
# (not one-time) -- the ghost's proximity is the natural counterbalance to
# any attempt to loiter there for repeated bonuses.
SHORTCUT_CELLS: Tuple[Tuple[int, int], ...] = ((4, 4), (4, 5), (5, 4), (5, 5))

TRAP_CANDIDATES: Tuple[Tuple[int, int], ...] = (
    (1, 5), (2, 1), (3, 8), (4, 1), (5, 8), (6, 2), (7, 6), (8, 4),
)
DIAMOND_CANDIDATES: Tuple[Tuple[int, int], ...] = ((1, 2), (2, 7), (7, 2), (8, 7))


class CursedCaveEnv(BaseEnvironment):
    """Room 3: unknown-model grid world with diamonds, traps, a risky
    shortcut, and a dynamically moving ghost.
    """

    name = "Cursed Treasure Cave"
    n_actions = 4

    def __init__(
        self,
        num_traps: int = 6,
        num_diamonds: int = 3,
        ghost_mode: str = "mixed",
        ghost_speed: float = 1.0,
        ghost_chase_prob: float = 0.6,
        max_steps: int = 250,
    ) -> None:
        super().__init__(max_steps=max_steps)
        assert ghost_mode in ("random", "chase", "mixed")
        assert 0 <= num_traps <= len(TRAP_CANDIDATES)
        assert 0 <= num_diamonds <= len(DIAMOND_CANDIDATES)
        assert ghost_speed > 0

        self.num_traps = num_traps
        self.num_diamonds = num_diamonds
        self.ghost_mode = ghost_mode
        self.ghost_speed = ghost_speed
        self.ghost_chase_prob = ghost_chase_prob

        self.traps = set(TRAP_CANDIDATES[:num_traps])
        self.diamond_positions = DIAMOND_CANDIDATES[:num_diamonds]
        self.shortcut_cells = set(SHORTCUT_CELLS)
        self.start = START
        self.exit = EXIT
        self.ghost_start = GHOST_START

        self._rng = np.random.default_rng()
        self.pirate_row, self.pirate_col = self.start
        self.ghost_row, self.ghost_col = self.ghost_start
        self.mask = 0
        self.step_count = 0
        self._ghost_accum = 0.0
        self._last_hazard: str | None = None
        self._path: List[Tuple[int, int]] = [self.start]
        self.ghost_collisions = 0
        self.traps_triggered = 0
        self.diamonds_collected = 0
        self.shortcut_uses = 0

    @property
    def effective_chase_prob(self) -> float:
        if self.ghost_mode == "random":
            return 0.0
        if self.ghost_mode == "chase":
            return 1.0
        return self.ghost_chase_prob  # "mixed"

    def reset(self, seed: int | None = None) -> Tuple[int, int, int, int, int]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self._rng_seed = seed
        self.pirate_row, self.pirate_col = self.start
        self.ghost_row, self.ghost_col = self.ghost_start
        self.mask = 0
        self.step_count = 0
        self._ghost_accum = 0.0
        self._last_hazard = None
        self._path = [self.start]
        self.ghost_collisions = 0
        self.traps_triggered = 0
        self.diamonds_collected = 0
        self.shortcut_uses = 0
        return self.get_state()

    def step(self, action: int) -> StepResult:
        assert not self.is_terminal(), "step() called after the episode already terminated"
        self.step_count += 1
        self._last_hazard = None

        old_pirate = (self.pirate_row, self.pirate_col)
        old_ghost = (self.ghost_row, self.ghost_col)

        new_pirate, tile_reward, terminated, next_mask, tile_hazard = self._apply_pirate_move(
            old_pirate, self.mask, action
        )

        if terminated:
            self.pirate_row, self.pirate_col = new_pirate
            self.mask = next_mask
            self._path.append(new_pirate)
            truncated = False
            return StepResult(self.get_state(), tile_reward, True, truncated, {"actual_action": action})

        new_ghost = self._maybe_move_ghost(old_ghost, new_pirate)

        # A collision happens either because the pirate walked straight into
        # where the ghost WAS standing (this alone is a collision -- it does
        # not matter where the ghost subsequently moves), or because the
        # ghost's move landed it on the pirate's new cell. Checking
        # ``new_pirate == old_ghost`` on its own already covers the "swap"
        # edge case (pirate and ghost trading cells on the same step).
        collided = (new_pirate == new_ghost) or (new_pirate == old_ghost)
        if collided:
            self.ghost_collisions += 1
            final_pirate = self.start
            reward = REWARD_GHOST
            final_mask = self.mask  # discard this step's tile effect entirely
            hazard = "ghost"
        else:
            final_pirate = new_pirate
            reward = tile_reward
            final_mask = next_mask
            hazard = tile_hazard

        self.pirate_row, self.pirate_col = final_pirate
        self.ghost_row, self.ghost_col = new_ghost
        self.mask = final_mask
        self._path.append(final_pirate)
        if hazard:
            self._last_hazard = hazard

        truncated = self.is_truncated()
        info: Dict[str, Any] = {"actual_action": action}
        if hazard:
            info["hazard"] = hazard
        return StepResult(self.get_state(), reward, False, truncated, info)

    def get_state(self) -> Tuple[int, int, int, int, int]:
        return (self.pirate_row, self.pirate_col, self.ghost_row, self.ghost_col, self.mask)

    def is_terminal(self) -> bool:
        return (self.pirate_row, self.pirate_col) == self.exit

    def get_valid_actions(self, state=None) -> List[int]:
        return [UP, DOWN, LEFT, RIGHT]

    def render_state(self) -> Dict[str, Any]:
        cell_types: Dict[Tuple[int, int], str] = {}
        for pos in self.traps:
            cell_types[pos] = "trap"
        for pos in self.shortcut_cells:
            cell_types[pos] = "shortcut"
        collected = set()
        for i, pos in enumerate(self.diamond_positions):
            if self.mask & (1 << i):
                collected.add(pos)
            elif pos not in cell_types:
                cell_types[pos] = "diamond"
        cell_types[self.start] = "start"
        cell_types[self.exit] = "exit"

        return {
            "grid_size": GRID_SIZE,
            "cell_types": cell_types,
            "collected_coins": collected,
            "agent_pos": (self.pirate_row, self.pirate_col),
            "path": list(self._path),
            "start_pos": self.start,
            "exit_pos": self.exit,
            "extra_markers": {"ghost": (self.ghost_row, self.ghost_col)},
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _apply_pirate_move(
        self, pos: Tuple[int, int], mask: int, action: int
    ) -> Tuple[Tuple[int, int], float, bool, int, str | None]:
        row, col = pos
        dr, dc = ACTION_DELTAS[action]
        nr, nc = row + dr, col + dc

        if not (0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE):
            return pos, REWARD_INVALID, False, mask, None

        if (nr, nc) == self.exit:
            return (nr, nc), REWARD_EXIT, True, mask, None

        if (nr, nc) in self.traps:
            self.traps_triggered += 1
            return self.start, REWARD_TRAP, False, mask, "trap"

        if (nr, nc) in self.shortcut_cells:
            self.shortcut_uses += 1
            return (nr, nc), REWARD_SHORTCUT, False, mask, None

        if (nr, nc) in self.diamond_positions:
            idx = self.diamond_positions.index((nr, nc))
            if not (mask & (1 << idx)):
                self.diamonds_collected += 1
                return (nr, nc), REWARD_DIAMOND, False, mask | (1 << idx), None

        return (nr, nc), REWARD_STEP, False, mask, None

    def _ghost_step_toward(self, ghost_pos: Tuple[int, int], target_pos: Tuple[int, int]) -> Tuple[int, int]:
        gr, gc = ghost_pos
        tr, tc = target_pos
        candidates = []
        for d in (UP, DOWN, LEFT, RIGHT):
            dr, dc = ACTION_DELTAS[d]
            nr, nc = gr + dr, gc + dc
            if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE:
                candidates.append((abs(nr - tr) + abs(nc - tc), (nr, nc)))
        if not candidates:
            return ghost_pos
        min_dist = min(dist for dist, _ in candidates)
        best = [pos for dist, pos in candidates if dist == min_dist]
        idx = int(self._rng.integers(len(best)))
        return best[idx]

    def _ghost_step_random(self, ghost_pos: Tuple[int, int]) -> Tuple[int, int]:
        gr, gc = ghost_pos
        options = [ghost_pos]
        for d in (UP, DOWN, LEFT, RIGHT):
            dr, dc = ACTION_DELTAS[d]
            nr, nc = gr + dr, gc + dc
            if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE:
                options.append((nr, nc))
        idx = int(self._rng.integers(len(options)))
        return options[idx]

    def _maybe_move_ghost(self, ghost_pos: Tuple[int, int], pirate_pos: Tuple[int, int]) -> Tuple[int, int]:
        self._ghost_accum += self.ghost_speed
        new_pos = ghost_pos
        while self._ghost_accum >= 1.0:
            self._ghost_accum -= 1.0
            if self._rng.random() < self.effective_chase_prob:
                new_pos = self._ghost_step_toward(new_pos, pirate_pos)
            else:
                new_pos = self._ghost_step_random(new_pos)
        return new_pos
