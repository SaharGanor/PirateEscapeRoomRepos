"""Room 4 -- Escape by Ship.

Leaves the grid entirely: the ship's position is continuous inside a 10x10
metre area while its velocity along each axis is restricted to the discrete
set {-1, 0, 1} m/s. This is exactly the setting that motivates function
approximation (Room 4 uses a DQN) instead of a Q-table: the state space is
uncountably infinite in (x, y).

State: ``[x, y, vx, vy]`` with x, y in [0, 10] (metres) and
vx, vy in {-1, 0, 1} (m/s). Physics update every ``SIMULATION_DT`` (0.02s)
seconds: ``x_next = x + vx*dt``, ``y_next = y + vy*dt``, plus a small,
BOUNDED disturbance from sea currents (a constant drift) and wind (random
turbulence, active only inside a "wind zone" band across the middle of the
area).

Reward convention (standalone per event, consistent with Rooms 1-3): a
harbor arrival gives +100 standalone; a rock collision gives -40 standalone
and resets the ship to the start; leaving the boundary gives -30 standalone
and resets the ship to the start; otherwise the reward is the per-step time
cost (-0.02) plus, if reward shaping is enabled, +0.2/-0.2 for moving
closer to/farther from the harbor than the previous step. Only reaching the
harbor is terminal.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np

from config.defaults import CONTINUOUS_AREA_SIZE, SIMULATION_DT
from environments.base_environment import BaseEnvironment, StepResult

N_ACTIONS = 9
ACTION_VELOCITIES: Dict[int, Tuple[int, int]] = {
    0: (-1, -1), 1: (-1, 0), 2: (-1, 1),
    3: (0, -1), 4: (0, 0), 5: (0, 1),
    6: (1, -1), 7: (1, 0), 8: (1, 1),
}
ACTION_NAMES = {a: f"v=({vx:+d},{vy:+d})" for a, (vx, vy) in ACTION_VELOCITIES.items()}

REWARD_TIME = -0.02
REWARD_CLOSER = 0.2
REWARD_FARTHER = -0.2
REWARD_ROCK = -40.0
REWARD_BOUNDARY = -30.0
REWARD_HARBOR = 100.0

START = (1.0, 1.0)
HARBOR = (8.5, 8.5)
HARBOR_RADIUS = 0.4
SHIP_RADIUS = 0.15

# Circular rock obstacles (cx, cy, radius), placed off the direct diagonal
# so a feasible path always exists but some maneuvering is required.
ROCKS: Tuple[Tuple[float, float, float], ...] = (
    (4.0, 3.0, 0.6),
    (6.5, 5.5, 0.6),
    (3.0, 6.5, 0.6),
)

# A band across the middle of the area where wind turbulence is active.
WIND_ZONE_Y_RANGE = (4.0, 6.0)


class ShipEscapeEnv(BaseEnvironment):
    """Room 4: continuous-position, discrete-velocity ship navigation."""

    name = "Escape by Ship"
    n_actions = N_ACTIONS

    def __init__(
        self,
        current_strength: float = 0.15,
        wind_strength: float = 0.10,
        max_steps: int = 700,
        reward_shaping: bool = True,
    ) -> None:
        super().__init__(max_steps=max_steps)
        self.current_strength = current_strength
        self.wind_strength = wind_strength
        self.reward_shaping = reward_shaping
        self.start = START
        self.harbor = HARBOR
        self.rocks = ROCKS

        self._rng = np.random.default_rng()
        self.x, self.y = self.start
        self.vx, self.vy = 0, 0
        self.step_count = 0
        self._terminal = False
        self._last_hazard: str | None = None
        self._path: List[Tuple[float, float]] = [self.start]
        self.rock_collisions = 0
        self.boundary_exits = 0

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self._rng_seed = seed
        self.x, self.y = self.start
        self.vx, self.vy = 0, 0
        self.step_count = 0
        self._terminal = False
        self._last_hazard = None
        self._path = [self.start]
        self.rock_collisions = 0
        self.boundary_exits = 0
        return self.get_state()

    def step(self, action: int) -> StepResult:
        assert not self.is_terminal(), "step() called after the episode already terminated"
        self.step_count += 1
        self._last_hazard = None

        vx, vy = ACTION_VELOCITIES[action]
        old_dist = self._distance_to_harbor(self.x, self.y)

        current_dx, current_dy = self.current_strength * SIMULATION_DT, 0.0
        wind_dx = wind_dy = 0.0
        if WIND_ZONE_Y_RANGE[0] <= self.y <= WIND_ZONE_Y_RANGE[1] and self.wind_strength > 0:
            wind_dx = self._rng.uniform(-1.0, 1.0) * self.wind_strength * SIMULATION_DT
            wind_dy = self._rng.uniform(-1.0, 1.0) * self.wind_strength * SIMULATION_DT

        new_x = self.x + vx * SIMULATION_DT + current_dx + wind_dx
        new_y = self.y + vy * SIMULATION_DT + current_dy + wind_dy

        if not (0.0 <= new_x <= CONTINUOUS_AREA_SIZE and 0.0 <= new_y <= CONTINUOUS_AREA_SIZE):
            self.x, self.y = self.start
            self.vx, self.vy = 0, 0
            self.boundary_exits += 1
            self._last_hazard = "boundary"
            reward = REWARD_BOUNDARY
            terminated = False
        elif self._hits_a_rock(new_x, new_y):
            self.x, self.y = self.start
            self.vx, self.vy = 0, 0
            self.rock_collisions += 1
            self._last_hazard = "rock"
            reward = REWARD_ROCK
            terminated = False
        elif self._distance_to_harbor(new_x, new_y) <= HARBOR_RADIUS:
            self.x, self.y = new_x, new_y
            self.vx, self.vy = vx, vy
            reward = REWARD_HARBOR
            terminated = True
        else:
            self.x, self.y = new_x, new_y
            self.vx, self.vy = vx, vy
            reward = REWARD_TIME
            if self.reward_shaping:
                new_dist = self._distance_to_harbor(new_x, new_y)
                reward += REWARD_CLOSER if new_dist < old_dist else REWARD_FARTHER
            terminated = False

        self._terminal = terminated
        self._path.append((self.x, self.y))
        truncated = (not terminated) and self.is_truncated()

        info: Dict[str, Any] = {"actual_action": action}
        if self._last_hazard:
            info["hazard"] = self._last_hazard
        return StepResult(self.get_state(), reward, terminated, truncated, info)

    def get_state(self) -> np.ndarray:
        return np.array([self.x, self.y, self.vx, self.vy], dtype=np.float64)

    def is_terminal(self) -> bool:
        return self._terminal

    def get_valid_actions(self, state=None) -> List[int]:
        return list(range(N_ACTIONS))

    def render_state(self) -> Dict[str, Any]:
        return {
            "area_size": CONTINUOUS_AREA_SIZE,
            "ship_pos": (self.x, self.y),
            "ship_vel": (self.vx, self.vy),
            "start_pos": self.start,
            "harbor_pos": self.harbor,
            "harbor_radius": HARBOR_RADIUS,
            "rocks": self.rocks,
            "wind_zone_y_range": WIND_ZONE_Y_RANGE,
            "path": list(self._path),
        }

    # ------------------------------------------------------------------
    @staticmethod
    def normalize_state(state: np.ndarray) -> np.ndarray:
        """Normalize [x, y, vx, vy] before feeding the neural network:
        positions are scaled to [-1, 1], velocities are already in {-1,0,1}.
        """
        x, y, vx, vy = state
        return np.array([
            (x / CONTINUOUS_AREA_SIZE) * 2 - 1,
            (y / CONTINUOUS_AREA_SIZE) * 2 - 1,
            vx, vy,
        ], dtype=np.float32)

    def _distance_to_harbor(self, x: float, y: float) -> float:
        return math.hypot(x - self.harbor[0], y - self.harbor[1])

    def _hits_a_rock(self, x: float, y: float) -> bool:
        for cx, cy, radius in self.rocks:
            if math.hypot(x - cx, y - cy) <= radius + SHIP_RADIUS:
                return True
        return False
