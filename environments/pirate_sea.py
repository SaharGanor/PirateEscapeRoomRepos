"""Room 5 -- Pirate Sea Escape.

The final, hardest room: a NEW ocean is randomly generated every episode
(obstacle count/positions/types, ship start, harbor, sea current), the ship
only observes obstacles within a configurable range (partial observation),
and the policy is learned with PPO instead of a value-based method. Together
these three things (randomization, partial observation, policy gradient)
are what makes this room require genuine generalization rather than
memorizing one fixed layout.

Observation (fixed size regardless of how many obstacles actually exist):
    [ship_x_norm, ship_y_norm, ship_vx, ship_vy,
     harbor_rel_x_norm, harbor_rel_y_norm, harbor_dist_norm] +
    max_visible_obstacles * [active, rel_x_norm, rel_y_norm, dist_norm,
                             is_rock, is_enemy_ship, is_mine, is_monster,
                             rel_vx_norm, rel_vy_norm]
The nearest ``max_visible_obstacles`` obstacles within ``observation_range``
(measured CENTER TO CENTER) are encoded, sorted by distance; unused slots
are zero-padded, and the leading ``active`` flag disambiguates a real
all-zero-relative-position obstacle from an empty padding slot. The harbor
bearing fields are always present (the harbor position is never occluded by
partial observation) so the agent always has a signal for where to go, even
though its per-episode location is randomized.

Reward convention (standalone per event, as in Rooms 1-4): harbor +200
(terminal), obstacle collision -50 (resets to start), leaving the area -30
(resets to start); otherwise -0.02 time cost, +0.3/-0.3 progress shaping (if
enabled, symmetric so the agent cannot farm reward by oscillating instead of
making net progress), -2.5 while within the "danger zone" of any obstacle
(without colliding), and a ONE-TIME +0.5 "safe avoidance" bonus per genuine
near-miss (ship was in an obstacle's danger zone, then moved clear of it
without colliding) -- an obstacle cannot pay out this bonus again until the
ship re-enters its danger zone, which prevents oscillation-farming.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config.defaults import CONTINUOUS_AREA_SIZE, OBSTACLE_WIDTH, SIMULATION_DT
from environments.base_environment import BaseEnvironment, StepResult

N_ACTIONS = 9
ACTION_NAMES = {
    0: "Keep velocity", 1: "Up", 2: "Down", 3: "Left", 4: "Right",
    5: "Up-Right", 6: "Up-Left", 7: "Down-Right", 8: "Down-Left",
}
ACTION_VECTORS: Dict[int, Tuple[int, int]] = {
    1: (0, 1), 2: (0, -1), 3: (-1, 0), 4: (1, 0),
    5: (1, 1), 6: (-1, 1), 7: (1, -1), 8: (-1, -1),
}

OBSTACLE_TYPES = ("rock", "enemy_ship", "mine", "monster")
OBSTACLE_RADIUS = OBSTACLE_WIDTH / 2.0
SHIP_RADIUS = 0.15
COLLISION_DIST = OBSTACLE_RADIUS + SHIP_RADIUS
DANGER_MARGIN = 0.35
DANGER_DIST = COLLISION_DIST + DANGER_MARGIN

REWARD_TIME = -0.02
REWARD_CLOSER = 0.3
REWARD_FARTHER = -0.3
REWARD_DANGER = -2.5
REWARD_SAFE_AVOIDANCE = 0.5
REWARD_COLLISION = -50.0
REWARD_BOUNDARY = -30.0
REWARD_HARBOR = 200.0

HARBOR_RADIUS = 0.4
MIN_CLEARANCE = 0.9  # minimum centre-to-centre distance obstacles must keep from start/harbor/each other
MAX_MAP_ATTEMPTS = 30
OCCUPANCY_CELL = 0.25  # grid cell size (metres) used only for the BFS feasibility check


class PirateSeaEnv(BaseEnvironment):
    """Room 5: randomized, partially observed, dynamic-obstacle ocean."""

    name = "Pirate Sea Escape"
    n_actions = N_ACTIONS

    def __init__(
        self,
        num_obstacles: int = 6,
        max_visible_obstacles: int = 5,
        observation_range: float = 4.0,
        obstacle_speed: float = 0.0,
        ship_speed: float = 2.0,
        randomness_level: float = 1.0,
        max_steps: int = 550,
        reward_shaping: bool = True,
    ) -> None:
        super().__init__(max_steps=max_steps)
        self.num_obstacles = num_obstacles
        self.max_visible_obstacles = max_visible_obstacles
        self.observation_range = observation_range
        self.obstacle_speed = obstacle_speed
        self.ship_speed = ship_speed
        self.randomness_level = randomness_level
        self.reward_shaping = reward_shaping
        self.area = CONTINUOUS_AREA_SIZE

        self._rng = np.random.default_rng()
        self.start = (1.0, 1.0)
        self.harbor = (9.0, 9.0)
        self.obstacles: List[Dict[str, Any]] = []
        self.current_vec = (0.0, 0.0)
        self.x, self.y = self.start
        self.vx, self.vy = 0.0, 0.0
        self.step_count = 0
        self._terminal = False
        self._last_hazard: Optional[str] = None
        self._near_flags: Dict[int, bool] = {}
        self._path: List[Tuple[float, float]] = [self.start]
        self.collisions = 0
        self.boundary_exits = 0
        self.last_seed_used: Optional[int] = None

    @property
    def obs_dim(self) -> int:
        return 7 + self.max_visible_obstacles * 10

    # ------------------------------------------------------------------
    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self._rng_seed = seed
            self.last_seed_used = seed
        self._generate_map()
        self.x, self.y = self.start
        self.vx, self.vy = 0.0, 0.0
        self.step_count = 0
        self._terminal = False
        self._last_hazard = None
        self._near_flags = {}
        self._path = [self.start]
        self.collisions = 0
        self.boundary_exits = 0
        return self.get_state()

    def step(self, action: int) -> StepResult:
        assert not self.is_terminal(), "step() called after the episode already terminated"
        self.step_count += 1
        self._last_hazard = None

        if action != 0:
            self.vx, self.vy = ACTION_VECTORS[action]
        self._move_obstacles()

        old_dist = self._distance((self.x, self.y), self.harbor)
        new_x = self.x + self.vx * self.ship_speed * SIMULATION_DT + self.current_vec[0] * SIMULATION_DT
        new_y = self.y + self.vy * self.ship_speed * SIMULATION_DT + self.current_vec[1] * SIMULATION_DT

        if not (0.0 <= new_x <= self.area and 0.0 <= new_y <= self.area):
            self._reset_ship_position()
            self.boundary_exits += 1
            self._last_hazard = "boundary"
            reward = REWARD_BOUNDARY
            terminated = False
        elif self._collided_obstacle(new_x, new_y) is not None:
            self._reset_ship_position()
            self.collisions += 1
            self._last_hazard = "collision"
            reward = REWARD_COLLISION
            terminated = False
        elif self._distance((new_x, new_y), self.harbor) <= HARBOR_RADIUS:
            self.x, self.y = new_x, new_y
            reward = REWARD_HARBOR
            terminated = True
        else:
            self.x, self.y = new_x, new_y
            reward = REWARD_TIME
            if self.reward_shaping:
                new_dist = self._distance((new_x, new_y), self.harbor)
                reward += REWARD_CLOSER if new_dist < old_dist else REWARD_FARTHER
            reward += self._proximity_reward(new_x, new_y)
            terminated = False

        self._terminal = terminated
        self._path.append((self.x, self.y))
        truncated = (not terminated) and self.is_truncated()

        info: Dict[str, Any] = {"actual_action": action}
        if self._last_hazard:
            info["hazard"] = self._last_hazard
        return StepResult(self.get_state(), reward, terminated, truncated, info)

    def get_state(self) -> np.ndarray:
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        obs[0] = (self.x / self.area) * 2 - 1
        obs[1] = (self.y / self.area) * 2 - 1
        obs[2] = self.vx
        obs[3] = self.vy
        obs[4] = (self.harbor[0] - self.x) / self.area
        obs[5] = (self.harbor[1] - self.y) / self.area
        obs[6] = self._distance((self.x, self.y), self.harbor) / (self.area * math.sqrt(2))

        visible = self._visible_obstacles_sorted()
        for slot, obstacle in enumerate(visible[: self.max_visible_obstacles]):
            base = 7 + slot * 10
            dist = obstacle["_dist"]
            obs[base + 0] = 1.0  # active
            obs[base + 1] = (obstacle["x"] - self.x) / self.observation_range
            obs[base + 2] = (obstacle["y"] - self.y) / self.observation_range
            obs[base + 3] = dist / self.observation_range
            type_idx = OBSTACLE_TYPES.index(obstacle["type"])
            obs[base + 4 + type_idx] = 1.0
            obs[base + 8] = obstacle["vx"] / max(self.obstacle_speed, 1e-6) if self.obstacle_speed > 0 else 0.0
            obs[base + 9] = obstacle["vy"] / max(self.obstacle_speed, 1e-6) if self.obstacle_speed > 0 else 0.0
        return obs

    def is_terminal(self) -> bool:
        return self._terminal

    @staticmethod
    def decode_ship_position(state: np.ndarray, area: float = CONTINUOUS_AREA_SIZE) -> Tuple[float, float]:
        """Inverse of get_state()'s x/y normalization: state[:2] is stored
        normalized to [-1, 1] (standard practice for network inputs, unlike
        Room 4's ShipEscapeEnv which stores raw metres) -- this recovers the
        real (x, y) position in metres for display/replay purposes.
        """
        return (float(state[0] + 1.0) / 2.0 * area, float(state[1] + 1.0) / 2.0 * area)

    def get_valid_actions(self, state=None) -> List[int]:
        return list(range(N_ACTIONS))

    def render_state(self) -> Dict[str, Any]:
        visible_ids = {id(o) for o in self._visible_obstacles_sorted()}
        obstacles = [
            {"x": o["x"], "y": o["y"], "radius": OBSTACLE_RADIUS, "type": o["type"], "visible": id(o) in visible_ids}
            for o in self.obstacles
        ]
        return {
            "area_size": self.area,
            "ship_pos": (self.x, self.y),
            "start_pos": self.start,
            "harbor_pos": self.harbor,
            "harbor_radius": HARBOR_RADIUS,
            "obstacles": obstacles,
            "path": list(self._path),
            "observation_range": self.observation_range,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def _reset_ship_position(self) -> None:
        self.x, self.y = self.start
        self.vx, self.vy = 0.0, 0.0
        self._near_flags = {}

    def _collided_obstacle(self, x: float, y: float) -> Optional[int]:
        for i, o in enumerate(self.obstacles):
            if self._distance((x, y), (o["x"], o["y"])) <= COLLISION_DIST:
                return i
        return None

    def _proximity_reward(self, x: float, y: float) -> float:
        any_near = False
        escaped = False
        for i, o in enumerate(self.obstacles):
            dist = self._distance((x, y), (o["x"], o["y"]))
            is_near = COLLISION_DIST < dist <= DANGER_DIST
            was_near = self._near_flags.get(i, False)
            if is_near:
                any_near = True
                self._near_flags[i] = True
            elif was_near and dist > DANGER_DIST:
                escaped = True
                self._near_flags[i] = False
        reward = 0.0
        if any_near:
            reward += REWARD_DANGER
        if escaped:
            reward += REWARD_SAFE_AVOIDANCE
        return reward

    def _visible_obstacles_sorted(self) -> List[Dict[str, Any]]:
        visible = []
        for o in self.obstacles:
            dist = self._distance((self.x, self.y), (o["x"], o["y"]))
            if dist <= self.observation_range:
                o = dict(o)
                o["_dist"] = dist
                visible.append(o)
        visible.sort(key=lambda o: o["_dist"])
        return visible

    def _move_obstacles(self) -> None:
        if self.obstacle_speed <= 0:
            return
        for o in self.obstacles:
            nx, ny = o["x"] + o["vx"] * SIMULATION_DT, o["y"] + o["vy"] * SIMULATION_DT
            if not (OBSTACLE_RADIUS <= nx <= self.area - OBSTACLE_RADIUS):
                o["vx"] *= -1
                nx = o["x"] + o["vx"] * SIMULATION_DT
            if not (OBSTACLE_RADIUS <= ny <= self.area - OBSTACLE_RADIUS):
                o["vy"] *= -1
                ny = o["y"] + o["vy"] * SIMULATION_DT
            o["x"], o["y"] = nx, ny

    # ------------------------------------------------------------------
    # Random map generation with a feasibility guarantee
    # ------------------------------------------------------------------
    def _generate_map(self) -> None:
        jitter = 1.5 * self.randomness_level
        for _attempt in range(MAX_MAP_ATTEMPTS):
            start = (
                float(np.clip(1.0 + self._rng.uniform(-0.5, 0.5) * self.randomness_level, 0.3, 2.5)),
                float(np.clip(1.0 + self._rng.uniform(-0.5, 0.5) * self.randomness_level, 0.3, 2.5)),
            )
            harbor = (
                float(np.clip(9.0 + self._rng.uniform(-0.5, 0.5) * self.randomness_level, 7.5, 9.7)),
                float(np.clip(9.0 + self._rng.uniform(-0.5, 0.5) * self.randomness_level, 7.5, 9.7)),
            )
            count_jitter = int(round(self._rng.uniform(-2, 2) * self.randomness_level))
            n_obstacles = max(0, self.num_obstacles + count_jitter)

            obstacles: List[Dict[str, Any]] = []
            ok = True
            for _ in range(n_obstacles):
                placed = False
                for _try in range(50):
                    cx = float(self._rng.uniform(0.5, self.area - 0.5))
                    cy = float(self._rng.uniform(0.5, self.area - 0.5))
                    if self._distance((cx, cy), start) < MIN_CLEARANCE:
                        continue
                    if self._distance((cx, cy), harbor) < MIN_CLEARANCE:
                        continue
                    if any(self._distance((cx, cy), (o["x"], o["y"])) < MIN_CLEARANCE for o in obstacles):
                        continue
                    obs_type = OBSTACLE_TYPES[int(self._rng.integers(0, len(OBSTACLE_TYPES)))]
                    angle = float(self._rng.uniform(0, 2 * math.pi))
                    vx = math.cos(angle) * self.obstacle_speed
                    vy = math.sin(angle) * self.obstacle_speed
                    obstacles.append({"x": cx, "y": cy, "type": obs_type, "vx": vx, "vy": vy})
                    placed = True
                    break
                if not placed:
                    ok = False
                    break

            if ok and self._is_path_feasible(start, harbor, obstacles):
                self.start, self.harbor, self.obstacles = start, harbor, obstacles
                angle = float(self._rng.uniform(0, 2 * math.pi))
                strength = 0.1 * self.randomness_level
                self.current_vec = (math.cos(angle) * strength, math.sin(angle) * strength)
                return

        # Fallback: guaranteed-feasible empty ocean, so an episode can always
        # be constructed even if randomized generation kept failing.
        self.start, self.harbor, self.obstacles = (1.0, 1.0), (9.0, 9.0), []
        self.current_vec = (0.0, 0.0)

    def _is_path_feasible(
        self, start: Tuple[float, float], harbor: Tuple[float, float], obstacles: List[Dict[str, Any]]
    ) -> bool:
        """Coarse occupancy-grid BFS used ONLY to validate that a generated
        map is solvable in principle -- never used as (or to derive) the
        learned policy.
        """
        n = int(self.area / OCCUPANCY_CELL) + 1
        blocked = np.zeros((n, n), dtype=bool)
        inflate = COLLISION_DIST + OCCUPANCY_CELL
        for o in obstacles:
            r_cells = int(math.ceil(inflate / OCCUPANCY_CELL))
            ocx, ocy = int(o["x"] / OCCUPANCY_CELL), int(o["y"] / OCCUPANCY_CELL)
            for dr in range(-r_cells, r_cells + 1):
                for dc in range(-r_cells, r_cells + 1):
                    r, c = ocx + dr, ocy + dc
                    if 0 <= r < n and 0 <= c < n and math.hypot(dr, dc) * OCCUPANCY_CELL <= inflate:
                        blocked[r, c] = True

        start_cell = (int(start[0] / OCCUPANCY_CELL), int(start[1] / OCCUPANCY_CELL))
        harbor_cell = (int(harbor[0] / OCCUPANCY_CELL), int(harbor[1] / OCCUPANCY_CELL))
        if blocked[start_cell] or blocked[harbor_cell]:
            return False

        visited = np.zeros_like(blocked)
        queue = deque([start_cell])
        visited[start_cell] = True
        while queue:
            r, c = queue.popleft()
            if (r, c) == harbor_cell:
                return True
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < n and 0 <= nc < n and not visited[nr, nc] and not blocked[nr, nc]:
                    visited[nr, nc] = True
                    queue.append((nr, nc))
        return False
