"""Per-room hyperparameter configuration dataclasses.

Each dataclass groups exactly the user-controllable parameters required by
the assignment spec for that room, with safe defaults and documented ranges
so the UI can build sliders/inputs generically (see ui/common_controls.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from config.defaults import DEFAULT_SEED


@dataclass
class Room1Config:
    """Frozen Treasure Cave -- Dynamic Programming (known model)."""

    algorithm: Literal["value_iteration", "policy_iteration"] = "value_iteration"
    gamma: float = 0.95
    theta: float = 1e-4  # convergence threshold on max value change
    max_iterations: int = 500
    slip_prob: float = 0.30  # total probability of slipping off the intended direction
    num_coins: int = 3
    seed: int = DEFAULT_SEED


@dataclass
class Room2Config:
    """Lost Jungle Island -- SARSA (on-policy, unknown model)."""

    alpha: float = 0.15
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995
    epsilon_mode: Literal["decaying", "constant"] = "decaying"
    num_episodes: int = 2000
    slip_prob: float = 0.20
    max_steps: int = 200
    seed: int = DEFAULT_SEED


@dataclass
class Room3Config:
    """Cursed Treasure Cave -- Q-Learning (off-policy, dynamic ghost)."""

    alpha: float = 0.15
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995
    num_episodes: int = 3000
    ghost_mode: Literal["random", "chase", "mixed"] = "mixed"
    ghost_speed: float = 1.0  # ghost moves every 1/ghost_speed agent steps (>=1 => every step)
    ghost_chase_prob: float = 0.6
    num_traps: int = 6
    num_diamonds: int = 3
    max_steps: int = 250
    seed: int = DEFAULT_SEED


@dataclass
class Room4Config:
    """Escape by Ship -- DQN (continuous position, discrete velocity)."""

    variant: Literal["vanilla", "replay_only", "full"] = "full"
    learning_rate: float = 1e-3
    gamma: float = 0.98
    batch_size: int = 64
    buffer_size: int = 20000
    target_update_freq: int = 200  # gradient steps between hard target syncs
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995
    num_episodes: int = 800
    hidden_size: int = 64
    current_strength: float = 0.15
    wind_strength: float = 0.10
    # With dt=0.02s and unit velocities, a route that skirts the rocks takes
    # ~380-400 physics steps (measured with a scripted obstacle-avoiding
    # controller); a rock/boundary hit resets to start without ending the
    # episode, so extra budget beyond that is needed to recover from an
    # imperfect policy's mistakes rather than just for one clean crossing --
    # see environments/ship_escape.py.
    max_steps: int = 700
    reward_shaping: bool = True  # progress-toward-harbor shaping term
    seed: int = DEFAULT_SEED


@dataclass
class Room5Config:
    """Pirate Sea Escape -- PPO (randomized, partially observed)."""

    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    batch_size: int = 64
    rollout_length: int = 2048
    num_epochs: int = 4
    observation_range: float = 4.0
    max_visible_obstacles: int = 5
    num_obstacles: int = 6
    obstacle_speed: float = 0.0  # 0 = static obstacles, >0 = moving obstacles
    ship_speed: float = 2.0  # multiplier on the ship's base movement speed
    randomness_level: float = 1.0
    # The ship needs ~350-400 steps to cross the sea diagonally at its fixed
    # speed even on a direct path (dt=0.02s, <=1 unit/step); values below
    # that make the harbor unreachable regardless of training.
    max_steps: int = 550
    reward_shaping: bool = True
    num_updates: int = 150
    seed: int = DEFAULT_SEED
