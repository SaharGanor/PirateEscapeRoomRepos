"""Global constants and file-layout defaults shared by every room.

Kept free of Streamlit imports so it can be used from tests, notebooks and
the experiment runner without pulling in the UI layer.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Repository layout (relative paths, created on demand -- see persistence/).
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
SAVED_EPISODES_DIR = os.path.join(PROJECT_ROOT, "saved_episodes")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

# ---------------------------------------------------------------------------
# Grid rooms (1-3) share a fixed 10x10 board size, per the assignment spec.
# ---------------------------------------------------------------------------
GRID_SIZE = 10

# ---------------------------------------------------------------------------
# Continuous rooms (4-5) share a fixed 10x10 metre physical area and a fixed
# physics time step. These numbers are asserted by tests/test_room_4.py and
# tests/test_room_5.py -- do not change them without updating the spec.
# ---------------------------------------------------------------------------
CONTINUOUS_AREA_SIZE = 10.0  # metres
SIMULATION_DT = 0.02  # seconds per physics step
OBSTACLE_WIDTH = 0.5  # metres (Room 5)

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
DEFAULT_SEED = 42

# ---------------------------------------------------------------------------
# Training presets. Every preset runs the REAL algorithm; only the episode
# budget / network size scales down for a fast demo. Quick Demo results must
# be labelled as short-run results in the UI (see visualization/theme.py).
# ---------------------------------------------------------------------------
PRESETS = {
    "Quick Demo": {"episode_scale": 0.1, "label": "Quick Demo (short run, for live demonstration only)"},
    "Balanced": {"episode_scale": 0.4, "label": "Balanced (moderate run)"},
    "Full Experiment": {"episode_scale": 1.0, "label": "Full Experiment (full statistical run)"},
}
DEFAULT_PRESET = "Balanced"


@dataclass(frozen=True)
class RoomMeta:
    """Static metadata used by the landing page / navigation map."""

    index: int
    key: str
    title: str
    subtitle: str
    algorithm: str
    difficulty: str
    color: str


ROOM_METADATA = [
    RoomMeta(1, "room_1", "Frozen Treasure Cave", "A known map, a slippery fate.",
             "Dynamic Programming (Value / Policy Iteration)", "Introductory", "#8ecae6"),
    RoomMeta(2, "room_2", "Lost Jungle Island", "No map. Only footsteps and snakes.",
             "SARSA (on-policy TD control)", "Easy", "#588157"),
    RoomMeta(3, "room_3", "Cursed Treasure Cave", "A ghost pirate hunts you in the dark.",
             "Q-Learning (off-policy TD control)", "Moderate", "#9d4edd"),
    RoomMeta(4, "room_4", "Escape by Ship", "Continuous seas, discrete will.",
             "Deep Q-Network (DQN)", "Hard", "#219ebc"),
    RoomMeta(5, "room_5", "Pirate Sea Escape", "A new ocean every voyage.",
             "Proximal Policy Optimization (PPO)", "Advanced", "#023047"),
]
