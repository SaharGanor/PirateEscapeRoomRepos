"""Reproducibility and shared-constant tests.

Grows as each room is implemented (each room's ``reset(seed=...)`` must
reproduce identical episodes -- see the per-room test files added in later
milestones). For now this covers the global constants asserted throughout
the spec.
"""

from __future__ import annotations

from config.defaults import (
    CONTINUOUS_AREA_SIZE,
    GRID_SIZE,
    OBSTACLE_WIDTH,
    ROOM_METADATA,
    SIMULATION_DT,
)


def test_grid_size_is_10x10():
    assert GRID_SIZE == 10


def test_continuous_area_is_10x10_metres():
    assert CONTINUOUS_AREA_SIZE == 10.0


def test_simulation_time_step_is_0_02_seconds():
    assert SIMULATION_DT == 0.02


def test_obstacle_width_is_0_5_metres():
    assert OBSTACLE_WIDTH == 0.5


def test_five_rooms_declared_in_increasing_index_order():
    assert len(ROOM_METADATA) == 5
    assert [m.index for m in ROOM_METADATA] == [1, 2, 3, 4, 5]
    algorithms = [m.algorithm for m in ROOM_METADATA]
    assert "Dynamic Programming" in algorithms[0]
    assert "SARSA" in algorithms[1]
    assert "Q-Learning" in algorithms[2]
    assert "DQN" in algorithms[3]
    assert "PPO" in algorithms[4]
