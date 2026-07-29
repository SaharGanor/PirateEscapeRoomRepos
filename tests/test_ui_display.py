"""Tests for the user-facing (display-only) coordinate formatting.

Internal environment/state/Q-table/value-table indexing must stay
zero-based everywhere -- only the TEXT shown to the user in the UI is
converted to a one-based "Row R, Column C" label. These tests cover the
pure formatting helpers directly, confirm the underlying environments are
untouched (still zero-based internally), and check the actual rendered
page for Room 1 (via AppTest) to make sure the human-readable label -- not
a raw zero-based tuple -- is what appears on screen.
"""

from __future__ import annotations

import os

from streamlit.testing.v1 import AppTest

from environments.frozen_cave import FrozenCaveEnv
from ui.common_controls import format_display_position, to_display_position

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


def test_to_display_position_zero_to_one_based():
    """Requirement 7, exactly as specified."""
    assert to_display_position(0, 0) == (1, 1)
    assert to_display_position(9, 9) == (10, 10)


def test_to_display_position_general_case():
    assert to_display_position(3, 5) == (4, 6)
    assert to_display_position(0, 9) == (1, 10)
    assert to_display_position(9, 0) == (10, 1)


def test_format_display_position_produces_the_required_label():
    assert format_display_position(0, 0) == "Row 1, Column 1"
    assert format_display_position(9, 9) == "Row 10, Column 10"


def test_internal_environment_coordinates_remain_zero_based():
    """This UI-only change must never touch internal indexing: the start
    state is still (0, 0) and the bottom-right/exit state is still (9, 9)
    inside the environment, its Q-table keys, and its transitions.
    """
    env = FrozenCaveEnv(slip_prob=0.0, num_coins=0, max_steps=50)
    state = env.reset(seed=0)
    assert state == (0, 0, 0)
    assert env.start == (0, 0)
    assert env.exit == (9, 9)
    # A full sweep of all_states() must still be built from zero-based
    # (row, col) pairs, e.g. (0, 0, mask) and (9, 9, mask) both exist.
    all_states = env.all_states()
    assert (0, 0, 0) in all_states
    assert (9, 9, 0) in all_states


def test_room_1_replay_shows_human_readable_row_column_not_a_raw_tuple():
    """End-to-end: after training and running the learned policy, the
    replay/animation panel must show "Row R, Column C" (one-based) rather
    than a raw zero-based tuple like "(9, 9)" as the primary Position label.
    """
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.session_state["page"] = "room_1"
    at.run()

    train_buttons = [b for b in at.button if b.label == "▶ Train"]
    train_buttons[0].click().run()
    assert not at.exception

    run_policy_buttons = [b for b in at.button if b.label == "🧭 Run Learned Policy"]
    run_policy_buttons[0].click().run()
    assert not at.exception

    all_markdown_text = " ".join(m.value for m in at.markdown)
    assert "Row" in all_markdown_text and "Column" in all_markdown_text
    assert "Position: **Row" in all_markdown_text


def test_room_1_replay_debug_expander_still_exposes_the_internal_state():
    """Requirement 5: the raw zero-based internal state must still be
    available (in the debug expander), never deleted -- only demoted from
    the primary label to an opt-in detail.
    """
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.session_state["page"] = "room_1"
    at.run()

    train_buttons = [b for b in at.button if b.label == "▶ Train"]
    train_buttons[0].click().run()
    run_policy_buttons = [b for b in at.button if b.label == "🧭 Run Learned Policy"]
    run_policy_buttons[0].click().run()
    assert not at.exception

    expander_labels = [e.label for e in at.expander]
    assert "Debug: internal coordinates" in expander_labels
    all_caption_text = " ".join(c.value for c in at.caption)
    assert "Internal state:" in all_caption_text
    assert "zero-based" in all_caption_text
