"""Small reusable Streamlit input helpers with mandatory tooltips.

Spec section 18: "Every configurable parameter must have a readable label,
valid range, safe default, tooltip/help text, explanation of its
algorithmic effect." These wrappers make skipping the ``help=`` text a
visible code-review smell rather than an easy omission.
"""

from __future__ import annotations

from typing import Optional, Tuple

import streamlit as st

from visualization.theme import card


def to_display_position(row: int, col: int) -> Tuple[int, int]:
    """Convert a zero-based internal grid state ``(row, col)`` into the
    one-based, human-readable position shown in the UI.

    Internal environment state, Q-tables, value tables, transitions, saved
    raw episode states and model inputs are all zero-based and MUST stay
    that way -- this helper only changes what gets PRINTED on screen. For
    example the internal start state ``(0, 0)`` displays as Row 1, Column 1;
    the internal bottom-right state of a 10x10 room, ``(9, 9)``, displays as
    Row 10, Column 10.
    """
    return row + 1, col + 1


def format_display_position(row: int, col: int) -> str:
    """Human-readable ``"Row R, Column C"`` label for a zero-based (row, col)."""
    display_row, display_col = to_display_position(row, col)
    return f"Row {display_row}, Column {display_col}"


def render_room_header(meta, emoji: str = "") -> None:
    """Consistent room banner: title, story subtitle, algorithm and
    difficulty badge -- used by every ``ui/room_pages/room_N.py`` so all
    five rooms share the same visual identity.
    """
    st.title(f"{meta.index}. {meta.title} {emoji}".strip())
    card(
        f"<i>{meta.subtitle}</i><br><br>"
        f"<span class='pte-status-line'>{meta.algorithm}</span>&nbsp;&nbsp;"
        f"<span class='pte-status-line'>Difficulty: {meta.difficulty}</span>"
    )


def param_slider(
    label: str,
    min_value: float,
    max_value: float,
    default: float,
    help_text: str,
    step: Optional[float] = None,
    key: Optional[str] = None,
) -> float:
    return st.slider(label, min_value=min_value, max_value=max_value, value=default, step=step, help=help_text, key=key)


def param_int_slider(
    label: str, min_value: int, max_value: int, default: int, help_text: str, step: int = 1, key: Optional[str] = None
) -> int:
    return st.slider(label, min_value=min_value, max_value=max_value, value=default, step=step, help=help_text, key=key)


def param_select(label: str, options: list, default_index: int, help_text: str, key: Optional[str] = None):
    return st.selectbox(label, options=options, index=default_index, help=help_text, key=key)


def param_checkbox(label: str, default: bool, help_text: str, key: Optional[str] = None) -> bool:
    return st.checkbox(label, value=default, help=help_text, key=key)


def preset_selector(key: str = "training_preset") -> str:
    from config.defaults import DEFAULT_PRESET, PRESETS

    options = list(PRESETS.keys())
    return st.selectbox(
        "Training preset",
        options=options,
        index=options.index(DEFAULT_PRESET),
        help=(
            "Scales the episode/iteration budget for a faster demo or a full "
            "statistical run. The SAME algorithm runs in every preset -- only "
            "the amount of training changes."
        ),
        key=key,
    )
