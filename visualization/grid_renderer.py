"""Matplotlib renderer for the 10x10 grid rooms (1-3).

Consumes the renderer-agnostic dict returned by ``env.render_state()`` --
this module never imports an environment class, keeping rendering decoupled
from RL logic (spec section 2.2).
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

CELL_COLORS = {
    "floor": "#ede0c8",
    "rock": "#4a4a4a",
    "ice": "#bde0fe",
    "trap": "#e63946",
    "coin": "#ffd60a",
    "start": "#8ecae6",
    "exit": "#2d6a4f",
    "swamp": "#6b8f71",
    "snake": "#5a3d2b",
    "bridge": "#c9ada7",
    "shortcut": "#f4a261",
    "diamond": "#8ecae6",
    "ghost": "#5a189a",
}

CELL_GLYPHS = {
    "rock": "▲",
    "ice": "❄",
    "trap": "✕",
    "coin": "●",
    "start": "S",
    "exit": "◈",
    "swamp": "≈",
    "snake": "S̸",
    "bridge": "=",
    "shortcut": "»",
    "diamond": "♦",
}

# Canonical, single source of truth for how a discrete grid action (0=Up,
# 1=Down, 2=Left, 3=Right -- see environments/frozen_cave.py's
# ACTION_DELTAS) renders as an arrow glyph. This is a direct action -> glyph
# lookup: there is no geometric vector, no quiver, no Matplotlib axis
# transform, and no coordinate inversion involved anywhere in it, so a
# rendered arrow cannot be flipped by an axis-direction/inversion mistake --
# what you see IS the glyph for that exact action, always. Every Room 1-3
# policy-arrow call site (the main game grid, the value/policy analysis
# view, replay, and the learned-policy animation) goes through
# ``render_grid`` below, which calls this function directly -- there is no
# alternate or duplicate arrow-direction mapping anywhere else in the code.
ACTION_TO_ARROW = {0: "↑", 1: "↓", 2: "←", 3: "→"}


def action_to_arrow(action: int) -> str:
    """Canonical action -> arrow-glyph mapping (0=Up->'↑', 1=Down->'↓',
    2=Left->'←', 3=Right->'→'). See ``ACTION_TO_ARROW`` above.
    """
    return ACTION_TO_ARROW[action]


def render_grid(
    render_state: Dict[str, Any],
    title: str = "",
    policy: Optional[Dict[Any, int]] = None,
    policy_mask: int = 0,
    show_path: bool = True,
    extra_markers: Optional[Dict[str, tuple]] = None,
    visitation: Optional[np.ndarray] = None,
    compact: bool = True,
) -> plt.Figure:
    """Render one grid room state.

    ``policy`` (optional) maps a full state tuple -> action; only the entries
    matching ``policy_mask`` (or 2-tuples if the room has no coin mask) are
    drawn, since arrows are only meaningful for a fixed "layer" of the state.
    ``visitation`` (optional) is a grid_size x grid_size array of visit
    counts drawn as a translucent heatmap under the terrain. ``compact``
    trims the figure to a smaller size with tight margins and a small title
    so the full 10x10 grid fits on screen without scrolling.
    """
    grid_size = render_state["grid_size"]
    cell_types = render_state["cell_types"]
    agent_pos = render_state["agent_pos"]

    fig, ax = plt.subplots(figsize=(4.6, 4.6) if compact else (5.2, 5.2))
    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xticks(range(grid_size + 1))
    ax.set_yticks(range(grid_size + 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.grid(True, color="#00000022", linewidth=0.6)

    if visitation is not None and visitation.max() > 0:
        norm = visitation / visitation.max()
        for r in range(grid_size):
            for c in range(grid_size):
                if norm[r, c] > 0:
                    ax.add_patch(
                        Rectangle((c, r), 1, 1, facecolor="#023047", alpha=0.15 + 0.55 * norm[r, c], zorder=1)
                    )

    for r in range(grid_size):
        for c in range(grid_size):
            cell_type = cell_types.get((r, c), "floor")
            color = CELL_COLORS.get(cell_type, CELL_COLORS["floor"])
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor=color, edgecolor="#00000015", zorder=2))
            glyph = CELL_GLYPHS.get(cell_type)
            if glyph and (r, c) in render_state.get("collected_coins", set()):
                continue  # collected coins render as plain floor
            if glyph:
                text_color = "white" if cell_type in ("rock", "exit", "ghost", "snake") else "#2b1d0e"
                ax.text(c + 0.5, r + 0.5, glyph, ha="center", va="center", fontsize=13, color=text_color, zorder=3)

    if show_path:
        path = render_state.get("path", [])
        if len(path) > 1:
            xs = [p[1] + 0.5 for p in path]
            ys = [p[0] + 0.5 for p in path]
            ax.plot(xs, ys, color="#9b2226", linewidth=2.0, alpha=0.75, zorder=4)

    if policy:
        # Policy arrows are rendered as the canonical text glyph for the
        # stored action -- NOT as a geometric vector -- so there is no
        # coordinate system, axis-inversion or quiver-direction computation
        # that could flip a rendered arrow relative to the action it
        # represents. Deliberately light/small: they are context, not the
        # focus -- the pirate and its executed trajectory must visually
        # dominate the map.
        for state, action in policy.items():
            if len(state) >= 3 and state[2] != policy_mask:
                continue
            r, c = state[0], state[1]
            if cell_types.get((r, c)) in ("rock", "exit"):
                continue
            ax.text(
                c + 0.5, r + 0.5, action_to_arrow(action),
                ha="center", va="center", fontsize=11, color="#457b9d", alpha=0.55, zorder=5,
            )

    # Agent marker (pirate). Emoji glyphs are unreliable across matplotlib's
    # default font, so the pirate is drawn as a simple, unambiguous shape
    # instead: a gold triangle with a dark outline, on top of a soft white
    # halo so it stays clearly visible even over a dark cell, an arrow, or
    # the trajectory line.
    ar, ac = agent_pos[0], agent_pos[1]
    ax.plot(
        ac + 0.5, ar + 0.5, marker="o", markersize=24,
        markerfacecolor="white", markeredgecolor="none", alpha=0.85, zorder=5.5,
    )
    ax.plot(
        ac + 0.5, ar + 0.5, marker="^", markersize=17,
        markerfacecolor="#ffb703", markeredgecolor="#2b1d0e", markeredgewidth=1.6, zorder=6,
    )

    if extra_markers:
        for _label, (mr, mc) in extra_markers.items():
            ax.plot(
                mc + 0.5, mr + 0.5, marker="X", markersize=14,
                markerfacecolor="#5a189a", markeredgecolor="white", markeredgewidth=1.2, zorder=6,
            )

    if title:
        ax.set_title(title, fontsize=9.5, color="#2b1d0e", pad=4)
    if compact:
        fig.subplots_adjust(left=0.01, right=0.99, top=0.94 if title else 0.99, bottom=0.01)
    else:
        fig.tight_layout()
    return fig


def render_value_heatmap(
    values_grid: np.ndarray, exit_pos, rocks: Iterable[tuple], title: str = "State-Value Heatmap"
) -> plt.Figure:
    """``values_grid`` is a (grid_size, grid_size) array, e.g. V(row, col)
    restricted to the mask=0 layer (no coins collected yet).
    """
    grid_size = values_grid.shape[0]
    masked = np.ma.array(values_grid, mask=False)
    for r, c in rocks:
        masked.mask[r, c] = True

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(masked, cmap="YlOrBr", origin="upper")
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    fig.colorbar(im, ax=ax, label="V(s)", shrink=0.85)
    ax.scatter([exit_pos[1]], [exit_pos[0]], marker="*", s=180, color="#2d6a4f", label="Exit")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig
