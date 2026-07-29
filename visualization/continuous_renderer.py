"""Matplotlib renderer for the continuous 10x10-metre rooms (4-5).

Like ``grid_renderer.py``, this module only consumes the renderer-agnostic
dict returned by ``env.render_state()`` -- it never imports an environment
class.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle


def render_ship_scene(render_state: Dict[str, Any], title: str = "") -> plt.Figure:
    """Room 4: ship, harbor, rocks, wind zone, trajectory -- all drawn at
    their true scale within the 10x10m area.
    """
    area = render_state["area_size"]
    fig, ax = plt.subplots(figsize=(5.4, 5.4))
    ax.set_xlim(0, area)
    ax.set_ylim(0, area)
    ax.set_aspect("equal")
    ax.set_xlabel("x (metres)")
    ax.set_ylabel("y (metres)")

    wind_range = render_state.get("wind_zone_y_range")
    if wind_range:
        ax.add_patch(Rectangle((0, wind_range[0]), area, wind_range[1] - wind_range[0],
                                facecolor="#8ecae6", alpha=0.18, zorder=1, label="Wind zone"))

    for cx, cy, radius in render_state.get("rocks", []):
        ax.add_patch(Circle((cx, cy), radius, facecolor="#4a4a4a", edgecolor="#241a10", zorder=2))

    hx, hy = render_state["harbor_pos"]
    ax.add_patch(Circle((hx, hy), render_state["harbor_radius"], facecolor="#2d6a4f", alpha=0.85, zorder=2, label="Harbor"))

    path = render_state.get("path", [])
    if len(path) > 1:
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        ax.plot(xs, ys, color="#9b2226", linewidth=1.6, alpha=0.75, zorder=3)

    sx, sy = render_state["ship_pos"]
    ax.plot(sx, sy, marker="^", markersize=14, markerfacecolor="#ffb703", markeredgecolor="#2b1d0e", markeredgewidth=1.3, zorder=4)

    ax.set_title(title, fontsize=12, color="#2b1d0e")
    ax.grid(True, color="#00000015", linewidth=0.5)
    fig.tight_layout()
    return fig


def render_ocean_scene(
    render_state: Dict[str, Any],
    title: str = "",
    observation_range: Optional[float] = None,
) -> plt.Figure:
    """Room 5: ship, harbor, typed obstacles (rock/enemy/mine/monster),
    observation-range circle, and visible-vs-invisible obstacle shading.
    """
    area = render_state["area_size"]
    fig, ax = plt.subplots(figsize=(5.4, 5.4))
    ax.set_xlim(0, area)
    ax.set_ylim(0, area)
    ax.set_aspect("equal")
    ax.set_xlabel("x (metres)")
    ax.set_ylabel("y (metres)")

    type_colors = {"rock": "#4a4a4a", "enemy_ship": "#9b2226", "mine": "#e63946", "monster": "#5a189a"}

    sx, sy = render_state["ship_pos"]

    if observation_range is not None:
        ax.add_patch(Circle((sx, sy), observation_range, facecolor="none", edgecolor="#219ebc", linestyle="--", linewidth=1.4, zorder=2))

    for obstacle in render_state.get("obstacles", []):
        cx, cy, radius, obs_type, visible = (
            obstacle["x"], obstacle["y"], obstacle["radius"], obstacle["type"], obstacle["visible"]
        )
        color = type_colors.get(obs_type, "#4a4a4a")
        alpha = 0.9 if visible else 0.18
        ax.add_patch(Circle((cx, cy), radius, facecolor=color, alpha=alpha, edgecolor="#241a10" if visible else "none", zorder=3))

    hx, hy = render_state["harbor_pos"]
    ax.add_patch(Circle((hx, hy), render_state["harbor_radius"], facecolor="#2d6a4f", alpha=0.85, zorder=2, label="Harbor"))

    path = render_state.get("path", [])
    if len(path) > 1:
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        ax.plot(xs, ys, color="#9b2226", linewidth=1.6, alpha=0.75, zorder=4)

    ax.plot(sx, sy, marker="^", markersize=14, markerfacecolor="#ffb703", markeredgecolor="#2b1d0e", markeredgewidth=1.3, zorder=5)

    ax.set_title(title, fontsize=12, color="#2b1d0e")
    ax.grid(True, color="#00000015", linewidth=0.5)
    fig.tight_layout()
    return fig
