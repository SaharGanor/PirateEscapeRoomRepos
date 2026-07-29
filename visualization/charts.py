"""Shared Plotly chart builders used across every room's analysis area.

All charts have explicit titles, axis labels and legends per spec section
17. Kept independent of any specific room so Rooms 1-5 all call the same
functions for their reward/steps/success-rate/exploration curves.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence

import numpy as np
import plotly.graph_objects as go

from visualization.theme import PALETTE


def _base_layout(title: str, xlabel: str, ylabel: str) -> dict:
    return dict(
        title=dict(text=title, font=dict(size=15)),
        xaxis_title=xlabel,
        yaxis_title=ylabel,
        template="plotly_white",
        margin=dict(l=50, r=20, t=45, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=320,
    )


def line_chart(
    x: Sequence[float],
    series: Dict[str, Sequence[float]],
    title: str,
    xlabel: str,
    ylabel: str,
    log_y: bool = False,
    colors: Optional[Dict[str, str]] = None,
) -> go.Figure:
    fig = go.Figure()
    palette_cycle = [PALETTE["ocean"], PALETTE["brass"], PALETTE["danger"], PALETTE["success"], PALETTE["rope"]]
    for i, (name, y) in enumerate(series.items()):
        color = (colors or {}).get(name, palette_cycle[i % len(palette_cycle)])
        fig.add_trace(go.Scatter(x=list(x[: len(y)]), y=list(y), mode="lines", name=name, line=dict(color=color)))
    layout = _base_layout(title, xlabel, ylabel)
    if log_y:
        layout["yaxis_type"] = "log"
    fig.update_layout(**layout)
    return fig


def training_curves(
    episodes: Sequence[int],
    reward: Sequence[float],
    moving_avg: Sequence[float],
    steps: Sequence[int],
    success_rate: Sequence[float],
    epsilon: Optional[Sequence[float]] = None,
) -> Dict[str, go.Figure]:
    """Build the standard four-to-five chart set required for every
    learning-based room: cumulative reward, moving average, steps, rolling
    success rate, and (optionally) the exploration value over training.
    """
    charts = {
        "reward": line_chart(episodes, {"Episode reward": reward}, "Reward per Episode", "Episode", "Reward"),
        "moving_avg": line_chart(
            range(len(moving_avg)), {"Moving-average reward": moving_avg},
            "Moving-Average Reward", "Episode (windowed)", "Reward",
        ),
        "steps": line_chart(episodes, {"Steps": steps}, "Steps per Episode", "Episode", "Steps"),
        "success_rate": line_chart(
            range(len(success_rate)), {"Rolling success rate": success_rate},
            "Rolling Success Rate", "Episode (windowed)", "Success rate",
        ),
    }
    if epsilon is not None:
        charts["epsilon"] = line_chart(episodes, {"epsilon": epsilon}, "Exploration Rate (epsilon)", "Episode", "epsilon")
    return charts


def bar_comparison(categories: Sequence[str], series: Dict[str, Sequence[float]], title: str, ylabel: str) -> go.Figure:
    fig = go.Figure()
    palette_cycle = [PALETTE["ocean"], PALETTE["brass"], PALETTE["danger"], PALETTE["success"]]
    for i, (name, values) in enumerate(series.items()):
        fig.add_trace(go.Bar(x=list(categories), y=list(values), name=name, marker_color=palette_cycle[i % len(palette_cycle)]))
    fig.update_layout(**_base_layout(title, "", ylabel))
    fig.update_layout(barmode="group")
    return fig
