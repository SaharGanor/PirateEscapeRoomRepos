"""Shared real-time training-progress panel (spec section 7).

Every room calls ``render_progress_panel`` with the same signature so the
"pirate-themed progress panel" looks and behaves consistently everywhere.
"""

from __future__ import annotations

from typing import Dict, Optional

import streamlit as st

STATUS_MESSAGES = {
    "Ready": "The pirate is waiting for orders.",
    "Initializing": "Unrolling the map...",
    "Training": "The pirate is exploring and learning...",
    "Paused": "The pirate pauses to catch their breath.",
    "Evaluating": "Evaluating the learned policy without exploration...",
    "Replaying": "Replaying a stored voyage...",
    "Completed": "Training complete. The route is charted.",
    "Error": "Something went wrong -- see the message below.",
}


def render_progress_panel(
    status: str,
    current: int,
    total: int,
    elapsed_seconds: float,
    latest_reward: Optional[float] = None,
    moving_avg_reward: Optional[float] = None,
    latest_length: Optional[int] = None,
    success_rate: Optional[float] = None,
    exploration_value: Optional[float] = None,
    room_metric: Optional[tuple[str, float]] = None,
    latest_loss: Optional[float] = None,
    custom_message: Optional[str] = None,
) -> None:
    pct = 0.0 if total <= 0 else min(1.0, current / total)
    st.progress(pct, text=f"{status} -- {current}/{total} ({pct * 100:.0f}%)")
    st.markdown(f"*{custom_message or STATUS_MESSAGES.get(status, '')}*")

    cols = st.columns(4)
    cols[0].metric("Status", status)
    cols[1].metric("Elapsed time", f"{elapsed_seconds:.1f}s")
    if latest_reward is not None:
        cols[2].metric("Latest episode reward", f"{latest_reward:.2f}")
    if moving_avg_reward is not None:
        cols[3].metric("Moving-avg reward", f"{moving_avg_reward:.2f}")

    cols2 = st.columns(4)
    if latest_length is not None:
        cols2[0].metric("Latest episode length", f"{latest_length}")
    if success_rate is not None:
        cols2[1].metric("Success rate", f"{success_rate * 100:.1f}%")
    if exploration_value is not None:
        cols2[2].metric("Exploration (epsilon)", f"{exploration_value:.3f}")
    if latest_loss is not None:
        cols2[3].metric("Latest loss", f"{latest_loss:.4f}")

    if room_metric is not None:
        name, value = room_metric
        st.caption(f"**{name}:** {value}")
