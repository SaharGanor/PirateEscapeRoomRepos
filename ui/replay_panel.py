"""Shared episode-replay / learned-policy-animation controls (spec section 8).

Replay ALWAYS plays back a stored ``EpisodeRecord`` -- it never re-runs a new
stochastic episode. ``on_render(step_index)`` is a room-specific callback
that draws the grid/continuous visualization for that exact step using only
data already present in ``record``.

Layout (grid drawn first via an ``st.empty()`` placeholder, controls below,
telemetry beside the grid) intentionally matches the "one grid, controls
underneath" hierarchy used across every room page. Autoplay is implemented
by sleeping for a single step's duration and calling ``st.rerun()`` once per
displayed step -- never a blocking loop over the whole episode -- so the UI
is never frozen for longer than one animation frame.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional

import streamlit as st

from persistence.episode_store import EpisodeRecord
from ui.common_controls import format_display_position

SPEED_OPTIONS = [0.25, 0.5, 1.0, 2.0, 4.0]


def _action_label(action: Any, action_names: Optional[Dict[Any, str]]) -> str:
    if action_names and action in action_names:
        return action_names[action]
    return str(action)


def _movement_description(record: EpisodeRecord, idx: int, action_names: Optional[Dict[Any, str]]) -> Optional[str]:
    """Describe what ACTUALLY happened vs. what the policy intended, using the
    raw per-step ``info`` dict captured by ``training/evaluator.collect_episode``.
    Returns ``None`` when that data isn't available (e.g. older saved episodes).
    """
    if idx == 0 or idx - 1 >= len(record.infos):
        return None
    info = record.infos[idx - 1]
    if not info:
        return None
    intended = info.get("intended_action")
    actual = info.get("actual_action")
    if intended is None or actual is None:
        return None
    if intended != actual:
        return f"Slipped! Intended **{_action_label(intended, action_names)}**, actually moved **{_action_label(actual, action_names)}**."
    return f"Moved as intended (**{_action_label(actual, action_names)}**)."


def _hazard_text(record: EpisodeRecord, idx: int) -> Optional[str]:
    for event in record.hazard_events:
        if event.get("step") == idx - 1:
            label = str(event.get("hazard", "hazard")).replace("_", " ")
            return f"Hazard encountered: **{label}**."
    return None


def render_replay_panel(
    record: EpisodeRecord,
    key_prefix: str,
    on_render: Callable[[int], None],
    action_names: Optional[Dict[Any, str]] = None,
    extra_info_fn: Optional[Callable[[int], Optional[str]]] = None,
    position_kind: str = "grid",
    sidebar_footer_fn: Optional[Callable[[], None]] = None,
    position_transform: Optional[Callable[[Any], Any]] = None,
) -> int:
    """``position_kind`` controls how the per-step "Position" telemetry is
    displayed: ``"grid"`` (Rooms 1-3) shows the one-based, human-readable
    "Row R, Column C" label (with the raw zero-based internal state tucked
    into a debug expander); ``"continuous"`` (Rooms 4-5) shows the raw
    (x, y) metre coordinates as-is, since those are physical positions, not
    zero-based array indices, and a "+1" offset would not make sense there.

    ``sidebar_footer_fn`` (optional), if given, is called with no arguments
    at the bottom of the telemetry column BESIDE the grid -- e.g. a room's
    static legend -- so it renders next to the map instead of underneath
    the whole panel.

    ``position_transform`` (optional), if given, is applied to
    ``record.states[idx][:2]`` before it is displayed as the "Position"
    telemetry -- e.g. Room 5 stores its ship's x/y normalized to [-1, 1]
    (unlike Room 4's raw metres), so it passes a transform that decodes the
    real (x, y) position. Left as-is (the raw ``state[:2]`` tuple) when no
    transform is given, so Room 4 is unaffected.
    """
    n_steps = record.length
    idx_key = f"{key_prefix}_replay_idx"
    playing_key = f"{key_prefix}_replay_playing"
    speed_key = f"{key_prefix}_replay_speed"
    pending_delta_key = f"{key_prefix}_replay_pending_delta"

    st.session_state.setdefault(idx_key, 0)
    st.session_state.setdefault(playing_key, False)
    st.session_state.setdefault(speed_key, 1.0)
    st.session_state.setdefault(pending_delta_key, 0)

    # Apply any pending programmatic step advance requested by autoplay at
    # the END of the PREVIOUS run. Streamlit forbids writing to
    # st.session_state[idx_key] after the slider widget below (key=idx_key)
    # has already been instantiated in a given run, so the autoplay loop
    # cannot mutate idx_key directly right before calling st.rerun() --
    # instead it leaves a pending delta here, which this run applies BEFORE
    # the slider is created (i.e. while it is still legal to do so).
    pending_delta = st.session_state[pending_delta_key]
    if pending_delta:
        st.session_state[idx_key] = max(0, min(n_steps, st.session_state[idx_key] + pending_delta))
        st.session_state[pending_delta_key] = 0

    st.session_state[idx_key] = min(st.session_state[idx_key], n_steps)

    st.caption(
        f"Voyage -- stage: **{record.stage}** · episode #{record.episode_number} "
        f"(seed={record.seed}, {n_steps} steps, "
        f"{'reached exit/harbor' if record.terminated else ('truncated by step limit' if record.truncated else 'in progress')})"
    )

    # Reserve the grid's screen position FIRST (top, visually dominant) even
    # though it is only actually drawn after the controls below have had a
    # chance to update the current step index for this script run. The
    # ~60/40 column split (rather than full container width) keeps a square
    # 10x10 map at roughly a 500-650px height on a typical desktop viewport
    # instead of stretching it to the full page width.
    grid_col, info_col = st.columns([1.5, 1])
    grid_placeholder = grid_col.empty()
    info_placeholder = info_col.empty()

    cols = st.columns(5)
    if cols[0].button("⏮ Restart", key=f"{key_prefix}_restart", use_container_width=True):
        st.session_state[idx_key] = 0
        st.session_state[playing_key] = False
    if cols[1].button("◀ Prev", key=f"{key_prefix}_prev", use_container_width=True):
        st.session_state[idx_key] = max(0, st.session_state[idx_key] - 1)
        st.session_state[playing_key] = False
    play_label = "⏸ Pause" if st.session_state[playing_key] else "▶ Play"
    if cols[2].button(play_label, key=f"{key_prefix}_playpause", use_container_width=True):
        st.session_state[playing_key] = not st.session_state[playing_key]
    if cols[3].button("Next ▶", key=f"{key_prefix}_next", use_container_width=True):
        st.session_state[idx_key] = min(n_steps, st.session_state[idx_key] + 1)
        st.session_state[playing_key] = False
    with cols[4]:
        st.select_slider("Speed", options=SPEED_OPTIONS, key=speed_key)

    # IMPORTANT: the slider's own ``key`` must BE ``idx_key`` itself, not a
    # separate synced copy. Streamlit widgets only honour an explicit
    # ``value=`` argument on the very first run; on every later rerun they
    # restore their OWN previously stored value for that key and ignore
    # ``value=`` entirely. A previous version of this function used a
    # different slider key and copied ``st.session_state[idx_key]`` into
    # ``value=`` -- which meant the slider silently reverted the index back
    # to its own stale value every rerun, undoing the autoplay loop's
    # increment and causing it to loop forever without ever reaching
    # ``n_steps``. Using ``key=idx_key`` directly (no ``value=``) makes the
    # slider the single source of truth, so Restart/Prev/Next/autoplay
    # writes to ``idx_key`` are always reflected immediately.
    idx = st.slider("Replay step", 0, n_steps, key=idx_key)

    with grid_placeholder.container():
        on_render(idx)

    with info_placeholder.container():
        st.markdown(f"**Step {idx} / {n_steps}**")
        if idx > 0:
            action = record.actions[idx - 1]
            reward = record.rewards[idx - 1]
            cumulative = record.cumulative_rewards[idx - 1]
            position = tuple(record.states[idx][:2]) if idx < len(record.states) else None
            if position is not None and position_transform is not None:
                position = position_transform(record.states[idx])

            st.markdown(f"Action selected: **{_action_label(action, action_names)}**")
            movement = _movement_description(record, idx, action_names)
            if movement:
                st.markdown(movement)
            st.markdown(f"Immediate reward: `{reward:+.2f}`")
            st.markdown(f"Cumulative reward: `{cumulative:+.2f}`")
            if position is not None:
                if position_kind == "grid":
                    st.markdown(f"Position: **{format_display_position(position[0], position[1])}**")
                    with st.expander("Debug: internal coordinates", expanded=False):
                        st.caption(f"Display position: {format_display_position(position[0], position[1])}")
                        st.caption(f"Internal state: `{position}` (zero-based)")
                else:
                    st.markdown(f"Position: `{position}`")

            hazard_text = _hazard_text(record, idx)
            if hazard_text:
                st.warning(hazard_text)
            if extra_info_fn:
                extra = extra_info_fn(idx)
                if extra:
                    st.success(extra)

            action_values = record.action_values[idx - 1] if idx - 1 < len(record.action_values) else None
            if action_values:
                with st.expander("Action values at this step", expanded=False):
                    st.dataframe(
                        {"action": list(action_values.keys()), "value": [round(v, 3) for v in action_values.values()]},
                        hide_index=True,
                        use_container_width=True,
                    )
        else:
            st.caption("Initial state -- press Play or Next to begin the voyage.")

        if sidebar_footer_fn:
            sidebar_footer_fn()

    if idx == n_steps:
        if record.terminated:
            st.success(f"⚓ Reached the exit! Total steps: {record.length} · Total reward: {record.cumulative_rewards[-1]:+.2f}")
        elif record.truncated:
            st.warning(f"⏱️ Truncated by the step limit. Total steps: {record.length} · Total reward: {record.cumulative_rewards[-1]:+.2f}")

    if st.session_state[playing_key]:
        if idx < n_steps:
            time.sleep(0.5 / st.session_state[speed_key])
            # Cannot write st.session_state[idx_key] directly here -- the
            # slider above already instantiated that key this run. Leave a
            # pending delta for the NEXT run to apply before its slider is
            # created (see the top of this function).
            st.session_state[pending_delta_key] = 1
            st.rerun()
        else:
            st.session_state[playing_key] = False

    return idx
