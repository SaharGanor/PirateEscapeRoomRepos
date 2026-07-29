"""Session-state driven navigation between the landing page, rooms and the
Research Lab. Streamlit reruns the whole script on every interaction, so all
"which page am I on" / "which rooms are unlocked" state lives in
``st.session_state`` and must never be recomputed from scratch on rerun.
"""

from __future__ import annotations

import streamlit as st

from config.defaults import ROOM_METADATA
from visualization.theme import status_badge

PAGE_LANDING = "landing"
PAGE_RESEARCH = "research_lab"


def init_session_state() -> None:
    """Create every top-level session_state key exactly once per session."""
    defaults = {
        "page": PAGE_LANDING,
        "completed_rooms": set(),
        "unlock_all_rooms": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def go_to(page: str) -> None:
    """Switch pages and force an immediate full rerun.

    Without an explicit ``st.rerun()``, Streamlit can leave stale elements
    from the previous page's DOM tree behind when the new page's layout
    (e.g. a different ``st.columns`` count) doesn't fully overwrite it --
    this was observed as leftover locked-room cards bleeding through onto
    a room page after navigating via the sidebar. Always rerunning here
    guarantees a clean redraw regardless of which page triggered the switch.
    """
    st.session_state["page"] = page
    st.rerun()


def is_room_unlocked(room_index: int) -> bool:
    """Room 1 is always unlocked; room N is unlocked once room N-1 is
    completed, unless the academic "unlock all rooms" override is set.
    """
    if st.session_state.get("unlock_all_rooms", False):
        return True
    if room_index == 1:
        return True
    return (room_index - 1) in st.session_state["completed_rooms"]


def mark_room_completed(room_index: int) -> None:
    st.session_state["completed_rooms"].add(room_index)


def sidebar_navigation() -> None:
    """Render the persistent sidebar: room list with lock state + Research Lab
    shortcut. This is the primary way to move between pages.
    """
    with st.sidebar:
        st.markdown("### 🗺️ Ship's Log")
        if st.button("Captain's Landing", use_container_width=True):
            go_to(PAGE_LANDING)

        st.markdown("---")
        for meta in ROOM_METADATA:
            unlocked = is_room_unlocked(meta.index)
            completed = meta.index in st.session_state["completed_rooms"]
            is_current = st.session_state["page"] == meta.key

            if completed:
                kind, label = "done", "Cleared"
            elif is_current:
                kind, label = "current", "Here"
            elif unlocked:
                kind, label = "available", "Open"
            else:
                kind, label = "locked", "Locked"

            st.markdown(
                f"**{meta.index}. {meta.title}** {status_badge(label, kind)}",
                unsafe_allow_html=True,
            )
            st.caption(meta.algorithm)
            if unlocked:
                if st.button(f"Enter Room {meta.index}", key=f"nav_{meta.key}", use_container_width=True):
                    go_to(meta.key)
            st.markdown("")

        st.markdown("---")
        st.checkbox(
            "Unlock all rooms (academic review)",
            key="unlock_all_rooms",
            help="Allows a grader to open any room without completing previous ones.",
        )
        if st.button("🔬 Research Lab", use_container_width=True):
            go_to(PAGE_RESEARCH)
