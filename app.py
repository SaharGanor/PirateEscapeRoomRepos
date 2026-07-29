"""Pirate Treasure Escape -- Streamlit entry point.

Run with:  streamlit run app.py

This file only handles page routing and the landing page. Each room's actual
game/algorithm UI lives in ``ui/room_pages/room_<n>.py`` and is imported
lazily so that a room under construction cannot crash the whole app.
"""

from __future__ import annotations

import streamlit as st

from config.defaults import ROOM_METADATA
from ui.navigation import (
    PAGE_LANDING,
    PAGE_RESEARCH,
    init_session_state,
    sidebar_navigation,
    go_to,
    is_room_unlocked,
)
from visualization.theme import inject_global_css, card, status_badge

st.set_page_config(
    page_title="Pirate Treasure Escape",
    page_icon="🏴‍☠️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Room UI modules are implemented incrementally (Milestones 2-6). Only rooms
# present in this map are considered playable; everything else shows an
# explicit "under construction" notice instead of a silently broken page.
IMPLEMENTED_ROOMS: dict[str, str] = {
    "room_1": "ui.room_pages.room_1",
    "room_2": "ui.room_pages.room_2",
    "room_3": "ui.room_pages.room_3",
    "room_4": "ui.room_pages.room_4",
    "room_5": "ui.room_pages.room_5",
}


def render_landing() -> None:
    st.title("🏴‍☠️ Pirate Treasure Escape")
    st.subheader("A Reinforcement Learning Adventure")

    card(
        "A pirate wakes up shipwrecked on a forgotten archipelago. Somewhere "
        "across five ever-more-treacherous places -- a frozen cave, a jungle "
        "island, a cursed cave, the open ship-lanes and finally a randomized "
        "sea -- lies a way home and a fortune in treasure. Each place hides its "
        "exit behind a different kind of uncertainty, and the pirate must "
        "learn, place by place, how to escape it. Every room in this app "
        "trains and evaluates a real reinforcement-learning agent to do "
        "exactly that."
    )

    st.markdown("### The Five Rooms")
    cols = st.columns(5)
    for col, meta in zip(cols, ROOM_METADATA):
        with col:
            unlocked = is_room_unlocked(meta.index)
            completed = meta.index in st.session_state["completed_rooms"]
            if completed:
                badge = status_badge("Cleared", "done")
            elif unlocked:
                badge = status_badge("Available", "available")
            else:
                badge = status_badge("Locked", "locked")
            card(
                f"<b>{meta.index}. {meta.title}</b><br>"
                f"{badge}<br><br>"
                f"<i>{meta.subtitle}</i><br><br>"
                f"<span class='pte-status-line'>{meta.algorithm}</span><br>"
                f"Difficulty: {meta.difficulty}",
                accent_color=meta.color,
            )
            if unlocked and st.button("Begin" if not completed else "Revisit", key=f"landing_{meta.key}"):
                go_to(meta.key)

    st.markdown(
        "Complexity increases from room to room: Room 1 gives the agent a "
        "fully known map (Dynamic Programming); Room 2 removes the map and "
        "forces learning from interaction (SARSA); Room 3 adds a moving "
        "adversary and off-policy learning (Q-Learning); Room 4 leaves the "
        "grid entirely for a continuous, physically simulated ship (DQN); "
        "Room 5 randomizes the whole ocean every episode and only shows the "
        "agent what is nearby (PPO)."
    )

    left, right = st.columns(2)
    with left:
        if st.button("⚓ Begin Adventure", use_container_width=True):
            go_to("room_1")
    with right:
        if st.button("🔬 Research Mode (Captain's Analysis Deck)", use_container_width=True):
            go_to(PAGE_RESEARCH)

    with st.expander("How to Use the App"):
        st.markdown(
            "- Each room has a **game area** (top), a **control deck** for "
            "hyperparameters and Train/Pause/Evaluate/Replay buttons, a "
            "**progress panel**, and an **analysis area** with learning "
            "curves below the game.\n"
            "- Training runs in short chunks so the page stays responsive; "
            "press **Train** repeatedly (or use the auto-advance option) to "
            "keep going, **Pause** to stop safely, **Reset** to start over.\n"
            "- **Evaluate Learned Policy** freezes the agent and disables "
            "exploration so you can see its real performance.\n"
            "- **Replay** plays back a *stored* episode step by step -- it "
            "never re-simulates a new run.\n"
            "- The sidebar checkbox *Unlock all rooms* is provided for "
            "academic review so a grader can jump to any room directly."
        )


def render_research_lab() -> None:
    import ui.research_lab as research_lab

    research_lab.render()


def render_room_not_implemented(meta) -> None:
    st.title(f"{meta.index}. {meta.title}")
    st.warning(
        f"**{meta.title}** ({meta.algorithm}) is not implemented yet. "
        "Per the project's development rules, incomplete rooms are marked "
        "explicitly rather than shown as working. This room is scheduled for "
        "an upcoming milestone -- see PROJECT_STATUS.md for current progress."
    )
    if st.button("Back to Landing"):
        go_to(PAGE_LANDING)


def main() -> None:
    init_session_state()
    inject_global_css()
    sidebar_navigation()

    page = st.session_state["page"]

    # Each page's content lives in its own uniquely-keyed container. Without
    # this, Streamlit's frontend addresses elements by their position in the
    # render tree, and switching between structurally different pages (e.g.
    # a 5-column landing grid vs a 3-column control deck) can briefly leave
    # stale elements from the previous page's tree on screen until the next
    # rerun. A stable per-page key makes each page's tree unambiguous.
    with st.container(key=f"page_container_{page}"):
        if page == PAGE_LANDING:
            render_landing()
        elif page == PAGE_RESEARCH:
            render_research_lab()
        else:
            meta = next((m for m in ROOM_METADATA if m.key == page), None)
            if meta is None:
                render_landing()
                return
            module_path = IMPLEMENTED_ROOMS.get(page)
            if module_path is None:
                render_room_not_implemented(meta)
                return
            import importlib

            room_module = importlib.import_module(module_path)
            room_module.render(meta)


if __name__ == "__main__":
    main()
