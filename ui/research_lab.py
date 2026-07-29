"""Captain's Analysis Deck -- the Research Lab.

Runs the six controlled experiments from spec section 15. Every experiment
here performs REAL training/evaluation (reusing the exact same
environments and agents as the rooms) and saves its configuration, seed,
raw metrics, summary metrics, timestamp and a measured conclusion via
``experiments/experiment_runner.py``. Nothing on this page is precomputed
or fabricated -- clicking "Run" actually trains/evaluates, which is why
each experiment shows an estimated running time and uses a spinner.
"""

from __future__ import annotations

import streamlit as st

from experiments import (
    dp_comparison,
    dqn_ablation,
    exploration_comparison,
    observation_range,
    reward_shaping,
    sarsa_vs_qlearning,
)
from experiments.experiment_runner import ExperimentResult, list_experiments
from ui.common_controls import param_int_slider
from ui.experiment_panel import render_experiment_result


def _init_state() -> None:
    ss = st.session_state
    for key in ("exp1", "exp2", "exp3", "exp4", "exp5", "exp6"):
        ss.setdefault(f"rl_{key}_result", None)


def render(_meta=None) -> None:
    _init_state()
    st.title("🔬 Captain's Analysis Deck")
    st.caption("Controlled experiments across all five rooms -- every run below is real training, not a canned demo.")

    tabs = st.tabs([
        "1. VI vs PI", "2. Exploration", "3. SARSA vs Q-Learning",
        "4. DQN Ablation", "5. Observation Range", "6. Reward Shaping", "Past Runs",
    ])

    with tabs[0]:
        st.markdown("**Value Iteration vs Policy Iteration** (Room 1) -- convergence time, iterations, value-function difference, and the effect of slip probability.")
        st.caption("Fast (~1-2 seconds): solves a 10x10 known-model MDP for a handful of slip probabilities.")
        if st.button("Run Experiment 1", key="rl_run_exp1"):
            with st.spinner("Running Value Iteration and Policy Iteration across slip probabilities..."):
                st.session_state["rl_exp1_result"] = dp_comparison.run()
        if st.session_state["rl_exp1_result"]:
            render_experiment_result(st.session_state["rl_exp1_result"])

    with tabs[1]:
        st.markdown("**Exploration Schedule Comparison** (Room 2, SARSA) -- decaying vs constant epsilon: learning speed, success, safety.")
        episodes_2 = param_int_slider("Training episodes per schedule", 200, 5000, 1500, "More episodes give a clearer picture but take longer.", step=100, key="rl_exp2_episodes")
        st.caption("Moderate (~5-15 seconds): trains two SARSA agents from scratch.")
        if st.button("Run Experiment 2", key="rl_run_exp2"):
            with st.spinner("Training decaying-epsilon and constant-epsilon SARSA agents..."):
                st.session_state["rl_exp2_result"] = exploration_comparison.run(num_episodes=episodes_2)
        if st.session_state["rl_exp2_result"]:
            render_experiment_result(st.session_state["rl_exp2_result"])

    with tabs[2]:
        st.markdown("**SARSA vs Q-Learning** (Room 3) -- identical dangerous cave/ghost configuration, safe vs risky behaviour.")
        episodes_3 = param_int_slider("Training episodes per algorithm", 200, 5000, 2000, "More episodes give a clearer picture but take longer.", step=100, key="rl_exp3_episodes")
        st.caption("Moderate (~10-30 seconds): trains SARSA and Q-Learning from scratch with a dynamic ghost.")
        if st.button("Run Experiment 3", key="rl_run_exp3"):
            with st.spinner("Training SARSA and Q-Learning on the cursed cave..."):
                st.session_state["rl_exp3_result"] = sarsa_vs_qlearning.run(num_episodes=episodes_3)
        if st.session_state["rl_exp3_result"]:
            render_experiment_result(st.session_state["rl_exp3_result"])

    with tabs[3]:
        st.markdown("**DQN Ablation** (Room 4) -- vanilla vs replay-only vs replay+target network: training stability and final performance.")
        episodes_4 = param_int_slider("Training episodes per variant", 30, 500, 150, "More episodes give a clearer picture but take longer.", step=10, key="rl_exp4_episodes")
        st.caption("Slow (~20-60 seconds): trains three DQN variants from scratch.")
        if st.button("Run Experiment 4", key="rl_run_exp4"):
            with st.spinner("Training all three DQN ablation variants..."):
                st.session_state["rl_exp4_result"] = dqn_ablation.run(num_episodes=episodes_4)
        if st.session_state["rl_exp4_result"]:
            render_experiment_result(st.session_state["rl_exp4_result"])

    with tabs[4]:
        st.markdown("**Observation-Range Experiment** (Room 5, PPO) -- one trained policy, evaluated at 1/2/4/6/10 metres.")
        updates_5 = param_int_slider("PPO updates before evaluation", 10, 200, 40, "More updates give a better-trained policy but take longer.", step=10, key="rl_exp5_updates")
        st.caption("Slow (~20-60 seconds): trains one PPO policy, then evaluates it at 5 different observation ranges.")
        if st.button("Run Experiment 5", key="rl_run_exp5"):
            with st.spinner("Training PPO, then evaluating across observation ranges..."):
                st.session_state["rl_exp5_result"] = observation_range.run(num_updates=updates_5)
        if st.session_state["rl_exp5_result"]:
            render_experiment_result(st.session_state["rl_exp5_result"])

    with tabs[5]:
        st.markdown("**Reward Shaping Comparison** (Room 4, DQN) -- terminal-only reward vs terminal + progress shaping.")
        episodes_6 = param_int_slider("Training episodes per variant", 30, 500, 150, "More episodes give a clearer picture but take longer.", step=10, key="rl_exp6_episodes")
        st.caption("Slow (~20-40 seconds): trains two DQN agents from scratch.")
        if st.button("Run Experiment 6", key="rl_run_exp6"):
            with st.spinner("Training shaped and unshaped DQN agents..."):
                st.session_state["rl_exp6_result"] = reward_shaping.run(num_episodes=episodes_6)
        if st.session_state["rl_exp6_result"]:
            render_experiment_result(st.session_state["rl_exp6_result"])

    with tabs[6]:
        st.markdown("**Previously saved experiment runs** (persisted under `results/experiments/`)")
        saved_ids = list_experiments()
        if not saved_ids:
            st.info("No experiments saved yet in this session/environment.")
        else:
            chosen = st.selectbox("Select a saved run to inspect", saved_ids, key="rl_saved_select")
            if st.button("Load", key="rl_load_saved"):
                st.session_state["rl_loaded_result"] = ExperimentResult.load(chosen)
            if st.session_state.get("rl_loaded_result"):
                render_experiment_result(st.session_state["rl_loaded_result"])
