"""Room 2 -- Lost Jungle Island: on-policy SARSA.

Same four-area layout as Room 1 (game area, control deck, progress panel,
analysis area), but training is now episodic and sample-based: each click of
Train runs a CHUNK of episodes (session-state holds the agent and environment
across Streamlit reruns) so Pause/Resume/Reset behave correctly and the page
never blocks for the full episode budget at once.
"""

from __future__ import annotations

import time

import numpy as np
import streamlit as st

from agents.sarsa import SARSAAgent
from environments.jungle_island import ACTION_NAMES, JungleIslandEnv
from persistence.episode_store import EpisodeRecord, save_episode
from persistence.result_store import RunResult, new_run_id
from training.evaluator import collect_episode, evaluate_policy
from training.metrics import TrainingMetrics
from training.tabular_trainer import run_sarsa_episode
from ui.common_controls import param_int_slider, param_select, param_slider, render_room_header
from ui.navigation import mark_room_completed
from ui.progress_panel import render_progress_panel
from ui.replay_panel import render_replay_panel
from visualization.charts import bar_comparison, line_chart, training_curves
from visualization.grid_renderer import render_grid

EPISODES_PER_CLICK = 50
STAGE_FRACTIONS = {"early": 0.05, "mid": 0.5, "late": 1.0}
# Spending the full episode budget is not the same as the pirate actually
# being able to reach the exit reliably -- the room is only marked solved
# once a real, frozen-policy evaluation (same 100-episode/greedy protocol as
# the Evaluate button) clears this bar (same pattern as Room 3; matches the
# >=90% target for Rooms 1-3 in README.md section 13).
ROOM_SOLVED_SUCCESS_RATE = 0.90


def _init_state() -> None:
    ss = st.session_state
    ss.setdefault("r2_env", None)
    ss.setdefault("r2_agent", None)
    ss.setdefault("r2_run_id", None)
    ss.setdefault("r2_status", "Ready")
    ss.setdefault("r2_metrics", TrainingMetrics())
    ss.setdefault("r2_target_episodes", 2000)
    ss.setdefault("r2_episodes_done", 0)
    ss.setdefault("r2_elapsed", 0.0)
    ss.setdefault("r2_snapshot_targets", set())
    ss.setdefault("r2_saved_episodes", {})
    ss.setdefault("r2_progress_log", [])
    ss.setdefault("r2_eval_metrics", None)
    ss.setdefault("r2_untrained_metrics", None)
    ss.setdefault("r2_exploration_comparison", None)
    ss.setdefault("r2_completion_notice", None)


def _reset_all() -> None:
    ss = st.session_state
    for key in (
        "r2_env", "r2_agent", "r2_run_id", "r2_eval_metrics", "r2_untrained_metrics", "r2_exploration_comparison",
    ):
        ss[key] = None
    ss["r2_status"] = "Ready"
    ss["r2_metrics"] = TrainingMetrics()
    ss["r2_episodes_done"] = 0
    ss["r2_elapsed"] = 0.0
    ss["r2_snapshot_targets"] = set()
    ss["r2_saved_episodes"] = {}
    ss["r2_progress_log"] = []
    ss["r2_completion_notice"] = None


def _snapshot_episode(env, agent, stage, run_id, seed=999):
    trace = collect_episode(env, agent, seed=seed, explore=False, max_steps=env.max_steps)
    record = EpisodeRecord(
        episode_number=len(st.session_state["r2_metrics"].episode),
        seed=seed, stage=stage,
        initial_state=trace["initial_state"], states=trace["states"], actions=trace["actions"],
        rewards=trace["rewards"], cumulative_rewards=trace["cumulative_rewards"],
        terminated=trace["terminated"], truncated=trace["truncated"], length=trace["length"],
        epsilon=agent.epsilon, action_values=trace["action_values"], hazard_events=trace["hazard_events"],
    )
    st.session_state["r2_saved_episodes"][stage] = record
    save_episode(run_id, record, name=stage)


def render(meta) -> None:
    _init_state()
    ss = st.session_state

    render_room_header(meta, "🌴")

    with st.expander("📜 The Pirate's Tale & Room Definition", expanded=False):
        st.markdown(
            "No map this time -- the pirate must learn the jungle by walking "
            "through it. A short path cuts near sleeping snakes; a longer "
            "bridge ring goes around them. SARSA is **on-policy**: it learns "
            "the value of the policy it actually follows (including its own "
            "epsilon-greedy mistakes), so it tends to learn a *safer* route "
            "than an agent that assumes it will always act greedily "
            "afterwards.\n\n"
            "- **State**: `(row, column, has_key)` -- `has_key` remembers whether the one-time shortcut has been used this episode.\n"
            "- **Reward**: step `-1`, invalid `-2`, swamp `-4`, snake `-25` (resets to start, NOT terminal), bridge `0`, shortcut (first time) `+8`, exit `+100`.\n"
            "- **Terminal state**: reaching the exit only."
        )

    st.subheader("⚙️ Control Deck")
    c1, c2, c3 = st.columns(3)
    with c1:
        alpha = param_slider("Learning rate (alpha)", 0.01, 1.0, 0.15, "Step size for the Q-value update. Higher = faster but noisier learning.", step=0.01, key="r2_alpha")
        gamma = param_slider("Discount factor (gamma)", 0.5, 0.999, 0.95, "Importance of future reward.", step=0.01, key="r2_gamma")
    with c2:
        epsilon_mode_label = param_select("Exploration schedule", ["Decaying epsilon", "Constant epsilon"], 0, "Decaying epsilon explores a lot early and settles into a greedy policy; constant epsilon keeps exploring throughout training.", key="r2_eps_mode")
        epsilon_start = param_slider("Epsilon start", 0.0, 1.0, 1.0, "Initial probability of taking a random action.", step=0.05, key="r2_eps_start")
        epsilon_min = param_slider("Epsilon minimum", 0.0, 0.5, 0.05, "Floor for epsilon under decay (ignored in constant mode, which always uses epsilon start).", step=0.01, key="r2_eps_min")
    with c3:
        epsilon_decay = param_slider("Epsilon decay", 0.90, 0.9999, 0.995, "Multiplicative decay applied to epsilon after every training episode.", step=0.0005, key="r2_eps_decay")
        slip_prob = param_slider("Swamp slip probability", 0.0, 0.9, 0.20, "Chance of slipping sideways while standing on a swamp tile.", step=0.05, key="r2_slip")
        num_episodes = param_int_slider("Number of training episodes", 100, 10000, 2000, "Total episode budget for this training run.", step=100, key="r2_num_episodes")
    seed = param_int_slider("Seed", 0, 9999, 42, "Random seed for reproducible environment/agent initialization.", key="r2_seed")
    max_steps = 200

    epsilon_mode = "decaying" if epsilon_mode_label == "Decaying epsilon" else "constant"

    needs_rebuild = (
        ss["r2_env"] is None
        or ss["r2_env"].slip_prob != slip_prob
        or ss["r2_agent"] is None
        # alpha/gamma/epsilon_* are baked into SARSAAgent at construction and
        # never re-read afterward -- without these checks, dragging any of
        # these sliders silently had no effect on training until slip
        # probability also happened to change (same bug class fixed in
        # Room 1's needs_rebuild).
        or ss["r2_agent"].alpha != alpha
        or ss["r2_agent"].gamma != gamma
        or ss["r2_agent"].epsilon_start != epsilon_start
        or ss["r2_agent"].epsilon_min != epsilon_min
        or ss["r2_agent"].epsilon_decay != epsilon_decay
        or ss["r2_agent"].epsilon_mode != epsilon_mode
    )
    if needs_rebuild:
        env = JungleIslandEnv(slip_prob=slip_prob, max_steps=max_steps)
        agent = SARSAAgent(
            n_actions=4, alpha=alpha, gamma=gamma, epsilon_start=epsilon_start, epsilon_min=epsilon_min,
            epsilon_decay=epsilon_decay, epsilon_mode=epsilon_mode, seed=seed, action_names=ACTION_NAMES,
        )
        ss["r2_env"] = env
        ss["r2_agent"] = agent
        ss["r2_run_id"] = new_run_id("room_2", "sarsa")
        ss["r2_target_episodes"] = num_episodes
        ss["r2_metrics"] = TrainingMetrics()
        ss["r2_episodes_done"] = 0
        ss["r2_snapshot_targets"] = set()
        ss["r2_saved_episodes"] = {}
        ss["r2_progress_log"] = []
        ss["r2_status"] = "Ready"

    env: JungleIslandEnv = ss["r2_env"]
    agent: SARSAAgent = ss["r2_agent"]
    run_id = ss["r2_run_id"]
    ss["r2_target_episodes"] = num_episodes
    metrics: TrainingMetrics = ss["r2_metrics"]

    btn_cols = st.columns(6)
    train_clicked = btn_cols[0].button("▶ Train", use_container_width=True, key="r2_train_btn")
    pause_clicked = btn_cols[1].button("⏸ Pause", use_container_width=True, key="r2_pause_btn")
    reset_clicked = btn_cols[2].button("🔄 Reset", use_container_width=True, key="r2_reset_btn")
    evaluate_clicked = btn_cols[3].button("✅ Evaluate", use_container_width=True, key="r2_eval_btn")
    run_policy_clicked = btn_cols[4].button("🧭 Run Learned Policy", use_container_width=True, key="r2_run_policy_btn")
    compare_clicked = btn_cols[5].button("📊 Exploration Comparison", use_container_width=True, key="r2_compare_btn")

    if reset_clicked:
        _reset_all()
        st.rerun()
    if pause_clicked:
        ss["r2_status"] = "Paused"

    st.subheader("🗺️ The Jungle")
    game_col, side_col = st.columns([2, 1])
    with game_col:
        fig = render_grid(env.render_state(), title="Lost Jungle Island")
        st.pyplot(fig, clear_figure=True)
    with side_col:
        st.markdown("**Legend**")
        st.markdown(
            "- 🟢 Swamp = slippery\n- Bridge = safe, 0 reward\n- Snake = -25, resets to start\n"
            "- Shortcut = +8 once\n- Exit = +100\n- 🔺 = pirate"
        )

    if train_clicked:
        ss["r2_status"] = "Training"

    if ss["r2_status"] == "Training":
        progress_placeholder = st.empty()
        start_time = time.perf_counter()
        target = ss["r2_target_episodes"]
        episodes_this_chunk = 0
        ep_result = None
        while ss["r2_episodes_done"] < target and episodes_this_chunk < EPISODES_PER_CLICK:
            ep_result = run_sarsa_episode(env, agent, max_steps=max_steps, train=True, seed=None)
            ss["r2_episodes_done"] += 1
            episodes_this_chunk += 1
            metrics.add_episode(
                episode=ss["r2_episodes_done"], reward=ep_result["total_reward"], length=ep_result["steps"],
                success=ep_result["terminated"], epsilon=agent.epsilon,
                snake_encounters=ep_result["snake_encounters"], swamp_entries=ep_result["swamp_entries"],
            )
            fraction = ss["r2_episodes_done"] / max(1, target)
            for stage, threshold in STAGE_FRACTIONS.items():
                if stage not in ss["r2_snapshot_targets"] and fraction >= threshold:
                    _snapshot_episode(env, agent, stage, run_id, seed=seed)
                    ss["r2_snapshot_targets"].add(stage)

        elapsed = time.perf_counter() - start_time
        ss["r2_elapsed"] += elapsed
        if episodes_this_chunk:
            ss["r2_progress_log"].append(ss["r2_episodes_done"])
        window = min(50, len(metrics.reward))
        moving_avg = float(np.mean(metrics.reward[-window:])) if window else 0.0
        success_rate = float(np.mean(metrics.success[-100:])) if metrics.success else 0.0
        with progress_placeholder.container():
            render_progress_panel(
                status="Training", current=ss["r2_episodes_done"], total=target, elapsed_seconds=ss["r2_elapsed"],
                latest_reward=metrics.reward[-1] if metrics.reward else None, moving_avg_reward=moving_avg,
                latest_length=metrics.length[-1] if metrics.length else None, success_rate=success_rate,
                exploration_value=agent.epsilon,
                room_metric=("Snake encounters (this episode)", ep_result["snake_encounters"]) if ep_result else None,
                custom_message="The pirate is exploring the jungle...",
            )

        if ss["r2_episodes_done"] >= target:
            # Spending the full episode budget is not the same as the
            # pirate actually being able to escape reliably -- measure the
            # frozen, greedy policy for real (identical protocol to the
            # Evaluate button) before deciding whether this room counts as
            # solved. `env` is reused directly (not a fresh copy): unlike
            # Rooms 4-5's step/rollout-chunked training, `run_sarsa_episode`
            # always calls `env.reset()` at its own start, so there is no
            # in-progress episode state that a standalone evaluation could
            # desync.
            completion_eval = evaluate_policy(env, agent, num_episodes=100, base_seed=5000, explore=False)
            if completion_eval.success_rate >= ROOM_SOLVED_SUCCESS_RATE:
                ss["r2_status"] = "Completed"
                ss["r2_completion_notice"] = None
                mark_room_completed(2)
                _snapshot_episode(env, agent, "late", run_id, seed=seed)
                ss["r2_snapshot_targets"].add("late")
            else:
                ss["r2_status"] = "Paused"
                ss["r2_completion_notice"] = completion_eval.success_rate
        # Otherwise r2_status stays "Training" and the rerun below starts
        # the next chunk automatically.

        # Always rerun once more after a chunk: if the target was just
        # reached, this is required to repaint the progress panel through
        # the "else" branch below with status="Completed" (the panel drawn
        # a few lines up is hard-coded to "Training" for this in-flight
        # chunk and would otherwise be left showing a stale "Training"
        # label forever). If the target was NOT reached, this is the
        # auto-continue step -- trigger another chunk on the next script
        # run, mirroring the autoplay rerun pattern in ui/replay_panel.py.
        # Either way, if the user clicks Pause, that button sets r2_status
        # to "Paused" at the very top of the NEXT run (before this block
        # runs), so the chunk loop stops after whichever chunk is
        # currently in flight -- it never starts a new one once paused.
        st.rerun()
    else:
        window = min(50, len(metrics.reward))
        moving_avg = float(np.mean(metrics.reward[-window:])) if window else 0.0
        success_rate = float(np.mean(metrics.success[-100:])) if metrics.success else 0.0
        render_progress_panel(
            status=ss["r2_status"], current=ss["r2_episodes_done"], total=ss["r2_target_episodes"],
            elapsed_seconds=ss["r2_elapsed"], latest_reward=metrics.reward[-1] if metrics.reward else None,
            moving_avg_reward=moving_avg, latest_length=metrics.length[-1] if metrics.length else None,
            success_rate=success_rate, exploration_value=agent.epsilon,
        )
        if ss.get("r2_completion_notice") is not None:
            st.warning(
                f"Training budget reached, but the evaluated success rate is only "
                f"**{ss['r2_completion_notice'] * 100:.1f}%** (this room is marked solved at "
                f"**{ROOM_SOLVED_SUCCESS_RATE * 100:.0f}%+**, measured over 100 greedy evaluation "
                "episodes -- same protocol as the Evaluate button). Raise **Number of training "
                "episodes** above and click **Train** again to keep training this same agent -- "
                "it resumes from its current Q-table, it does not restart."
            )

    if evaluate_clicked:
        if ss["r2_episodes_done"] == 0:
            st.warning("Train the agent before evaluating.")
        else:
            ss["r2_eval_metrics"] = evaluate_policy(env, agent, num_episodes=100, base_seed=5000, explore=False)
            untrained_agent = SARSAAgent(n_actions=4, alpha=alpha, gamma=gamma, seed=seed, action_names=ACTION_NAMES)
            ss["r2_untrained_metrics"] = evaluate_policy(env, untrained_agent, num_episodes=100, base_seed=5000, explore=False)

    if run_policy_clicked:
        if ss["r2_episodes_done"] == 0:
            st.warning("Train the agent before running the learned policy.")
        else:
            _snapshot_episode(env, agent, "custom", run_id, seed=seed)

    if compare_clicked:
        def train_fresh_agent(mode: str, eps_start: float, eps_min: float, eps_decay: float, episodes: int):
            local_env = JungleIslandEnv(slip_prob=slip_prob, max_steps=max_steps)
            local_agent = SARSAAgent(
                n_actions=4, alpha=alpha, gamma=gamma, epsilon_start=eps_start, epsilon_min=eps_min,
                epsilon_decay=eps_decay, epsilon_mode=mode, seed=seed, action_names=ACTION_NAMES,
            )
            local_metrics = TrainingMetrics()
            for i in range(episodes):
                res = run_sarsa_episode(local_env, local_agent, max_steps=max_steps, train=True, seed=None)
                local_metrics.add_episode(i, res["total_reward"], res["steps"], res["terminated"], local_agent.epsilon,
                                           snake_encounters=res["snake_encounters"])
            eval_metrics = evaluate_policy(local_env, local_agent, num_episodes=100, base_seed=9000, explore=False)
            return local_metrics, eval_metrics

        decaying_metrics, decaying_eval = train_fresh_agent("decaying", 1.0, 0.05, 0.995, min(1500, num_episodes))
        constant_metrics, constant_eval = train_fresh_agent("constant", 0.3, 0.3, 1.0, min(1500, num_episodes))
        ss["r2_exploration_comparison"] = {
            "decaying_metrics": decaying_metrics, "constant_metrics": constant_metrics,
            "decaying_eval": decaying_eval, "constant_eval": constant_eval,
        }

    st.subheader("🎬 Replay a Saved Voyage")
    episodes = ss["r2_saved_episodes"]
    if not episodes:
        st.info("No saved episodes yet -- train the agent to generate early/mid/late snapshots.")
    else:
        stage_choice = st.selectbox("Choose a training stage to replay", list(episodes.keys()), key="r2_replay_stage")
        record = episodes[stage_choice]

        def _draw(step_idx: int) -> None:
            states_so_far = record.states[: step_idx + 1]
            agent_pos = tuple(states_so_far[-1][:2])
            path = [tuple(s[:2]) for s in states_so_far]
            render_state = env.render_state()
            render_state["agent_pos"] = agent_pos
            render_state["path"] = path
            fig = render_grid(render_state, title=f"Replay -- {stage_choice}")
            st.pyplot(fig, clear_figure=True)

        render_replay_panel(record, key_prefix="r2", on_render=_draw, position_kind="grid")

    st.subheader("📈 Analysis")
    if metrics.episode:
        charts = training_curves(
            metrics.episode, metrics.reward, metrics.moving_average(window=50).tolist(),
            metrics.length, metrics.rolling_success_rate(window=100).tolist(), metrics.epsilon,
        )
        row1 = st.columns(2)
        row1[0].plotly_chart(charts["reward"], use_container_width=True)
        row1[1].plotly_chart(charts["moving_avg"], use_container_width=True)
        row2 = st.columns(2)
        row2[0].plotly_chart(charts["steps"], use_container_width=True)
        row2[1].plotly_chart(charts["success_rate"], use_container_width=True)
        row3 = st.columns(2)
        row3[0].plotly_chart(charts["epsilon"], use_container_width=True)
        if "snake_encounters" in metrics.custom:
            row3[1].plotly_chart(
                line_chart(metrics.episode, {"Snake encounters": metrics.custom["snake_encounters"]},
                           "Snake Encounters per Episode", "Episode", "Count"),
                use_container_width=True,
            )

    if ss["r2_eval_metrics"] is not None:
        em, um = ss["r2_eval_metrics"], ss["r2_untrained_metrics"]
        st.markdown("**Trained vs. Untrained Agent (100 evaluation episodes, exploration disabled)**")
        st.plotly_chart(
            bar_comparison(["Success rate", "Mean reward", "Mean steps"],
                            {"Untrained": [um.success_rate, um.mean_reward, um.mean_steps],
                             "Trained": [em.success_rate, em.mean_reward, em.mean_steps]},
                            "Trained vs Untrained Agent", "Value"),
            use_container_width=True,
        )
        st.caption(f"Trained: success={em.success_rate*100:.1f}%, mean reward={em.mean_reward:.2f}, mean steps={em.mean_steps:.1f}.")

    if ss["r2_exploration_comparison"] is not None:
        comp = ss["r2_exploration_comparison"]
        st.markdown("**Exploration Schedule Comparison (identical map/seed, decaying vs constant epsilon)**")
        d_metrics, c_metrics = comp["decaying_metrics"], comp["constant_metrics"]
        st.plotly_chart(
            line_chart(d_metrics.episode,
                       {"Decaying epsilon": d_metrics.moving_average(50).tolist()[: len(d_metrics.episode)] or d_metrics.reward,
                        "Constant epsilon": c_metrics.moving_average(50).tolist()[: len(c_metrics.episode)] or c_metrics.reward},
                       "Moving-Average Reward: Decaying vs Constant Epsilon", "Episode", "Reward"),
            use_container_width=True,
        )
        d_eval, c_eval = comp["decaying_eval"], comp["constant_eval"]
        st.plotly_chart(
            bar_comparison(["Success rate", "Mean reward", "Snake encounters"],
                            {"Decaying epsilon": [d_eval.success_rate, d_eval.mean_reward, d_eval.safety_metrics.get("snake", 0.0)],
                             "Constant epsilon": [c_eval.success_rate, c_eval.mean_reward, c_eval.safety_metrics.get("snake", 0.0)]},
                            "Decaying vs Constant Epsilon -- Evaluation", "Value"),
            use_container_width=True,
        )

    with st.expander("⬇️ Export Results"):
        if st.button("Prepare export bundle", key="r2_export_btn"):
            run = RunResult(
                run_id=run_id, room="room_2", algorithm="sarsa",
                hyperparameters={
                    "alpha": alpha, "gamma": gamma, "epsilon_start": epsilon_start, "epsilon_min": epsilon_min,
                    "epsilon_decay": epsilon_decay, "epsilon_mode": epsilon_mode, "slip_prob": slip_prob,
                    "num_episodes": num_episodes,
                },
                map_config={"grid_size": 10, "start": env.start, "exit": env.exit},
                seed=seed, training_metrics=metrics, evaluation_metrics=ss["r2_eval_metrics"],
                notes="Room 2 -- Lost Jungle Island (SARSA).",
            )
            run.save()
            zip_bytes = run.export_zip_bytes()
            st.download_button("Download ZIP", data=zip_bytes, file_name=f"{run_id}.zip", mime="application/zip", key="r2_download")
