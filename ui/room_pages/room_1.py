"""Room 1 -- Frozen Treasure Cave: known-model Dynamic Programming.

Wires ``environments.frozen_cave.FrozenCaveEnv`` and
``agents.dynamic_programming`` (Value Iteration / Policy Iteration) into the
four-area room layout: game area, control deck, progress panel, analysis
area.
"""

from __future__ import annotations

import time

import numpy as np
import streamlit as st

from agents.dynamic_programming import PolicyIterationAgent, ValueIterationAgent
from environments.frozen_cave import ACTION_NAMES, FrozenCaveEnv
from persistence.episode_store import EpisodeRecord, save_episode
from persistence.result_store import RunResult, new_run_id
from training.evaluator import collect_episode, evaluate_policy
from ui.common_controls import param_int_slider, param_select, param_slider, render_room_header
from ui.navigation import mark_room_completed
from ui.progress_panel import render_progress_panel
from ui.replay_panel import render_replay_panel
from visualization.charts import bar_comparison, line_chart
from visualization.grid_renderer import render_grid, render_value_heatmap

STAGE_FRACTIONS = {"early": 0.1, "mid": 0.5, "late": 1.0}


def _init_state() -> None:
    ss = st.session_state
    ss.setdefault("r1_agent", None)
    ss.setdefault("r1_env", None)
    ss.setdefault("r1_run_id", None)
    ss.setdefault("r1_status", "Ready")
    ss.setdefault("r1_episodes", {})
    ss.setdefault("r1_eval_metrics", None)
    ss.setdefault("r1_untrained_metrics", None)
    ss.setdefault("r1_comparison", None)
    ss.setdefault("r1_elapsed", 0.0)
    ss.setdefault("r1_snapshot_targets", set())


def _reset_all() -> None:
    ss = st.session_state
    ss["r1_agent"] = None
    ss["r1_env"] = None
    ss["r1_run_id"] = None
    ss["r1_status"] = "Ready"
    ss["r1_episodes"] = {}
    ss["r1_eval_metrics"] = None
    ss["r1_untrained_metrics"] = None
    ss["r1_comparison"] = None
    ss["r1_elapsed"] = 0.0
    ss["r1_snapshot_targets"] = set()


def _values_grid(agent, grid_size: int) -> np.ndarray:
    grid = np.zeros((grid_size, grid_size))
    for (r, c, mask), v in agent.V.items():
        if mask == 0:
            grid[r, c] = v
    return grid


def _mask0_policy(agent) -> dict:
    return {s: a for s, a in agent.policy.items() if s[2] == 0}


def _rollout_policy_arrows(record: EpisodeRecord) -> dict:
    """Policy arrows for the ANIMATED voyage view.

    Built directly from THIS stored rollout's own (state, action) pairs --
    not re-derived from ``agent.policy`` -- so a displayed arrow is
    guaranteed, by construction, to equal the action this specific rollout
    actually took at that cell. This matters because ``agent.policy`` is a
    single dict keyed by the FULL augmented state ``(row, col,
    collected_coins_mask)``; the whole-grid reference view
    (``_mask0_policy``) only shows the mask=0 layer, so once a rollout has
    collected a coin (mask != 0) the optimal action at a given (row, col)
    can legitimately differ between the mask=0 layer and the mask the
    rollout is actually in -- which made the mask=0 arrow at a
    post-coin-pickup cell inconsistent with what the rollout actually did
    there, even though neither the arrow-direction mapping nor the policy
    itself was wrong. Keying by (row, col) instead of the full state also
    means this stays correct for an older 'early'/'mid' snapshot even after
    ``agent.policy`` has since moved on to a later training iteration.
    """
    return {(state[0], state[1]): action for state, action in zip(record.states[:-1], record.actions)}


def _snapshot_episode(env: FrozenCaveEnv, agent, stage: str, run_id: str, seed: int = 999) -> None:
    trace = collect_episode(env, agent, seed=seed, explore=False, max_steps=env.max_steps)
    record = EpisodeRecord(
        episode_number=agent.iterations_run,
        seed=seed,
        stage=stage,
        initial_state=trace["initial_state"],
        states=trace["states"],
        actions=trace["actions"],
        rewards=trace["rewards"],
        cumulative_rewards=trace["cumulative_rewards"],
        terminated=trace["terminated"],
        truncated=trace["truncated"],
        length=trace["length"],
        action_values=trace["action_values"],
        hazard_events=trace["hazard_events"],
        infos=trace["infos"],
    )
    st.session_state["r1_episodes"][stage] = record
    save_episode(run_id, record, name=stage)


def _coin_pickup_info(env: FrozenCaveEnv, record: EpisodeRecord, step_idx: int):
    """Room-1-specific telemetry: was a coin collected on this exact step?
    Derived by diffing the collected-coins bitmask between consecutive
    stored states -- no new environment/algorithm logic involved.
    """
    if step_idx == 0 or step_idx > len(record.states) - 1:
        return None
    prev_state, cur_state = record.states[step_idx - 1], record.states[step_idx]
    if len(prev_state) > 2 and len(cur_state) > 2 and cur_state[2] != prev_state[2]:
        return "🪙 Coin collected!"
    return None


def _render_legend() -> None:
    """Rendered NEXT TO the map (in the side column beside the grid),
    not underneath the whole game area. Plain, always-visible markdown --
    same style as Rooms 2-3's legends -- rather than a collapsed expander,
    so it's actually seen without an extra click.
    """
    st.markdown("**Legend**")
    st.markdown(
        "- ❄ Ice = slippery\n"
        "- ▲ Rock = blocked\n"
        "- ● Coin = +5 (once)\n"
        "- ✕ Ice trap = -8\n"
        "- S = start\n"
        "- ◈ Exit = +100\n"
        "- 🔺 = pirate (current position)\n"
        "- Light blue arrows = greedy policy (no coins collected layer)\n"
        "- Dark red line = executed trajectory so far"
    )


def render(meta) -> None:
    _init_state()
    ss = st.session_state

    render_room_header(meta, "🧊")

    with st.expander("📜 The Pirate's Tale & Room Definition", expanded=False):
        st.markdown(
            "The pirate enters an ancient frozen cave holding an old map that "
            "already shows the cave's full layout and the odds of slipping on "
            "the ice. Because the model is fully known, the optimal route can "
            "be *computed directly* with Dynamic Programming -- no trial and "
            "error needed.\n\n"
            "- **State space**: `(row, column, collected_coins_mask)` on a fixed 10x10 grid.\n"
            "- **Action space**: `0=Up, 1=Down, 2=Left, 3=Right`.\n"
            "- **Transition model**: on ice, the intended direction happens with "
            "probability `1 - slip_prob`, and each of the two perpendicular "
            "directions with `slip_prob / 2`. Walking into a rock or the "
            "boundary leaves the agent in place.\n"
            "- **Reward**: step `-1`, invalid move `-2`, coin `+5`, ice trap `-8`, exit `+100`.\n"
            "- **Terminal state**: reaching the exit is the only terminal state."
        )

    # ------------------------------------------------------------------
    # Control deck
    # ------------------------------------------------------------------
    st.subheader("⚙️ Control Deck")
    c1, c2, c3 = st.columns(3)
    with c1:
        algorithm_label = param_select(
            "Algorithm", ["Value Iteration", "Policy Iteration"], 0,
            "Value Iteration sweeps all states directly toward the optimal value "
            "function. Policy Iteration alternates fully evaluating the current "
            "policy with greedily improving it.",
            key="r1_algorithm",
        )
        gamma = param_slider(
            "Discount factor (gamma)", 0.5, 0.999, 0.95,
            "How much future reward matters relative to immediate reward. Close to 1 favors long-term planning.",
            step=0.01, key="r1_gamma",
        )
    with c2:
        theta = param_slider(
            "Convergence threshold (theta)", 1e-6, 1e-2, 1e-4,
            "Iteration stops once the largest value-function change across all "
            "states falls below this threshold.",
            step=1e-6, key="r1_theta",
        )
        max_iterations = param_int_slider(
            "Max iterations", 10, 1000, 500,
            "Safety cap on how many sweeps/rounds Dynamic Programming may run.",
            key="r1_max_iter",
        )
    with c3:
        slip_prob = param_slider(
            "Slip probability", 0.0, 0.9, 0.30,
            "Total probability that the agent slips off its intended direction "
            "on an ice tile (split evenly between the two perpendicular directions).",
            step=0.05, key="r1_slip",
        )
        num_coins = param_int_slider(
            "Number of coins", 0, 4, 3,
            "More coins enlarge the state space (each coin doubles it) -- kept "
            "small so Dynamic Programming remains practical.",
            key="r1_num_coins",
        )
    seed = param_int_slider("Evaluation / replay seed", 0, 9999, 42, "Seed used for evaluation episodes and policy rollouts.", key="r1_seed")

    algorithm_key = "value_iteration" if algorithm_label == "Value Iteration" else "policy_iteration"

    needs_rebuild = (
        ss["r1_env"] is None
        or ss["r1_env"].slip_prob != slip_prob
        or ss["r1_env"].num_coins != num_coins
        or ss["r1_agent"] is None
        or ss["r1_agent"].name != algorithm_label
        # gamma/theta are baked into the agent at construction time and are
        # never re-read afterward (step_iteration uses self.gamma/self.theta,
        # not a live slider value) -- without these two checks, dragging
        # either slider silently had no effect on training until some other
        # parameter also happened to force a rebuild.
        or ss["r1_agent"].gamma != gamma
        or ss["r1_agent"].theta != theta
    )

    btn_cols = st.columns(6)
    train_clicked = btn_cols[0].button("▶ Train", use_container_width=True)
    pause_clicked = btn_cols[1].button("⏸ Pause", use_container_width=True)
    reset_clicked = btn_cols[2].button("🔄 Reset", use_container_width=True)
    evaluate_clicked = btn_cols[3].button("✅ Evaluate", use_container_width=True)
    run_policy_clicked = btn_cols[4].button("🧭 Run Learned Policy", use_container_width=True)
    compare_clicked = btn_cols[5].button("📊 Compare VI vs PI", use_container_width=True)

    if reset_clicked:
        _reset_all()
        st.rerun()

    if needs_rebuild and not reset_clicked:
        env = FrozenCaveEnv(slip_prob=slip_prob, num_coins=num_coins, max_steps=200)
        env.reset(seed=seed)
        agent_cls = ValueIterationAgent if algorithm_key == "value_iteration" else PolicyIterationAgent
        agent = agent_cls(env, gamma=gamma, theta=theta, max_iterations=max_iterations)
        ss["r1_env"] = env
        ss["r1_agent"] = agent
        ss["r1_run_id"] = new_run_id("room_1", algorithm_key)
        ss["r1_status"] = "Ready"
        ss["r1_episodes"] = {}
        ss["r1_snapshot_targets"] = set()

    env: FrozenCaveEnv = ss["r1_env"]
    agent = ss["r1_agent"]
    run_id = ss["r1_run_id"]

    if pause_clicked:
        ss["r1_status"] = "Paused"

    # ------------------------------------------------------------------
    # Training (iterative sweeps), progress panel
    # ------------------------------------------------------------------
    if train_clicked:
        ss["r1_status"] = "Training"
        progress_placeholder = st.empty()
        start_time = time.perf_counter()
        iterations_this_click = 0
        target_iterations = max_iterations
        while agent.iterations_run < target_iterations and not agent.converged:
            agent.step_iteration()
            iterations_this_click += 1
            elapsed = time.perf_counter() - start_time
            with progress_placeholder.container():
                render_progress_panel(
                    status="Training",
                    current=agent.iterations_run,
                    total=target_iterations,
                    elapsed_seconds=elapsed,
                    latest_reward=None,
                    room_metric=("Max value change (delta)", round(agent.delta_history[-1], 5)),
                    custom_message="Updating the treasure map with Dynamic Programming...",
                )
            # Snapshot representative "episodes" (greedy rollouts) at early / mid / converged stages.
            fraction = agent.iterations_run / max(1, target_iterations)
            for stage, threshold in STAGE_FRACTIONS.items():
                if stage not in ss["r1_snapshot_targets"] and (fraction >= threshold or agent.converged):
                    _snapshot_episode(env, agent, stage, run_id, seed=seed)
                    ss["r1_snapshot_targets"].add(stage)
            time.sleep(0.01)  # cosmetic pacing only, so the progress bar is visibly incremental
            if agent.converged:
                break
        ss["r1_elapsed"] += time.perf_counter() - start_time
        ss["r1_status"] = "Completed" if agent.converged else "Paused"
        if agent.converged:
            mark_room_completed(1)
            _snapshot_episode(env, agent, "late", run_id, seed=seed)
            ss["r1_snapshot_targets"].add("late")
            # app.py draws the sidebar BEFORE this room's own render(), so
            # the sidebar drawn earlier in this exact script run still shows
            # the pre-completion "Locked" state for Room 2 -- without this,
            # it would stay stale until some unrelated later click happened
            # to trigger a fresh rerun. Force one now so the sidebar (and
            # everything else) repaints immediately with Room 2 unlocked.
            st.rerun()

    render_progress_panel(
        status=ss["r1_status"],
        current=agent.iterations_run,
        total=max_iterations,
        elapsed_seconds=ss["r1_elapsed"],
        room_metric=("Max value change (delta)", round(agent.delta_history[-1], 5) if agent.delta_history else float("nan")),
        custom_message=None,
    )

    # ------------------------------------------------------------------
    # Evaluation / Run learned policy
    # ------------------------------------------------------------------
    if evaluate_clicked:
        if agent.iterations_run == 0:
            st.warning("Train the agent before evaluating -- there is no learned policy yet.")
        else:
            ss["r1_status"] = "Evaluating"
            ss["r1_eval_metrics"] = evaluate_policy(env, agent, num_episodes=100, base_seed=1000, explore=False)
            untrained_cls = ValueIterationAgent if algorithm_key == "value_iteration" else PolicyIterationAgent
            untrained_agent = untrained_cls(env, gamma=gamma, theta=theta, max_iterations=1)
            ss["r1_untrained_metrics"] = evaluate_policy(env, untrained_agent, num_episodes=100, base_seed=1000, explore=False)
            ss["r1_status"] = "Completed" if agent.converged else "Ready"

    if run_policy_clicked:
        if agent.iterations_run == 0:
            st.warning("Train the agent before running the learned policy.")
        else:
            _snapshot_episode(env, agent, "custom", run_id, seed=seed)
            # Immediately switch the map to this fresh voyage and start
            # animating it -- clicking the button must visibly show the
            # pirate moving, not just silently compute a path in the
            # background (see the "Learned-Policy Voyage" section below).
            ss["r1_status"] = "Replaying"
            ss["r1_replay_stage"] = "custom"
            ss["r1_replay_idx"] = 0
            ss["r1_replay_playing"] = True
            st.rerun()

    if compare_clicked:
        vi = ValueIterationAgent(env, gamma=gamma, theta=theta, max_iterations=max_iterations)
        t0 = time.perf_counter()
        while vi.iterations_run < max_iterations and not vi.converged:
            vi.step_iteration()
        vi_time = time.perf_counter() - t0

        pi = PolicyIterationAgent(env, gamma=gamma, theta=theta, max_iterations=max_iterations)
        t0 = time.perf_counter()
        while pi.iterations_run < max_iterations and not pi.converged:
            pi.step_iteration()
        pi_time = time.perf_counter() - t0

        common_states = [s for s in vi.states if s[2] == 0]
        value_diff = max(abs(vi.V[s] - pi.V[s]) for s in common_states)
        disagreement = np.mean([vi.policy[s] != pi.policy[s] for s in common_states if (s[0], s[1]) != env.exit])

        ss["r1_comparison"] = {
            "vi_iterations": vi.iterations_run, "pi_iterations": pi.iterations_run,
            "vi_time": vi_time, "pi_time": pi_time,
            "vi_converged": vi.converged, "pi_converged": pi.converged,
            "value_diff": value_diff, "disagreement": float(disagreement),
        }

    # ------------------------------------------------------------------
    # Game area: one 10x10 grid, animated with the learned-policy voyage
    # whenever a saved episode is selected, otherwise the idle map.
    # ------------------------------------------------------------------
    st.subheader("🗺️ The Cave")
    episodes = ss["r1_episodes"]

    if episodes:
        stage_options = list(episodes.keys())
        # Seed (not pass as `index=`) the default so the widget's own
        # session_state (key="r1_replay_stage") is the single source of
        # truth -- passing both `index=` and a `key` whose session_state
        # value was already set programmatically (by the Run Learned Policy
        # button) triggers a Streamlit warning and risks the same kind of
        # stale-value desync fixed in ui/replay_panel.py's step slider.
        if ss.get("r1_replay_stage") not in stage_options:
            ss["r1_replay_stage"] = stage_options[-1]
        stage_choice = st.selectbox(
            "Voyage to display",
            stage_options,
            key="r1_replay_stage",
            help="Pick a training-stage snapshot -- or the latest 'Run Learned Policy' voyage -- to animate on the map.",
        )
        record = episodes[stage_choice]

        def _draw(step_idx: int) -> None:
            states_so_far = record.states[: step_idx + 1]
            agent_pos = tuple(states_so_far[-1][:2])
            path = [tuple(s[:2]) for s in states_so_far]
            collected = set()
            if len(states_so_far[-1]) > 2:
                mask = states_so_far[-1][2]
                for i, pos in enumerate(env.coin_positions):
                    if mask & (1 << i):
                        collected.add(pos)
            render_state = env.render_state()
            render_state["agent_pos"] = agent_pos
            render_state["path"] = path
            render_state["collected_coins"] = collected
            # env.render_state()'s cell_types only marks a position "coin"
            # if the LIVE env's CURRENT collected_mask says it's still
            # uncollected -- for an animated replay of an earlier snapshot
            # (or after the live env has since collected coins in a later
            # run), that's the wrong mask: a coin the live env now considers
            # already collected would never be listed as "coin" at all, so
            # it silently disappeared from every replay frame regardless of
            # THIS frame's own mask. Rebuild the coin entries using this
            # frame's mask instead, mirroring the same "don't overwrite an
            # already-claimed cell" guard FrozenCaveEnv.render_state() uses.
            for i, pos in enumerate(env.coin_positions):
                if pos in collected:
                    render_state["cell_types"].pop(pos, None)
                elif pos not in render_state["cell_types"] or render_state["cell_types"][pos] == "coin":
                    render_state["cell_types"][pos] = "coin"
            fig = render_grid(
                render_state, title=f"{stage_choice.title()} voyage",
                policy=_rollout_policy_arrows(record), show_path=True,
            )
            st.pyplot(fig, clear_figure=True, use_container_width=True)

        render_replay_panel(
            record, key_prefix="r1", on_render=_draw,
            action_names=ACTION_NAMES,
            extra_info_fn=lambda step_idx: _coin_pickup_info(env, record, step_idx),
            position_kind="grid",
            sidebar_footer_fn=_render_legend,
        )
    else:
        # Match render_replay_panel's ~60/40 column split so the idle map is
        # the same size as the animated one, instead of stretching to the
        # full page width. The legend goes in the side column, next to the
        # map, instead of underneath it.
        idle_grid_col, idle_legend_col = st.columns([1.5, 1])
        with idle_grid_col:
            fig = render_grid(env.render_state(), title="Frozen Treasure Cave", policy=_mask0_policy(agent))
            st.pyplot(fig, clear_figure=True, use_container_width=True)
            st.caption(
                "Train the agent, then click **Run Learned Policy** to watch the pirate navigate the "
                "cave step by step, or wait for the automatic early/mid/converged snapshots."
            )
        with idle_legend_col:
            _render_legend()

    # ------------------------------------------------------------------
    # Analysis area
    # ------------------------------------------------------------------
    st.subheader("📈 Analysis")

    if agent.delta_history:
        st.plotly_chart(
            line_chart(range(1, len(agent.delta_history) + 1), {"max value delta": agent.delta_history},
                       "Convergence: Max Value Change per Iteration", "Iteration", "Max |delta V|", log_y=True),
            use_container_width=True,
        )
        st.caption(f"Iterations to convergence: **{agent.iterations_run}** (converged={agent.converged})")

    # The learned policy's arrows are already overlaid on the single game
    # map above, so Analysis only adds the value heatmap here rather than a
    # second, duplicate policy-arrow grid.
    values_grid = _values_grid(agent, env.render_state()["grid_size"])
    st.pyplot(
        render_value_heatmap(values_grid, env.exit, env.rocks, "State-Value Heatmap (no coins collected)"),
        clear_figure=True, use_container_width=True,
    )

    if ss["r1_eval_metrics"] is not None:
        em = ss["r1_eval_metrics"]
        um = ss["r1_untrained_metrics"]
        st.markdown("**Trained vs. Untrained Agent (100 evaluation episodes, exploration disabled)**")
        st.plotly_chart(
            bar_comparison(
                ["Success rate", "Mean reward", "Mean steps"],
                {
                    "Untrained (0 iterations)": [um.success_rate, um.mean_reward, um.mean_steps],
                    "Trained": [em.success_rate, em.mean_reward, em.mean_steps],
                },
                "Trained vs Untrained Agent", "Value",
            ),
            use_container_width=True,
        )
        st.caption(
            f"Trained: success={em.success_rate * 100:.1f}%, mean reward={em.mean_reward:.2f}, "
            f"mean steps={em.mean_steps:.1f} (target: >=90% success over 100 episodes)."
        )

    if ss["r1_comparison"] is not None:
        comp = ss["r1_comparison"]
        st.markdown("**Value Iteration vs Policy Iteration (same map, gamma, theta, slip probability)**")
        st.plotly_chart(
            bar_comparison(
                ["Iterations", "Runtime (s)"],
                {
                    "Value Iteration": [comp["vi_iterations"], comp["vi_time"]],
                    "Policy Iteration": [comp["pi_iterations"], comp["pi_time"]],
                },
                "Value Iteration vs Policy Iteration", "Value",
            ),
            use_container_width=True,
        )
        st.caption(
            f"Max |V_VI - V_PI| across shared states: {comp['value_diff']:.5f} · "
            f"Policy disagreement rate: {comp['disagreement'] * 100:.2f}%"
        )

        # -- Compact interpretation of the comparison above, computed
        # directly from the measured comp values -- no hard-coded numbers,
        # no new experiment logic, no new chart.
        policy_agreement_pct = (1.0 - comp["disagreement"]) * 100
        st.markdown("**Comparison Summary**")
        st.dataframe(
            {
                "Metric": [
                    "Iterations to convergence", "Runtime (s)", "Converged",
                    "Final policy agreement", "Max value-function difference",
                ],
                "Value Iteration": [
                    comp["vi_iterations"], f"{comp['vi_time']:.4f}",
                    "Yes" if comp.get("vi_converged") else "No",
                    f"{policy_agreement_pct:.2f}%", f"{comp['value_diff']:.5f}",
                ],
                "Policy Iteration": [
                    comp["pi_iterations"], f"{comp['pi_time']:.4f}",
                    "Yes" if comp.get("pi_converged") else "No",
                    f"{policy_agreement_pct:.2f}%", f"{comp['value_diff']:.5f}",
                ],
            },
            hide_index=True,
            use_container_width=True,
        )

        findings = []
        if comp["vi_iterations"] < comp["pi_iterations"]:
            findings.append("Value Iteration converged in fewer outer iterations.")
        elif comp["pi_iterations"] < comp["vi_iterations"]:
            findings.append("Policy Iteration converged in fewer outer iterations.")
        else:
            findings.append("Both algorithms took the same number of iterations to converge.")

        if comp["vi_time"] < comp["pi_time"]:
            findings.append("Value Iteration completed faster in wall-clock time for this run.")
        elif comp["pi_time"] < comp["vi_time"]:
            findings.append("Policy Iteration completed faster in wall-clock time for this run.")
        else:
            findings.append("Both algorithms completed in almost the same wall-clock time for this run.")

        if comp["disagreement"] == 0.0:
            findings.append("Both algorithms produced the same final policy.")
        elif comp["value_diff"] < 1e-3:
            findings.append("The final value functions are numerically almost identical.")
        else:
            findings.append(
                f"The learned policies differ on {comp['disagreement'] * 100:.1f}% of shared states, "
                f"with a maximum value-function difference of {comp['value_diff']:.5f}."
            )

        st.markdown("**Key Findings**")
        st.markdown("\n".join(f"- {finding}" for finding in findings))
        st.caption("Both methods solve the same MDP, but they differ in how they reach the solution.")

    with st.expander("⬇️ Export Results"):
        if st.button("Prepare export bundle", key="r1_export_btn"):
            run = RunResult(
                run_id=run_id,
                room="room_1",
                algorithm=algorithm_key,
                hyperparameters={
                    "gamma": gamma, "theta": theta, "max_iterations": max_iterations,
                    "slip_prob": slip_prob, "num_coins": num_coins,
                },
                map_config={"grid_size": 10, "start": env.start, "exit": env.exit},
                seed=seed,
                evaluation_metrics=ss["r1_eval_metrics"],
                notes="Room 1 -- Frozen Treasure Cave (Dynamic Programming).",
            )
            run.save()
            zip_bytes = run.export_zip_bytes()
            st.download_button(
                "Download ZIP", data=zip_bytes, file_name=f"{run_id}.zip", mime="application/zip", key="r1_download",
            )
