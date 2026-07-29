"""Room 4 -- Escape by Ship: Deep Q-Network (DQN).

Training is step-based (see ``training/dqn_trainer.py``) rather than
episode-based, because a single episode can be hundreds of physics steps
long. Each Train click runs a bounded number of environment steps so the UI
stays responsive; the in-progress episode persists in session_state across
clicks/reruns.
"""

from __future__ import annotations

import time

import numpy as np
import streamlit as st

from agents.dqn import DQNAgent
from environments.ship_escape import ShipEscapeEnv
from persistence.episode_store import EpisodeRecord, save_episode
from persistence.result_store import RunResult, new_run_id
from training.dqn_trainer import run_dqn_training_chunk
from training.evaluator import collect_episode, evaluate_policy
from training.metrics import TrainingMetrics
from ui.common_controls import param_checkbox, param_int_slider, param_select, param_slider, render_room_header
from ui.navigation import mark_room_completed
from ui.progress_panel import render_progress_panel
from ui.replay_panel import render_replay_panel
from visualization.charts import bar_comparison, line_chart, training_curves
from visualization.continuous_renderer import render_ship_scene

STEPS_PER_CLICK = 3000
STAGE_FRACTIONS = {"early": 0.05, "mid": 0.5, "late": 1.0}
ABLATION_EPISODES = 150
ABLATION_MAX_STEPS = 200
# Spending the full episode budget is not the same as the ship actually
# being able to reach the harbor reliably -- the room is only marked solved
# once a real, frozen-policy evaluation (same protocol as the Evaluate
# button) clears this bar (same pattern as Room 3; matches the >=85% target
# for Room 4 in README.md section 13).
ROOM_SOLVED_SUCCESS_RATE = 0.85


def _init_state() -> None:
    ss = st.session_state
    ss.setdefault("r4_env", None)
    ss.setdefault("r4_agent", None)
    ss.setdefault("r4_run_id", None)
    ss.setdefault("r4_status", "Ready")
    ss.setdefault("r4_metrics", TrainingMetrics())
    ss.setdefault("r4_target_episodes", 800)
    ss.setdefault("r4_train_state", {})
    ss.setdefault("r4_elapsed", 0.0)
    ss.setdefault("r4_snapshot_targets", set())
    ss.setdefault("r4_saved_episodes", {})
    ss.setdefault("r4_eval_metrics", None)
    ss.setdefault("r4_untrained_metrics", None)
    ss.setdefault("r4_ablation", None)
    ss.setdefault("r4_completion_notice", None)


def _reset_all() -> None:
    ss = st.session_state
    for key in ("r4_env", "r4_agent", "r4_run_id", "r4_eval_metrics", "r4_untrained_metrics", "r4_ablation"):
        ss[key] = None
    ss["r4_status"] = "Ready"
    ss["r4_metrics"] = TrainingMetrics()
    ss["r4_train_state"] = {}
    ss["r4_elapsed"] = 0.0
    ss["r4_snapshot_targets"] = set()
    ss["r4_saved_episodes"] = {}
    ss["r4_completion_notice"] = None


def _fresh_rollout_env(env: ShipEscapeEnv) -> ShipEscapeEnv:
    """A standalone environment, same configuration as the live training
    ``env``, for any self-contained reset()+step()-to-completion rollout
    (episode snapshots, Evaluate).

    Room 4's training env is fundamentally different from Rooms 1-3's: a
    single physics episode can be hundreds of steps, so ``run_dqn_training_chunk``
    deliberately does NOT reset it between Train clicks -- its live
    x/y/vx/vy position is persisted in ``st.session_state["r4_train_state"]``
    so the in-progress episode resumes correctly across chunks. Running an
    independent rollout (e.g. ``collect_episode`` or ``evaluate_policy``) on
    that SAME shared object would silently teleport it mid-training-episode
    to wherever the rollout happens to end -- desyncing it from
    ``r4_train_state`` and corrupting the very next transition the training
    loop stores (the tracked "state" passed to the agent would no longer be
    the position ``env`` actually steps from). If the rollout happens to end
    exactly on the harbor, the environment is even left ``terminated``, so
    the next real training step hits ``assert not self.is_terminal()`` and
    crashes outright. Always use a fresh instance for these instead.
    """
    return ShipEscapeEnv(
        current_strength=env.current_strength, wind_strength=env.wind_strength,
        max_steps=env.max_steps, reward_shaping=env.reward_shaping,
    )


def _snapshot_episode(env, agent, stage, run_id, seed=999):
    trace = collect_episode(_fresh_rollout_env(env), agent, seed=seed, explore=False, max_steps=env.max_steps)
    record = EpisodeRecord(
        episode_number=len(st.session_state["r4_metrics"].episode), seed=seed, stage=stage,
        initial_state=trace["initial_state"], states=trace["states"], actions=trace["actions"],
        rewards=trace["rewards"], cumulative_rewards=trace["cumulative_rewards"],
        terminated=trace["terminated"], truncated=trace["truncated"], length=trace["length"],
        epsilon=agent.epsilon, action_values=trace["action_values"], hazard_events=trace["hazard_events"],
    )
    st.session_state["r4_saved_episodes"][stage] = record
    save_episode(run_id, record, name=stage)


def render(meta) -> None:
    _init_state()
    ss = st.session_state

    render_room_header(meta, "⛵")

    with st.expander("📜 The Pirate's Tale & Room Definition", expanded=False):
        st.markdown(
            "Treasure in hand, the pirate boards a ship and must reach the "
            "harbor through open water -- no grid this time, just continuous "
            "position and a handful of discrete velocities. A table can't "
            "represent this state space, so a neural network approximates "
            "Q(s, a) instead: this is Deep Q-Learning (DQN).\n\n"
            "- **State**: `[x, y, vx, vy]` -- x, y continuous in [0, 10] metres, vx, vy in `{-1, 0, 1}` m/s.\n"
            "- **Actions**: 9 velocity vectors (all combinations of vx, vy in `{-1,0,1}`).\n"
            "- **Physics**: updated every `dt = 0.02s`; sea currents add a constant drift, wind adds bounded turbulence inside a mid-area band.\n"
            "- **Reward**: `-0.02` per step, `+0.2`/`-0.2` for progress toward/away from the harbor (if shaping is on), `-40` rock collision, `-30` leaving the area (both reset to start, not terminal), `+100` reaching harbor.\n"
            "- **Terminal state**: reaching the harbor only."
        )

    st.subheader("⚙️ Control Deck")
    c1, c2, c3 = st.columns(3)
    with c1:
        variant_label = param_select("DQN variant", ["Full (replay + target network)", "Replay only (no target network)", "Vanilla (no replay, no target)"], 0,
                                      "The full ablation set from spec section 12 -- see the Ablation experiment below to compare all three directly.", key="r4_variant")
        learning_rate = param_slider("Learning rate", 1e-4, 5e-3, 1e-3, "Adam step size for the Q-network.", step=1e-4, key="r4_lr")
        gamma = param_slider("Discount factor (gamma)", 0.8, 0.999, 0.98, "Importance of future reward.", step=0.005, key="r4_gamma")
    with c2:
        batch_size = param_int_slider("Batch size", 8, 256, 64, "Mini-batch size sampled from the replay buffer per gradient step.", key="r4_batch")
        buffer_size = param_int_slider("Replay buffer size", 500, 50000, 20000, "Maximum number of past transitions retained for sampling.", step=500, key="r4_buffer")
        target_update_freq = param_int_slider("Target update frequency", 10, 1000, 200, "Gradient steps between hard copies of the online network into the target network.", key="r4_target_freq")
    with c3:
        epsilon_start = param_slider("Epsilon start", 0.0, 1.0, 1.0, "Initial random-action probability.", step=0.05, key="r4_eps_start")
        epsilon_min = param_slider("Epsilon minimum", 0.0, 0.5, 0.05, "Floor for epsilon.", step=0.01, key="r4_eps_min")
        epsilon_decay = param_slider("Epsilon decay (per episode)", 0.90, 0.9999, 0.995, "Multiplicative epsilon decay applied at the end of each episode.", step=0.0005, key="r4_eps_decay")

    c4, c5, c6 = st.columns(3)
    with c4:
        hidden_size = param_int_slider("Hidden layer size", 16, 256, 64, "Width of each of the two hidden layers.", step=16, key="r4_hidden")
        num_episodes = param_int_slider("Number of training episodes", 50, 3000, 800, "Total episode budget.", step=50, key="r4_num_episodes")
    with c5:
        current_strength = param_slider("Sea current strength", 0.0, 0.5, 0.15, "Constant drift added to every step.", step=0.01, key="r4_current")
        wind_strength = param_slider("Wind strength", 0.0, 0.5, 0.10, "Random bounded turbulence inside the wind zone.", step=0.01, key="r4_wind")
    with c6:
        max_steps = param_int_slider("Max steps per episode", 100, 1200, 700, "Truncation cutoff (dt=0.02s per step). A route around the rocks takes roughly 380-400 steps even for a near-optimal path, and a rock/boundary hit resets to start without ending the episode -- so the budget needs headroom beyond that for the agent to recover from mistakes, not just for one clean crossing.", step=50, key="r4_max_steps")
        reward_shaping = param_checkbox("Progress reward shaping", True, "Add +0.2/-0.2 for moving closer to/farther from the harbor each step, on top of the terminal +100.", key="r4_shaping")
    seed = param_int_slider("Seed", 0, 9999, 42, "Random seed for reproducible initialization.", key="r4_seed")

    variant = {"Full (replay + target network)": "full", "Replay only (no target network)": "replay_only", "Vanilla (no replay, no target)": "vanilla"}[variant_label]

    needs_rebuild = (
        ss["r4_env"] is None
        or ss["r4_env"].current_strength != current_strength
        or ss["r4_env"].wind_strength != wind_strength
        or ss["r4_env"].reward_shaping != reward_shaping
        or ss["r4_agent"] is None
        or ss["r4_agent"].variant != variant
        # learning_rate/gamma/batch_size/buffer_size/target_update_freq/
        # hidden_size/epsilon_* are baked into DQNAgent at construction and
        # never re-read afterward -- without these checks, dragging any of
        # these sliders silently had no effect on training until an
        # environment slider or the variant selector also happened to change
        # (same bug class fixed in Rooms 1-3's and Room 5's needs_rebuild).
        or ss["r4_agent"].learning_rate != learning_rate
        or ss["r4_agent"].gamma != gamma
        or ss["r4_agent"].batch_size != batch_size
        or ss["r4_agent"].buffer_size != buffer_size
        or ss["r4_agent"].target_update_freq != target_update_freq
        or ss["r4_agent"].hidden_size != hidden_size
        or ss["r4_agent"].epsilon_start != epsilon_start
        or ss["r4_agent"].epsilon_min != epsilon_min
        or ss["r4_agent"].epsilon_decay != epsilon_decay
    )
    if needs_rebuild:
        env = ShipEscapeEnv(current_strength=current_strength, wind_strength=wind_strength, max_steps=max_steps, reward_shaping=reward_shaping)
        agent = DQNAgent(
            variant=variant, hidden_size=hidden_size, learning_rate=learning_rate, gamma=gamma, batch_size=batch_size,
            buffer_size=buffer_size, target_update_freq=target_update_freq, epsilon_start=epsilon_start,
            epsilon_min=epsilon_min, epsilon_decay=epsilon_decay, seed=seed,
        )
        ss["r4_env"] = env
        ss["r4_agent"] = agent
        ss["r4_run_id"] = new_run_id("room_4", f"dqn_{variant}")
        ss["r4_target_episodes"] = num_episodes
        ss["r4_metrics"] = TrainingMetrics()
        ss["r4_train_state"] = {}
        ss["r4_snapshot_targets"] = set()
        ss["r4_saved_episodes"] = {}
        ss["r4_status"] = "Ready"

    env: ShipEscapeEnv = ss["r4_env"]
    env.max_steps = max_steps
    agent: DQNAgent = ss["r4_agent"]
    run_id = ss["r4_run_id"]
    ss["r4_target_episodes"] = num_episodes
    metrics: TrainingMetrics = ss["r4_metrics"]

    btn_cols = st.columns(6)
    train_clicked = btn_cols[0].button("▶ Train", use_container_width=True, key="r4_train_btn")
    pause_clicked = btn_cols[1].button("⏸ Pause", use_container_width=True, key="r4_pause_btn")
    reset_clicked = btn_cols[2].button("🔄 Reset", use_container_width=True, key="r4_reset_btn")
    evaluate_clicked = btn_cols[3].button("✅ Evaluate", use_container_width=True, key="r4_eval_btn")
    run_policy_clicked = btn_cols[4].button("🧭 Run Learned Policy", use_container_width=True, key="r4_run_policy_btn")
    ablation_clicked = btn_cols[5].button("📊 DQN Ablation Study", use_container_width=True, key="r4_ablation_btn")

    if reset_clicked:
        _reset_all()
        st.rerun()
    if pause_clicked:
        ss["r4_status"] = "Paused"

    st.subheader("🌊 The Open Sea")
    game_col, side_col = st.columns([2, 1])
    with game_col:
        fig = render_ship_scene(env.render_state(), title="Escape by Ship")
        st.pyplot(fig, clear_figure=True)
    with side_col:
        st.markdown("**Legend**")
        st.markdown("- Dark circles = rocks (-40, resets to start)\n- Green circle = harbor (+100)\n- Shaded band = wind zone\n- 🔺 = ship")

    if train_clicked:
        ss["r4_status"] = "Training"

    if ss["r4_status"] == "Training":
        progress_placeholder = st.empty()
        start_time = time.perf_counter()
        target = ss["r4_target_episodes"]
        chunk = run_dqn_training_chunk(env, agent, ss["r4_train_state"], n_steps=STEPS_PER_CLICK)
        for ep in chunk["completed_episodes"]:
            metrics.add_episode(
                episode=len(metrics.episode) + 1, reward=ep["total_reward"], length=ep["steps"], success=ep["terminated"],
                epsilon=ep["epsilon"], loss=ep["loss"] if ep["loss"] is not None else float("nan"),
                rock_collisions=ep["rock_collisions"], boundary_exits=ep["boundary_exits"],
                avg_q=ep["avg_q"] if ep["avg_q"] is not None else float("nan"),
            )
            fraction = len(metrics.episode) / max(1, target)
            for stage, threshold in STAGE_FRACTIONS.items():
                if stage not in ss["r4_snapshot_targets"] and fraction >= threshold:
                    _snapshot_episode(env, agent, stage, run_id, seed=seed)
                    ss["r4_snapshot_targets"].add(stage)

        elapsed = time.perf_counter() - start_time
        ss["r4_elapsed"] += elapsed
        window = min(50, len(metrics.reward))
        moving_avg = float(np.mean(metrics.reward[-window:])) if window else 0.0
        success_rate = float(np.mean(metrics.success[-100:])) if metrics.success else 0.0
        with progress_placeholder.container():
            render_progress_panel(
                status="Training", current=len(metrics.episode), total=target, elapsed_seconds=ss["r4_elapsed"],
                latest_reward=metrics.reward[-1] if metrics.reward else None, moving_avg_reward=moving_avg,
                latest_length=metrics.length[-1] if metrics.length else None, success_rate=success_rate,
                exploration_value=agent.epsilon, latest_loss=agent.last_loss,
                room_metric=("Average predicted Q-value", round(agent.last_avg_q, 3) if agent.last_avg_q is not None else float("nan")),
                custom_message="The ship is learning to avoid rocks...",
            )
        if len(metrics.episode) >= target:
            # Spending the full episode budget is not the same as the ship
            # actually being able to reach the harbor reliably -- measure
            # the frozen, greedy policy for real (identical protocol to the
            # Evaluate button, including the same `_fresh_rollout_env` --
            # see its docstring for why the live training `env` cannot be
            # reused for a standalone rollout) before deciding whether this
            # room counts as solved.
            completion_eval = evaluate_policy(_fresh_rollout_env(env), agent, num_episodes=50, base_seed=5000, explore=False)
            if completion_eval.success_rate >= ROOM_SOLVED_SUCCESS_RATE:
                ss["r4_status"] = "Completed"
                ss["r4_completion_notice"] = None
                mark_room_completed(4)
                _snapshot_episode(env, agent, "late", run_id, seed=seed)
                ss["r4_snapshot_targets"].add("late")
            else:
                ss["r4_status"] = "Paused"
                ss["r4_completion_notice"] = completion_eval.success_rate
        # Otherwise r4_status stays "Training" and the rerun below starts
        # the next chunk automatically.

        # Always rerun once more after a chunk: if the target was just
        # reached, this is required to repaint the progress panel through
        # the "else" branch below with status="Completed" (the panel drawn
        # a few lines up is hard-coded to "Training" for this in-flight
        # chunk and would otherwise be left showing a stale "Training"
        # label forever). If the target was NOT reached, this is the
        # auto-continue step -- trigger another chunk on the next script
        # run, mirroring the same pattern in Rooms 2/3. Either way, if the
        # user clicks Pause, that button sets r4_status to "Paused" at the
        # very top of the NEXT run (before this block runs), so the chunk
        # loop stops after whichever chunk is currently in flight -- it
        # never starts a new one once paused.
        st.rerun()
    else:
        window = min(50, len(metrics.reward))
        moving_avg = float(np.mean(metrics.reward[-window:])) if window else 0.0
        success_rate = float(np.mean(metrics.success[-100:])) if metrics.success else 0.0
        render_progress_panel(
            status=ss["r4_status"], current=len(metrics.episode), total=ss["r4_target_episodes"],
            elapsed_seconds=ss["r4_elapsed"], latest_reward=metrics.reward[-1] if metrics.reward else None,
            moving_avg_reward=moving_avg, latest_length=metrics.length[-1] if metrics.length else None,
            success_rate=success_rate, exploration_value=agent.epsilon, latest_loss=agent.last_loss,
        )
        if ss.get("r4_completion_notice") is not None:
            st.warning(
                f"Training budget reached, but the evaluated success rate is only "
                f"**{ss['r4_completion_notice'] * 100:.1f}%** (this room is marked solved at "
                f"**{ROOM_SOLVED_SUCCESS_RATE * 100:.0f}%+**, measured over 50 greedy evaluation "
                "episodes -- same protocol as the Evaluate button). Raise **Number of training "
                "episodes** above and click **Train** again to keep training this same agent -- "
                "it resumes from its current network weights, it does not restart."
            )

    if evaluate_clicked:
        if not metrics.episode:
            st.warning("Train the agent before evaluating.")
        else:
            # Independent envs -- evaluate_policy resets/steps to completion
            # 50 times each; reusing the live training `env` would corrupt
            # its in-progress position the same way a snapshot would (see
            # _fresh_rollout_env).
            ss["r4_eval_metrics"] = evaluate_policy(_fresh_rollout_env(env), agent, num_episodes=50, base_seed=5000, explore=False)
            untrained_agent = DQNAgent(variant=variant, hidden_size=hidden_size, seed=seed)
            ss["r4_untrained_metrics"] = evaluate_policy(_fresh_rollout_env(env), untrained_agent, num_episodes=50, base_seed=5000, explore=False)

    if run_policy_clicked:
        if not metrics.episode:
            st.warning("Train the agent before running the learned policy.")
        else:
            _snapshot_episode(env, agent, "custom", run_id, seed=seed)

    if ablation_clicked:
        with st.spinner("Training all three DQN ablation variants (this may take a little while)..."):
            ablation_results = {}
            for v in ("vanilla", "replay_only", "full"):
                v_env = ShipEscapeEnv(current_strength=current_strength, wind_strength=wind_strength, max_steps=ABLATION_MAX_STEPS, reward_shaping=reward_shaping)
                v_agent = DQNAgent(variant=v, hidden_size=hidden_size, learning_rate=learning_rate, gamma=gamma,
                                    batch_size=batch_size, buffer_size=buffer_size, target_update_freq=target_update_freq,
                                    epsilon_start=epsilon_start, epsilon_min=epsilon_min, epsilon_decay=epsilon_decay, seed=seed)
                v_metrics = TrainingMetrics()
                v_train_state: dict = {}
                steps_done = 0
                while len(v_metrics.episode) < ABLATION_EPISODES and steps_done < ABLATION_EPISODES * ABLATION_MAX_STEPS * 2:
                    chunk = run_dqn_training_chunk(v_env, v_agent, v_train_state, n_steps=1000)
                    steps_done += 1000
                    for ep in chunk["completed_episodes"]:
                        v_metrics.add_episode(len(v_metrics.episode) + 1, ep["total_reward"], ep["steps"], ep["terminated"],
                                               epsilon=ep["epsilon"], loss=ep["loss"] if ep["loss"] is not None else float("nan"))
                v_eval = evaluate_policy(v_env, v_agent, num_episodes=30, base_seed=9000, explore=False)
                ablation_results[v] = {"metrics": v_metrics, "eval": v_eval}
            ss["r4_ablation"] = ablation_results

    st.subheader("🎬 Replay a Saved Voyage")
    episodes = ss["r4_saved_episodes"]
    if not episodes:
        st.info("No saved episodes yet -- train the agent to generate early/mid/late snapshots.")
    else:
        stage_choice = st.selectbox("Choose a training stage to replay", list(episodes.keys()), key="r4_replay_stage")
        record = episodes[stage_choice]

        def _draw(step_idx: int) -> None:
            states_so_far = record.states[: step_idx + 1]
            render_state = env.render_state()
            render_state["ship_pos"] = tuple(states_so_far[-1][:2])
            render_state["path"] = [tuple(s[:2]) for s in states_so_far]
            fig = render_ship_scene(render_state, title=f"Replay -- {stage_choice}")
            st.pyplot(fig, clear_figure=True)

        render_replay_panel(record, key_prefix="r4", on_render=_draw, position_kind="continuous")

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
        valid_loss = [v for v in metrics.loss if not np.isnan(v)]
        if valid_loss:
            row3[0].plotly_chart(line_chart(range(len(valid_loss)), {"Loss": valid_loss}, "DQN Training Loss (Huber)", "Completed episode", "Loss"), use_container_width=True)
        if "avg_q" in metrics.custom:
            row3[1].plotly_chart(line_chart(metrics.episode, {"Average predicted Q": metrics.custom["avg_q"]}, "Average Predicted Q-Value", "Episode", "Q"), use_container_width=True)

    if ss["r4_eval_metrics"] is not None:
        em, um = ss["r4_eval_metrics"], ss["r4_untrained_metrics"]
        st.markdown("**Trained vs. Untrained Agent (50 evaluation episodes, exploration disabled)**")
        st.plotly_chart(
            bar_comparison(["Success rate", "Mean reward", "Mean steps"],
                            {"Untrained": [um.success_rate, um.mean_reward, um.mean_steps],
                             "Trained": [em.success_rate, em.mean_reward, em.mean_steps]},
                            "Trained vs Untrained Agent", "Value"),
            use_container_width=True,
        )
        st.caption(f"Trained: success={em.success_rate*100:.1f}%, mean reward={em.mean_reward:.2f}, mean steps={em.mean_steps:.1f} (target: >=85%).")

    if ss["r4_ablation"] is not None:
        st.markdown(f"**DQN Ablation Study** ({ABLATION_EPISODES} training episodes each, capped at {ABLATION_MAX_STEPS} steps/episode, identical other hyperparameters)")
        ablation = ss["r4_ablation"]
        curves = {}
        for v, data in ablation.items():
            ma = data["metrics"].moving_average(window=20).tolist()
            curves[v] = ma
        max_len = max((len(v) for v in curves.values()), default=0)
        st.plotly_chart(
            line_chart(range(max_len), curves, "Moving-Average Reward by DQN Variant", "Completed episode (windowed)", "Reward"),
            use_container_width=True,
        )
        st.plotly_chart(
            bar_comparison(
                ["Success rate", "Mean reward"],
                {v: [data["eval"].success_rate, data["eval"].mean_reward] for v, data in ablation.items()},
                "DQN Ablation -- Evaluation (30 episodes, greedy)", "Value",
            ),
            use_container_width=True,
        )
        st.caption(
            "Vanilla trains on only the single most recent transition with no target network; Replay-only adds "
            "mini-batch experience replay but still bootstraps off the online network; Full adds a separate, "
            "periodically-synced target network. Compare the curves above for training stability, not just final performance."
        )

    with st.expander("⬇️ Export Results"):
        if st.button("Prepare export bundle", key="r4_export_btn"):
            run = RunResult(
                run_id=run_id, room="room_4", algorithm=f"dqn_{variant}",
                hyperparameters={
                    "learning_rate": learning_rate, "gamma": gamma, "batch_size": batch_size, "buffer_size": buffer_size,
                    "target_update_freq": target_update_freq, "epsilon_start": epsilon_start, "epsilon_min": epsilon_min,
                    "epsilon_decay": epsilon_decay, "hidden_size": hidden_size, "current_strength": current_strength,
                    "wind_strength": wind_strength, "max_steps": max_steps, "reward_shaping": reward_shaping,
                    "num_episodes": num_episodes,
                },
                map_config={"area_size": 10.0, "start": env.start, "harbor": env.harbor},
                seed=seed, training_metrics=metrics, evaluation_metrics=ss["r4_eval_metrics"],
                notes="Room 4 -- Escape by Ship (DQN).",
            )
            run.save()
            zip_bytes = run.export_zip_bytes()
            st.download_button("Download ZIP", data=zip_bytes, file_name=f"{run_id}.zip", mime="application/zip", key="r4_download")
