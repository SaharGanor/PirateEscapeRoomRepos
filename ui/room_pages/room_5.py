"""Room 5 -- Pirate Sea Escape: PPO with partial observation and a new
randomized ocean every episode.

Training proceeds one PPO UPDATE at a time (collect a rollout, then run the
clipped-surrogate optimization over it); a few updates run per Train click
so progress is visible without making a single click too slow.
"""

from __future__ import annotations

import time

import numpy as np
import streamlit as st

from agents.ppo import PPOAgent
from environments.pirate_sea import PirateSeaEnv
from persistence.episode_store import EpisodeRecord, save_episode
from persistence.result_store import RunResult, new_run_id
from training.evaluator import collect_episode, evaluate_policy
from training.metrics import TrainingMetrics
from training.ppo_trainer import run_ppo_update
from ui.common_controls import param_checkbox, param_int_slider, param_select, param_slider, render_room_header
from ui.navigation import mark_room_completed
from ui.progress_panel import render_progress_panel
from ui.replay_panel import render_replay_panel
from visualization.charts import bar_comparison, line_chart, training_curves
from visualization.continuous_renderer import render_ocean_scene

UPDATES_PER_CLICK = 3
STAGE_FRACTIONS = {"early": 0.05, "mid": 0.5, "late": 1.0}
GENERALIZATION_SEED_BASE = 50000
OBS_RANGE_EXPERIMENT_VALUES = [1, 2, 4, 6, 10]
# Spending the full update budget is not the same as the ship actually being
# able to reach the harbor reliably -- the room is only marked solved once a
# real, frozen-policy evaluation (same protocol as the Evaluate button)
# clears this bar (same pattern as Room 3; matches the >=80% held-out target
# for Room 5 in README.md section 13).
ROOM_SOLVED_SUCCESS_RATE = 0.80


def _init_state() -> None:
    ss = st.session_state
    ss.setdefault("r5_env", None)
    ss.setdefault("r5_agent", None)
    ss.setdefault("r5_run_id", None)
    ss.setdefault("r5_status", "Ready")
    ss.setdefault("r5_metrics", TrainingMetrics())
    ss.setdefault("r5_target_updates", 150)
    ss.setdefault("r5_train_state", {})
    ss.setdefault("r5_elapsed", 0.0)
    ss.setdefault("r5_snapshot_targets", set())
    ss.setdefault("r5_saved_episodes", {})
    ss.setdefault("r5_eval_metrics", None)
    ss.setdefault("r5_untrained_metrics", None)
    ss.setdefault("r5_generalization", None)
    ss.setdefault("r5_obs_range_experiment", None)
    ss.setdefault("r5_completion_notice", None)


def _reset_all() -> None:
    ss = st.session_state
    for key in ("r5_env", "r5_agent", "r5_run_id", "r5_eval_metrics", "r5_untrained_metrics",
                "r5_generalization", "r5_obs_range_experiment"):
        ss[key] = None
    ss["r5_status"] = "Ready"
    ss["r5_metrics"] = TrainingMetrics()
    ss["r5_train_state"] = {}
    ss["r5_elapsed"] = 0.0
    ss["r5_snapshot_targets"] = set()
    ss["r5_saved_episodes"] = {}
    ss["r5_completion_notice"] = None


def _snapshot_episode(env, agent, stage, run_id, seed=999):
    trace = collect_episode(env, agent, seed=seed, explore=False, max_steps=env.max_steps)
    record = EpisodeRecord(
        episode_number=len(st.session_state["r5_metrics"].episode), seed=seed, stage=stage,
        initial_state=trace["initial_state"], states=trace["states"], actions=trace["actions"],
        rewards=trace["rewards"], cumulative_rewards=trace["cumulative_rewards"],
        terminated=trace["terminated"], truncated=trace["truncated"], length=trace["length"],
        action_values=trace["action_values"], hazard_events=trace["hazard_events"],
    )
    st.session_state["r5_saved_episodes"][stage] = record
    save_episode(run_id, record, name=stage)


def render(meta) -> None:
    _init_state()
    ss = st.session_state

    render_room_header(meta, "🌊")

    with st.expander("📜 The Pirate's Tale & Room Definition", expanded=False):
        st.markdown(
            "The final voyage: a brand-new sea is generated every episode, "
            "full of rocks, enemy ships, mines and monsters, and the pirate "
            "can only see what is nearby. PPO learns a stochastic policy "
            "directly (an actor) alongside a value estimate (a critic), "
            "using a clipped objective so updates never move the policy too "
            "far at once.\n\n"
            "- **Observation**: ship position/velocity, relative bearing and distance to the harbor, plus the nearest *k* obstacles within the observation range (relative position, distance, type, zero-padded, with an explicit padding flag).\n"
            "- **Reward**: `-0.02`/step, `+0.3`/`-0.3` progress shaping, `-2.5` inside an obstacle's danger zone, `+0.5` one-time safe-escape bonus, `-50` collision, `-30` boundary (both reset, not terminal), `+200` harbor.\n"
            "- **Terminal state**: reaching the harbor only."
        )

    st.subheader("⚙️ Control Deck")
    c1, c2, c3 = st.columns(3)
    with c1:
        learning_rate = param_slider("Learning rate", 1e-5, 3e-3, 3e-4, "Adam step size for the actor-critic network.", step=1e-5, key="r5_lr")
        gamma = param_slider("Discount factor (gamma)", 0.9, 0.999, 0.99, "Importance of future reward.", step=0.001, key="r5_gamma")
        gae_lambda = param_slider("GAE lambda", 0.8, 1.0, 0.95, "Bias-variance tradeoff for advantage estimation (1.0 = pure Monte Carlo, 0 = pure TD).", step=0.01, key="r5_lambda")
    with c2:
        clip_range = param_slider("PPO clip range", 0.05, 0.4, 0.2, "Limits how far a single update can move the policy for any one action.", step=0.01, key="r5_clip")
        entropy_coef = param_slider("Entropy coefficient", 0.0, 0.05, 0.01, "Encourages continued exploration by rewarding policy randomness.", step=0.001, key="r5_entropy")
        value_coef = param_slider("Value loss coefficient", 0.1, 1.0, 0.5, "Weight of the critic's value-function loss in the total loss.", step=0.05, key="r5_value_coef")
    with c3:
        batch_size = param_int_slider("Mini-batch size", 16, 512, 64, "Size of each gradient-step mini-batch drawn from the rollout.", step=16, key="r5_batch")
        rollout_length = param_int_slider("Rollout length", 256, 4096, 2048, "Environment steps collected before each PPO update.", step=256, key="r5_rollout")
        num_epochs = param_int_slider("Epochs per update", 1, 10, 4, "How many passes over the rollout data each update performs.", key="r5_epochs")

    c4, c5, c6 = st.columns(3)
    with c4:
        observation_range = param_slider("Observation range (metres)", 1.0, 10.0, 4.0, "Obstacles farther than this (centre-to-centre) are invisible to the agent.", step=0.5, key="r5_obs_range")
        max_visible_obstacles = param_int_slider("Max visible obstacles", 1, 10, 5, "Fixed number of nearest-obstacle slots encoded in the observation.", key="r5_max_visible")
    with c5:
        num_obstacles = param_int_slider("Number of obstacles", 0, 15, 6, "Base obstacle count (randomized each episode by the environment-randomness level).", key="r5_num_obstacles")
        obstacle_speed = param_slider("Obstacle speed (m/s)", 0.0, 1.0, 0.0, "0 = static obstacles; higher values make obstacles move and bounce within the area.", step=0.1, key="r5_obs_speed")
    with c6:
        randomness_level = param_slider("Environment randomness level", 0.0, 2.0, 1.0, "Scales how much the start/harbor position and obstacle count vary between episodes.", step=0.1, key="r5_randomness")
        num_updates = param_int_slider("Number of PPO updates", 10, 1000, 150, "Total training-update budget.", step=10, key="r5_num_updates")
    ship_speed = param_slider("Ship speed multiplier", 0.5, 3.0, 2.0, "Multiplies the ship's base movement speed. Higher values shorten the ~350-400 step crossing horizon, which is what actually makes reaching the harbor learnable within a normal training budget.", step=0.1, key="r5_ship_speed")
    max_steps = param_int_slider("Max steps per episode", 100, 750, 550, "Truncation cutoff per episode. The ship needs roughly 350-400 steps to cross the sea diagonally at its fixed speed even on a direct path, so values below ~400 make the harbor unreachable regardless of training.", step=25, key="r5_max_steps")
    reward_shaping = param_checkbox("Progress reward shaping", True, "Add +0.3/-0.3 for moving closer to/farther from the harbor.", key="r5_shaping")
    seed = param_int_slider("Seed", 0, 9999, 42, "Random seed for reproducible training-map generation.", key="r5_seed")

    needs_rebuild = (
        ss["r5_env"] is None
        or ss["r5_env"].num_obstacles != num_obstacles
        or ss["r5_env"].max_visible_obstacles != max_visible_obstacles
        or ss["r5_env"].obstacle_speed != obstacle_speed
        or ss["r5_env"].randomness_level != randomness_level
        or ss["r5_env"].reward_shaping != reward_shaping
        or ss["r5_agent"] is None
        # learning_rate/gamma/gae_lambda/clip_range/entropy_coef/value_coef/
        # batch_size/num_epochs are baked into PPOAgent at construction and
        # never re-read afterward -- without these checks, dragging any of
        # these sliders silently had no effect on training until an
        # environment slider also happened to change (same bug class fixed
        # in Rooms 1-3's needs_rebuild). rollout_length is NOT here -- it's
        # read fresh every click and passed straight to run_ppo_update, so it
        # never had this bug. observation_range/max_steps/ship_speed are also
        # not here -- they're live-mutated onto the existing env a few lines
        # below every rerun instead, the other valid way to handle a
        # hyperparameter change.
        or ss["r5_agent"].learning_rate != learning_rate
        or ss["r5_agent"].gamma != gamma
        or ss["r5_agent"].gae_lambda != gae_lambda
        or ss["r5_agent"].clip_range != clip_range
        or ss["r5_agent"].entropy_coef != entropy_coef
        or ss["r5_agent"].value_coef != value_coef
        or ss["r5_agent"].batch_size != batch_size
        or ss["r5_agent"].num_epochs != num_epochs
    )
    if needs_rebuild:
        env = PirateSeaEnv(
            num_obstacles=num_obstacles, max_visible_obstacles=max_visible_obstacles,
            observation_range=observation_range, obstacle_speed=obstacle_speed, ship_speed=ship_speed,
            randomness_level=randomness_level, max_steps=max_steps, reward_shaping=reward_shaping,
        )
        agent = PPOAgent(
            obs_dim=env.obs_dim, learning_rate=learning_rate, gamma=gamma, gae_lambda=gae_lambda,
            clip_range=clip_range, entropy_coef=entropy_coef, value_coef=value_coef,
            batch_size=batch_size, num_epochs=num_epochs, seed=seed,
        )
        ss["r5_env"] = env
        ss["r5_agent"] = agent
        ss["r5_run_id"] = new_run_id("room_5", "ppo")
        ss["r5_target_updates"] = num_updates
        ss["r5_metrics"] = TrainingMetrics()
        ss["r5_train_state"] = {}
        ss["r5_snapshot_targets"] = set()
        ss["r5_saved_episodes"] = {}
        ss["r5_status"] = "Ready"

    env: PirateSeaEnv = ss["r5_env"]
    env.observation_range = observation_range
    env.max_steps = max_steps
    env.ship_speed = ship_speed
    agent: PPOAgent = ss["r5_agent"]
    run_id = ss["r5_run_id"]
    ss["r5_target_updates"] = num_updates
    metrics: TrainingMetrics = ss["r5_metrics"]

    btn_cols = st.columns(4)
    train_clicked = btn_cols[0].button("▶ Train", use_container_width=True, key="r5_train_btn")
    pause_clicked = btn_cols[1].button("⏸ Pause", use_container_width=True, key="r5_pause_btn")
    reset_clicked = btn_cols[2].button("🔄 Reset", use_container_width=True, key="r5_reset_btn")
    evaluate_clicked = btn_cols[3].button("✅ Evaluate", use_container_width=True, key="r5_eval_btn")
    btn_cols2 = st.columns(4)
    run_policy_clicked = btn_cols2[0].button("🧭 Run Learned Policy", use_container_width=True, key="r5_run_policy_btn")
    generalize_clicked = btn_cols2[1].button("🗺️ Generate Random Ocean + Run Policy", use_container_width=True, key="r5_generalize_btn")
    obs_range_exp_clicked = btn_cols2[2].button("📊 Observation-Range Experiment", use_container_width=True, key="r5_obsrange_btn")

    if reset_clicked:
        _reset_all()
        st.rerun()
    if pause_clicked:
        ss["r5_status"] = "Paused"

    st.subheader("🌊 The Uncharted Sea")
    game_col, side_col = st.columns([2, 1])
    with game_col:
        fig = render_ocean_scene(env.render_state(), title="Pirate Sea Escape", observation_range=observation_range)
        st.pyplot(fig, clear_figure=True)
    with side_col:
        st.markdown("**Legend**")
        st.markdown(
            "- Dark grey = rock, red = enemy ship, bright red = mine, purple = monster\n"
            "- Faded circles = currently INVISIBLE (outside observation range)\n"
            "- Dashed circle = observation range\n- Green = harbor\n- 🔺 = ship"
        )

    if train_clicked:
        ss["r5_status"] = "Training"

    if ss["r5_status"] == "Training":
        progress_placeholder = st.empty()
        start_time = time.perf_counter()
        target = ss["r5_target_updates"]
        updates_done_this_click = 0
        last_update_metrics = None
        while len(metrics.custom.get("policy_loss", [])) < target and updates_done_this_click < UPDATES_PER_CLICK:
            chunk = run_ppo_update(env, agent, ss["r5_train_state"], rollout_length=rollout_length)
            last_update_metrics = chunk["update_metrics"]
            updates_done_this_click += 1
            update_index = len(metrics.custom.get("policy_loss", [])) + 1
            mean_ep_reward = float(np.mean([e["total_reward"] for e in chunk["completed_episodes"]])) if chunk["completed_episodes"] else float("nan")
            mean_ep_len = float(np.mean([e["steps"] for e in chunk["completed_episodes"]])) if chunk["completed_episodes"] else float("nan")
            success = float(np.mean([e["terminated"] for e in chunk["completed_episodes"]])) if chunk["completed_episodes"] else float("nan")
            metrics.add_episode(
                episode=update_index, reward=mean_ep_reward, length=int(mean_ep_len) if not np.isnan(mean_ep_len) else 0,
                success=bool(success > 0.5) if not np.isnan(success) else False,
                policy_loss=last_update_metrics["policy_loss"], value_loss=last_update_metrics["value_loss"],
                entropy=last_update_metrics["entropy"], approx_kl=last_update_metrics["approx_kl"],
                clip_fraction=last_update_metrics["clip_fraction"], success_rate_this_update=success,
            )
            fraction = update_index / max(1, target)
            for stage, threshold in STAGE_FRACTIONS.items():
                if stage not in ss["r5_snapshot_targets"] and fraction >= threshold:
                    _snapshot_episode(env, agent, stage, run_id, seed=seed)
                    ss["r5_snapshot_targets"].add(stage)

        elapsed = time.perf_counter() - start_time
        ss["r5_elapsed"] += elapsed
        window = min(20, len(metrics.reward))
        moving_avg = float(np.nanmean(metrics.reward[-window:])) if window else 0.0
        with progress_placeholder.container():
            render_progress_panel(
                status="Training", current=len(metrics.episode), total=target, elapsed_seconds=ss["r5_elapsed"],
                latest_reward=metrics.reward[-1] if metrics.reward else None, moving_avg_reward=moving_avg,
                latest_length=metrics.length[-1] if metrics.length else None,
                success_rate=metrics.custom.get("success_rate_this_update", [None])[-1],
                room_metric=("Approx. KL divergence", round(last_update_metrics["approx_kl"], 5) if last_update_metrics else float("nan")),
                custom_message="Charting a new course through the uncharted sea...",
            )
        if len(metrics.episode) >= target:
            # Spending the full update budget is not the same as the ship
            # actually being able to reach the harbor reliably -- measure
            # the frozen, greedy policy for real (identical protocol to the
            # Evaluate button) before deciding whether this room counts as
            # solved. A fresh env (same construction as `generalize_clicked`
            # below) is used rather than the live training `env`: PPO's
            # rollout is resumed across Train clicks via
            # `ss["r5_train_state"]["current_obs"]` tied to `env`'s own
            # internal state (see `training/ppo_trainer.py::run_ppo_update`),
            # so a standalone evaluation on that same shared object would
            # desync it from `r5_train_state` exactly like Room 4's
            # `_fresh_rollout_env` docstring describes for DQN.
            completion_env = PirateSeaEnv(num_obstacles=num_obstacles, max_visible_obstacles=max_visible_obstacles,
                                           observation_range=observation_range, obstacle_speed=obstacle_speed,
                                           ship_speed=ship_speed, randomness_level=randomness_level,
                                           max_steps=max_steps, reward_shaping=reward_shaping)
            completion_eval = evaluate_policy(completion_env, agent, num_episodes=30, base_seed=5000, explore=False)
            if completion_eval.success_rate >= ROOM_SOLVED_SUCCESS_RATE:
                ss["r5_status"] = "Completed"
                ss["r5_completion_notice"] = None
                mark_room_completed(5)
                _snapshot_episode(env, agent, "late", run_id, seed=seed)
                ss["r5_snapshot_targets"].add("late")
            else:
                ss["r5_status"] = "Paused"
                ss["r5_completion_notice"] = completion_eval.success_rate
        # Otherwise r5_status stays "Training" and the rerun below starts
        # the next chunk automatically.

        # Always rerun once more after a chunk: if the target was just
        # reached, this is required to repaint the progress panel through
        # the "else" branch below with status="Completed" (the panel drawn
        # a few lines up is hard-coded to "Training" for this in-flight
        # chunk and would otherwise be left showing a stale "Training"
        # label forever). If the target was NOT reached, this is the
        # auto-continue step -- trigger another chunk on the next script
        # run, mirroring the same pattern in Rooms 2/3/4. Either way, if the
        # user clicks Pause, that button sets r5_status to "Paused" at the
        # very top of the NEXT run (before this block runs), so the chunk
        # loop stops after whichever chunk is currently in flight -- it
        # never starts a new one once paused.
        st.rerun()
    else:
        window = min(20, len(metrics.reward))
        moving_avg = float(np.nanmean(metrics.reward[-window:])) if window else 0.0
        render_progress_panel(
            status=ss["r5_status"], current=len(metrics.episode), total=ss["r5_target_updates"],
            elapsed_seconds=ss["r5_elapsed"], latest_reward=metrics.reward[-1] if metrics.reward else None,
            moving_avg_reward=moving_avg, latest_length=metrics.length[-1] if metrics.length else None,
        )
        if ss.get("r5_completion_notice") is not None:
            st.warning(
                f"Training budget reached, but the evaluated success rate is only "
                f"**{ss['r5_completion_notice'] * 100:.1f}%** (this room is marked solved at "
                f"**{ROOM_SOLVED_SUCCESS_RATE * 100:.0f}%+**, measured over 30 greedy evaluation "
                "episodes -- same protocol as the Evaluate button). Raise **Number of PPO "
                "updates** above and click **Train** again to keep training this same agent -- "
                "it resumes from its current network weights, it does not restart."
            )

    if evaluate_clicked:
        if not metrics.episode:
            st.warning("Train the agent before evaluating.")
        else:
            ss["r5_eval_metrics"] = evaluate_policy(env, agent, num_episodes=30, base_seed=6000, explore=False)
            untrained_agent = PPOAgent(obs_dim=env.obs_dim, seed=seed)
            ss["r5_untrained_metrics"] = evaluate_policy(env, untrained_agent, num_episodes=30, base_seed=6000, explore=False)

    if run_policy_clicked:
        if not metrics.episode:
            st.warning("Train the agent before running the learned policy.")
        else:
            _snapshot_episode(env, agent, "custom", run_id, seed=seed)

    if generalize_clicked:
        if not metrics.episode:
            st.warning("Train the agent before testing generalization.")
        else:
            held_out_seed = GENERALIZATION_SEED_BASE + int(np.random.default_rng().integers(0, 10000))
            gen_env = PirateSeaEnv(num_obstacles=num_obstacles, max_visible_obstacles=max_visible_obstacles,
                                    observation_range=observation_range, obstacle_speed=obstacle_speed,
                                    ship_speed=ship_speed, randomness_level=randomness_level,
                                    max_steps=max_steps, reward_shaping=reward_shaping)
            trace = collect_episode(gen_env, agent, seed=held_out_seed, explore=False, max_steps=max_steps)
            gen_eval = evaluate_policy(gen_env, agent, num_episodes=20, base_seed=held_out_seed, explore=False)
            ss["r5_generalization"] = {"seed": held_out_seed, "trace": trace, "env": gen_env, "eval": gen_eval}

    if obs_range_exp_clicked:
        if not metrics.episode:
            st.warning("Train the agent before running the observation-range experiment.")
        else:
            results = {}
            for r in OBS_RANGE_EXPERIMENT_VALUES:
                exp_env = PirateSeaEnv(num_obstacles=num_obstacles, max_visible_obstacles=max_visible_obstacles,
                                        observation_range=float(r), obstacle_speed=obstacle_speed,
                                        ship_speed=ship_speed, randomness_level=randomness_level,
                                        max_steps=max_steps, reward_shaping=reward_shaping)
                results[r] = evaluate_policy(exp_env, agent, num_episodes=20, base_seed=7000, explore=False)
            ss["r5_obs_range_experiment"] = results

    st.subheader("🎬 Replay a Saved Voyage")
    episodes = ss["r5_saved_episodes"]
    if not episodes:
        st.info("No saved episodes yet -- train the agent to generate early/mid/late snapshots.")
    else:
        stage_choice = st.selectbox("Choose a training stage to replay", list(episodes.keys()), key="r5_replay_stage")
        record = episodes[stage_choice]

        def _draw(step_idx: int) -> None:
            render_state = env.render_state()
            current = record.states[step_idx]
            render_state["ship_pos"] = PirateSeaEnv.decode_ship_position(current, env.area)
            path_positions = [PirateSeaEnv.decode_ship_position(s, env.area) for s in record.states[: step_idx + 1]]
            render_state["path"] = path_positions
            fig = render_ocean_scene(render_state, title=f"Replay -- {stage_choice}", observation_range=env.observation_range)
            st.pyplot(fig, clear_figure=True)

        render_replay_panel(
            record, key_prefix="r5", on_render=_draw, position_kind="continuous",
            position_transform=lambda s: PirateSeaEnv.decode_ship_position(s, env.area),
        )

    st.subheader("📈 Analysis")
    if metrics.episode:
        row1 = st.columns(2)
        row1[0].plotly_chart(line_chart(metrics.episode, {"Mean episode reward (per update)": metrics.reward}, "Mean Episode Reward per PPO Update", "Update", "Reward"), use_container_width=True)
        row1[1].plotly_chart(line_chart(metrics.episode, {"Success rate (per update)": metrics.custom.get("success_rate_this_update", [])}, "Success Rate per PPO Update", "Update", "Success rate"), use_container_width=True)
        row2 = st.columns(2)
        row2[0].plotly_chart(line_chart(metrics.episode, {"Policy loss": metrics.custom.get("policy_loss", []), "Value loss": metrics.custom.get("value_loss", [])}, "Policy / Value Loss", "Update", "Loss"), use_container_width=True)
        row2[1].plotly_chart(line_chart(metrics.episode, {"Entropy": metrics.custom.get("entropy", [])}, "Policy Entropy", "Update", "Entropy"), use_container_width=True)
        row3 = st.columns(2)
        row3[0].plotly_chart(line_chart(metrics.episode, {"Approx. KL": metrics.custom.get("approx_kl", [])}, "Approximate KL Divergence", "Update", "KL"), use_container_width=True)
        row3[1].plotly_chart(line_chart(metrics.episode, {"Clip fraction": metrics.custom.get("clip_fraction", [])}, "PPO Clip Fraction", "Update", "Fraction"), use_container_width=True)

    if ss["r5_eval_metrics"] is not None:
        em, um = ss["r5_eval_metrics"], ss["r5_untrained_metrics"]
        st.markdown("**Trained vs. Untrained Agent (30 evaluation episodes, deterministic policy)**")
        st.plotly_chart(
            bar_comparison(["Success rate", "Mean reward", "Mean steps"],
                            {"Untrained": [um.success_rate, um.mean_reward, um.mean_steps],
                             "Trained": [em.success_rate, em.mean_reward, em.mean_steps]},
                            "Trained vs Untrained Agent", "Value"),
            use_container_width=True,
        )
        st.caption(f"Trained: success={em.success_rate*100:.1f}%, mean reward={em.mean_reward:.2f} (target: >=80% on held-out randomized maps).")

    if ss["r5_generalization"] is not None:
        gen = ss["r5_generalization"]
        st.markdown(f"**Generalization to an Unseen Ocean** (held-out seed = `{gen['seed']}`, weights frozen, no exploration)")
        render_state = gen["env"].render_state()
        render_state["path"] = [PirateSeaEnv.decode_ship_position(s, gen["env"].area) for s in gen["trace"]["states"]]
        render_state["ship_pos"] = PirateSeaEnv.decode_ship_position(gen["trace"]["states"][-1], gen["env"].area)
        st.pyplot(render_ocean_scene(render_state, title="Unseen Ocean -- Learned Policy", observation_range=observation_range), clear_figure=True)
        st.caption(
            f"20-episode evaluation on this unseen configuration: success={gen['eval'].success_rate*100:.1f}%, "
            f"mean reward={gen['eval'].mean_reward:.2f}, collisions={gen['eval'].safety_metrics.get('collision', 0.0):.1f}."
        )

    if ss["r5_obs_range_experiment"] is not None:
        st.markdown("**Observation-Range Experiment** (same trained policy, evaluated at each range -- 20 episodes each)")
        results = ss["r5_obs_range_experiment"]
        ranges = list(results.keys())
        st.plotly_chart(
            bar_comparison([str(r) + "m" for r in ranges],
                            {"Success rate": [results[r].success_rate for r in ranges],
                             "Mean steps (scaled /100)": [results[r].mean_steps / 100 for r in ranges]},
                            "Observation Range vs. Performance", "Value"),
            use_container_width=True,
        )
        st.caption(
            "Results are measured, not assumed -- a larger observation range is not guaranteed to improve "
            "performance; compare the bars above for this specific trained policy."
        )

    with st.expander("⬇️ Export Results"):
        if st.button("Prepare export bundle", key="r5_export_btn"):
            run = RunResult(
                run_id=run_id, room="room_5", algorithm="ppo",
                hyperparameters={
                    "learning_rate": learning_rate, "gamma": gamma, "gae_lambda": gae_lambda, "clip_range": clip_range,
                    "entropy_coef": entropy_coef, "value_coef": value_coef, "batch_size": batch_size,
                    "rollout_length": rollout_length, "num_epochs": num_epochs, "observation_range": observation_range,
                    "max_visible_obstacles": max_visible_obstacles, "num_obstacles": num_obstacles,
                    "obstacle_speed": obstacle_speed, "ship_speed": ship_speed,
                    "randomness_level": randomness_level, "max_steps": max_steps,
                    "reward_shaping": reward_shaping, "num_updates": num_updates,
                },
                map_config={"area_size": 10.0},
                seed=seed, training_metrics=metrics, evaluation_metrics=ss["r5_eval_metrics"],
                notes="Room 5 -- Pirate Sea Escape (PPO).",
            )
            run.save()
            zip_bytes = run.export_zip_bytes()
            st.download_button("Download ZIP", data=zip_bytes, file_name=f"{run_id}.zip", mime="application/zip", key="r5_download")
