"""Room 3 -- Cursed Treasure Cave: off-policy Q-Learning with a dynamic ghost.

Same room-page structure as Rooms 1-2. The signature "advanced component"
here is a direct SARSA-vs-Q-Learning comparison trained on an IDENTICAL
cave/ghost configuration and seed.
"""

from __future__ import annotations

import time

import numpy as np
import streamlit as st

from agents.q_learning import QLearningAgent
from agents.sarsa import SARSAAgent
from environments.cursed_cave import ACTION_NAMES, CursedCaveEnv
from persistence.episode_store import EpisodeRecord, save_episode
from persistence.result_store import RunResult, new_run_id
from training.evaluator import collect_episode, evaluate_policy
from training.metrics import TrainingMetrics
from training.tabular_trainer import run_qlearning_episode, run_sarsa_episode
from ui.common_controls import param_int_slider, param_select, param_slider, render_room_header
from ui.navigation import mark_room_completed
from ui.progress_panel import render_progress_panel
from ui.replay_panel import render_replay_panel
from visualization.charts import bar_comparison, line_chart, training_curves
from visualization.grid_renderer import render_grid

EPISODES_PER_CLICK = 50
STAGE_FRACTIONS = {"early": 0.05, "mid": 0.5, "late": 1.0}
# The ghost-augmented state space (pirate x ghost x diamond mask) is far
# larger than Rooms 1-2's, so "the episode budget ran out" is not by itself
# evidence the pirate can reliably escape. The room is only marked solved
# once a real, frozen-policy evaluation (same 100-episode/greedy protocol as
# the Evaluate button) clears this bar.
ROOM_SOLVED_SUCCESS_RATE = 0.75

# --- Combination-aware difficulty validation -----------------------------
# Independently-valid sliders can still combine into an unreliable run.
# Measured (100-episode greedy evaluation, 3000 training episodes):
#   chase_prob=0.5, speed=1.0 (chase_prob*speed = 0.50) at traps=8,
#     diamonds=4, alpha=0.1 -> 69% FAIL
#   chase_prob=0.75, speed=1.5 (=1.125), same traps/diamonds/alpha -> 66% FAIL
#   chase_prob=0.4, speed=1.375 (=0.55), same traps/diamonds/alpha -> 69% FAIL
#   chase_prob=0.5, speed=1.5 (=0.75), same traps/diamonds/alpha -> 81% PASS
#   chase_prob=0.75, speed=1.0 (=0.75), same traps/diamonds/alpha -> 95% PASS
#   chase_prob=0.75, speed=1.267 (=0.95), same traps/diamonds/alpha -> 79% PASS (barely)
#   every default/alternative config tested (0.60-0.77) also passed at
#     90-100%, across every tested traps/diamonds/alpha combination
# `ghost_chase_prob * ghost_speed` -- the actual rate of genuine chase
# events per pirate step -- is the real joint driver of failure, not
# either factor alone: it correctly separates every pass/fail case above,
# INCLUDING at the hardest traps=8/diamonds=4/alpha=0.1 corner, with no
# further dependency on traps/diamonds/alpha needed (tried making alpha's
# floor rise with traps/diamonds too, but the data didn't support a clean
# rule and it invalidated the room's own default -- see PROJECT_STATUS.md).
# A small safety margin is built into the window (0.58-0.92 rather than
# the raw 0.55-0.95 measured boundary).
CHASE_INTENSITY_MIN = 0.58
CHASE_INTENSITY_MAX = 0.92
# Room-wide alpha floor (unchanged from the prior fix): alpha=0.01 -> 59%,
# alpha=0.1 -> 75-95%+ across every tested ghost/traps/diamonds combination
# once chase intensity is kept in the window above.
ALPHA_MIN = 0.1


def _ghost_speed_bounds(chase_prob: float) -> tuple[float, float]:
    """Given ghost_chase_prob's CURRENT value, return the dynamic
    (speed_lo, speed_hi) window that keeps chase_prob * ghost_speed inside
    the validated-safe range -- so a high chase probability leaves less
    room at the top of the Ghost speed slider, and a low one leaves less
    room at the bottom, instead of the two being independently capped.
    Called fresh every rerun with whatever chase_prob the user currently
    has selected.
    """
    speed_lo = max(1.0, CHASE_INTENSITY_MIN / chase_prob)
    speed_hi = min(1.5, CHASE_INTENSITY_MAX / chase_prob)
    if speed_lo > speed_hi:
        # Cannot occur for chase_prob within its own [0.4, 0.75] range
        # intersected with speed's [1.0, 1.5] range, but guard against any
        # floating-point edge case collapsing the window to nothing.
        speed_lo, speed_hi = 1.0, 1.5
    return speed_lo, speed_hi


def _init_state() -> None:
    ss = st.session_state
    ss.setdefault("r3_env", None)
    ss.setdefault("r3_agent", None)
    ss.setdefault("r3_run_id", None)
    ss.setdefault("r3_status", "Ready")
    ss.setdefault("r3_metrics", TrainingMetrics())
    ss.setdefault("r3_target_episodes", 3000)
    ss.setdefault("r3_episodes_done", 0)
    ss.setdefault("r3_elapsed", 0.0)
    ss.setdefault("r3_snapshot_targets", set())
    ss.setdefault("r3_saved_episodes", {})
    ss.setdefault("r3_eval_metrics", None)
    ss.setdefault("r3_untrained_metrics", None)
    ss.setdefault("r3_sarsa_vs_q", None)
    ss.setdefault("r3_completion_notice", None)


def _reset_all() -> None:
    ss = st.session_state
    for key in ("r3_env", "r3_agent", "r3_run_id", "r3_eval_metrics", "r3_untrained_metrics", "r3_sarsa_vs_q"):
        ss[key] = None
    ss["r3_status"] = "Ready"
    ss["r3_metrics"] = TrainingMetrics()
    ss["r3_episodes_done"] = 0
    ss["r3_elapsed"] = 0.0
    ss["r3_snapshot_targets"] = set()
    ss["r3_saved_episodes"] = {}
    ss["r3_completion_notice"] = None


def _snapshot_episode(env, agent, stage, run_id, seed=999):
    trace = collect_episode(env, agent, seed=seed, explore=False, max_steps=env.max_steps)
    record = EpisodeRecord(
        episode_number=len(st.session_state["r3_metrics"].episode), seed=seed, stage=stage,
        initial_state=trace["initial_state"], states=trace["states"], actions=trace["actions"],
        rewards=trace["rewards"], cumulative_rewards=trace["cumulative_rewards"],
        terminated=trace["terminated"], truncated=trace["truncated"], length=trace["length"],
        epsilon=agent.epsilon, action_values=trace["action_values"], hazard_events=trace["hazard_events"],
    )
    st.session_state["r3_saved_episodes"][stage] = record
    save_episode(run_id, record, name=stage)


def _draw_state(env, record, step_idx: int, title: str) -> None:
    states_so_far = record.states[: step_idx + 1]
    current = states_so_far[-1]
    render_state = env.render_state()
    render_state["agent_pos"] = tuple(current[:2])
    render_state["path"] = [tuple(s[:2]) for s in states_so_far]
    render_state["extra_markers"] = {"ghost": tuple(current[2:4])}
    if len(current) > 4:
        mask = current[4]
        collected = {pos for i, pos in enumerate(env.diamond_positions) if mask & (1 << i)}
        render_state["collected_coins"] = collected
        # env.render_state()'s cell_types only marks a position "diamond" if
        # the LIVE env's CURRENT mask says it's still uncollected -- for an
        # animated replay of an earlier snapshot (or after the live env has
        # since collected diamonds in a later run), that's the wrong mask,
        # so a diamond silently disappears from every replay frame
        # regardless of THIS frame's own mask. Rebuild the diamond entries
        # using this frame's mask instead, mirroring the same
        # "don't overwrite an already-claimed cell" guard
        # CursedCaveEnv.render_state() uses.
        for i, pos in enumerate(env.diamond_positions):
            if pos in collected:
                render_state["cell_types"].pop(pos, None)
            elif pos not in render_state["cell_types"] or render_state["cell_types"][pos] == "diamond":
                render_state["cell_types"][pos] = "diamond"
    fig = render_grid(render_state, title=title)
    st.pyplot(fig, clear_figure=True)


def render(meta) -> None:
    _init_state()
    ss = st.session_state

    render_room_header(meta, "☠️")

    with st.expander("📜 The Pirate's Tale & Room Definition", expanded=False):
        st.markdown(
            "A cursed cave, diamonds glittering in the dark, and a ghost "
            "pirate that roams the halls -- sometimes randomly, sometimes "
            "hunting. Q-Learning is **off-policy**: it always bootstraps off "
            "the best possible next action, so it can end up preferring the "
            "shorter, riskier route through the ghost's territory even while "
            "still exploring.\n\n"
            "- **State**: `(pirate_row, pirate_col, ghost_row, ghost_col, collected_diamonds_mask)`.\n"
            "- **Reward**: step `-1`, invalid `-2`, diamond `+12`, trap `-20` (resets to start), "
            "ghost collision `-35` (resets to start), risky shortcut `+4` (every visit), exit `+100`.\n"
            "- **Terminal state**: reaching the exit only -- traps and ghost collisions reset position but never end the episode."
        )

    st.subheader("⚙️ Control Deck")
    # Read ghost_chase_prob's CURRENT value (from session state, which
    # already reflects whatever the user just changed -- Streamlit applies
    # a widget interaction to session_state before rerunning the script,
    # regardless of where that widget's own st.slider(...) call sits below)
    # so ghost_speed's dynamic window can be computed before its own
    # slider is drawn in column c3.
    _prior_chase_prob = st.session_state.get("r3_chase_prob", 0.6)
    _speed_lo, _speed_hi = _ghost_speed_bounds(_prior_chase_prob)

    c1, c2, c3 = st.columns(3)
    with c1:
        # Measured (100-episode greedy evaluation after 3000 training
        # episodes): alpha=0.01 -> 59% success, alpha=0.1 -> 75-95%+ across
        # every tested ghost/traps/diamonds combination once chase
        # intensity is kept in the window below. Floor raised from 0.01 to
        # 0.1 so a slow-learning-rate choice cannot by itself starve
        # Q-learning of enough real updates within the episode budget.
        alpha = param_slider("Learning rate (alpha)", ALPHA_MIN, 1.0, 0.15, "Step size for the Q-value update.", step=0.01, key="r3_alpha")
        gamma = param_slider("Discount factor (gamma)", 0.5, 0.999, 0.95, "Importance of future reward.", step=0.01, key="r3_gamma")
        epsilon_start = param_slider("Epsilon start", 0.0, 1.0, 1.0, "Initial probability of a random action.", step=0.05, key="r3_eps_start")
    with c2:
        epsilon_min = param_slider("Epsilon minimum", 0.0, 0.5, 0.05, "Floor for epsilon under decay.", step=0.01, key="r3_eps_min")
        epsilon_decay = param_slider("Epsilon decay", 0.90, 0.9999, 0.995, "Multiplicative decay applied every episode.", step=0.0005, key="r3_eps_decay")
        num_episodes = param_int_slider("Number of training episodes", 100, 15000, 3000, "Total episode budget.", step=100, key="r3_num_episodes")
    with c3:
        # Measured with the same protocol: "Random" (0% chase) and "Chase"
        # (100% chase, deterministic every move) both reliably collapse
        # success to ~0% across the entire ghost_speed range -- an
        # always-random ghost never threatens the pirate near the risky
        # shortcut, so Q-learning finds it more profitable to farm the
        # repeatable +4 bonus forever than to ever risk the exit route,
        # while an always-optimal deterministic chaser can reliably corner
        # the pirate. Only "Mixed" (a partly-random ghost) was found safe,
        # so it is the only selectable option -- ghost_chase_prob below
        # remains a real, continuously adjustable dial within that safe
        # mode. (CursedCaveEnv itself still fully supports "random"/"chase"
        # -- this restricts the Room 3 UI only, not the environment.)
        ghost_mode_label = param_select("Ghost behaviour", ["Mixed"], 0, "Ghost moves toward the pirate with the configured chase probability below, otherwise wanders randomly. (\"Random\"/\"Chase\" -- 0%/100% chase probability -- were measured to make training unreliable across the whole ghost-speed range and are not offered.)", key="r3_ghost_mode")
        # Measured: chase_prob<=~0.4 combined with the lower end of the
        # ghost_speed range below lets the pirate farm the shortcut forever
        # instead of exiting (as low as 16% success); chase_prob>=~0.85
        # combined with the upper end lets the ghost corner the pirate too
        # reliably (as low as 34%). 0.4-0.75 held up across every tested
        # ghost_speed/traps/diamonds combination.
        ghost_chase_prob = param_slider("Ghost chase probability", 0.4, 0.75, 0.6, "Probability the ghost moves toward the pirate instead of randomly.", step=0.05, key="r3_chase_prob")
        # Measured: every tested speed below 1.0 (down to the old minimum
        # 0.25) collapsed success toward 0% via the same shortcut-farming
        # exploit described above; speeds above 1.5 (up to the old maximum
        # 2.0) let the ghost close in too often. 1.0-1.5 held up across
        # every tested chase-probability/traps/diamonds combination. Its
        # own [1.0, 1.5] range is further narrowed every rerun, dynamically,
        # to whatever window keeps ghost_chase_prob * ghost_speed (the
        # actual rate of genuine chase events per pirate step) inside the
        # validated-safe (0.58, 0.92) band -- see _ghost_speed_bounds. A
        # high chase probability therefore leaves less room at the top of
        # this slider, and a low one leaves less room at the bottom,
        # instead of the two being independently capped.
        ghost_speed = param_slider(
            "Ghost speed", _speed_lo, _speed_hi, min(max(1.0, _speed_lo), _speed_hi),
            "Ghost moves per pirate step.", step=0.1, key="r3_ghost_speed",
        )
        if _speed_lo > 1.0 or _speed_hi < 1.5:
            st.caption(
                f"↔️ Range narrowed to {_speed_lo:.2f}-{_speed_hi:.2f} (from 1.00-1.50) because, at the "
                f"current Ghost chase probability ({_prior_chase_prob:.2f}), a speed outside that window "
                "would push the combined chase rate outside the range measured to converge reliably."
            )
    c4, c5 = st.columns(2)
    with c4:
        num_traps = param_int_slider("Number of traps", 0, 8, 6, "More traps mean more reset-to-start setbacks.", key="r3_num_traps")
    with c5:
        num_diamonds = param_int_slider("Number of diamonds", 0, 4, 3, "One-time collectible bonuses.", key="r3_num_diamonds")
    seed = param_int_slider("Seed", 0, 9999, 42, "Random seed for reproducible initialization.", key="r3_seed")
    max_steps = 250

    ghost_mode = ghost_mode_label.lower()

    needs_rebuild = (
        ss["r3_env"] is None
        or ss["r3_env"].ghost_mode != ghost_mode
        or ss["r3_env"].num_traps != num_traps
        or ss["r3_env"].num_diamonds != num_diamonds
        or ss["r3_agent"] is None
        # alpha/gamma/epsilon_* are baked into QLearningAgent at construction
        # and never re-read afterward -- without these checks, dragging any
        # of these sliders silently had no effect on training until
        # ghost_mode/num_traps/num_diamonds also happened to change (same
        # bug class fixed in Room 1's and Room 2's needs_rebuild). Note
        # ghost_speed/ghost_chase_prob are NOT here -- they're live-mutated
        # onto the existing env a few lines below every rerun instead, which
        # is the other valid way to handle a hyperparameter change and is
        # why they never had this bug.
        or ss["r3_agent"].alpha != alpha
        or ss["r3_agent"].gamma != gamma
        or ss["r3_agent"].epsilon_start != epsilon_start
        or ss["r3_agent"].epsilon_min != epsilon_min
        or ss["r3_agent"].epsilon_decay != epsilon_decay
    )
    if needs_rebuild:
        env = CursedCaveEnv(
            num_traps=num_traps, num_diamonds=num_diamonds, ghost_mode=ghost_mode,
            ghost_speed=ghost_speed, ghost_chase_prob=ghost_chase_prob, max_steps=max_steps,
        )
        agent = QLearningAgent(
            n_actions=4, alpha=alpha, gamma=gamma, epsilon_start=epsilon_start, epsilon_min=epsilon_min,
            epsilon_decay=epsilon_decay, seed=seed, action_names=ACTION_NAMES,
        )
        ss["r3_env"] = env
        ss["r3_agent"] = agent
        ss["r3_run_id"] = new_run_id("room_3", "q_learning")
        ss["r3_target_episodes"] = num_episodes
        ss["r3_metrics"] = TrainingMetrics()
        ss["r3_episodes_done"] = 0
        ss["r3_snapshot_targets"] = set()
        ss["r3_saved_episodes"] = {}
        ss["r3_status"] = "Ready"

    env: CursedCaveEnv = ss["r3_env"]
    env.ghost_speed = ghost_speed
    env.ghost_chase_prob = ghost_chase_prob
    agent: QLearningAgent = ss["r3_agent"]
    run_id = ss["r3_run_id"]
    ss["r3_target_episodes"] = num_episodes
    metrics: TrainingMetrics = ss["r3_metrics"]

    btn_cols = st.columns(6)
    train_clicked = btn_cols[0].button("▶ Train", use_container_width=True, key="r3_train_btn")
    pause_clicked = btn_cols[1].button("⏸ Pause", use_container_width=True, key="r3_pause_btn")
    reset_clicked = btn_cols[2].button("🔄 Reset", use_container_width=True, key="r3_reset_btn")
    evaluate_clicked = btn_cols[3].button("✅ Evaluate", use_container_width=True, key="r3_eval_btn")
    run_policy_clicked = btn_cols[4].button("🧭 Run Learned Policy", use_container_width=True, key="r3_run_policy_btn")
    compare_clicked = btn_cols[5].button("📊 SARSA vs Q-Learning", use_container_width=True, key="r3_compare_btn")

    if reset_clicked:
        _reset_all()
        st.rerun()
    if pause_clicked:
        ss["r3_status"] = "Paused"

    st.subheader("🗺️ The Cursed Cave")
    game_col, side_col = st.columns([2, 1])
    with game_col:
        fig = render_grid(env.render_state(), title="Cursed Treasure Cave", extra_markers=env.render_state()["extra_markers"])
        st.pyplot(fig, clear_figure=True)
    with side_col:
        st.markdown("**Legend**")
        st.markdown(
            "- ♦ Diamond = +12 (once)\n- ✕ Trap = -20, resets to start\n"
            "- Shortcut zone = +4 every visit (risky, near the ghost)\n"
            "- ✕ purple = ghost (-35 on collision, resets pirate to start)\n- Exit = +100"
        )

    if train_clicked:
        # Defense-in-depth: the sliders' dynamic bounds above should already
        # make an unsafe combination unreachable through normal interaction,
        # but this blocks starting training outright if one is nonetheless
        # in effect (e.g. a value restored from an older session).
        _current_intensity = ghost_chase_prob * ghost_speed
        if not (CHASE_INTENSITY_MIN <= _current_intensity <= CHASE_INTENSITY_MAX) or alpha < ALPHA_MIN:
            st.error(
                "This combination is outside the range measured to train reliably: chase rate "
                f"(chase probability × speed) = **{_current_intensity:.2f}**, safe range "
                f"**{CHASE_INTENSITY_MIN:.2f}-{CHASE_INTENSITY_MAX:.2f}**; alpha = **{alpha:.2f}**, "
                f"minimum **{ALPHA_MIN:.2f}**. Adjust **Ghost chase probability**, **Ghost speed**, "
                "or **Learning rate (alpha)** above, then click **Train** again."
            )
        else:
            ss["r3_status"] = "Training"

    if ss["r3_status"] == "Training":
        progress_placeholder = st.empty()
        start_time = time.perf_counter()
        target = ss["r3_target_episodes"]
        episodes_this_click = 0
        ep_result = None
        while ss["r3_episodes_done"] < target and episodes_this_click < EPISODES_PER_CLICK:
            ep_result = run_qlearning_episode(env, agent, max_steps=max_steps, train=True, seed=None)
            ss["r3_episodes_done"] += 1
            episodes_this_click += 1
            metrics.add_episode(
                episode=ss["r3_episodes_done"], reward=ep_result["total_reward"], length=ep_result["steps"],
                success=ep_result["terminated"], epsilon=agent.epsilon,
                ghost_collisions=ep_result["ghost_collisions"], traps_triggered=ep_result["traps_triggered"],
                diamonds_collected=ep_result["diamonds_collected"],
            )
            fraction = ss["r3_episodes_done"] / max(1, target)
            for stage, threshold in STAGE_FRACTIONS.items():
                if stage not in ss["r3_snapshot_targets"] and fraction >= threshold:
                    _snapshot_episode(env, agent, stage, run_id, seed=seed)
                    ss["r3_snapshot_targets"].add(stage)

        elapsed = time.perf_counter() - start_time
        ss["r3_elapsed"] += elapsed
        window = min(50, len(metrics.reward))
        moving_avg = float(np.mean(metrics.reward[-window:])) if window else 0.0
        success_rate = float(np.mean(metrics.success[-100:])) if metrics.success else 0.0
        with progress_placeholder.container():
            render_progress_panel(
                status="Training", current=ss["r3_episodes_done"], total=target, elapsed_seconds=ss["r3_elapsed"],
                latest_reward=metrics.reward[-1] if metrics.reward else None, moving_avg_reward=moving_avg,
                latest_length=metrics.length[-1] if metrics.length else None, success_rate=success_rate,
                exploration_value=agent.epsilon,
                room_metric=("Ghost collisions (this episode)", ep_result["ghost_collisions"] if ep_result else 0),
                custom_message="The ship is learning to avoid the ghost pirate...",
            )

        if ss["r3_episodes_done"] >= target:
            # Spending the full episode budget is not the same as the pirate
            # actually being able to escape reliably -- measure the frozen,
            # greedy policy for real (identical protocol to the Evaluate
            # button) before deciding whether this room counts as solved.
            completion_eval = evaluate_policy(env, agent, num_episodes=100, base_seed=5000, explore=False)
            if completion_eval.success_rate >= ROOM_SOLVED_SUCCESS_RATE:
                ss["r3_status"] = "Completed"
                ss["r3_completion_notice"] = None
                mark_room_completed(3)
                _snapshot_episode(env, agent, "late", run_id, seed=seed)
                ss["r3_snapshot_targets"].add("late")
            else:
                ss["r3_status"] = "Paused"
                ss["r3_completion_notice"] = completion_eval.success_rate
        # Otherwise r3_status stays "Training" and the rerun below starts
        # the next chunk automatically.

        # Always rerun after a chunk (mirrors Room 2's pattern): if the
        # target was just reached this repaints the panel below with the
        # final status instead of leaving a stale "Training" label on
        # screen; if not, this is what makes Train auto-continue chunk
        # after chunk instead of requiring dozens of manual clicks (the
        # default 3000-episode budget is 60 chunks of 50 -- without this
        # rerun, a click only ever ran ONE chunk and then silently stopped,
        # which is why default settings looked like they never converged).
        # Pause still works correctly: it sets r3_status away from
        # "Training" at the very top of the NEXT run, before this block is
        # reached, so the loop stops after whichever chunk is in flight.
        st.rerun()
    else:
        window = min(50, len(metrics.reward))
        moving_avg = float(np.mean(metrics.reward[-window:])) if window else 0.0
        success_rate = float(np.mean(metrics.success[-100:])) if metrics.success else 0.0
        render_progress_panel(
            status=ss["r3_status"], current=ss["r3_episodes_done"], total=ss["r3_target_episodes"],
            elapsed_seconds=ss["r3_elapsed"], latest_reward=metrics.reward[-1] if metrics.reward else None,
            moving_avg_reward=moving_avg, latest_length=metrics.length[-1] if metrics.length else None,
            success_rate=success_rate, exploration_value=agent.epsilon,
        )
        if ss.get("r3_completion_notice") is not None:
            st.warning(
                f"Training budget reached, but the evaluated success rate is only "
                f"**{ss['r3_completion_notice'] * 100:.1f}%** (this room is marked solved at "
                f"**{ROOM_SOLVED_SUCCESS_RATE * 100:.0f}%+**, measured over 100 greedy evaluation "
                "episodes -- same protocol as the Evaluate button). Either raise **Number of "
                "training episodes** above and click **Train** again to keep training this same "
                "agent (it resumes from its current Q-table, it does not restart), or, if this "
                "keeps happening, try easier settings: a **Ghost chase probability** and "
                "**Ghost speed** closer to the middle of their allowed ranges, or a higher "
                "**Learning rate (alpha)**, converge most reliably."
            )

    if evaluate_clicked:
        if ss["r3_episodes_done"] == 0:
            st.warning("Train the agent before evaluating.")
        else:
            ss["r3_eval_metrics"] = evaluate_policy(env, agent, num_episodes=100, base_seed=5000, explore=False)
            untrained_agent = QLearningAgent(n_actions=4, alpha=alpha, gamma=gamma, seed=seed, action_names=ACTION_NAMES)
            ss["r3_untrained_metrics"] = evaluate_policy(env, untrained_agent, num_episodes=100, base_seed=5000, explore=False)

    if run_policy_clicked:
        if ss["r3_episodes_done"] == 0:
            st.warning("Train the agent before running the learned policy.")
        else:
            _snapshot_episode(env, agent, "custom", run_id, seed=seed)

    if compare_clicked:
        compare_episodes = min(2000, num_episodes)

        sarsa_env = CursedCaveEnv(num_traps=num_traps, num_diamonds=num_diamonds, ghost_mode=ghost_mode, ghost_speed=ghost_speed, ghost_chase_prob=ghost_chase_prob, max_steps=max_steps)
        sarsa_agent = SARSAAgent(n_actions=4, alpha=alpha, gamma=gamma, epsilon_start=epsilon_start, epsilon_min=epsilon_min, epsilon_decay=epsilon_decay, seed=seed, action_names=ACTION_NAMES)
        sarsa_metrics = TrainingMetrics()
        for i in range(compare_episodes):
            res = run_sarsa_episode(sarsa_env, sarsa_agent, max_steps=max_steps, train=True, seed=None)
            sarsa_metrics.add_episode(i, res["total_reward"], res["steps"], res["terminated"], sarsa_agent.epsilon)
        sarsa_eval = evaluate_policy(sarsa_env, sarsa_agent, num_episodes=100, base_seed=9000, explore=False)

        q_env = CursedCaveEnv(num_traps=num_traps, num_diamonds=num_diamonds, ghost_mode=ghost_mode, ghost_speed=ghost_speed, ghost_chase_prob=ghost_chase_prob, max_steps=max_steps)
        q_agent = QLearningAgent(n_actions=4, alpha=alpha, gamma=gamma, epsilon_start=epsilon_start, epsilon_min=epsilon_min, epsilon_decay=epsilon_decay, seed=seed, action_names=ACTION_NAMES)
        q_metrics = TrainingMetrics()
        for i in range(compare_episodes):
            res = run_qlearning_episode(q_env, q_agent, max_steps=max_steps, train=True, seed=None)
            q_metrics.add_episode(i, res["total_reward"], res["steps"], res["terminated"], q_agent.epsilon)
        q_eval = evaluate_policy(q_env, q_agent, num_episodes=100, base_seed=9000, explore=False)

        ss["r3_sarsa_vs_q"] = {
            "sarsa_metrics": sarsa_metrics, "q_metrics": q_metrics,
            "sarsa_eval": sarsa_eval, "q_eval": q_eval,
        }

    st.subheader("🎬 Replay a Saved Voyage")
    episodes = ss["r3_saved_episodes"]
    if not episodes:
        st.info("No saved episodes yet -- train the agent to generate early/mid/late snapshots.")
    else:
        stage_choice = st.selectbox("Choose a training stage to replay", list(episodes.keys()), key="r3_replay_stage")
        record = episodes[stage_choice]
        render_replay_panel(
            record, key_prefix="r3", on_render=lambda idx: _draw_state(env, record, idx, f"Replay -- {stage_choice}"),
            position_kind="grid",
        )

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
        if "ghost_collisions" in metrics.custom:
            row3[1].plotly_chart(
                line_chart(metrics.episode, {"Ghost collisions": metrics.custom["ghost_collisions"], "Traps triggered": metrics.custom.get("traps_triggered", [])},
                           "Hazards per Episode", "Episode", "Count"),
                use_container_width=True,
            )

    if ss["r3_eval_metrics"] is not None:
        em, um = ss["r3_eval_metrics"], ss["r3_untrained_metrics"]
        st.markdown("**Trained vs. Untrained Agent (100 evaluation episodes, exploration disabled)**")
        st.plotly_chart(
            bar_comparison(["Success rate", "Mean reward", "Mean steps"],
                            {"Untrained": [um.success_rate, um.mean_reward, um.mean_steps],
                             "Trained": [em.success_rate, em.mean_reward, em.mean_steps]},
                            "Trained vs Untrained Agent", "Value"),
            use_container_width=True,
        )

    if ss["r3_sarsa_vs_q"] is not None:
        comp = ss["r3_sarsa_vs_q"]
        st.markdown("**SARSA vs Q-Learning (identical cave, ghost configuration and seed)**")
        s_eval, q_eval = comp["sarsa_eval"], comp["q_eval"]
        st.plotly_chart(
            bar_comparison(
                ["Success rate", "Mean reward", "Mean steps", "Ghost collisions", "Trap hits"],
                {
                    "SARSA (on-policy)": [s_eval.success_rate, s_eval.mean_reward, s_eval.mean_steps,
                                           s_eval.safety_metrics.get("ghost", 0.0), s_eval.safety_metrics.get("trap", 0.0)],
                    "Q-Learning (off-policy)": [q_eval.success_rate, q_eval.mean_reward, q_eval.mean_steps,
                                                 q_eval.safety_metrics.get("ghost", 0.0), q_eval.safety_metrics.get("trap", 0.0)],
                },
                "SARSA vs Q-Learning -- Evaluation (100 episodes, greedy)", "Value",
            ),
            use_container_width=True,
        )
        st.caption(
            "SARSA updates using the action it actually selects under its exploratory policy, so it tends to "
            "learn a policy that stays farther from the ghost/traps. Q-Learning updates using the greedy best "
            "next action, so it tends to prefer the shorter route even when that route is riskier. This is the "
            "MEASURED result of this run, not an assumed conclusion -- compare the numbers above."
        )

    with st.expander("⬇️ Export Results"):
        if st.button("Prepare export bundle", key="r3_export_btn"):
            run = RunResult(
                run_id=run_id, room="room_3", algorithm="q_learning",
                hyperparameters={
                    "alpha": alpha, "gamma": gamma, "epsilon_start": epsilon_start, "epsilon_min": epsilon_min,
                    "epsilon_decay": epsilon_decay, "ghost_mode": ghost_mode, "ghost_speed": ghost_speed,
                    "ghost_chase_prob": ghost_chase_prob, "num_traps": num_traps, "num_diamonds": num_diamonds,
                    "num_episodes": num_episodes,
                },
                map_config={"grid_size": 10, "start": env.start, "exit": env.exit},
                seed=seed, training_metrics=metrics, evaluation_metrics=ss["r3_eval_metrics"],
                notes="Room 3 -- Cursed Treasure Cave (Q-Learning).",
            )
            run.save()
            zip_bytes = run.export_zip_bytes()
            st.download_button("Download ZIP", data=zip_bytes, file_name=f"{run_id}.zip", mime="application/zip", key="r3_download")
