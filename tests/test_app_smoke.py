"""End-to-end Streamlit smoke tests using streamlit's AppTest harness.

These run the REAL app script (not a mock) headlessly and assert no
exception was raised, which catches import errors, session-state bugs and
widget-wiring mistakes that unit tests on the RL logic alone would miss.
"""

from __future__ import annotations

import os
import unittest.mock

from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


def test_landing_page_loads_without_exception():
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception
    assert any("Pirate Treasure Escape" in t.value for t in at.title)


def test_room_1_loads_and_can_train_one_click_without_exception():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.session_state["page"] = "room_1"
    at.run()
    assert not at.exception

    train_buttons = [b for b in at.button if b.label == "▶ Train"]
    assert train_buttons, "Room 1 Train button not found"
    train_buttons[0].click().run()
    assert not at.exception


def test_room_1_reset_button_clears_state_without_exception():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.session_state["page"] = "room_1"
    at.run()
    reset_buttons = [b for b in at.button if b.label == "🔄 Reset"]
    assert reset_buttons, "Room 1 Reset button not found"
    reset_buttons[0].click().run()
    assert not at.exception


def test_room_1_run_learned_policy_animates_a_real_generated_rollout():
    """Clicking "Run Learned Policy" must not silently compute a path in the
    background -- it must immediately select and start animating a freshly
    generated episode. AppTest actually drives the autoplay loop's internal
    st.rerun() calls to completion (each step sleeps ~0.5s/speed), so this
    test allows a generous timeout; the default map/seed converges to an
    ~18-step rollout, so this finishes in well under a minute.
    """
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.session_state["page"] = "room_1"
    at.run()

    train_buttons = [b for b in at.button if b.label == "▶ Train"]
    train_buttons[0].click().run()
    assert not at.exception
    agent = at.session_state["r1_agent"]
    assert agent.converged

    run_policy_buttons = [b for b in at.button if b.label == "🧭 Run Learned Policy"]
    assert run_policy_buttons, "Room 1 Run Learned Policy button not found"
    run_policy_buttons[0].click().run()
    assert not at.exception

    # A "custom" episode must have been generated and immediately selected
    # for animation (not left for the user to discover manually).
    assert "custom" in at.session_state["r1_episodes"]
    assert at.session_state["r1_replay_stage"] == "custom"
    record = at.session_state["r1_episodes"]["custom"]
    assert record.length > 0

    # Autoplay must run to completion on its own (AppTest chases the
    # internal st.rerun() calls) and then stop itself exactly at the end.
    assert at.session_state["r1_replay_idx"] == record.length
    assert at.session_state["r1_replay_playing"] is False

    # The animation must reflect the REAL environment transitions (including
    # any slips) and the actual learned policy -- not a hard-coded path.
    for state, stored_action in zip(record.states[:-1], record.actions):
        assert agent.select_action(state, explore=False) == stored_action
    assert record.terminated or record.truncated


def test_room_1_compare_vi_vs_pi_renders_summary_table_and_key_findings():
    """Clicking "Compare VI vs PI" must run the real comparison and render
    the Comparison Summary table + Key Findings + closing sentence without
    exception, using the actual measured values (not hard-coded numbers).
    """
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.session_state["page"] = "room_1"
    at.run()

    compare_buttons = [b for b in at.button if b.label == "📊 Compare VI vs PI"]
    assert compare_buttons, "Room 1 Compare VI vs PI button not found"
    compare_buttons[0].click().run()
    assert not at.exception

    comp = at.session_state["r1_comparison"]
    assert comp is not None
    all_markdown_text = " ".join(m.value for m in at.markdown)
    assert "Comparison Summary" in all_markdown_text
    assert "Key Findings" in all_markdown_text
    all_caption_text = " ".join(c.value for c in at.caption)
    assert "Both methods solve the same MDP, but they differ in how they reach the solution." in all_caption_text


def test_room_2_loads_and_can_train_one_click_without_exception():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.session_state["page"] = "room_2"
    at.run()
    assert not at.exception

    train_buttons = [b for b in at.button if b.label == "▶ Train"]
    assert train_buttons, "Room 2 Train button not found"
    train_buttons[0].click().run()
    assert not at.exception


def test_room_2_train_one_click_auto_continues_through_all_chunks():
    """One "Train" click must reach the full configured episode target without
    any further manual clicks, even though training is still processed
    internally in EPISODES_PER_CLICK=50-episode chunks for Streamlit
    responsiveness. ``r2_progress_log`` is appended to once per chunk, so its
    contents prove the run actually passed through 50/100/150/200 (not a
    single unchunked blocking loop) while still finishing in one click.
    """
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.session_state["page"] = "room_2"
    at.run()
    assert not at.exception

    num_episodes_slider = [s for s in at.slider if s.key == "r2_num_episodes"][0]
    num_episodes_slider.set_value(200).run()
    assert not at.exception

    train_buttons = [b for b in at.button if b.label == "▶ Train"]
    train_buttons[0].click().run()
    assert not at.exception

    assert at.session_state["r2_episodes_done"] == 200
    assert at.session_state["r2_status"] == "Completed"
    assert at.session_state["r2_progress_log"] == [50, 100, 150, 200]
    assert at.session_state["r2_metrics"].episode == list(range(1, 201))


def test_room_2_pause_stops_training_without_advancing_and_train_resumes():
    """Pause must stop the auto-continuing run (without losing progress or
    advancing further), and clicking Train again must resume from the
    current episode count rather than restarting from zero.
    """
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.session_state["page"] = "room_2"
    at.run()

    num_episodes_slider = [s for s in at.slider if s.key == "r2_num_episodes"][0]
    num_episodes_slider.set_value(200).run()

    train_buttons = [b for b in at.button if b.label == "▶ Train"]
    train_buttons[0].click().run()
    assert not at.exception
    assert at.session_state["r2_episodes_done"] == 200
    assert at.session_state["r2_status"] == "Completed"

    # Simulate pausing mid-run: a completed 200/200 run has nothing left to
    # pause, so raise the target (via the slider -- the render loop always
    # re-derives r2_target_episodes from it) and directly set status back to
    # "Training" with the run already in flight -- this is exactly the state
    # the app would be in between two of its own internal auto-continue
    # reruns, just before a real user's Pause click reaches the server.
    # (Element proxies go stale after a run(), so the slider must be
    # re-fetched from the freshly parsed tree before staging a new value.)
    num_episodes_slider = [s for s in at.slider if s.key == "r2_num_episodes"][0]
    num_episodes_slider.set_value(400)
    at.session_state["r2_status"] = "Training"
    pause_buttons = [b for b in at.button if b.label == "⏸ Pause"]
    pause_buttons[0].click().run()
    assert not at.exception

    # Pause must win: no further chunk should have run, and the status must
    # reflect "Paused", not silently keep training or report "Completed".
    assert at.session_state["r2_status"] == "Paused"
    assert at.session_state["r2_episodes_done"] == 200

    # Resume: clicking Train again must continue from episode 200, not reset.
    train_buttons = [b for b in at.button if b.label == "▶ Train"]
    train_buttons[0].click().run()
    assert not at.exception
    assert at.session_state["r2_status"] == "Completed"
    assert at.session_state["r2_episodes_done"] == 400
    assert at.session_state["r2_metrics"].episode == list(range(1, 401))


def test_room_2_only_completes_when_evaluated_success_rate_is_met():
    """Regression test for the bug where Rooms 2/4/5 marked themselves
    "Cleared" purely because the training episode budget ran out, with no
    check that the learned policy actually succeeds (Room 3 already gated
    correctly on a real evaluation; Room 2 did not). Monkeypatches
    `evaluate_policy` to return a controlled success rate so the test does
    not depend on whether real training actually clears the bar.
    """
    import ui.room_pages.room_2 as room_2_module
    from training.metrics import EvaluationMetrics

    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.session_state["page"] = "room_2"
    at.run()
    assert not at.exception

    num_episodes_slider = [s for s in at.slider if s.key == "r2_num_episodes"][0]
    num_episodes_slider.set_value(100)
    at.run()
    assert not at.exception

    below_threshold = EvaluationMetrics(success_rate=room_2_module.ROOM_SOLVED_SUCCESS_RATE - 0.1)
    with unittest.mock.patch.object(room_2_module, "evaluate_policy", return_value=below_threshold):
        train_buttons = [b for b in at.button if b.label == "▶ Train"]
        train_buttons[0].click().run()
        assert not at.exception

    assert at.session_state["r2_episodes_done"] == 100
    assert at.session_state["r2_status"] == "Paused"
    assert at.session_state["r2_completion_notice"] == below_threshold.success_rate


def test_room_2_reset_button_clears_state_without_exception():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.session_state["page"] = "room_2"
    at.run()
    reset_buttons = [b for b in at.button if b.label == "🔄 Reset"]
    assert reset_buttons, "Room 2 Reset button not found"
    reset_buttons[0].click().run()
    assert not at.exception


def test_room_3_loads_and_can_train_one_click_without_exception():
    # Room 3's default budget (3000 episodes, EPISODES_PER_CLICK=50 -> 60
    # auto-continuing reruns) needs meaningfully more wall-clock time than
    # Room 2's default (2000 episodes -> 40 reruns) even though the raw
    # Q-learning loop itself is fast (~14s for 3000 episodes measured
    # standalone) -- most of the per-rerun cost is Streamlit/AppTest/
    # matplotlib overhead, not RL computation, and it's paid once per rerun
    # regardless of episode count. 60s was too tight a margin for that many
    # reruns under any real machine load; 120 matches the headroom already
    # given to Rooms 4/5's heavier tests.
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.session_state["page"] = "room_3"
    at.run()
    assert not at.exception

    train_buttons = [b for b in at.button if b.label == "▶ Train"]
    assert train_buttons, "Room 3 Train button not found"
    train_buttons[0].click().run()
    assert not at.exception


def test_room_3_reset_button_clears_state_without_exception():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.session_state["page"] = "room_3"
    at.run()
    reset_buttons = [b for b in at.button if b.label == "🔄 Reset"]
    assert reset_buttons, "Room 3 Reset button not found"
    reset_buttons[0].click().run()
    assert not at.exception


def test_room_4_train_one_click_auto_continues_through_all_chunks():
    """One "Train" click must reach the full configured episode target
    without any further manual clicks, even though training is still
    processed internally in STEPS_PER_CLICK=3000-step chunks for Streamlit
    responsiveness -- this is the regression test for the bug where Room 4's
    Train button used to run exactly one chunk and then silently stop,
    requiring a manual re-click for every ~6 episodes. Episode budget and
    episode length are shrunk via the sliders so this still completes
    quickly instead of running the full (much more expensive, real-gradient-
    descent) default 800-episode/500-step budget end-to-end.
    """
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.session_state["page"] = "room_4"
    at.run()
    assert not at.exception

    num_episodes_slider = [s for s in at.slider if s.key == "r4_num_episodes"][0]
    num_episodes_slider.set_value(50)
    max_steps_slider = [s for s in at.slider if s.key == "r4_max_steps"][0]
    max_steps_slider.set_value(100)
    at.run()
    assert not at.exception

    train_buttons = [b for b in at.button if b.label == "▶ Train"]
    assert train_buttons, "Room 4 Train button not found"
    train_buttons[0].click().run()
    assert not at.exception

    # Unlike Rooms 2/3 (which chunk by whole episodes and so land on the
    # target exactly), Room 4 chunks by a fixed STEPS_PER_CLICK regardless of
    # how many episodes that produces -- it only checks the target *after* a
    # chunk finishes, so it can legitimately overshoot by up to one chunk's
    # worth of episodes. The real regression this test guards against is
    # reaching the target across MULTIPLE chunks within a single click at
    # all (old behavior: stuck after the first chunk, e.g. 6/800).
    assert len(at.session_state["r4_metrics"].episode) >= 50
    # Reaching the episode budget only guarantees the "did any episode reach
    # the harbor" check RAN (see
    # test_room_4_completes_as_soon_as_one_episode_reaches_the_harbor and
    # test_room_4_stays_paused_when_budget_exhausted_without_a_success below)
    # -- with a budget this tiny the agent has no realistic chance of
    # actually reaching the harbor, so "Paused" with a recorded completion
    # notice is the expected outcome here, not "Completed".
    assert at.session_state["r4_status"] in ("Completed", "Paused")
    if at.session_state["r4_status"] == "Paused":
        assert at.session_state["r4_completion_notice"] is not None
    else:
        assert at.session_state["r4_completion_notice"] is None


def _dqn_chunk(terminated: bool) -> dict:
    return {
        "completed_episodes": [{
            "total_reward": 10.0, "steps": 5, "terminated": terminated, "truncated": not terminated,
            "rock_collisions": 0, "boundary_exits": 0, "epsilon": 0.5, "loss": 0.1, "avg_q": 1.0,
        }],
        "losses": [0.1],
    }


def test_room_4_completes_as_soon_as_one_episode_reaches_the_harbor():
    """Room 4's completion bar is a single successful voyage, not a
    statistical success-rate threshold (unlike Rooms 2/3, which still
    require ~90% over 100 held-out evaluation episodes). Monkeypatches
    `run_dqn_training_chunk` so a "reached the harbor" episode is guaranteed
    on the very first chunk, independent of whether real training would
    actually succeed that fast.
    """
    import ui.room_pages.room_4 as room_4_module

    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.session_state["page"] = "room_4"
    at.run()
    assert not at.exception

    with unittest.mock.patch.object(room_4_module, "run_dqn_training_chunk", return_value=_dqn_chunk(terminated=True)):
        train_buttons = [b for b in at.button if b.label == "▶ Train"]
        train_buttons[0].click().run()
        assert not at.exception

    assert at.session_state["r4_status"] == "Completed"
    assert at.session_state["r4_completion_notice"] is None
    assert 4 in at.session_state["completed_rooms"]


def test_room_4_stays_paused_when_budget_exhausted_without_a_success():
    import ui.room_pages.room_4 as room_4_module

    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.session_state["page"] = "room_4"
    at.run()
    assert not at.exception

    num_episodes_slider = [s for s in at.slider if s.key == "r4_num_episodes"][0]
    num_episodes_slider.set_value(50)  # the slider's minimum
    at.run()
    assert not at.exception

    with unittest.mock.patch.object(room_4_module, "run_dqn_training_chunk", return_value=_dqn_chunk(terminated=False)):
        train_buttons = [b for b in at.button if b.label == "▶ Train"]
        train_buttons[0].click().run()
        assert not at.exception

    assert at.session_state["r4_status"] == "Paused"
    assert at.session_state["r4_completion_notice"] is True
    assert 4 not in at.session_state["completed_rooms"]


def test_room_4_reset_button_clears_state_without_exception():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.session_state["page"] = "room_4"
    at.run()
    reset_buttons = [b for b in at.button if b.label == "🔄 Reset"]
    assert reset_buttons, "Room 4 Reset button not found"
    reset_buttons[0].click().run()
    assert not at.exception


def test_room_4_dqn_hyperparameter_sliders_trigger_agent_rebuild():
    """learning_rate/gamma/batch_size/buffer_size/target_update_freq/
    hidden_size/epsilon_* are baked into DQNAgent at construction and never
    re-read afterward -- dragging any of these sliders must force a fresh
    agent, or the change would silently have no effect on training (the same
    bug class fixed in Rooms 1-3's and Room 5's needs_rebuild; this is the
    Room 4 regression test for that fix).
    """
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.session_state["page"] = "room_4"
    at.run()
    assert not at.exception

    first_agent = at.session_state["r4_agent"]
    assert first_agent.gamma != 0.9
    assert first_agent.learning_rate != 0.002

    gamma_slider = [s for s in at.slider if s.key == "r4_gamma"][0]
    gamma_slider.set_value(0.9).run()
    assert not at.exception

    second_agent = at.session_state["r4_agent"]
    assert second_agent is not first_agent
    assert second_agent.gamma == 0.9

    lr_slider = [s for s in at.slider if s.key == "r4_lr"][0]
    lr_slider.set_value(0.002).run()
    assert not at.exception

    third_agent = at.session_state["r4_agent"]
    assert third_agent is not second_agent
    assert third_agent.learning_rate == 0.002
    # The rebuild must not have thrown away the still-current gamma slider value.
    assert third_agent.gamma == 0.9


def test_room_5_train_one_click_auto_continues_through_all_chunks():
    """One "Train" click must reach the full configured update target
    without any further manual clicks, even though training is still
    processed internally in UPDATES_PER_CLICK=3-update chunks for Streamlit
    responsiveness -- this is the regression test for the bug where Room 5's
    Train button used to run exactly one chunk (3 PPO updates) and then
    silently stop, requiring a manual re-click to make further progress.
    Update budget and rollout length are shrunk via the sliders so this
    still completes quickly instead of running the full (much more
    expensive) default 150-update/2048-step-rollout budget end-to-end.
    """
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.session_state["page"] = "room_5"
    at.run()
    assert not at.exception

    num_updates_slider = [s for s in at.slider if s.key == "r5_num_updates"][0]
    num_updates_slider.set_value(10)
    rollout_slider = [s for s in at.slider if s.key == "r5_rollout"][0]
    rollout_slider.set_value(256)
    at.run()
    assert not at.exception

    train_buttons = [b for b in at.button if b.label == "▶ Train"]
    assert train_buttons, "Room 5 Train button not found"
    train_buttons[0].click().run()
    assert not at.exception

    # Unlike Room 4 (which chunks by a fixed number of environment steps and
    # so can overshoot the target), Room 5's while-loop checks the target
    # after every single PPO update, so it lands on it exactly.
    # This assumes a fully-random early PPO policy does not stumble into the
    # harbor purely by luck within 10 updates -- true in practice given
    # obstacles and the small 0.4m harbor radius (see
    # test_room_5_completes_as_soon_as_one_episode_reaches_the_harbor below
    # for the deliberately-forced case). If this ever flakes, that luck is
    # the reason: reaching the harbor now stops training immediately rather
    # than waiting for the full budget.
    assert len(at.session_state["r5_metrics"].episode) == 10
    # Reaching the update budget only guarantees the "did any episode reach
    # the harbor" check RAN (see
    # test_room_5_completes_as_soon_as_one_episode_reaches_the_harbor and
    # test_room_5_stays_paused_when_budget_exhausted_without_a_success below)
    # -- with a budget this tiny the agent has no realistic chance of
    # actually reaching the harbor, so "Paused" with a recorded completion
    # notice is the expected outcome here, not "Completed".
    assert at.session_state["r5_status"] in ("Completed", "Paused")
    if at.session_state["r5_status"] == "Paused":
        assert at.session_state["r5_completion_notice"] is not None
    else:
        assert at.session_state["r5_completion_notice"] is None


def _ppo_chunk(terminated: bool) -> dict:
    return {
        "completed_episodes": [{
            "total_reward": 10.0, "steps": 5, "terminated": terminated, "truncated": not terminated,
            "collisions": 0, "boundary_exits": 0,
        }],
        "update_metrics": {"policy_loss": 0.1, "value_loss": 0.1, "entropy": 0.5, "approx_kl": 0.01, "clip_fraction": 0.05},
    }


def test_room_5_completes_as_soon_as_one_episode_reaches_the_harbor():
    """Room 5's completion bar is a single successful voyage, not a
    statistical success-rate threshold (unlike Rooms 2/3, which still
    require ~90%/75% over 100 held-out evaluation episodes). Monkeypatches
    `run_ppo_update` so a "reached the harbor" episode is guaranteed on the
    very first update, independent of whether real training would actually
    succeed that fast.
    """
    import ui.room_pages.room_5 as room_5_module

    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.session_state["page"] = "room_5"
    at.run()
    assert not at.exception

    with unittest.mock.patch.object(room_5_module, "run_ppo_update", return_value=_ppo_chunk(terminated=True)):
        train_buttons = [b for b in at.button if b.label == "▶ Train"]
        train_buttons[0].click().run()
        assert not at.exception

    assert at.session_state["r5_status"] == "Completed"
    assert at.session_state["r5_completion_notice"] is None
    assert 5 in at.session_state["completed_rooms"]


def test_room_5_stays_paused_when_budget_exhausted_without_a_success():
    import ui.room_pages.room_5 as room_5_module

    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.session_state["page"] = "room_5"
    at.run()
    assert not at.exception

    num_updates_slider = [s for s in at.slider if s.key == "r5_num_updates"][0]
    num_updates_slider.set_value(10)  # the slider's minimum
    at.run()
    assert not at.exception

    with unittest.mock.patch.object(room_5_module, "run_ppo_update", return_value=_ppo_chunk(terminated=False)):
        train_buttons = [b for b in at.button if b.label == "▶ Train"]
        train_buttons[0].click().run()
        assert not at.exception

    assert at.session_state["r5_status"] == "Paused"
    assert at.session_state["r5_completion_notice"] is True
    assert 5 not in at.session_state["completed_rooms"]


def test_room_5_reset_button_clears_state_without_exception():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.session_state["page"] = "room_5"
    at.run()
    reset_buttons = [b for b in at.button if b.label == "🔄 Reset"]
    assert reset_buttons, "Room 5 Reset button not found"
    reset_buttons[0].click().run()
    assert not at.exception


def test_room_5_ppo_hyperparameter_sliders_trigger_agent_rebuild():
    """learning_rate/gamma/gae_lambda/clip_range/entropy_coef/value_coef/
    batch_size/num_epochs are baked into PPOAgent at construction and never
    re-read afterward -- dragging any of these sliders must force a fresh
    agent, or the change would silently have no effect on training (the same
    bug class fixed in Rooms 1-3's needs_rebuild; this is the Room 5
    regression test for that fix).
    """
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.session_state["page"] = "room_5"
    at.run()
    assert not at.exception

    first_agent = at.session_state["r5_agent"]
    assert first_agent.entropy_coef != 0.03
    assert first_agent.learning_rate != 0.001

    entropy_slider = [s for s in at.slider if s.key == "r5_entropy"][0]
    entropy_slider.set_value(0.03).run()
    assert not at.exception

    second_agent = at.session_state["r5_agent"]
    assert second_agent is not first_agent
    assert second_agent.entropy_coef == 0.03

    lr_slider = [s for s in at.slider if s.key == "r5_lr"][0]
    lr_slider.set_value(0.001).run()
    assert not at.exception

    third_agent = at.session_state["r5_agent"]
    assert third_agent is not second_agent
    assert third_agent.learning_rate == 0.001
    # The rebuild must not have thrown away the still-current entropy slider value.
    assert third_agent.entropy_coef == 0.03


def test_research_lab_loads_and_runs_experiment_1_without_exception():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.session_state["page"] = "research_lab"
    at.run()
    assert not at.exception

    run_buttons = [b for b in at.button if b.label == "Run Experiment 1"]
    assert run_buttons, "Research Lab Experiment 1 button not found"
    run_buttons[0].click().run()
    assert not at.exception
