"""Tests for Room 1 -- Frozen Treasure Cave (environment + Value/Policy Iteration)."""

from __future__ import annotations

import numpy as np
import pytest

from agents.dynamic_programming import PolicyIterationAgent, ValueIterationAgent
from environments.frozen_cave import DOWN, LEFT, RIGHT, UP, FrozenCaveEnv


def make_env(slip_prob=0.30, num_coins=3):
    return FrozenCaveEnv(slip_prob=slip_prob, num_coins=num_coins, max_steps=300)


def test_smoke_instantiate_and_run_a_few_steps():
    env = make_env()
    state = env.reset(seed=1)
    assert state == (0, 0, 0)
    for _ in range(5):
        result = env.step(RIGHT)
        assert isinstance(result.reward, float)
        if result.terminated:
            break


def test_transition_probabilities_sum_to_one():
    env = make_env(slip_prob=0.30, num_coins=2)
    for state in env.all_states()[:60]:
        for action in (UP, DOWN, LEFT, RIGHT):
            outcomes = env.transition_model(state, action)
            total_prob = sum(p for p, *_ in outcomes)
            assert total_prob == pytest.approx(1.0, abs=1e-9)


def test_rocks_are_never_entered():
    env = make_env()
    for state in env.all_states():
        for action in (UP, DOWN, LEFT, RIGHT):
            for _prob, next_state, _reward, _terminated in env.transition_model(state, action):
                assert (next_state[0], next_state[1]) not in env.rocks


def test_invalid_movement_keeps_state_unchanged():
    env = make_env(slip_prob=0.0)  # disable slipping to test pure wall-bump determinism
    env.reset(seed=0)
    # From (0,0), moving Up or Left immediately hits the boundary.
    result_up = env.step(UP)
    assert result_up.next_state[:2] == (0, 0)
    assert result_up.reward == -2.0
    env.reset(seed=0)
    result_left = env.step(LEFT)
    assert result_left.next_state[:2] == (0, 0)
    assert result_left.reward == -2.0


def test_collected_coins_cannot_be_collected_twice():
    env = make_env(slip_prob=0.0, num_coins=1)
    coin_r, coin_c = env.coin_positions[0]
    # With the coin's bit already set in the mask, stepping onto the coin
    # cell must give the plain -1 step reward, never the +5 bonus again.
    mask_with_coin = 1
    for r in range(10):
        for c in range(10):
            if (r, c) in env.rocks:
                continue
            for action in (UP, DOWN, LEFT, RIGHT):
                for prob, next_state, reward, terminated in env.transition_model((r, c, mask_with_coin), action):
                    if terminated:
                        continue
                    moved = (next_state[0], next_state[1]) != (r, c)
                    if moved and (next_state[0], next_state[1]) == (coin_r, coin_c):
                        assert reward == -1.0, "coin already collected must not add +5 again"


def test_reward_magnitudes_match_spec_exactly():
    env = make_env(slip_prob=0.0, num_coins=1)
    coin_r, coin_c = env.coin_positions[0]
    trap_r, trap_c = next(iter(env.traps))

    # Landing on an unclaimed coin gives exactly +5.
    for r in range(10):
        for c in range(10):
            if (r, c) in env.rocks:
                continue
            for action in (UP, DOWN, LEFT, RIGHT):
                for _prob, next_state, reward, terminated in env.transition_model((r, c, 0), action):
                    if terminated or (next_state[0], next_state[1]) != (r, c):
                        if (next_state[0], next_state[1]) == (coin_r, coin_c) and not terminated:
                            assert reward == 5.0
                        if (next_state[0], next_state[1]) == (trap_r, trap_c) and not terminated:
                            assert reward == -8.0

    # Moving from a cell adjacent to the exit, into the exit, gives exactly +100.
    adjacent_row, adjacent_col = env.exit[0], env.exit[1] - 1  # one step Left of the exit
    for _prob, next_state, reward, terminated in env.transition_model((adjacent_row, adjacent_col, 0), RIGHT):
        assert (next_state[0], next_state[1]) == env.exit
        assert reward == 100.0
        assert terminated


def test_exit_is_the_only_terminal_state():
    env = make_env()
    for state in env.all_states():
        is_exit = (state[0], state[1]) == env.exit
        for action in (UP, DOWN, LEFT, RIGHT):
            for _prob, next_state, _reward, terminated in env.transition_model(state, action):
                if terminated:
                    assert (next_state[0], next_state[1]) == env.exit
                if is_exit:
                    assert terminated


def test_value_iteration_converges_on_default_map():
    env = make_env()
    agent = ValueIterationAgent(env, gamma=0.95, theta=1e-4, max_iterations=500)
    for _ in range(agent.max_iterations):
        agent.step_iteration()
        if agent.converged:
            break
    assert agent.converged, "Value Iteration should converge on the default 10x10 map"
    assert agent.iterations_run < 500


def test_policy_iteration_produces_a_stable_policy():
    env = make_env()
    agent = PolicyIterationAgent(env, gamma=0.95, theta=1e-4, max_iterations=50)
    for _ in range(50):
        agent.step_iteration()
        if agent.converged:
            break
    assert agent.converged, "Policy Iteration should reach a stable policy"


def test_deterministic_policy_can_reach_the_exit():
    """With slipping disabled, following the learned greedy policy from the
    start must reach the exit within a bounded number of steps."""
    env = make_env(slip_prob=0.0, num_coins=3)
    agent = ValueIterationAgent(env, gamma=0.95, theta=1e-4, max_iterations=500)
    for _ in range(agent.max_iterations):
        agent.step_iteration()
        if agent.converged:
            break
    assert agent.converged

    state = env.reset(seed=0)
    for _ in range(300):
        action = agent.select_action(state, explore=False)
        result = env.step(action)
        state = result.next_state
        if result.terminated:
            break
    assert env.is_terminal(), "greedy policy from Value Iteration must reach the exit"


def test_num_coins_controls_state_space_size():
    env2 = make_env(num_coins=2)
    env3 = make_env(num_coins=3)
    non_rock_cells = 100 - len(env2.rocks)
    assert len(env2.all_states()) == non_rock_cells * 4
    assert len(env3.all_states()) == non_rock_cells * 8


# ---------------------------------------------------------------------------
# Generated rollout / replay data used by the "Run Learned Policy" animation
# ---------------------------------------------------------------------------

def _trained_agent(env, max_iterations=500):
    from agents.dynamic_programming import ValueIterationAgent as _VI

    agent = _VI(env, gamma=0.95, theta=1e-4, max_iterations=max_iterations)
    for _ in range(max_iterations):
        agent.step_iteration()
        if agent.converged:
            break
    assert agent.converged
    return agent


def test_collect_episode_infos_capture_intended_and_actual_action():
    from training.evaluator import collect_episode

    env = make_env(slip_prob=0.30, num_coins=3)
    agent = _trained_agent(env)
    trace = collect_episode(env, agent, seed=42, explore=False, max_steps=env.max_steps)

    assert len(trace["infos"]) == trace["length"] == len(trace["actions"])
    for info in trace["infos"]:
        assert "intended_action" in info
        assert "actual_action" in info
        assert info["intended_action"] in (UP, DOWN, LEFT, RIGHT)
        assert info["actual_action"] in (UP, DOWN, LEFT, RIGHT)


def test_stored_rollout_actions_match_the_deterministic_policy():
    """Directly verifies that every action in a generated rollout is exactly
    what ``agent.select_action(state, explore=False)`` returns for that
    state -- i.e. the animation never shows an action other than the one the
    stored/learned policy actually picked (spec verification requirement:
    "displayed actions match the stored policy").
    """
    from training.evaluator import collect_episode

    env = make_env(slip_prob=0.30, num_coins=3)
    agent = _trained_agent(env)
    trace = collect_episode(env, agent, seed=42, explore=False, max_steps=env.max_steps)

    for state, stored_action in zip(trace["states"][:-1], trace["actions"]):
        assert agent.select_action(state, explore=False) == stored_action


def test_infos_correctly_flag_a_slip_when_one_occurs():
    """With slip_prob=1.0 every ice-cell step must slip (the intended
    direction is never taken), so intended_action != actual_action must hold
    for a step starting on an ice tile."""
    env = make_env(slip_prob=1.0, num_coins=0)
    env.reset(seed=0)
    assert (0, 0) not in env.ice  # start is never on ice in this layout
    # Walk the pirate onto a known ice cell, then take a step from there.
    ice_r, ice_c = next(iter(env.ice))
    env.row, env.col = ice_r, ice_c
    result = env.step(UP)
    assert result.info["intended_action"] == UP
    assert result.info["actual_action"] != UP  # guaranteed slip at slip_prob=1.0


def test_episode_record_round_trip_preserves_infos():
    from persistence.episode_store import EpisodeRecord
    from training.evaluator import collect_episode

    env = make_env(slip_prob=0.30, num_coins=3)
    agent = _trained_agent(env)
    trace = collect_episode(env, agent, seed=42, explore=False, max_steps=env.max_steps)

    record = EpisodeRecord(
        episode_number=agent.iterations_run, seed=42, stage="custom",
        initial_state=trace["initial_state"], states=trace["states"], actions=trace["actions"],
        rewards=trace["rewards"], cumulative_rewards=trace["cumulative_rewards"],
        terminated=trace["terminated"], truncated=trace["truncated"], length=trace["length"],
        action_values=trace["action_values"], hazard_events=trace["hazard_events"], infos=trace["infos"],
    )
    roundtripped = EpisodeRecord.from_dict(record.to_dict())
    assert len(roundtripped.infos) == len(trace["infos"])
    for original, restored in zip(trace["infos"], roundtripped.infos):
        assert original["intended_action"] == restored["intended_action"]
        assert original["actual_action"] == restored["actual_action"]


def test_generated_rollout_reaches_the_exit_or_honestly_reports_truncation():
    env = make_env(slip_prob=0.30, num_coins=3)
    agent = _trained_agent(env)
    from training.evaluator import collect_episode

    trace = collect_episode(env, agent, seed=42, explore=False, max_steps=env.max_steps)
    assert trace["terminated"] or trace["truncated"]
    assert not (trace["terminated"] and trace["truncated"])
    if trace["terminated"]:
        assert tuple(trace["states"][-1][:2]) == env.exit


# ---------------------------------------------------------------------------
# Policy-arrow vs. executed-trajectory consistency
#
# A real bug was found and fixed here: the grid renderer's vertical arrow
# vectors were swapped (Up rendered pointing down, Down rendered pointing
# up) because the y-axis is inverted (row 0 at the top of the figure) but
# the arrow deltas had not been written with that inversion in mind. These
# tests pin the fix down at three levels: (1) the action encoding itself,
# (2) the raw arrow-vector data used for drawing, and (3) an end-to-end
# check that a real, deterministic (slip_prob=0) Value Iteration rollout's
# executed movement always agrees with the policy arrow drawn in the
# ORIGINATING cell.
# ---------------------------------------------------------------------------

def test_action_encoding_is_up_down_left_right():
    """Requirement 1: confirm the environment's action encoding."""
    assert (UP, DOWN, LEFT, RIGHT) == (0, 1, 2, 3)


def test_action_arrow_glyphs_are_correct_for_all_four_actions():
    """Requirements 2 and 6: Up/Down/Left/Right must render as ↑/↓/←/→,
    via the single canonical ``action_to_arrow`` mapping used by every
    Room 1-3 policy-arrow rendering call site (there is no other
    action-to-glyph mapping anywhere in the codebase -- see
    test_no_alternative_or_duplicate_arrow_mapping_exists below).
    """
    from visualization.grid_renderer import action_to_arrow

    assert action_to_arrow(UP) == "↑"
    assert action_to_arrow(DOWN) == "↓"
    assert action_to_arrow(LEFT) == "←"
    assert action_to_arrow(RIGHT) == "→"


def test_row_column_deltas_match_the_specified_movement_semantics():
    """Requirement 5, verified directly and explicitly (independent of any
    rendering code): Up decreases row, Down increases row, Left decreases
    column, Right increases column.
    """
    from environments.frozen_cave import ACTION_DELTAS

    assert ACTION_DELTAS[UP] == (-1, 0)
    assert ACTION_DELTAS[DOWN] == (1, 0)
    assert ACTION_DELTAS[LEFT] == (0, -1)
    assert ACTION_DELTAS[RIGHT] == (0, 1)


def test_no_alternative_or_duplicate_arrow_mapping_exists():
    """Requirement 3/4: the arrow glyph must come directly from the
    canonical action->glyph lookup, never from a Matplotlib vector,
    quiver, or axis-transform computation. Guards against a regression
    back to the old FancyArrow-vector approach (which was the source of
    two prior direction bugs).
    """
    import inspect

    import visualization.grid_renderer as gr

    assert not hasattr(gr, "FancyArrow")
    assert not hasattr(gr, "ACTION_ARROWS"), "the old vector-based mapping must not be reintroduced"
    source = inspect.getsource(gr.render_grid)
    assert "FancyArrow" not in source
    assert "action_to_arrow(action)" in source, "render_grid must draw arrows via the canonical mapping"


def _direction_glyph_from_delta(drow: int, dcol: int) -> str:
    """Same up/down/left/right-glyph convention as action_to_arrow, but
    computed directly from an observed (row, col) movement delta -- used
    to describe what the pirate ACTUALLY did on a given step.
    """
    if drow != 0:
        return "↓" if drow > 0 else "↑"
    if dcol != 0:
        return "→" if dcol > 0 else "←"
    return "·"  # no movement (e.g. blocked/invalid)


def test_policy_rollout_and_rendered_arrows_agree_when_deterministic():
    """Requirements 4, 5, 7 and 9: with slip_prob=0 (fully deterministic),
    every step of a real Value-Iteration-greedy rollout must agree, exactly,
    across all three of: the policy's stored action for the originating
    state, the rollout's recorded (intended) action, and the arrow that
    would be rendered in that cell -- and the actual executed movement
    direction must match that same arrow (no slip can occur at
    slip_prob=0).
    """
    from training.evaluator import collect_episode
    from visualization.grid_renderer import action_to_arrow

    env = make_env(slip_prob=0.0, num_coins=3)
    agent = _trained_agent(env)
    trace = collect_episode(env, agent, seed=42, explore=False, max_steps=env.max_steps)
    assert trace["terminated"], "expected the deterministic greedy rollout to reach the exit"

    rows = []
    for state, rollout_action, next_state in zip(trace["states"][:-1], trace["actions"], trace["states"][1:]):
        policy_action = agent.select_action(state, explore=False)
        rendered_arrow = action_to_arrow(policy_action)
        drow, dcol = next_state[0] - state[0], next_state[1] - state[1]
        actual_glyph = _direction_glyph_from_delta(drow, dcol)
        rows.append({
            "state": state, "policy_action": policy_action,
            "rollout_intended_action": rollout_action, "rendered_arrow": rendered_arrow,
            "actual_movement": actual_glyph,
        })

    header = f"{'state':<18}{'policy_action':<15}{'rollout_action':<16}{'rendered_arrow':<16}{'actual_movement'}"
    lines = [header, "-" * len(header)]
    for row in rows:
        lines.append(
            f"{str(row['state']):<18}{row['policy_action']:<15}{row['rollout_intended_action']:<16}"
            f"{row['rendered_arrow']:<16}{row['actual_movement']}"
        )
    table_text = "\n".join(lines)
    try:
        print("\n" + table_text)
    except UnicodeEncodeError:
        # Some Windows console codepages can't display arrow glyphs directly;
        # fall back to an ASCII-safe rendering rather than let a print()
        # crash a test whose actual assertions below are unaffected.
        print("\n" + table_text.encode("ascii", errors="replace").decode("ascii"))

    for row in rows:
        assert row["policy_action"] == row["rollout_intended_action"], row
        # No slip is possible at slip_prob=0, so the tile actually entered
        # must be the one the intended action's arrow points toward, UNLESS
        # the move was invalid (blocked by a wall/rock), in which case the
        # pirate stays in place and there is no movement to compare.
        if row["actual_movement"] != "·":
            assert row["rendered_arrow"] == row["actual_movement"], row


def test_arrow_is_never_redrawn_to_match_an_accidental_slip():
    """Requirement 8: the static policy arrow must always reflect the
    POLICY's chosen action for a state, never the specific (possibly
    slipped) outcome of one particular rollout -- i.e. render_grid's
    ``policy`` argument, not anything derived from a stored episode's
    per-step ``infos``, is what determines the arrow.
    """
    import inspect

    from visualization.grid_renderer import render_grid

    source = inspect.getsource(render_grid)
    assert "infos" not in source, "policy arrows must not be derived from per-step slip/info data"


# ---------------------------------------------------------------------------
# Mask-layer consistency: the ANIMATED voyage view's policy arrows
#
# A second, real inconsistency (distinct from the arrow-direction sign bug)
# was found: agent.policy is keyed by the FULL augmented state
# (row, col, collected_coins_mask), but the whole-grid reference view only
# ever showed the mask=0 layer's arrow at each cell. Once a rollout collects
# a coin (mask != 0), the optimal action at a given (row, col) can
# legitimately differ between the mask=0 layer and the mask the rollout is
# actually in, which would make the mask=0 arrow inconsistent with what
# that specific rollout actually did there -- even though neither the
# arrow-direction mapping nor the policy table itself was wrong. It would
# also make an "early"/"mid" snapshot's displayed arrows silently drift
# once ``agent.policy`` moved on to a later training iteration.
#
# Fixed by building the arrows shown in the ANIMATED view directly from the
# specific stored rollout's own (state, action) pairs
# (``ui/room_pages/room_1.py::_rollout_policy_arrows``), which guarantees,
# by construction, that a displayed arrow always equals the action that
# exact rollout took at that cell.
# ---------------------------------------------------------------------------

def test_rollout_policy_arrows_are_built_from_the_stored_rollout_not_the_current_agent():
    """Direct test of ``_rollout_policy_arrows``: it must reflect the
    RECORD's own actions, not ``agent.policy`` -- verified by mutating
    ``agent.policy`` to something obviously different AFTER the record was
    created and confirming the arrows shown are unaffected.
    """
    from persistence.episode_store import EpisodeRecord
    from ui.room_pages.room_1 import _rollout_policy_arrows

    record = EpisodeRecord(
        episode_number=1, seed=42, stage="custom",
        initial_state=(0, 0, 0), states=[(0, 0, 0), (1, 0, 0), (1, 1, 0)],
        actions=[DOWN, RIGHT], rewards=[-1.0, -1.0], cumulative_rewards=[-1.0, -2.0],
        terminated=False, truncated=True, length=2,
    )
    arrows = _rollout_policy_arrows(record)
    assert arrows == {(0, 0): DOWN, (1, 0): RIGHT}


def test_mask0_reference_policy_can_diverge_from_the_rollouts_own_policy_by_construction():
    """Demonstrates (with a synthetic policy, independent of any specific
    map's numeric values) exactly the failure mode that made the OLD
    whole-grid ``_mask0_policy`` view inconsistent with a real rollout: the
    same (row, col) cell can have a different optimal action depending on
    which coin-mask layer is active. The fixed ``_rollout_policy_arrows``
    must side-step this entirely by using the rollout's own recorded
    action, never a re-lookup against a single fixed mask layer.
    """
    from persistence.episode_store import EpisodeRecord
    from ui.room_pages.room_1 import _rollout_policy_arrows

    # A rollout that visits (2, 2) once with mask=0 (goes Right) and later
    # revisits (2, 2) with mask=1 where the "true" optimal action is Down
    # instead (e.g. because a shorter route back to the exit opened up
    # after a coin was collected).
    record = EpisodeRecord(
        episode_number=1, seed=1, stage="custom",
        initial_state=(2, 2, 0),
        states=[(2, 2, 0), (2, 3, 0), (2, 2, 1), (3, 2, 1)],
        actions=[RIGHT, LEFT, DOWN], rewards=[-1.0, 5.0, -1.0], cumulative_rewards=[-1.0, 4.0, 3.0],
        terminated=False, truncated=True, length=3,
    )
    arrows = _rollout_policy_arrows(record)
    # The LAST visit to (2, 2) is the one shown (Down, from the mask=1
    # visit) -- never silently falls back to a different mask's action.
    assert arrows[(2, 2)] == DOWN


def test_full_verification_table_state_policy_rollout_and_arrow_all_agree():
    """Requirements 4-5 and 9, exactly as specified: for every state along a
    real, deterministic (slip_prob=0) Value-Iteration rollout, print
    (state, stored policy action, rendered arrow, rollout intended action,
    rollout actual movement) and assert all four agree -- using the EXACT
    arrow-construction logic the fixed UI uses
    (``_rollout_policy_arrows``), not a re-derivation of it.
    """
    from training.evaluator import collect_episode
    from ui.room_pages.room_1 import _rollout_policy_arrows
    from visualization.grid_renderer import action_to_arrow

    env = make_env(slip_prob=0.0, num_coins=3)
    agent = _trained_agent(env)
    trace = collect_episode(env, agent, seed=42, explore=False, max_steps=env.max_steps)
    assert trace["terminated"]

    from persistence.episode_store import EpisodeRecord
    record = EpisodeRecord(
        episode_number=agent.iterations_run, seed=42, stage="custom",
        initial_state=trace["initial_state"], states=trace["states"], actions=trace["actions"],
        rewards=trace["rewards"], cumulative_rewards=trace["cumulative_rewards"],
        terminated=trace["terminated"], truncated=trace["truncated"], length=trace["length"],
    )
    rendered_policy = _rollout_policy_arrows(record)

    header = f"{'state':<16}{'policy_action':<15}{'rendered_arrow':<16}{'rollout_action':<16}{'actual_movement'}"
    lines = [header, "-" * len(header)]
    all_ok = True
    for state, rollout_action, next_state in zip(trace["states"][:-1], trace["actions"], trace["states"][1:]):
        stored_policy_action = agent.select_action(state, explore=False)
        rendered_action = rendered_policy[(state[0], state[1])]
        rendered_arrow = action_to_arrow(rendered_action)
        drow, dcol = next_state[0] - state[0], next_state[1] - state[1]
        actual = _direction_glyph_from_delta(drow, dcol)

        row_ok = stored_policy_action == rollout_action == rendered_action
        if actual != "·":
            row_ok = row_ok and (rendered_arrow == actual)
        all_ok = all_ok and row_ok
        lines.append(
            f"{str(state):<16}{stored_policy_action:<15}{rendered_arrow:<16}{rollout_action:<16}{actual}"
            + ("" if row_ok else "  <-- MISMATCH")
        )

    table_text = "\n".join(lines)
    try:
        print("\n" + table_text)
    except UnicodeEncodeError:
        print("\n" + table_text.encode("ascii", errors="replace").decode("ascii"))

    assert all_ok, "policy action, rendered arrow and rollout movement diverged for at least one state:\n" + table_text
