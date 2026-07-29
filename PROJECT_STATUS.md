# Project Status

Last updated: 2026-07-28 (post-launch: Rooms 4-5 hyperparameter-slider staleness + Train auto-continue bugs)

## Post-launch: Rooms 4-5 hyperparameter-slider staleness + Train auto-continue bugs (2026-07-28)

Two independent bug classes fixed in Room 4 (DQN) and Room 5 (PPO), both
extending fixes already made in Rooms 1-3 (see the 2026-07-27 entry below).

**1. `needs_rebuild` staleness (same bug class as Rooms 1-3)**: Room 4's
`needs_rebuild` was missing `learning_rate`, `gamma`, `batch_size`,
`buffer_size`, `target_update_freq`, `hidden_size`, `epsilon_start`,
`epsilon_min`, `epsilon_decay` entirely -- only `current_strength`/
`wind_strength`/`reward_shaping`/`variant` were checked. Room 5's
`needs_rebuild` was missing `learning_rate`, `gamma`, `gae_lambda`,
`clip_range`, `entropy_coef`, `value_coef`, `batch_size`, `num_epochs`. Both
sets are baked into the respective agent's constructor (`DQNAgent`'s Adam
optimizer/`QNetwork`/`ReplayBuffer`; `PPOAgent`'s Adam optimizer/plain
attributes) and never re-read afterward, so dragging any of the missing
sliders silently had no effect on training until an env-level slider or the
algorithm-variant selector also happened to change. `DQNAgent` now also
stores `learning_rate`, `hidden_size`, `buffer_size` as plain attributes,
and `PPOAgent` now stores `learning_rate`, purely so these checks have
something to compare against. Files: `agents/dqn.py`, `agents/ppo.py`,
`ui/room_pages/room_4.py`, `ui/room_pages/room_5.py`, `tests/test_app_smoke.py`
(added `test_room_4_dqn_hyperparameter_sliders_trigger_agent_rebuild`,
`test_room_5_ppo_hyperparameter_sliders_trigger_agent_rebuild`).

**2. Train button not auto-continuing**: Unlike Rooms 2-3, Rooms 4 and 5's
Train button only ever ran a single internal chunk (Room 4: one
3000-environment-step chunk; Room 5: up to 3 PPO updates) and then stopped,
requiring a manual re-click for every further chunk -- reported by the user
as training appearing stuck at a small fraction of the target (e.g. 6/800
episodes in Room 4) even though nothing had actually failed; reaching the
full default budget would have needed on the order of 100+ manual clicks.
Root cause: both rooms gated the training block on the one-shot
`if train_clicked:` button flag and never called `st.rerun()` at the end of
a chunk, unlike Rooms 2-3's `if ss["rN_status"] == "Training":` gate (which
persists across reruns) plus an unconditional `st.rerun()` after each chunk.
Fixed by applying the same pattern to Rooms 4 and 5: one Train click now
auto-continues, chunk after chunk, until the target is reached or Pause is
clicked -- exactly like Rooms 2-3. Total training wall-clock time is
unchanged (DQN/PPO's per-step cost is what it is); only the need for manual
re-clicking is removed. Note Room 4 checks its stop condition once per
step-chunk (so it can slightly overshoot the target episode count by up to
one chunk's worth) while Room 5 checks it once per PPO update (so it lands
on the target exactly) -- both are correct given each room's underlying
chunking granularity, not a bug. Files: `ui/room_pages/room_4.py`,
`ui/room_pages/room_5.py`, `tests/test_app_smoke.py` (replaced the one-click
smoke tests with `test_room_4_train_one_click_auto_continues_through_all_chunks`
and `test_room_5_train_one_click_auto_continues_through_all_chunks`, which
verify a single click reaches `"Completed"` status on a shrunk budget).

Full suite: **108 passed, 0 failed**.

## Post-launch: Rooms 1-3 hyperparameter-slider staleness bug (2026-07-27)

**Root cause**: each room's `needs_rebuild` session-state check (used to
decide whether to construct a fresh environment/agent or keep training the
existing one) didn't cover every hyperparameter baked into the agent at
construction time. Room 1: `gamma`/`theta` were never checked, so dragging
either slider silently had no effect on training until `slip_prob`/
`num_coins`/algorithm choice also happened to change. Same bug class in
Room 2 (`alpha`/`gamma`/`epsilon_start`/`epsilon_min`/`epsilon_decay`/
`epsilon_mode`) and Room 3 (`alpha`/`gamma`/`epsilon_start`/`epsilon_min`/
`epsilon_decay`). Fixed by adding the missing attribute-comparison checks to
each room's `needs_rebuild`, each with an explanatory comment (Room 3's
comment also documents why `ghost_speed`/`ghost_chase_prob` did NOT need a
check -- they're live-mutated onto the existing env instead, the other
valid way to handle a hyperparameter change). Files: `ui/room_pages/room_1.py`,
`ui/room_pages/room_2.py`, `ui/room_pages/room_3.py`. Full suite: **106
passed, 0 failed**. (Room 4 was also touched in this session but its
`needs_rebuild` was left incomplete -- see the 2026-07-28 entry above for
the completion of that fix, plus the same bug class found and fixed in
Room 5.)

## Post-launch: one-based, human-readable position display (2026-07-26)

Added `ui/common_controls.py::to_display_position(row, col) -> (row+1,
col+1)` and `format_display_position(row, col) -> "Row R, Column C"` as the
single canonical UI-display conversion, and wired it into
`ui/replay_panel.py`'s per-step "Position" telemetry (the only place in the
app that showed a raw coordinate tuple to the user -- used by every room's
replay/learned-policy-animation panel). Grid rooms (1-3) now show "Position:
**Row R, Column C**" with the raw zero-based state tucked into a "Debug:
internal coordinates" expander; continuous rooms (4-5), whose positions are
physical metre coordinates rather than zero-based array indices, are
unchanged. Internal environment state, Q-/value-tables, transitions, saved
raw episode states and model inputs are all untouched and remain zero-based
(explicitly re-verified by test). Files: `ui/common_controls.py`,
`ui/replay_panel.py`, `ui/room_pages/room_{1,2,3,4,5}.py` (one-line call-site
update each), `tests/test_ui_display.py` (new). Full suite: **103 passed, 0
failed**. Re-verified visually: Room 1's replay panel shows "Position: Row 5,
Column 2" with "Internal state: (4, 1) (zero-based)" available in the debug
expander.

## Post-launch: Room 1 policy arrows switched to canonical text-glyph rendering (2026-07-26)

Replaced the vector/`FancyArrow`-based policy-arrow rendering in
`visualization/grid_renderer.py` with a single canonical
`action_to_arrow(action)` lookup (`{0: "↑", 1: "↓", 2: "←", 3: "→"}`) drawn
directly as text via `ax.text(...)`. This removes any Matplotlib
axis/vector computation from arrow rendering entirely, so no coordinate-
inversion mistake is possible there anymore -- eliminating the whole class
of bug from the previous two fixes at the source, per the user's explicit
request to stop deriving direction from axis vectors altogether. The
"before training" all-arrows-point-up appearance the user observed is the
untrained agent's default policy (initialized to action 0 for every state)
-- confirmed expected, not a bug. `ACTION_ARROWS`/`FancyArrow` are fully
removed (a regression test now asserts they cannot be reintroduced). Files:
`visualization/grid_renderer.py`, `tests/test_room_1.py`. Full suite:
**97 passed, 0 failed**. Re-verified visually with slip_probability=0: the
red trajectory and the rendered arrows agree exactly at every step, both
before and after training.

## Post-launch: Room 1 policy-arrow / rollout mask-layer consistency (2026-07-26)

A second report of the same symptom led to a second, real (distinct) bug:
the animated voyage view drew policy arrows for the ENTIRE grid from
`agent.policy` filtered to the `mask=0` layer only
(`_mask0_policy`), while the rollout being animated can pass through
states with a non-zero coin mask -- for which the optimal action can
legitimately differ from the mask=0 layer's action at that same
(row, col). The arrow-direction sign fix alone was geometrically verified
correct (rendered-vertex display-coordinate transform, a live browser
check at slip_prob=0, and unit tests) but did not address this second,
independent source of inconsistency. Fixed by making the animated view's
arrows come directly from the specific stored rollout's own recorded
(state, action) pairs (`ui/room_pages/room_1.py::_rollout_policy_arrows`),
so a displayed arrow is consistent with that rollout **by construction**
-- it can never drift, regardless of coin masks or how much
`agent.policy` has changed since an "early"/"mid" snapshot was taken. The
idle (no-episode-yet) map still shows the whole-grid mask=0 reference
policy, since there is no specific rollout to be consistent with there.
Files: `ui/room_pages/room_1.py`, `tests/test_room_1.py`. Full suite:
**96 passed, 0 failed**. Re-verified visually in a fresh browser context
(no cache) -- arrows now appear ONLY along the executed path, each one
exactly matching the actual movement direction at every step.

## Post-launch: Room 1 policy-arrow direction bug (2026-07-26)

**Root cause**: `visualization/grid_renderer.py`'s `ACTION_ARROWS` vertical
deltas were swapped relative to `render_grid`'s `ax.invert_yaxis()` (row 0
at the top). Up used `dy=+0.35` and Down used `dy=-0.35` -- backwards, since
a decreasing data-y value is what appears higher on an inverted axis. Every
vertical policy arrow rendered opposite to its actual action; horizontal
(Left/Right) arrows were unaffected (the x-axis isn't inverted). Fixed by
swapping the two vectors to `{0: (0, -0.35), 1: (0, 0.35), ...}`, matching
the same row-as-y-data convention already used correctly by the Rectangle
cells, the pirate marker, and the trajectory path. Added
`arrow_glyph_for_action()` as a single source of truth, a direct
sign-comparison test against `ACTION_DELTAS`, and an end-to-end test that
builds a `state | policy action | rollout action | rendered arrow | actual
movement` table from a real, deterministic (slip_prob=0) Value Iteration
rollout and asserts all four agree at every step. Visually re-verified in a
real browser with slip_prob=0: every arrow along the trajectory now points
the way the pirate actually moved. Files: `visualization/grid_renderer.py`,
`tests/test_room_1.py`. Full suite: **93 passed, 0 failed** (this is a
shared-renderer fix, so Rooms 2-3's grids are corrected too).

## Post-launch: Room 1 visualization and learned-policy animation (2026-07-26)

**What changed and why**: "Run Learned Policy" previously computed and saved
a rollout silently -- nothing on screen changed until the user manually
scrolled to a separate "Replay a Saved Voyage" section and picked "custom"
from a dropdown. Fixed by auto-selecting and auto-playing the fresh episode
immediately. While building this, testing surfaced and fixed a real latent
bug in the shared replay/autoplay widget (a stale-slider desync that made
autoplay hang indefinitely) -- see the full writeup delivered to the user in
this session for root cause, implementation details, and exact test
results. Files touched: `training/evaluator.py`, `persistence/episode_store.py`,
`ui/replay_panel.py`, `visualization/grid_renderer.py`, `ui/room_pages/room_1.py`,
`tests/test_room_1.py`, `tests/test_app_smoke.py`. Full suite: **88 passed,
0 failed**. This shared-widget bug fix also benefits Rooms 2-3, which reuse
the same replay panel.

## How to read this file
- `[x]` = implemented and tested. `[ ]` = not yet implemented (never marked
  done based on a plan alone -- only after code exists and tests pass).

## Mandatory assignment requirements
- [x] Five rooms (5/5 playable)
- [x] Room 1 — Dynamic Programming
- [x] Room 2 — SARSA
- [x] Room 3 — Q-Learning
- [x] Room 4 — Continuous state with function approximation (DQN)
- [x] Room 5 — Dynamic obstacles and observation range (PPO)
- [x] One terminal state per room (tested explicitly for every room)
- [x] Hyperparameter control (every room's control deck)
- [x] Training graphs (every room's analysis area)
- [x] Episode replay (every room)
- [x] Increasing difficulty (DP -> SARSA -> Q-Learning -> DQN -> PPO)
- [x] Streamlit deployment compatibility (app boots, serves HTTP 200 -- verified via smoke test)
- [x] README (complete, with honest placeholders for screenshots/demo video/division-of-work/measured-results)
- [x] Reproducibility scaffolding (seeded run IDs, config/seed persisted per run)

## Advanced components
- [x] Value Iteration vs Policy Iteration
- [x] SARSA vs Q-Learning
- [x] DQN ablation
- [x] PPO
- [x] Partial observation
- [x] Random-map generalization
- [x] Reward-shaping experiment
- [x] Observation-range experiment
- [x] Export results (mechanism built: `RunResult.export_zip_bytes`; wired into every room's UI)

## Milestone log

### Milestone 0 — Repository inspection (done)
Repository was empty except for the original Hebrew assignment document
(`חדר בריחה - פרויקט גמר למידת חיזוקים - רעיון פיראטים.docx`). Its content was
extracted and cross-checked against the detailed spec provided in chat; they
match. No existing code to preserve.

### Milestone 1 — Foundation (done)
**Implemented**
- Package skeleton under `pirate_treasure_escape/` matching the recommended
  structure (`config`, `environments`, `agents`, `training`, `experiments`,
  `visualization`, `ui`, `persistence`, `models`, `results`, `saved_episodes`,
  `assets`, `tests`).
- `environments/base_environment.py`: shared `BaseEnvironment` ABC +
  `StepResult` dataclass (`next_state, reward, terminated, truncated, info`),
  documenting the terminated/truncated/hazard-reset convention every room
  must follow.
- `agents/base_agent.py`: shared `BaseAgent` ABC (`select_action(..., explore)`,
  `get_action_values`, `save`, `load`).
- `config/defaults.py`: global constants (`GRID_SIZE=10`,
  `CONTINUOUS_AREA_SIZE=10.0`, `SIMULATION_DT=0.02`, `OBSTACLE_WIDTH=0.5`,
  `DEFAULT_SEED`, training presets, room metadata for the landing page/nav).
- `config/room_configs.py`: one dataclass per room with every
  user-controllable hyperparameter named in the spec, safe defaults.
- `training/metrics.py`: `TrainingMetrics` (per-episode history + moving
  average / rolling success rate helpers) and `EvaluationMetrics`, kept as
  separate types so evaluation can never leak into training graphs.
- `persistence/result_store.py`: `RunResult` (config/seed/metrics
  save+load, CSV export, ZIP bundle export), `new_run_id`, `list_runs`.
- `persistence/episode_store.py`: `EpisodeRecord` + save/load/list, JSON
  on disk, used verbatim by the (future) replay UI.
- `persistence/checkpoint_store.py`: path helpers for Q-table/model
  checkpoints under `models/<run_id>/`.
- `visualization/theme.py`: pirate palette (parchment/wood/brass/ocean),
  global CSS injection, no external font/CDN dependency (keeps the app
  deployable with no runtime network access).
- `ui/navigation.py`: session-state bootstrap, room lock/unlock logic,
  sidebar "Ship's Log" navigation, academic "unlock all rooms" override.
- `app.py`: landing page (story, 5-room map, progress badges, Begin
  Adventure / Research Mode, How-to-Use expander), page router that shows an
  explicit "not implemented yet" notice for any room not yet wired in
  (currently all of them -- honest per spec 2.5, not a fake success screen).

**Files created**: see list above; all under `pirate_treasure_escape/`.

**Tests**: `tests/test_persistence.py` (RunResult and EpisodeRecord
save/load roundtrips, TrainingMetrics moving average/success rate),
`tests/test_reproducibility.py` (global constants: 10x10 grid, 10x10 m
continuous area, dt=0.02, obstacle width 0.5, 5 rooms with the right
algorithm names in order).

**Test results**: `pytest -q` → **8 passed, 0 failed**.

**Manual verification**: `streamlit run app.py --server.headless true`
launched successfully and served `HTTP 200` on first request (smoke test,
then process terminated).

**Remaining risks**
- No room is playable yet -- this is expected at end of Milestone 1 and is
  shown honestly in the app rather than hidden.
- `EpisodeRecord.states` round-trips through JSON as lists (tuples become
  lists); this is accounted for in code that consumes replay data, and is
  covered by the persistence test.

### Milestone 2 — Room 1: Frozen Treasure Cave (done)
**Implemented**
- `environments/frozen_cave.py`: `FrozenCaveEnv`, a fully known-model 10x10
  grid (hand-designed layout, not randomized, since the room's premise is a
  known map). Rocks, slippery ice (configurable slip probability split
  0.70/0.15/0.15 by default), up to 4 one-time coins (`state = (row, col,
  collected_coins_mask)`), 2 ice traps. Exposes `all_states()` and
  `transition_model(state, action) -> [(prob, next_state, reward,
  terminated), ...]` -- the exact known-model API Dynamic Programming needs.
  Documented reward-composition convention (move cost + event bonus/penalty,
  exit reward stands alone) used consistently for later rooms too.
- `agents/dynamic_programming.py`: `ValueIterationAgent` and
  `PolicyIterationAgent`, both with a `step_iteration()` that performs
  exactly one sweep/round and returns the max value delta, so the UI can
  animate convergence instead of jumping to a finished result. `save`/`load`
  via `.npz`.
- `visualization/grid_renderer.py`: shared matplotlib renderer for grid
  rooms (used by Rooms 1-3): terrain colors, hazard glyphs, agent marker,
  path trace, greedy-policy arrows, visitation heatmap overlay hook. Also
  `render_value_heatmap` for the state-value heatmap.
- `visualization/charts.py`: shared Plotly chart builders (line charts,
  training-curve bundle, grouped bar comparison) reused by every room.
- `training/evaluator.py`: `evaluate_policy` (frozen policy, greedy by
  default, N evaluation episodes, per-episode + aggregate stats, safety
  metrics from `info["hazard"]`) and `collect_episode` (full step-by-step
  trace for replay/analysis) -- both environment/agent-agnostic, reused by
  every learning room.
- `ui/common_controls.py`, `ui/progress_panel.py`, `ui/replay_panel.py`:
  reusable Streamlit widgets (labelled sliders with mandatory help text,
  the pirate-themed progress panel, and the Play/Pause/Prev/Next/Restart
  replay controller that plays back a stored `EpisodeRecord` verbatim).
- `ui/room_pages/room_1.py`: full room page -- control deck (algorithm
  choice, gamma, theta, max iterations, slip probability, coin count,
  seed), Train/Pause/Reset/Evaluate/Run-Learned-Policy/Compare-VI-vs-PI
  buttons, live progress panel during iteration, saved-episode snapshots at
  ~10%/50%/100% of the iteration budget (each a real greedy rollout of the
  policy at that point in training, not fabricated), replay panel, value
  heatmap + policy arrows, trained-vs-untrained bar comparison, VI-vs-PI
  bar comparison (iterations + runtime) with max value-function difference
  and policy-disagreement rate, and an Export Results button producing a
  downloadable ZIP via `RunResult`.
- Wired into `app.py` (`IMPLEMENTED_ROOMS["room_1"]`).
- Fixed a matplotlib font-glyph issue: emoji (pirate flag, ghost) are not
  reliably renderable via matplotlib's default DejaVu Sans font, so the
  agent/ghost markers are drawn as simple colored marker shapes (triangle /
  X) instead -- confirmed no more missing-glyph warnings.

**Files created/modified**: `environments/frozen_cave.py`,
`agents/dynamic_programming.py`, `visualization/grid_renderer.py`,
`visualization/charts.py`, `training/evaluator.py`, `ui/common_controls.py`,
`ui/progress_panel.py`, `ui/replay_panel.py`, `ui/room_pages/room_1.py`,
`app.py` (room wiring).

**Tests**: `tests/test_room_1.py` -- smoke instantiation, transition
probabilities sum to 1, rocks never entered, invalid movement keeps state
unchanged, collected coins never re-rewarded, exit is the only terminal
state, Value Iteration converges, Policy Iteration reaches a stable policy,
the deterministic greedy policy reaches the exit, coin count controls state
space size exactly as expected. `tests/test_app_smoke.py` -- real
`streamlit.testing.v1.AppTest` end-to-end runs: landing page loads with no
exception, Room 1 loads and can run a full Train click with no exception,
Reset clears state with no exception.

**Test results**: `pytest -q` → **21 passed, 0 failed** (8 foundation + 10
Room 1 logic + 3 app smoke tests).

**Manual verification**: ran the Train/Evaluate/Compare/Replay/Export flow
through `AppTest` (a real script execution, not a mock) and separately
confirmed via the earlier `streamlit run` smoke test that the process boots
cleanly.

**Remaining risks**
- Coin/trap placement and the cave layout are hand-designed rather than
  procedurally generated; this is intentional (Room 1's premise is a fixed,
  fully known map) but means map variety relies on the coin-count and
  slip-probability sliders rather than a new layout each time.
- "Saved episode stages" for a Dynamic-Programming room are, by necessity,
  greedy-policy rollouts captured at iteration checkpoints (DP has no
  notion of a training "episode"); this is documented in the code and is a
  faithful, non-fabricated way to satisfy the "replay episodes from
  different training stages" requirement for a model-based room.

### Milestone 3 — Room 2: Lost Jungle Island (done)
**Implemented**
- `environments/jungle_island.py`: `JungleIslandEnv`, unknown-model 10x10
  grid (hand-designed, no rocks -- boundary is the only "invalid move"
  hazard). Swamp slip mechanic (same 1-slip/slip/2/slip/2 split as Room 1,
  configurable), 4 fixed snakes (reset-to-start, non-terminal, -25), a
  bridge ring (reward 0, cheaper than a regular -1 step) forming the safe
  route, and a one-time shortcut tile (+8, tracked via `has_key` bit in
  `state = (row, col, has_key)`). Standalone reward convention documented
  and matches Room 1.
- `agents/sarsa.py`: `SARSAAgent` with genuine on-policy
  `Q[s,a] += alpha*(r + gamma*Q[s',a'] - Q[s,a])` using the actual next
  action selected by the current epsilon-greedy policy. Epsilon-greedy with
  configurable constant/decaying schedule; random tie-breaking while
  exploring, deterministic (lowest-index) tie-breaking for reproducible
  greedy evaluation. `.npz` save/load.
- `training/tabular_trainer.py`: `run_sarsa_episode`, one full on-policy
  episode (train or frozen-policy-snapshot mode), returning reward/steps/
  success plus room-specific counters (snake encounters, swamp entries,
  shortcut use) for the metrics/analysis charts.
- `ui/room_pages/room_2.py`: control deck (alpha, gamma, exploration
  schedule + start/min/decay, slip probability, episode budget, seed),
  chunked training (50 episodes/click so Pause/Resume/Reset behave
  correctly across Streamlit reruns), live progress panel, saved-episode
  snapshots at ~5%/50%/100% of the episode budget (real epsilon-greedy
  rollouts of the policy at that point, not fabricated), replay panel,
  full training-curve set (reward, moving average, steps, rolling success
  rate, epsilon, snake encounters), trained-vs-untrained comparison, and an
  **exploration-schedule comparison** (decaying vs constant epsilon on an
  identical map/seed: moving-average reward curves + evaluation bar chart
  including snake-encounter safety), and Export Results.
- Wired into `app.py`.

**Files created/modified**: `environments/jungle_island.py`,
`agents/sarsa.py`, `training/tabular_trainer.py`, `ui/room_pages/room_2.py`,
`app.py` (room wiring), `tests/test_room_2.py`, `tests/test_app_smoke.py`
(added Room 2 cases).

**Tests**: `tests/test_room_2.py` -- smoke run, snake encounter penalizes
and resets to start without ending the episode, exit is the only terminal
state, the one-time shortcut bonus is granted exactly once, **a direct unit
test of the SARSA update proving it bootstraps off the specific
`next_action` passed in and NOT the greedy max** (the defining SARSA-vs-Q-
Learning distinction), epsilon behaves differently under decaying vs
constant mode, greedy evaluation is deterministic/reproducible across two
rollouts with the same seed, and `env.reset(seed=...)` reproduces an
identical trajectory. `tests/test_app_smoke.py` -- Room 2 loads, trains one
chunk, and resets, all with no exception (real `AppTest` runs, not mocks).

**Test results**: `pytest -q` → **32 passed, 0 failed** (22 from Milestones
1-2 + 8 Room 2 logic + 2 Room 2 app-smoke tests).

**Manual verification**: exercised Train/Evaluate/Compare/Replay/Reset for
Room 2 through `AppTest`.

**Remaining risks**
- The exploration-comparison button trains two fresh SARSA runs on the fly
  (capped at 1500 episodes each) synchronously within one click, which adds
  a few seconds of UI latency at the "Full Experiment" preset; acceptable
  for now, revisit if it becomes a UX problem once combined with the
  Research Lab's own experiment runner in Milestone 7.
- Snake/swamp/bridge/shortcut positions are hand-designed like Room 1's
  layout, not procedurally generated -- intentional so the two route
  families (short-dangerous vs long-safe) are guaranteed to exist.

### Milestone 4 — Room 3: Cursed Treasure Cave (done)
**Implemented**
- `environments/cursed_cave.py`: `CursedCaveEnv`. State
  `(pirate_row, pirate_col, ghost_row, ghost_col, collected_diamonds_mask)`.
  Diamonds (one-time, +12), traps (-20, resets to start, non-terminal, per
  spec section 11 -- unlike Room 1's ice trap, which does NOT reset), a
  repeatable risky-shortcut zone (+4 every visit, counterbalanced by ghost
  proximity), and a dynamic ghost with 3 modes (random / chase / mixed with
  configurable chase probability) and configurable speed (fractional/multi
  moves per pirate step via an accumulator). Documented, exact step order
  (agent moves -> tile effect -> ghost moves -> collision check ->
  reward/state); collision detection correctly covers the "swap" edge case
  (pirate walks into the ghost's pre-move cell) as a single, deterministic
  condition rather than a probabilistic one (an initial implementation had
  a race-condition-like bug here that the swap-case test caught and a fix
  resolved -- see test `test_swap_edge_case_counts_as_a_collision`).
- `agents/q_learning.py`: `QLearningAgent`, genuine off-policy
  `Q[s,a] += alpha*(r + gamma*max_a' Q[s',a'] - Q[s,a])`, terminal-safe
  (no bootstrap through a terminal transition), same epsilon-greedy /
  deterministic-eval tie-break convention as SARSA.
- `training/tabular_trainer.py`: added `run_qlearning_episode` alongside
  the existing SARSA runner.
- `ui/room_pages/room_3.py`: control deck (alpha, gamma, epsilon
  start/min/decay, ghost mode/chase-probability/speed, trap/diamond counts,
  episode budget, seed), chunked training, progress panel, saved-episode
  snapshots, replay (ghost rendered via the grid renderer's
  `extra_markers`), full training-curve set plus ghost-collision/trap
  counts, trained-vs-untrained comparison, and the **SARSA vs Q-Learning**
  comparison: both algorithms trained from scratch on an identical cave
  configuration and seed, evaluated greedily over 100 episodes, and
  reported side by side (success rate, mean reward, mean steps, ghost
  collisions, trap hits) with a caption that explicitly says the
  on-policy-vs-off-policy safety difference is the MEASURED result of that
  run, not an assumed conclusion.
- Wired into `app.py`.

**Files created/modified**: `environments/cursed_cave.py`,
`agents/q_learning.py`, `training/tabular_trainer.py` (added
`run_qlearning_episode`), `ui/room_pages/room_3.py`, `app.py`,
`tests/test_room_3.py`, `tests/test_app_smoke.py` (added Room 3 cases).

**Tests**: `tests/test_room_3.py` -- smoke run, exit is the only terminal
state, trap resets to start without ending the episode, ghost collision
resets to start without ending the episode, the pirate-walks-into-ghost
"swap" edge case is detected deterministically, diamonds are collected only
once, **a direct unit test proving the Q-Learning update bootstraps off
`max_a Q[s',a]` regardless of the next action actually taken** (the
defining off-policy property, mirroring the SARSA test in Room 2), a
terminal transition never bootstraps even when the successor state's
Q-values are deliberately huge, `env.reset(seed=...)` reproducibility,
chase-mode ghost strictly closes distance when possible, and a 20-episode
smoke training loop. `tests/test_app_smoke.py` -- Room 3 loads, trains, and
resets with no exception.

**Test results**: `pytest -q` → **45 passed, 0 failed**.

**Manual verification**: exercised Train/Evaluate/SARSA-vs-Q-Learning/
Replay/Reset for Room 3 through `AppTest`.

**Remaining risks**
- The SARSA-vs-Q-Learning button trains two fresh agents synchronously
  (capped at 2000 episodes each), same latency tradeoff noted for Room 2's
  exploration comparison -- to be revisited once the Research Lab
  (Milestone 7) can run and cache these comparisons out-of-band.
- No slip/slippery mechanic in Room 3 (the spec does not call for one here;
  stochasticity comes entirely from the ghost), unlike Rooms 1-2.

### Milestone 5 — Room 4: Escape by Ship (done)
**Implemented**
- `environments/ship_escape.py`: `ShipEscapeEnv`, continuous
  `[x, y, vx, vy]` state in a true 10x10m area, 9 velocity-setting actions,
  physics stepped at the exact spec `dt=0.02`. Sea current (constant drift)
  and wind (bounded uniform turbulence, active only inside a mid-area
  "wind zone" band) as the two disturbance sources. 3 circular rocks placed
  off the direct diagonal (feasible path guaranteed). Standalone reward
  convention consistent with Rooms 1-3: harbor +100, rock -40 (resets to
  start), boundary -30 (resets to start), otherwise -0.02 time cost plus
  optional +0.2/-0.2 progress shaping. Only the harbor is terminal.
  `ShipEscapeEnv.normalize_state` centralizes the position normalization
  used before every network forward pass.
- `agents/dqn.py`: `QNetwork` (4 -> hidden -> hidden -> 9), `ReplayBuffer`,
  and `DQNAgent` implementing the exact 3-variant ablation set from spec
  section 12 (`vanilla` / `replay_only` / `full`) behind one shared
  `variant` flag so every other hyperparameter stays identical across
  variants. Huber loss, gradient-norm clipping, HARD target-network sync
  every `target_update_freq` gradient steps (documented explicitly, per the
  spec's "state whether hard or soft" requirement). Bellman-target masking
  extracted into a standalone, directly testable `compute_td_target`
  static method so the terminal-masking rule can be unit-tested without
  depending on gradient-descent noise.
- `training/dqn_trainer.py`: `run_dqn_training_chunk`, a STEP-based (not
  episode-based) resumable training loop -- necessary because a single
  episode can be hundreds of physics steps, so Streamlit training is
  chunked by environment steps with the in-progress episode persisted
  across clicks/reruns.
- `visualization/continuous_renderer.py`: `render_ship_scene` (true-scale
  rocks/harbor/wind-zone/trajectory in the 10x10m area) and
  `render_ocean_scene` (added now, ready for Room 5's typed/partially
  observed obstacles).
- `ui/room_pages/room_4.py`: control deck (variant, learning rate, gamma,
  batch size, buffer size, target update frequency, epsilon
  start/min/decay, hidden size, episode budget, current/wind strength, max
  steps, reward-shaping toggle, seed), step-chunked training with a live
  progress panel (loss + average predicted Q shown), saved-episode
  snapshots, replay via the continuous renderer, training curves (reward,
  moving average, steps, success rate, loss, average Q), trained-vs-
  untrained comparison, and the **DQN Ablation Study** (all three variants
  trained from scratch with identical other hyperparameters, moving-average
  reward curves overlaid, evaluation bar chart), and Export Results.
- Wired into `app.py`.

**Files created/modified**: `environments/ship_escape.py`, `agents/dqn.py`,
`training/dqn_trainer.py`, `visualization/continuous_renderer.py`,
`ui/room_pages/room_4.py`, `app.py`, `config/room_configs.py` (bumped
`Room4Config.max_steps` default from 300 to 500 -- at dt=0.02s and unit
velocity, crossing the 10m area needs several hundred steps, so 300 was too
tight), `tests/test_room_4.py`, `tests/test_app_smoke.py` (added Room 4
cases).

**Tests**: `tests/test_room_4.py` -- smoke run, state is exactly
`[x, y, vx, vy]`, velocities always in `{-1, 0, 1}`, `dt == 0.02` verified
both as a constant and against actual displacement, area is 10x10m, rock
and boundary hazards reset without ending the episode, reaching the harbor
is terminal with a standalone +100, `env.reset(seed=...)` reproducibility,
**a direct test of the Bellman-target masking** (a terminal transition
must ignore an artificially huge next-state Q-value entirely), all three
ablation variants train for 100 steps without error, and the training
chunk correctly resumes a still-in-progress episode across two separate
calls. `tests/test_app_smoke.py` -- Room 4 loads, trains one step-chunk,
and resets, all with no exception.

**Test results**: `pytest -q` → **60 passed, 0 failed** (full suite runtime
~46s, the increase mostly from Room 4's real gradient-descent training
during the AppTest smoke run).

**Manual verification**: exercised Train/Evaluate/Ablation/Replay/Reset for
Room 4 through `AppTest`.

**Remaining risks**
- The DQN Ablation Study button trains 3 fresh agents synchronously
  (capped at 150 episodes / 200 steps each); this is the slowest button in
  the app so far (tens of seconds) -- acceptable for now given the
  `st.spinner` warning, but a candidate for the Research Lab's
  out-of-band experiment runner in Milestone 7.
- Reaching >=85% success in 100 test-configuration episodes (the spec's
  Room 4 target) has not yet been measured over a full training run in
  this session -- Milestone 7's controlled experiments will report the
  actual measured numbers rather than assuming the target is met.

### Milestone 6 — Room 5: Pirate Sea Escape (done)
**Implemented**
- `environments/pirate_sea.py`: `PirateSeaEnv`. Randomizes obstacle count/
  positions/types, ship start, harbor and sea current every episode
  (scaled by a `randomness_level` parameter), with a coarse occupancy-grid
  BFS feasibility check (retried up to `MAX_MAP_ATTEMPTS`, with a guaranteed
  -feasible empty-ocean fallback) used ONLY to validate map generation, not
  as the learned policy. 4 obstacle types (rock/enemy ship/mine/monster),
  width exactly 0.5m (radius 0.25), optional movement with wall-bounce.
  Fixed-size, partially-observed observation vector: `[ship_x, ship_y,
  ship_vx, ship_vy]` + `max_visible_obstacles` slots of `[active,
  rel_x, rel_y, dist, one-hot type (4), rel_vx, rel_vy]`, sorted by
  distance, zero-padded, with an explicit `active` flag disambiguating
  padding from a real all-zero-relative obstacle. Distance is measured
  centre-to-centre, exactly as specified. Reward: standalone -0.02/+0.2/
  -0.2/-2/+0.5/-50/-30/+100 exactly as designed, with a per-obstacle
  "near" state machine so the +0.5 safe-avoidance bonus requires a genuine
  new proximity event each time (verified by test -- see below) instead of
  being farmable by oscillating near an already-escaped obstacle.
- `agents/ppo.py`: `ActorCritic` (shared trunk + policy/value heads),
  `RolloutBuffer` with GAE (`compute_gae`, correctly zeroing bootstrap only
  on true termination, still bootstrapping through truncation via the
  critic's estimate), and `PPOAgent.update` implementing every required PPO
  component: clipped surrogate objective, value loss, entropy bonus,
  advantage normalization, multiple epochs over shuffled mini-batches, and
  diagnostics (approx. KL, clip fraction, explained variance) exposed for
  the analysis charts.
- `training/ppo_trainer.py`: `run_ppo_update`, one resumable rollout
  collection (persisting an in-progress episode across calls) followed by
  one full PPO update -- the natural PPO training unit.
- `visualization/continuous_renderer.py`: added `render_ocean_scene`
  (typed, visible-vs-invisible obstacles, dashed observation-range circle
  at true scale, harbor, trajectory).
- `ui/room_pages/room_5.py`: full control deck covering every Room 5
  hyperparameter in the spec, update-chunked training (a few PPO updates
  per Train click), progress panel, saved-episode snapshots, replay,
  policy/value/entropy/KL/clip-fraction charts, trained-vs-untrained
  comparison, **Generate Random Ocean + Run Learned Policy** (a genuinely
  held-out seed range never used during training, weights frozen, greedy
  action selection, reporting measured success/collision numbers), and an
  **observation-range experiment** (the current trained policy evaluated
  -- not retrained -- at 1/2/4/6/10m, reported as measured, explicitly
  captioned that a larger range is not assumed to be better).
- Wired into `app.py` -- **all five rooms are now playable**.

**Files created/modified**: `environments/pirate_sea.py`, `agents/ppo.py`,
`training/ppo_trainer.py`, `visualization/continuous_renderer.py` (added
`render_ocean_scene`), `ui/room_pages/room_5.py`, `app.py`,
`tests/test_room_5.py`, `tests/test_app_smoke.py` (added Room 5 cases).

**Tests**: `tests/test_room_5.py` -- smoke run, obstacle width is exactly
0.5m (radius 0.25), observation distance is measured centre-to-centre
(verified against the actual nearest obstacle, not assumed ordering),
obstacles outside the observation range are excluded and the observation
vector stays fixed-size regardless of how many obstacles exist, only the
harbor is terminal, collision/boundary hazards reset without ending the
episode, **the safe-avoidance bonus is proven not to double-pay without a
fresh proximity event** (directly tests the anti-farming state machine),
generated maps are BFS-feasible across 10 different seeds, `reset(seed=
...)` reproduces an identical map, **GAE is proven to zero the bootstrap
only on true termination** (a directly computed, non-network-dependent
test), a PPO update produces a well-formed, in-range clip fraction, and a
full rollout-collection-plus-update smoke test. `tests/test_app_smoke.py`
-- Room 5 loads, runs one training click (a full rollout + PPO update),
and resets, all with no exception.

**Test results**: `pytest -q` → **75 passed, 0 failed** (full suite
runtime ~51s).

**Manual verification**: exercised Train/Evaluate/Generalization/
Observation-range-experiment/Replay/Reset for Room 5 through `AppTest`,
including the real held-out-ocean generalization check.

**Remaining risks**
- The observation-range experiment evaluates (does not retrain) the
  current policy at each range, which is the much cheaper of the two
  spec-permitted interpretations ("trained or evaluated"); a true
  train-from-scratch-per-range comparison would be substantially more
  expensive and is left to the Research Lab (Milestone 7) if pursued
  further.
- Room 5's >=80% held-out success target has not yet been measured over a
  full training run in this session -- to be reported honestly once
  Milestone 7's controlled experiments actually run it to completion.
- The safe-avoidance state (`_near_flags`) is keyed by obstacle list index;
  since obstacles don't change identity mid-episode (only position, if
  moving) this is safe, but would need revisiting if obstacles could ever
  be added/removed mid-episode (they currently cannot).

### Milestone 7 — Research Lab / Captain's Analysis Deck (done)
**Implemented**
- `experiments/experiment_runner.py`: shared `ExperimentResult` dataclass
  (config, seed, timestamp, raw_metrics, summary_metrics, conclusion) with
  `save`/`load`/`list_experiments`, persisted under
  `results/experiments/<experiment_id>/result.json`.
- `experiments/dp_comparison.py` (Experiment 1): Value Iteration vs Policy
  Iteration across several slip probabilities on Room 1's map -- iterations,
  runtime, max value-function difference, policy disagreement rate, and a
  measured effect-of-slip-probability trend.
- `experiments/exploration_comparison.py` (Experiment 2): decaying vs
  constant epsilon SARSA on Room 2's identical map/seed -- learning speed
  (first episode a 100-episode moving average exceeds a threshold), greedy
  evaluation success rate and snake-encounter safety.
- `experiments/sarsa_vs_qlearning.py` (Experiment 3): both algorithms
  trained from scratch on an identical Room 3 cave/ghost configuration,
  reporting measured ghost-collision counts and route length side by side
  (explicitly captioned as measured, not assumed).
- `experiments/dqn_ablation.py` (Experiment 4): the same 3-variant DQN
  ablation as Room 4's in-room button, exposed as a standalone, saved
  experiment with reward-variance-based stability comparison.
- `experiments/observation_range.py` (Experiment 5): one PPO policy
  trained at a fixed observation range, evaluated (not retrained) at
  1/2/4/6/10m, explicitly reporting whether the largest range actually won
  in this run rather than assuming it would.
- `experiments/reward_shaping.py` (Experiment 6): DQN with vs without
  progress-reward shaping on Room 4's ship, comparing convergence speed
  (via moving-average reward crossing a threshold), success and collisions.
- `ui/experiment_panel.py`: shared renderer for any `ExperimentResult`
  (config, summary metrics, raw-metric line charts, and the measured
  conclusion in a highlighted callout).
- `ui/research_lab.py`: the "Captain's Analysis Deck" page -- one tab per
  experiment (with a couple of budget sliders each and an honest runtime
  estimate/spinner, since every run performs real training), plus a "Past
  Runs" tab that lists and reloads previously saved experiment results
  from disk.
- Wired into `app.py`, replacing the earlier honest "not implemented yet"
  placeholder.

**Files created/modified**: `experiments/experiment_runner.py`,
`experiments/dp_comparison.py`, `experiments/exploration_comparison.py`,
`experiments/sarsa_vs_qlearning.py`, `experiments/dqn_ablation.py`,
`experiments/observation_range.py`, `experiments/reward_shaping.py`,
`ui/experiment_panel.py`, `ui/research_lab.py`, `app.py`,
`tests/test_experiments.py`, `tests/test_app_smoke.py` (added Research Lab
case).

**Tests**: `tests/test_experiments.py` -- each of the 6 experiment
functions is run end-to-end at a small (fast) budget, asserting a non-empty
conclusion, the expected summary-metric keys, and (for Experiment 1) a
successful save/load round trip. `tests/test_app_smoke.py` -- the Research
Lab page loads and Experiment 1 (fast: Dynamic Programming) runs via a
real button click, both with no exception.

**Test results**: `pytest -q` → **82 passed, 0 failed** (full suite
runtime ~81s -- the increase is expected and acceptable: Milestone 7 adds
real, if small-budget, training runs of every algorithm in the project).

**Manual verification**: ran all 6 experiments through `AppTest`-style
direct function calls (see the test file) and Experiment 1 through the
actual Streamlit button.

**Remaining risks**
- Experiments 2-6 default to modest budgets (hundreds, not thousands, of
  episodes/updates) so a click stays under roughly a minute; this means
  the Research Lab's out-of-the-box conclusions are directionally
  informative but not the definitive, fully-converged numbers a longer
  offline run would produce. The sliders let a user increase the budget
  for a more rigorous run at the cost of a longer wait.
- No cross-experiment comparison table or CSV/PNG export exists yet for
  the Research Lab specifically (Room-level `RunResult` export already
  covers each room); if time allows this is a natural Milestone 8/9
  addition, otherwise it is limitations material for the README.

### Milestone 8 — Visual polish (done)
**Implemented**
- `ui/common_controls.py`: added `render_room_header(meta, emoji)`, a
  shared room banner (title, story subtitle, algorithm badge, difficulty
  badge) now used by all five `ui/room_pages/room_N.py` instead of each
  page hand-rolling its own `st.title`/`st.caption`, giving every room a
  consistent visual identity.
- `visualization/theme.py`: `card()` now accepts an optional
  `accent_color`; the landing page's five room cards each use their own
  `ROOM_METADATA` accent colour as a left border, making the room map more
  visually distinct room-to-room (verified in a real browser screenshot).
- **Real browser verification**: installed Playwright + Chromium in this
  environment (not previously available) and drove the actual running app
  with a headless browser -- not just `AppTest` -- to look at the landing
  page and all five rooms. The pirate theme (parchment/wood/brass/ocean
  palette, room-accent borders, badges, grid/continuous renderers,
  tooltips on every slider) renders as intended.
- **Bug found and fixed via visual testing**: clicking a room link in the
  sidebar (as opposed to the landing page's own buttons) did not call
  `st.rerun()`, unlike every other navigation path. Fixed by moving
  `st.rerun()` INTO `ui/navigation.go_to()` itself, so every navigation
  path is now consistent, and removed the now-redundant explicit
  `st.rerun()` calls that followed `go_to()` at each call site in `app.py`.
- Also wrapped each page's content in `app.py` in a uniquely-keyed
  `st.container(key=f"page_container_{page}")`, to give Streamlit's
  frontend an unambiguous element-address boundary between structurally
  different pages (landing's 5-column grid vs a room's 3-column control
  deck) sharing the same script.

**Files created/modified**: `ui/common_controls.py` (added
`render_room_header`), `visualization/theme.py` (`card` accent_color
parameter), `app.py` (room-accent cards, page-container keys, navigation
cleanup), `ui/navigation.py` (`go_to` now reruns), all five
`ui/room_pages/room_N.py` (use the shared header).

**Tests**: full `pytest -q` suite re-run after every change in this
milestone to confirm no regression (82 passed throughout).

**Manual verification**: real Playwright/Chromium screenshots of the
landing page and all five rooms (Room 1 grid + policy arrows + heatmap,
Room 2 swamp/bridge/snake grid, Room 3 ghost cave, Room 4 continuous ship
control deck, Room 5 PPO control deck) -- all render cleanly with correct
sidebar lock-state, tooltips, and room-appropriate legends.

**Remaining risks / known limitation**
- **Intermittent transient rendering artifact**: on a small fraction of
  page navigations (observed more often on the heavier Room 4/5 pages,
  which take longer to initialize a neural network), a screenshot taken a
  few seconds after navigating can catch a brief, self-healing frame where
  Streamlit's frontend has not yet fully cleared elements from the
  previous page (confirmed via direct DOM inspection: the settled DOM
  always contains exactly one correct copy of every element; a raw-text
  search never finds a duplicate once the page has fully settled, and any
  subsequent interaction -- even opening an expander -- clears it
  immediately). This is a frontend reconciliation timing quirk inherent to
  driving multiple "pages" from session_state within one Streamlit script
  (rather than native `st.Page`/`st.navigation`), not an application logic
  or state bug -- all 82 automated tests (which inspect the settled
  element tree, not mid-transition frames) pass, and it never affects
  computed results, saved data, or training correctness. Documented here
  rather than hidden; a full fix would likely require migrating to
  Streamlit's native multipage APIs, which is noted as future work in the
  README.

### Milestone 9 — Documentation and final verification (done)
**Implemented**
- `README.md`: full project documentation covering all 28 items from spec
  section 21 (overview, story, screenshot placeholders with instructions,
  architecture, installation, local execution, Streamlit deployment,
  room-by-room reference tables, algorithm explanations, hyperparameters,
  training/evaluation process, experiment descriptions, a measured-results
  section left honestly blank pending a dedicated experiment pass,
  algorithm comparison table, reproducibility/seed policy, limitations,
  future work, division-of-work and demo-video placeholders, GitHub/
  deployed-app link placeholders, and an oral-defense walkthrough guide).
- `REQUIREMENTS_AUDIT.md`: a full requirement-by-requirement audit (core
  assignment requirements, the spec's room-specific "special attention"
  checklist, and every advanced/high-grade component), each row citing the
  implementing file and the test that verifies it, plus an honest
  known-gaps section.
- **Dependency cleanup**: discovered `Pillow` was listed in
  `requirements.txt` but never imported anywhere (matplotlib/CSS were used
  instead) and removed it; discovered `pandas` was ALSO listed but unused,
  so rather than just deleting it, refactored
  `persistence/result_store.py`'s CSV export/import
  (`_write_training_csv`/`_read_training_csv`) to genuinely use
  `pandas.DataFrame`/`to_csv`/`read_csv` instead of the manual `csv` module
  -- a real simplification, not a token import, and re-verified with
  `tests/test_persistence.py`.
- `.streamlit/config.toml`: a theme block matching the pirate palette
  (parchment background, brass primary colour, serif font) plus
  `gatherUsageStats = false`, so the deployed app's native chrome matches
  the custom CSS theme from first paint.
- `assets/screenshots/.gitkeep`: the directory the README's screenshot
  placeholders point at now exists and is ready to receive real images.
- **Final verification pass**: re-ran the full `pytest -q` suite (82
  passed) after every documentation-adjacent code change in this
  milestone, and re-confirmed a clean `streamlit run app.py` startup
  (HTTP 200) with the new `.streamlit/config.toml` in place.
- **Repository hygiene**: removed the accumulated `results/`,
  `saved_episodes/` and `models/` subdirectories generated by dozens of
  test runs across the whole session (all gitignored, but cleaned up for
  a tidy deliverable state), leaving only the `.gitkeep` placeholders.

**Files created/modified**: `README.md`, `REQUIREMENTS_AUDIT.md`,
`requirements.txt` (removed unused `Pillow`), `persistence/result_store.py`
(pandas-based CSV I/O), `.streamlit/config.toml`,
`assets/screenshots/.gitkeep`.

**Test results**: `pytest -q` → **82 passed, 0 failed** (final run of the
session, ~79-94s depending on machine load).

**Manual verification**: `streamlit run app.py --server.headless true`
served `HTTP 200` with the new theme config; the persistence round-trip
(`RunResult.save`/`.load`) re-verified after switching to pandas-based CSV
I/O.

**Remaining risks / honest final limitations** (see `README.md` section 16
and `REQUIREMENTS_AUDIT.md`'s "Known gaps" section for the complete list):
- The project has not yet been pushed to a real GitHub repository or
  deployed to Streamlit Community Cloud in this session -- both are
  one-time actions for the user to perform (instructions are in the
  README); the app has been verified deployment-ready (no GPU/DB/external
  API, clean headless startup, pinned `requirements.txt`).
- Measured results (section 13 of the README), the division-of-work table,
  screenshots and a demo video are all explicit, honest placeholders --
  filling them in requires the team's own input and a dedicated,
  longer-budget experiment run, which is out of scope for an autonomous
  build session per the spec's own instruction not to report unmeasured
  target values as achieved results.

## Definition of done -- self-check against spec section 27

1. `streamlit run app.py` launches successfully. **Yes** (verified repeatedly).
2. Every room opens without crashing. **Yes** (AppTest + manual Playwright).
3. Every Train button performs real training. **Yes** (no synthetic curves anywhere; every algorithm has direct correctness tests).
4. Progress is visible during training. **Yes** (`ui/progress_panel.py` in every room).
5. Pause, Resume and Reset work correctly. **Yes** (chunked/step-based training persisted in `st.session_state`).
6. Every Evaluate button evaluates a frozen learned policy. **Yes** (`training/evaluator.py`, exploration disabled by default).
7. Every replay uses stored episode data. **Yes** (`persistence/episode_store.py` + `ui/replay_panel.py`).
8. No room has more than one true terminal state. **Yes** (explicitly tested per room).
9. All required graphs use actual data. **Yes** (`visualization/charts.py` fed directly from `TrainingMetrics`/`EvaluationMetrics`).
10. All major hyperparameters are controllable. **Yes** (every room's control deck).
11. Results can be exported. **Yes** (`RunResult.export_zip_bytes`, every room).
12. Tests pass. **Yes** (82/82).
13. README is complete. **Yes** (with honest, clearly-labelled placeholders where real content requires user/team input).
14. `PROJECT_STATUS.md` is updated. **Yes** (this file).
15. `REQUIREMENTS_AUDIT.md` is complete. **Yes**.
16. `requirements.txt` contains all required dependencies (and only those actually used). **Yes**.
17. The project can run without a GPU. **Yes** (CPU-only throughout).
18. The design clearly communicates a pirate escape-room theme. **Yes** (parchment/wood/brass palette, per-room story text, themed legends, real browser-screenshot-verified).
19. No essential control is decorative or nonfunctional. **Yes** (every button wired to real logic; incomplete features, if any existed, would be marked explicitly rather than faked -- none remain incomplete as of Milestone 9).
20. No experimental conclusions are fabricated. **Yes** (every experiment's conclusion text is generated from that specific run's measured `summary_metrics`).
