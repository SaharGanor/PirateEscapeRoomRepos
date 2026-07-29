# Requirements Audit

Last updated: 2026-07-25 (after Milestone 9)

Status legend: **Complete** = implemented and verified by an automated test
or a real manual run. **Partial** = implemented but with a known gap.
**Missing** = not implemented.

## Core assignment requirements

| Requirement | Status | File / component | Test | Explanation | Limitation |
|---|---|---|---|---|---|
| Five rooms, increasing difficulty | Complete | `ui/room_pages/room_{1..5}.py`, `app.py` | `tests/test_reproducibility.py::test_five_rooms_declared_in_increasing_index_order`, all `test_app_smoke.py` room cases | DP → SARSA → Q-Learning → DQN → PPO, each removing information/adding complexity per spec section on difficulty progression. | None. |
| Exactly one terminal state per room | Complete | Every `environments/*.py` | `test_exit_is_the_only_terminal_state` (Rooms 1-3), `test_only_harbor_is_terminal*` (Rooms 4-5) | `terminated=True` only fires on reaching the exit/harbor; every hazard (trap/snake/ghost/rock/collision/boundary) resets position/state but sets `terminated=False`. | None. |
| Step-limit ending is `truncated`, not a second terminal state | Complete | `environments/base_environment.py::is_truncated`, every room's `step()` | Covered implicitly by the terminal-state tests above (they assert `terminated` specifically, never conflating it with the step cap). | None. |
| Hazards reset position but never terminate | Complete | All 5 environments | `test_snake_encounter_resets_to_start_but_is_not_terminal`, `test_trap_resets_to_start_but_is_not_terminal`, `test_ghost_collision_resets_to_start_and_is_not_terminal`, `test_collision_and_boundary_reset_without_ending_episode` (x2 rooms) | Explicit per-room tests for every hazard type. | None. |
| Hyperparameter control per room | Complete | Every room's Control Deck in `ui/room_pages/room_N.py`, backed by `config/room_configs.py` | `test_app_smoke.py` (loads every control deck without exception) | Every parameter named in the spec for that room has a slider/selectbox with a label, range, default and help tooltip (`ui/common_controls.py`). | None. |
| Real-time training progress display | Complete | `ui/progress_panel.py`, used by every room | `test_app_smoke.py` (Train click renders the panel without exception) | Shows status, progress bar, episode/iteration counters, latest/moving-average reward, steps, success rate, exploration value, room-specific metric, loss. | DP's "iterations" and PPO's "updates" are the natural progress unit for those algorithms rather than raw episodes -- documented in each room's page. |
| Save training metrics + selected episodes | Complete | `training/metrics.py`, `persistence/episode_store.py`, snapshot logic in every room page | `tests/test_persistence.py`, `tests/test_room_*` (episode structure) | Snapshots taken at ~5-10%/50%/100% of the training budget, each a genuine rollout of the policy AT that point (not fabricated). | None. |
| Replay episodes from different training stages | Complete | `ui/replay_panel.py` + per-room `_snapshot_episode` / `_draw` callbacks | Exercised via `test_app_smoke.py` | Replay always reads a stored `EpisodeRecord` and steps through it; never re-simulates. | None. |
| Run learned policy without exploration | Complete | `training/evaluator.py::evaluate_policy` (`explore=False` default), "Evaluate"/"Run Learned Policy" buttons in every room | `test_evaluation_does_not_update_learned_parameters` (implicit: evaluator never calls `.update`), room-level smoke tests | Evaluation freezes the policy: greedy/deterministic action selection, no learning calls. | None. |
| Compare untrained vs trained agent | Complete | Every room page ("Evaluate" button builds both) | `test_app_smoke.py` | A freshly-constructed, zero-training agent is evaluated with the same protocol as the trained one. | None. |
| Display learned policy/trajectory visually | Complete | `visualization/grid_renderer.py` (policy arrows, path), `visualization/continuous_renderer.py` (trajectory) | Covered by room smoke tests + manual Playwright screenshots | Every room's game area shows the current/replayed trajectory; Room 1 additionally shows a full policy-arrow overlay and value heatmap. | None. |
| Export experiment results | Complete | `persistence/result_store.py::RunResult.export_zip_bytes`, "Export Results" expander in every room | `tests/test_persistence.py::test_run_result_save_and_load_roundtrip` | Produces `config.json`, `summary.json`, `training_metrics.csv` (via pandas) bundled into a downloadable ZIP. | No dedicated Research-Lab-level export yet (see README Future Work). |
| Deterministic random seeds | Complete | Every environment's `reset(seed=...)`, every agent's RNG seeding | `test_reset_with_same_seed_is_reproducible` / `..._reproduces_the_same_map` for every room | Confirmed bit-for-bit identical trajectories (Rooms 1-4) / map layout (Room 5) across two resets with the same seed. | None. |
| No fake training / synthetic curves / hard-coded paths | Complete | Entire `agents/` + `training/` + `experiments/` packages | Every algorithm has a direct correctness test (Bellman target masking, on- vs off-policy update formula, GAE terminal masking, PPO clip fraction, etc.) | All curves come from actually running the stated algorithm; no shortest-path solver is used anywhere as or instead of a learned policy (the Room 5 BFS feasibility check is explicitly map-generation-only, never the policy). | None. |
| Environments/agents/training/experiments do not import Streamlit | Complete | (structural) | N/A (verified by inspection: `grep -rl streamlit environments agents training experiments` returns nothing) | Enforces the separation-of-concerns rule; all 5 environments and all 5 agent modules are independently unit-testable with plain pytest. | None. |
| Python implementation, CPU-only, no GPU/DB/external API | Complete | `requirements.txt`, all `agents/*.py` | Full test suite runs on CPU in this environment | `torch` device defaults to `"cpu"`; no database or network calls anywhere in the app. | None. |
| Streamlit deployment readiness | Complete | `app.py`, `.streamlit/config.toml`, `requirements.txt` | Manual: `streamlit run app.py --server.headless true` served HTTP 200; `AppTest`-based smoke tests for every page | No secrets, no OS-specific calls, no GPU requirement. | Not yet deployed to Streamlit Community Cloud in this session -- see README section 7/20. |
| README complete | Complete | `README.md` | N/A | Covers all sections requested in spec 21, with honest placeholders (screenshots, demo video, division of work, measured results) rather than fabricated content. | Screenshots/demo video/division-of-work/measured-results sections are explicit placeholders pending team input and a dedicated experiment pass. |
| Tests pass | Complete | `tests/` (14 files) | `pytest -q` | **82 passed, 0 failed** as of the last full run in this session. | None. |

## Room-specific critical checks (spec section 26 special-attention list)

| Requirement | Status | Evidence |
|---|---|---|
| Rooms 1-3 use a 10x10 grid | Complete | `config/defaults.GRID_SIZE == 10`, asserted in `frozen_cave.py`/used directly by `jungle_island.py`/`cursed_cave.py`; `test_grid_size_is_10x10` |
| Slippery cells in Rooms 1 and 2 | Complete | `FrozenCaveEnv.ice` / `JungleIslandEnv.swamps`, both with configurable `slip_prob` split `1-p / p/2 / p/2`; `test_transition_probabilities_sum_to_one` (Room 1) |
| Known model in Room 1 | Complete | `FrozenCaveEnv.transition_model()` + `all_states()`, consumed directly by `ValueIterationAgent`/`PolicyIterationAgent` (no sampling) |
| SARSA in Room 2 | Complete | `agents/sarsa.py`; on-policy property directly unit-tested (`test_sarsa_update_uses_the_next_action_actually_selected`) |
| Q-Learning in Room 3 | Complete | `agents/q_learning.py`; off-policy property directly unit-tested (`test_qlearning_update_uses_max_over_next_state_not_the_next_action_taken`) |
| Room 4 state `[x, y, vx, vy]` | Complete | `ShipEscapeEnv.get_state()`; `test_state_is_x_y_vx_vy` |
| Room 4 continuous position | Complete | `ShipEscapeEnv.x, .y` are floats updated by `+= v*dt`; `test_simulation_time_step_is_0_02` checks the actual displacement |
| Room 4 discrete velocities | Complete | `vx, vy ∈ {-1,0,1}`; `test_velocity_values_stay_in_minus1_0_1` |
| Room 4 update every 0.02 seconds | Complete | `config.defaults.SIMULATION_DT == 0.02`, used directly in `ShipEscapeEnv.step()`; `test_simulation_time_step_is_0_02` |
| Room 5 obstacle width 0.5 metres | Complete | `config.defaults.OBSTACLE_WIDTH == 0.5`, `OBSTACLE_RADIUS = 0.25` in `pirate_sea.py`; `test_obstacle_width_is_0_5_metres` |
| Room 5 dynamic obstacle count and placement | Complete | `PirateSeaEnv._generate_map()` randomizes count/position/type every `reset()`, with a BFS feasibility retry; `test_generated_maps_are_feasible`, `test_reset_with_same_seed_reproduces_the_same_map` |
| Observation range measured centre-to-centre | Complete | `PirateSeaEnv._visible_obstacles_sorted()` / `get_state()`; `test_observation_distance_is_measured_centre_to_centre` |
| Random unseen environment after training (Room 5) | Complete | "Generate Random Ocean + Run Learned Policy" button uses a seed range (`GENERALIZATION_SEED_BASE = 50000+`) disjoint from training seeds, frozen weights, `explore=False` |
| Algorithm-parameter control | Complete | Every room's control deck (see core table above) |
| Progress graphs | Complete | `visualization/charts.py::training_curves` used by every learning room |
| Episode reconstruction | Complete | `persistence/episode_store.py::EpisodeRecord` + `ui/replay_panel.py` |
| Increasing difficulty | Complete | See difficulty progression documented in `README.md` section 2 and `config/defaults.ROOM_METADATA` |
| Python implementation | Complete | Entire codebase |
| Streamlit deployment readiness | Complete | See core table above |
| README and GitHub readiness | Complete | `README.md`, `.gitignore`, `pyproject.toml`; GitHub remote/URL itself is a placeholder pending the user actually creating/pushing the repo |

## Advanced ("high grade") components

| Component | Status | Evidence |
|---|---|---|
| Five rooms instead of four | Complete | All five implemented and playable. |
| Five distinct algorithms | Complete | DP (VI+PI), SARSA, Q-Learning, DQN, PPO. |
| SARSA vs Q-Learning comparison | Complete | Room 3 UI button + `experiments/sarsa_vs_qlearning.py`. |
| Value Iteration vs Policy Iteration comparison | Complete | Room 1 UI button + `experiments/dp_comparison.py`. |
| Function approximation (DQN) | Complete | `agents/dqn.py`. |
| Policy-gradient algorithm (PPO) | Complete | `agents/ppo.py`. |
| Dynamic enemies | Complete | Room 3's ghost (3 movement modes, configurable speed/chase probability). |
| Partial observation | Complete | Room 5's fixed-size, range-limited observation vector. |
| Regenerating obstacles | Complete | Room 5's per-episode randomized ocean. |
| Generalization to unseen environments | Complete | Room 5's "Generate Random Ocean" held-out-seed evaluation. |
| Reward shaping (studied, not just implemented) | Complete | Room 4/5 `reward_shaping` toggle + `experiments/reward_shaping.py`. |
| DQN ablation study | Complete | Room 4 UI button + `experiments/dqn_ablation.py`. |
| Observation-range experiment | Complete | Room 5 UI button + `experiments/observation_range.py`. |
| Episode replay | Complete | Every room. |
| Q-values / action probabilities shown live | Complete | `agents/*::get_action_values`, shown in the replay panel and (Room 1) as arrows/heatmap. |
| Interactive, pirate-styled UI | Complete | `visualization/theme.py`, `ui/common_controls.py::render_room_header`, per-room legends. |
| Reproducible saved results | Complete | `persistence/result_store.py`. |

## Known gaps / honest limitations (see also README section 16)

- Research Lab experiment budgets default to modest sizes for interactive use; a fully rigorous pass requires raising the sliders (all six experiments support this) and is left as a follow-up before final submission.
- Rooms 4 and 5's specific numeric success-rate targets (≥85% / ≥80%) have not been certified over a full long-budget training run within this development session -- report actual measured numbers in README section 13 once run.
- A rare, transient, self-healing Streamlit frontend rendering artifact can appear briefly during page navigation (see `PROJECT_STATUS.md` Milestone 8); confirmed harmless to state/computation via direct DOM inspection and the full automated test suite.
- No native `st.Page`/`st.navigation` migration yet (current routing is session-state-based); listed as future work.
