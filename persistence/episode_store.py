"""Storage for saved episodes used by the replay UI.

An ``EpisodeRecord`` is a complete, self-contained trace of one episode:
every state, action, reward and (when available) the agent's action-values
at each step. Replay MUST use this stored data verbatim -- it never re-runs
a new stochastic episode (spec section 8).
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from config.defaults import SAVED_EPISODES_DIR


def _to_jsonable(value: Any) -> Any:
    """Recursively convert numpy/tuple values into plain JSON-safe types."""
    import numpy as np

    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


@dataclass
class EpisodeRecord:
    """A single fully-reconstructable episode.

    Fields follow spec section 8 exactly: episode number, seed, initial
    state, per-step states/actions/rewards, cumulative rewards, termination
    and truncation flags, length, exploration/policy metrics, per-step
    action-values, and hazard events.
    """

    episode_number: int
    seed: Optional[int]
    stage: str  # "early" | "mid" | "late" | "best" | "custom"
    initial_state: Any
    states: List[Any]
    actions: List[Any]
    rewards: List[float]
    cumulative_rewards: List[float]
    terminated: bool
    truncated: bool
    length: int
    epsilon: Optional[float] = None
    action_values: List[Optional[Dict[str, float]]] = field(default_factory=list)
    hazard_events: List[Dict[str, Any]] = field(default_factory=list)
    # Raw per-step env.step() info dicts (e.g. intended vs. actual action on a
    # slippery cell). Optional/backward-compatible: episodes saved before this
    # field existed simply load with an empty list.
    infos: List[Dict[str, Any]] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return _to_jsonable(asdict(self))

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "EpisodeRecord":
        return cls(**d)


def _run_dir(run_id: str) -> str:
    path = os.path.join(SAVED_EPISODES_DIR, run_id)
    os.makedirs(path, exist_ok=True)
    return path


def save_episode(run_id: str, record: EpisodeRecord, name: Optional[str] = None) -> str:
    """Persist ``record`` as JSON under ``saved_episodes/<run_id>/<name>.json``."""
    directory = _run_dir(run_id)
    filename = name or f"{record.stage}_ep{record.episode_number}"
    path = os.path.join(directory, f"{filename}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record.to_dict(), f, indent=2)
    return path


def load_episode(path: str) -> EpisodeRecord:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return EpisodeRecord.from_dict(data)


def list_episodes(run_id: str) -> List[str]:
    """Return sorted list of saved-episode file paths for a run."""
    directory = _run_dir(run_id)
    files = [os.path.join(directory, f) for f in os.listdir(directory) if f.endswith(".json")]
    return sorted(files)
