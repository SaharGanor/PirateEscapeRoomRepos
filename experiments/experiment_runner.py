"""Shared persistence + result container for every "Research Lab" experiment.

Each experiment module (``dp_comparison.py``, ``exploration_comparison.py``,
``sarsa_vs_qlearning.py``, ``dqn_ablation.py``, ``observation_range.py``,
``reward_shaping.py``) exposes a ``run(...)`` function that performs REAL
training/evaluation and returns an ``ExperimentResult``. The conclusion
text is always derived from the measured summary metrics of that specific
run -- never a hard-coded claim.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict

from config.defaults import RESULTS_DIR

EXPERIMENTS_DIR = os.path.join(RESULTS_DIR, "experiments")


def new_experiment_id(name: str) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return f"{name}_{timestamp}_{uuid.uuid4().hex[:6]}"


@dataclass
class ExperimentResult:
    experiment_id: str
    name: str
    config: Dict[str, Any]
    seed: int
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    raw_metrics: Dict[str, Any] = field(default_factory=dict)
    summary_metrics: Dict[str, Any] = field(default_factory=dict)
    conclusion: str = ""

    def save(self) -> str:
        directory = os.path.join(EXPERIMENTS_DIR, self.experiment_id)
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "result.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, default=str)
        return path

    @classmethod
    def load(cls, experiment_id: str) -> "ExperimentResult":
        path = os.path.join(EXPERIMENTS_DIR, experiment_id, "result.json")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)


def list_experiments() -> list[str]:
    if not os.path.isdir(EXPERIMENTS_DIR):
        return []
    return sorted(d for d in os.listdir(EXPERIMENTS_DIR) if os.path.isdir(os.path.join(EXPERIMENTS_DIR, d)))
