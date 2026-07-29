"""Shared metrics containers for training and evaluation.

Kept strictly separate (see spec section 6: "Training and evaluation
statistics must be kept separate. Do not add evaluation episodes to the
training graphs."). ``TrainingMetrics`` accumulates one record per training
episode; ``EvaluationMetrics`` is produced fresh each time "Evaluate Learned
Policy" runs and is never merged into the training history.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class TrainingMetrics:
    """Per-episode training history, one entry appended per completed episode."""

    episode: List[int] = field(default_factory=list)
    reward: List[float] = field(default_factory=list)
    length: List[int] = field(default_factory=list)
    success: List[bool] = field(default_factory=list)
    epsilon: List[float] = field(default_factory=list)
    loss: List[float] = field(default_factory=list)
    # Room-specific extra series, e.g. {"snake_encounters": [...], "ghost_collisions": [...]}
    custom: Dict[str, List[float]] = field(default_factory=dict)
    elapsed_seconds: float = 0.0

    def add_episode(
        self,
        episode: int,
        reward: float,
        length: int,
        success: bool,
        epsilon: Optional[float] = None,
        loss: Optional[float] = None,
        **custom_metrics: float,
    ) -> None:
        self.episode.append(episode)
        self.reward.append(reward)
        self.length.append(length)
        self.success.append(success)
        self.epsilon.append(float(epsilon) if epsilon is not None else float("nan"))
        self.loss.append(float(loss) if loss is not None else float("nan"))
        for key, value in custom_metrics.items():
            self.custom.setdefault(key, []).append(value)

    def moving_average(self, window: int = 50) -> np.ndarray:
        if not self.reward:
            return np.array([])
        rewards = np.asarray(self.reward, dtype=float)
        if len(rewards) < window:
            window = max(1, len(rewards))
        kernel = np.ones(window) / window
        return np.convolve(rewards, kernel, mode="valid")

    def rolling_success_rate(self, window: int = 100) -> np.ndarray:
        if not self.success:
            return np.array([])
        successes = np.asarray(self.success, dtype=float)
        if len(successes) < window:
            window = max(1, len(successes))
        kernel = np.ones(window) / window
        return np.convolve(successes, kernel, mode="valid")

    def to_dict(self) -> Dict[str, List[float]]:
        d = {
            "episode": self.episode,
            "reward": self.reward,
            "length": self.length,
            "success": self.success,
            "epsilon": self.epsilon,
            "loss": self.loss,
            "elapsed_seconds": self.elapsed_seconds,
        }
        d.update(self.custom)
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "TrainingMetrics":
        known = {"episode", "reward", "length", "success", "epsilon", "loss", "elapsed_seconds"}
        custom = {k: v for k, v in d.items() if k not in known}
        return cls(
            episode=list(d.get("episode", [])),
            reward=list(d.get("reward", [])),
            length=list(d.get("length", [])),
            success=list(d.get("success", [])),
            epsilon=list(d.get("epsilon", [])),
            loss=list(d.get("loss", [])),
            custom=custom,
            elapsed_seconds=d.get("elapsed_seconds", 0.0),
        )


@dataclass
class EvaluationMetrics:
    """Aggregate results of running a frozen policy for N evaluation episodes.

    Produced only by ``training/evaluator.py`` and never written into
    ``TrainingMetrics``.
    """

    num_episodes: int = 0
    success_rate: float = 0.0
    mean_reward: float = 0.0
    std_reward: float = 0.0
    mean_steps: float = 0.0
    used_exploration: bool = False
    safety_metrics: Dict[str, float] = field(default_factory=dict)
    per_episode_reward: List[float] = field(default_factory=list)
    per_episode_length: List[int] = field(default_factory=list)
    per_episode_success: List[bool] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "num_episodes": self.num_episodes,
            "success_rate": self.success_rate,
            "mean_reward": self.mean_reward,
            "std_reward": self.std_reward,
            "mean_steps": self.mean_steps,
            "used_exploration": self.used_exploration,
            "safety_metrics": self.safety_metrics,
            "per_episode_reward": self.per_episode_reward,
            "per_episode_length": self.per_episode_length,
            "per_episode_success": self.per_episode_success,
        }
