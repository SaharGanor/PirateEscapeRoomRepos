"""Room 4 -- Deep Q-Network (DQN).

A neural network approximates Q(s, a) instead of a table, because Room 4's
state ``[x, y, vx, vy]`` has continuous (x, y) components. Implements the
three genuine ablation variants required by the spec (all sharing the same
network, optimizer settings and hyperparameters, differing only in the
mechanism named):

  * ``"vanilla"``      -- no replay buffer, no target network: trains on the
                          single most recent transition, bootstrapping off
                          the ONLINE network's own next-state estimate.
  * ``"replay_only"``  -- experience replay (mini-batches of past
                          transitions) but still bootstraps off the online
                          network (no separate target network).
  * ``"full"``         -- experience replay AND a target network, updated
                          with a HARD (full weight copy) sync every
                          ``target_update_freq`` gradient steps.

The Bellman target always masks out the bootstrap term on a terminal
transition (``(1 - terminated)``), so the network never bootstraps through
a true terminal state, and gradients are clipped for numerical stability.
"""

from __future__ import annotations

import random
from collections import deque
from typing import Deque, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agents.base_agent import BaseAgent
from environments.ship_escape import ACTION_NAMES, N_ACTIONS, ShipEscapeEnv

Transition = Tuple[np.ndarray, int, float, np.ndarray, bool]


class QNetwork(nn.Module):
    def __init__(self, state_dim: int = 4, n_actions: int = N_ACTIONS, hidden_size: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int = 0):
        self.buffer: Deque[Transition] = deque(maxlen=capacity)
        self._random = random.Random(seed)

    def push(self, transition: Transition) -> None:
        self.buffer.append(transition)

    def sample(self, batch_size: int) -> list[Transition]:
        return self._random.sample(self.buffer, batch_size)

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent(BaseAgent):
    name = "DQN"

    def __init__(
        self,
        variant: str = "full",
        state_dim: int = 4,
        n_actions: int = N_ACTIONS,
        hidden_size: int = 64,
        learning_rate: float = 1e-3,
        gamma: float = 0.98,
        batch_size: int = 64,
        buffer_size: int = 20000,
        target_update_freq: int = 200,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        grad_clip_norm: float = 10.0,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        assert variant in ("vanilla", "replay_only", "full")
        self.variant = variant
        self.use_replay_buffer = variant in ("replay_only", "full")
        self.use_target_network = variant == "full"

        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.epsilon_start = epsilon_start
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.grad_clip_norm = grad_clip_norm
        self.n_actions = n_actions
        self.device = torch.device(device)
        # learning_rate/hidden_size/buffer_size are otherwise only baked into
        # self.optimizer/self.online/self.buffer below (read once at
        # construction and never again) -- stored here too, purely so callers
        # (Room 4's needs_rebuild check) can detect a changed slider value
        # without reaching into those objects.
        self.learning_rate = learning_rate
        self.hidden_size = hidden_size
        self.buffer_size = buffer_size

        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)

        self.online = QNetwork(state_dim, n_actions, hidden_size).to(self.device)
        self.target = QNetwork(state_dim, n_actions, hidden_size).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate)
        self.buffer = ReplayBuffer(buffer_size, seed=seed) if self.use_replay_buffer else None
        self._last_transition: Optional[Transition] = None

        self.gradient_steps = 0
        self.last_loss: Optional[float] = None
        self.last_avg_q: Optional[float] = None

    # ------------------------------------------------------------------
    def select_action(self, state: np.ndarray, explore: bool = True) -> int:
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))
        with torch.no_grad():
            normalized = ShipEscapeEnv.normalize_state(state)
            q = self.online(torch.as_tensor(normalized, dtype=torch.float32, device=self.device).unsqueeze(0))
            return int(torch.argmax(q, dim=1).item())

    def store_transition(self, state, action, reward, next_state, terminated) -> None:
        transition = (state, action, reward, next_state, terminated)
        if self.use_replay_buffer:
            self.buffer.push(transition)
        else:
            self._last_transition = transition

    def ready_to_train(self) -> bool:
        if self.use_replay_buffer:
            return len(self.buffer) >= self.batch_size
        return self._last_transition is not None

    def train_step(self) -> Optional[float]:
        if not self.ready_to_train():
            return None

        batch = self.buffer.sample(self.batch_size) if self.use_replay_buffer else [self._last_transition]
        states = np.stack([ShipEscapeEnv.normalize_state(t[0]) for t in batch])
        actions = np.array([t[1] for t in batch], dtype=np.int64)
        rewards = np.array([t[2] for t in batch], dtype=np.float32)
        next_states = np.stack([ShipEscapeEnv.normalize_state(t[3]) for t in batch])
        terminated = np.array([t[4] for t in batch], dtype=np.float32)

        states_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, device=self.device).unsqueeze(1)
        rewards_t = torch.as_tensor(rewards, device=self.device)
        next_states_t = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        terminated_t = torch.as_tensor(terminated, device=self.device)

        q_values = self.online(states_t).gather(1, actions_t).squeeze(1)

        with torch.no_grad():
            bootstrap_net = self.target if self.use_target_network else self.online
            next_q = bootstrap_net(next_states_t).max(dim=1).values
            td_target = self.compute_td_target(rewards_t, next_q, terminated_t, self.gamma)

        loss = F.smooth_l1_loss(q_values, td_target)  # Huber loss

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.grad_clip_norm)
        self.optimizer.step()

        self.gradient_steps += 1
        if self.use_target_network and self.gradient_steps % self.target_update_freq == 0:
            self.target.load_state_dict(self.online.state_dict())  # hard update

        self.last_loss = float(loss.item())
        self.last_avg_q = float(q_values.mean().item())
        return self.last_loss

    @staticmethod
    def compute_td_target(
        rewards: torch.Tensor, next_q_max: torch.Tensor, terminated: torch.Tensor, gamma: float
    ) -> torch.Tensor:
        """The Bellman target used by every variant: a terminal transition
        (``terminated == 1``) never bootstraps through ``next_q_max``.
        """
        return rewards + gamma * next_q_max * (1.0 - terminated)

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def get_action_values(self, state: np.ndarray) -> Dict[str, float]:
        with torch.no_grad():
            normalized = ShipEscapeEnv.normalize_state(state)
            q = self.online(torch.as_tensor(normalized, dtype=torch.float32, device=self.device).unsqueeze(0))
        q = q.squeeze(0).cpu().numpy()
        return {ACTION_NAMES[a]: float(q[a]) for a in range(self.n_actions)}

    def save(self, path: str) -> None:
        torch.save({
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "epsilon": self.epsilon,
            "variant": self.variant,
        }, path)

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.online.load_state_dict(checkpoint["online"])
        self.target.load_state_dict(checkpoint["target"])
        self.epsilon = checkpoint.get("epsilon", self.epsilon)
