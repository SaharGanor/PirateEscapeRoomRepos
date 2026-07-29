"""Room 5 -- Proximal Policy Optimization (PPO).

An actor-critic, policy-gradient method: instead of learning Q-values, it
directly learns a stochastic policy pi(a|s) (the actor) alongside a state
value function V(s) (the critic) used to compute advantages via
Generalized Advantage Estimation (GAE). Implements every component listed
in spec section 13: clipped surrogate objective, value loss, entropy
bonus, GAE, multiple optimization epochs over mini-batches, advantage
normalization, and approximate-KL / clip-fraction tracking for diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from agents.base_agent import BaseAgent
from environments.pirate_sea import ACTION_NAMES, N_ACTIONS


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int = N_ACTIONS, hidden_size: int = 64):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size), nn.Tanh(),
        )
        self.policy_head = nn.Linear(hidden_size, n_actions)
        self.value_head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.shared(x)
        return self.policy_head(h), self.value_head(h).squeeze(-1)


@dataclass
class RolloutBuffer:
    observations: List[np.ndarray] = field(default_factory=list)
    actions: List[int] = field(default_factory=list)
    log_probs: List[float] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    values: List[float] = field(default_factory=list)
    terminated: List[bool] = field(default_factory=list)  # True ONLY on a genuine terminal transition

    def add(self, obs, action, log_prob, reward, value, terminated) -> None:
        self.observations.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.terminated.append(terminated)

    def __len__(self) -> int:
        return len(self.rewards)

    def compute_gae(self, last_value: float, gamma: float, gae_lambda: float) -> Tuple[np.ndarray, np.ndarray]:
        """Generalized Advantage Estimation. A terminal transition zeroes the
        bootstrap; a truncated (but not terminated) rollout boundary still
        bootstraps through ``last_value`` (the critic's estimate of the cut
        -off state), which is the standard, correct treatment of truncation.
        """
        T = len(self.rewards)
        advantages = np.zeros(T, dtype=np.float32)
        last_gae = 0.0
        values = np.array(self.values + [last_value], dtype=np.float32)
        for t in reversed(range(T)):
            non_terminal = 0.0 if self.terminated[t] else 1.0
            delta = self.rewards[t] + gamma * values[t + 1] * non_terminal - values[t]
            last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
            advantages[t] = last_gae
        returns = advantages + np.array(self.values, dtype=np.float32)
        return advantages, returns


class PPOAgent(BaseAgent):
    name = "PPO"

    def __init__(
        self,
        obs_dim: int,
        n_actions: int = N_ACTIONS,
        hidden_size: int = 64,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        batch_size: int = 64,
        num_epochs: int = 4,
        grad_clip_norm: float = 0.5,
        seed: int = 42,
    ) -> None:
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        # learning_rate is only otherwise baked into self.optimizer below (Adam
        # reads it once at construction and never again) -- stored here too,
        # purely so callers (Room 5's needs_rebuild check) can detect a
        # changed slider value without needing to reach into self.optimizer.
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_range = clip_range
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.grad_clip_norm = grad_clip_norm

        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.net = ActorCritic(obs_dim, n_actions, hidden_size)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=learning_rate)

        self.last_policy_loss: Optional[float] = None
        self.last_value_loss: Optional[float] = None
        self.last_entropy: Optional[float] = None
        self.last_approx_kl: Optional[float] = None
        self.last_clip_fraction: Optional[float] = None
        self.last_explained_variance: Optional[float] = None

    # ------------------------------------------------------------------
    def act_with_value(self, obs: np.ndarray, explore: bool = True) -> Tuple[int, float, float]:
        """Used by the rollout collector: returns (action, log_prob, value)."""
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            logits, value = self.net(obs_t)
            dist = Categorical(logits=logits)
            if explore:
                action = dist.sample()
            else:
                action = torch.argmax(logits, dim=-1)
            log_prob = dist.log_prob(action)
        return int(action.item()), float(log_prob.item()), float(value.item())

    def select_action(self, state: np.ndarray, explore: bool = True) -> int:
        action, _log_prob, _value = self.act_with_value(state, explore=explore)
        return action

    def get_action_values(self, state: np.ndarray) -> Dict[str, float]:
        with torch.no_grad():
            obs_t = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
            logits, _value = self.net(obs_t)
            probs = F.softmax(logits, dim=-1).squeeze(0).numpy()
        return {ACTION_NAMES[a]: float(probs[a]) for a in range(self.n_actions)}

    # ------------------------------------------------------------------
    def update(self, buffer: RolloutBuffer, last_value: float) -> Dict[str, float]:
        advantages, returns = buffer.compute_gae(last_value, self.gamma, self.gae_lambda)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)  # advantage normalization

        obs = torch.as_tensor(np.stack(buffer.observations), dtype=torch.float32)
        actions = torch.as_tensor(buffer.actions, dtype=torch.long)
        old_log_probs = torch.as_tensor(buffer.log_probs, dtype=torch.float32)
        advantages_t = torch.as_tensor(advantages, dtype=torch.float32)
        returns_t = torch.as_tensor(returns, dtype=torch.float32)

        n = len(buffer)
        policy_losses, value_losses, entropies, approx_kls, clip_fractions = [], [], [], [], []

        for _epoch in range(self.num_epochs):
            permutation = self.rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = permutation[start:start + self.batch_size]
                idx_t = torch.as_tensor(idx, dtype=torch.long)

                logits, values = self.net(obs[idx_t])
                dist = Categorical(logits=logits)
                new_log_probs = dist.log_prob(actions[idx_t])
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_log_probs - old_log_probs[idx_t])
                batch_adv = advantages_t[idx_t]
                surrogate1 = ratio * batch_adv
                surrogate2 = torch.clamp(ratio, 1.0 - self.clip_range, 1.0 + self.clip_range) * batch_adv
                policy_loss = -torch.min(surrogate1, surrogate2).mean()

                value_loss = F.mse_loss(values, returns_t[idx_t])

                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = (old_log_probs[idx_t] - new_log_probs).mean().item()
                    clip_fraction = (torch.abs(ratio - 1.0) > self.clip_range).float().mean().item()

                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropies.append(entropy.item())
                approx_kls.append(approx_kl)
                clip_fractions.append(clip_fraction)

        var_returns = float(np.var(returns))
        explained_variance = (
            1.0 - float(np.var(returns - np.array(buffer.values))) / var_returns if var_returns > 1e-8 else 0.0
        )

        self.last_policy_loss = float(np.mean(policy_losses))
        self.last_value_loss = float(np.mean(value_losses))
        self.last_entropy = float(np.mean(entropies))
        self.last_approx_kl = float(np.mean(approx_kls))
        self.last_clip_fraction = float(np.mean(clip_fractions))
        self.last_explained_variance = explained_variance

        return {
            "policy_loss": self.last_policy_loss, "value_loss": self.last_value_loss,
            "entropy": self.last_entropy, "approx_kl": self.last_approx_kl,
            "clip_fraction": self.last_clip_fraction, "explained_variance": self.last_explained_variance,
        }

    def save(self, path: str) -> None:
        torch.save({"net": self.net.state_dict()}, path)

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location="cpu")
        self.net.load_state_dict(checkpoint["net"])
