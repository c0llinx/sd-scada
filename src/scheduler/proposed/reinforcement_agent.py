# Copyright 2024 SD-SCADA Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Optional PPO-based reinforcement learning agent for placement refinement.

When enabled, the RL agent observes the current system state (encoded as a
fixed-dimensional vector) and outputs action adjustments that bias the
multi-objective optimizer's node assignments.  The agent uses a simple
Actor-Critic architecture with PPO clipping.

If ``config.rl.enabled`` is ``False`` (the default), all methods return
safe defaults (None, 0.0, etc.) so the scheduler's hot path is unaffected.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:
    from src.scada.state_store import StateStore


# ---------------------------------------------------------------------------
# Actor-Critic network
# ---------------------------------------------------------------------------

class _ActorCritic(nn.Module):
    """Simple Actor-Critic MLP for PPO.

    The actor outputs a mean vector (one per action dimension) and a
    learned log-std.  The critic outputs a single scalar state value.
    """

    def __init__(self, state_dim: int, action_dim: int) -> None:
        """Initialize the Actor-Critic network.

        Args:
            state_dim: Dimensionality of the state vector.
            action_dim: Dimensionality of the action vector.
        """
        super().__init__()
        hidden = 128

        # Shared feature extractor.
        self.shared_fc1 = nn.Linear(state_dim, hidden)
        self.shared_fc2 = nn.Linear(hidden, hidden)

        # Actor head.
        self.actor_mean = nn.Linear(hidden, action_dim)
        self.actor_log_std = nn.Parameter(torch.zeros(action_dim))

        # Critic head.
        self.critic = nn.Linear(hidden, 1)

    def forward(
        self, state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass producing action mean, log-std, and state value.

        Args:
            state: Batch of state vectors, shape ``(batch, state_dim)``.

        Returns:
            Tuple of:
            - ``action_mean`` -- shape ``(batch, action_dim)``.
            - ``action_log_std`` -- shape ``(action_dim,)`` (broadcast).
            - ``value`` -- shape ``(batch, 1)``.
        """
        x = F.relu(self.shared_fc1(state))
        x = F.relu(self.shared_fc2(x))
        action_mean = self.actor_mean(x)
        value = self.critic(x)
        return action_mean, self.actor_log_std, value

    def get_action_and_value(
        self, state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample an action from the policy and return log-prob and value.

        Args:
            state: Single state vector, shape ``(1, state_dim)``.

        Returns:
            Tuple of (action, log_prob, entropy, value).
        """
        action_mean, log_std, value = self(state)
        std = log_std.exp()
        dist = torch.distributions.Normal(action_mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)
        return action, log_prob, entropy, value

    def evaluate_actions(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate log-probs and entropy for given (state, action) pairs.

        Args:
            states: Batch of states, shape ``(batch, state_dim)``.
            actions: Batch of actions, shape ``(batch, action_dim)``.

        Returns:
            Tuple of (log_probs, entropy, values).
        """
        action_mean, log_std, values = self(states)
        std = log_std.exp()
        dist = torch.distributions.Normal(action_mean, std)
        log_probs = dist.log_prob(actions).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)
        return log_probs, entropy, values


# ---------------------------------------------------------------------------
# PPO experience buffer
# ---------------------------------------------------------------------------

class _PPOBuffer:
    """Simple rollout buffer for PPO training."""

    def __init__(self) -> None:
        self.states: List[np.ndarray] = []
        self.actions: List[np.ndarray] = []
        self.log_probs: List[float] = []
        self.rewards: List[float] = []
        self.values: List[float] = []
        self.dones: List[bool] = []

    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        log_prob: float,
        reward: float,
        value: float,
        done: bool,
    ) -> None:
        """Store a single transition."""
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def clear(self) -> None:
        """Clear all stored transitions."""
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.values.clear()
        self.dones.clear()

    def __len__(self) -> int:
        return len(self.states)


# ---------------------------------------------------------------------------
# ReinforcementAgent
# ---------------------------------------------------------------------------

class ReinforcementAgent:
    """PPO-based reinforcement learning agent for scheduling refinement.

    When disabled (``config.rl.enabled == False``), all methods return
    safe no-op defaults so the main scheduler is not affected.

    Args:
        config: Dictionary with RL parameters.  Expected keys under
            ``"rl"`` sub-key:

            * ``enabled`` (bool): Whether the agent is active.
              Default ``False``.
            * ``state_dim`` (int): State vector size.  Default ``128``.
            * ``action_dim`` (int): Action vector size.  Default ``32``.
            * ``gamma`` (float): Discount factor.  Default ``0.99``.
            * ``lr`` (float): Learning rate.  Default ``0.0003``.
            * ``episodes`` (int): Training episodes.  Default ``5000``.

    Example:
        >>> agent = ReinforcementAgent({"rl": {"enabled": True}})
        >>> state_vec = agent.get_state_vector(system_state)
        >>> action = agent.select_action(state_vec)
    """

    # PPO hyperparameters.
    _CLIP_EPSILON: float = 0.2
    _ENTROPY_COEFF: float = 0.01
    _VALUE_COEFF: float = 0.5
    _MAX_GRAD_NORM: float = 0.5
    _PPO_EPOCHS: int = 4
    _BATCH_SIZE: int = 64

    def __init__(self, config: Dict[str, Any]) -> None:
        rl_cfg = config.get("rl", config)

        self._enabled: bool = bool(rl_cfg.get("enabled", False))
        self._state_dim: int = int(rl_cfg.get("state_dim", 128))
        self._action_dim: int = int(rl_cfg.get("action_dim", 32))
        self._gamma: float = float(rl_cfg.get("gamma", 0.99))
        self._lr: float = float(rl_cfg.get("lr", 0.0003))
        self._max_episodes: int = int(rl_cfg.get("episodes", 5000))

        self._device = torch.device("cpu")

        # Training statistics.
        self._total_updates: int = 0
        self._total_episodes: int = 0
        self._cumulative_reward: float = 0.0
        self._last_loss: float = 0.0

        if self._enabled:
            self._model = _ActorCritic(self._state_dim, self._action_dim)
            self._model.to(self._device)
            self._optimizer = torch.optim.Adam(
                self._model.parameters(), lr=self._lr
            )
            self._buffer = _PPOBuffer()
        else:
            self._model = None  # type: ignore[assignment]
            self._optimizer = None  # type: ignore[assignment]
            self._buffer = None  # type: ignore[assignment]

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def select_action(self, state_vector: np.ndarray) -> Optional[np.ndarray]:
        """Select an action given a state vector.

        When the agent is disabled, returns ``None``.

        Args:
            state_vector: 1-D numpy array of shape ``(state_dim,)``.

        Returns:
            Action array of shape ``(action_dim,)`` or ``None`` if disabled.
        """
        if not self._enabled or self._model is None:
            return None

        state_t = torch.tensor(
            state_vector.reshape(1, -1), dtype=torch.float32, device=self._device
        )
        self._model.eval()
        with torch.no_grad():
            action, log_prob, _, value = self._model.get_action_and_value(state_t)

        action_np = action.cpu().numpy().flatten()

        # Store transition if buffer exists (reward will be filled later).
        if self._buffer is not None:
            self._buffer.add(
                state=state_vector,
                action=action_np,
                log_prob=float(log_prob.item()),
                reward=0.0,  # placeholder
                value=float(value.item()),
                done=False,
            )

        return action_np

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def update(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> float:
        """Perform a single PPO update step.

        Args:
            state: Current state vector.
            action: Action taken.
            reward: Reward received.
            next_state: Next state vector.
            done: Whether the episode ended.

        Returns:
            Training loss.  Returns ``0.0`` if the agent is disabled.
        """
        if not self._enabled or self._model is None:
            return 0.0

        # Update last buffer entry's reward.
        if self._buffer is not None and len(self._buffer) > 0:
            self._buffer.rewards[-1] = reward
            self._buffer.dones[-1] = done

        self._cumulative_reward += reward

        if done:
            self._total_episodes += 1

        # Only train when buffer has enough samples.
        if self._buffer is None or len(self._buffer) < self._BATCH_SIZE:
            return 0.0

        loss = self._ppo_update()
        self._last_loss = loss
        self._total_updates += 1

        return loss

    def _ppo_update(self) -> float:
        """Run PPO epochs on the current buffer.

        Returns:
            Average loss across epochs.
        """
        if self._buffer is None or self._model is None or self._optimizer is None:
            return 0.0

        n = len(self._buffer)
        states = torch.tensor(
            np.array(self._buffer.states), dtype=torch.float32, device=self._device
        )
        actions = torch.tensor(
            np.array(self._buffer.actions), dtype=torch.float32, device=self._device
        )
        old_log_probs = torch.tensor(
            np.array(self._buffer.log_probs), dtype=torch.float32, device=self._device
        ).unsqueeze(-1)
        rewards_np = np.array(self._buffer.rewards, dtype=np.float64)
        values_np = np.array(self._buffer.values, dtype=np.float64)
        dones_np = np.array(self._buffer.dones, dtype=np.float64)

        # Compute returns using GAE (Generalized Advantage Estimation).
        gae_lambda = 0.95
        advantages = np.zeros(n, dtype=np.float64)
        returns = np.zeros(n, dtype=np.float64)
        last_gae = 0.0
        last_value = 0.0

        for t in reversed(range(n)):
            if t == n - 1:
                next_value = last_value
            else:
                next_value = values_np[t + 1]
            delta = rewards_np[t] + self._gamma * next_value * (1.0 - dones_np[t]) - values_np[t]
            advantages[t] = last_gae = delta + self._gamma * gae_lambda * (1.0 - dones_np[t]) * last_gae
            returns[t] = advantages[t] + values_np[t]

        advantages_t = torch.tensor(advantages, dtype=torch.float32, device=self._device).unsqueeze(-1)
        returns_t = torch.tensor(returns, dtype=torch.float32, device=self._device).unsqueeze(-1)

        # Normalise advantages.
        adv_mean = advantages_t.mean()
        adv_std = advantages_t.std() + 1e-8
        advantages_t = (advantages_t - adv_mean) / adv_std

        total_loss = 0.0
        for _ in range(self._PPO_EPOCHS):
            # Shuffle indices.
            indices = np.random.permutation(n)
            for start in range(0, n, self._BATCH_SIZE):
                end = min(start + self._BATCH_SIZE, n)
                idx = indices[start:end]

                batch_states = states[idx]
                batch_actions = actions[idx]
                batch_old_log_probs = old_log_probs[idx]
                batch_advantages = advantages_t[idx]
                batch_returns = returns_t[idx]

                new_log_probs, entropy, new_values = self._model.evaluate_actions(
                    batch_states, batch_actions
                )

                # PPO clipped surrogate objective.
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(
                    ratio, 1.0 - self._CLIP_EPSILON, 1.0 + self._CLIP_EPSILON
                ) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss.
                value_loss = F.mse_loss(new_values, batch_returns)

                # Entropy bonus.
                entropy_loss = -entropy.mean()

                loss = (
                    policy_loss
                    + self._VALUE_COEFF * value_loss
                    + self._ENTROPY_COEFF * entropy_loss
                )

                self._optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self._model.parameters(), self._MAX_GRAD_NORM
                )
                self._optimizer.step()

                total_loss += float(loss.item())

        # Clear buffer after update.
        self._buffer.clear()

        return total_loss / max(1, self._PPO_EPOCHS)

    # ------------------------------------------------------------------
    # State encoding
    # ------------------------------------------------------------------

    def get_state_vector(self, system_state: "StateStore") -> np.ndarray:
        """Encode the current system state into a fixed-dimension vector.

        The encoding concatenates per-node utilization metrics, truncated
        or zero-padded to ``state_dim``.

        Args:
            system_state: The :class:`StateStore` with current node states.

        Returns:
            1-D numpy array of shape ``(state_dim,)``.
        """
        state_vec = np.zeros(self._state_dim, dtype=np.float64)

        node_states = system_state.get_all_node_states()
        idx = 0
        for node_id in sorted(node_states.keys()):
            ns = node_states[node_id]
            if idx + 4 > self._state_dim:
                break
            state_vec[idx] = ns.get("cpu_utilization", 0.0)
            state_vec[idx + 1] = ns.get("gpu_utilization", 0.0)
            state_vec[idx + 2] = ns.get("memory_utilization", 0.0)
            state_vec[idx + 3] = ns.get("queue_depth", 0) / 100.0
            idx += 4

        return state_vec

    # ------------------------------------------------------------------
    # Reward computation
    # ------------------------------------------------------------------

    def compute_reward(
        self,
        placements: List[Dict[str, Any]],
        outcomes: List[Dict[str, Any]],
    ) -> float:
        """Compute reward signal from placement outcomes.

        Reward = sum over tasks of:
          - ``-latency_us / 1000`` if deadline met
          - ``-10.0`` (penalty) if deadline missed

        Args:
            placements: List of placement dictionaries with
                ``"estimated_latency_us"`` and ``"task_id"``.
            outcomes: List of outcome dictionaries with ``"actual_latency_us"``
                and ``"deadline_met"`` (bool).

        Returns:
            Scalar reward value.
        """
        if not self._enabled:
            return 0.0

        total_reward = 0.0
        outcome_map: Dict[str, Dict[str, Any]] = {}
        for o in outcomes:
            tid = o.get("task_id", "")
            outcome_map[tid] = o

        for p in placements:
            tid = p.get("task_id", "")
            o = outcome_map.get(tid, {})
            if o.get("deadline_met", True):
                actual = o.get("actual_latency_us", p.get("estimated_latency_us", 1000))
                total_reward -= actual / 1000.0
            else:
                total_reward -= 10.0

        return total_reward

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Save the agent's model and optimizer state.

        Args:
            path: File path to write the checkpoint to.
        """
        if not self._enabled or self._model is None:
            return

        checkpoint = {
            "model_state_dict": self._model.state_dict(),
            "optimizer_state_dict": self._optimizer.state_dict(),
            "total_updates": self._total_updates,
            "total_episodes": self._total_episodes,
            "cumulative_reward": self._cumulative_reward,
        }
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save(checkpoint, path)

    def load(self, path: str) -> None:
        """Load a previously saved checkpoint.

        Args:
            path: File path to the checkpoint.

        Raises:
            FileNotFoundError: If the checkpoint file does not exist.
        """
        if not self._enabled or self._model is None:
            return

        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        checkpoint = torch.load(path, map_location=self._device)
        self._model.load_state_dict(checkpoint["model_state_dict"])
        self._optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self._total_updates = checkpoint.get("total_updates", 0)
        self._total_episodes = checkpoint.get("total_episodes", 0)
        self._cumulative_reward = checkpoint.get("cumulative_reward", 0.0)

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def get_training_stats(self) -> Dict[str, Any]:
        """Return training statistics.

        Returns:
            Dictionary with keys ``"enabled"``, ``"total_updates"``,
            ``"total_episodes"``, ``"cumulative_reward"``, ``"last_loss"``,
            and ``"buffer_size"``.
        """
        return {
            "enabled": self._enabled,
            "total_updates": self._total_updates,
            "total_episodes": self._total_episodes,
            "cumulative_reward": self._cumulative_reward,
            "last_loss": self._last_loss,
            "buffer_size": len(self._buffer) if self._buffer is not None else 0,
        }

    def __repr__(self) -> str:
        if not self._enabled:
            return "ReinforcementAgent(enabled=False)"
        return (
            f"ReinforcementAgent(enabled=True, "
            f"state_dim={self._state_dim}, action_dim={self._action_dim}, "
            f"updates={self._total_updates})"
        )
