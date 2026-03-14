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

"""Deep Q-Network (DQN) baseline scheduler.

Uses a PyTorch neural network to learn a mapping from system state to
node-assignment actions.  The state representation concatenates all node
utilization metrics with per-task features (type one-hot encoding, WCET,
deadline, priority).  The action space is a discrete node index.

Training is performed online via experience replay with epsilon-greedy
exploration and exponential epsilon decay.
"""

from __future__ import annotations

import logging
import random
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim

    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

from src.scheduler.base_scheduler import BaseScheduler
from src.scheduler.common.placement_result import PlacementResult

if TYPE_CHECKING:
    from src.compute.node import ComputeNode
    from src.network.topology import Topology
    from src.workload.task import Task

logger = logging.getLogger(__name__)

# Canonical task type ordering for one-hot encoding.
_TASK_TYPES: List[str] = [
    "sensing",
    "perception",
    "planning",
    "actuation",
    "monitoring",
]
_NUM_TASK_TYPES: int = len(_TASK_TYPES)
_TASK_TYPE_TO_INDEX: Dict[str, int] = {t: i for i, t in enumerate(_TASK_TYPES)}

# Number of utilization features per node: cpu, gpu, memory, queue_depth.
_NODE_FEATURES: int = 4

# Number of per-task scalar features: wcet, deadline, priority.
_TASK_SCALAR_FEATURES: int = 3


class _QNetwork(nn.Module):
    """Feedforward Q-network mapping state vectors to Q-values per action.

    Architecture:
        ``Linear(state_dim, hidden) -> ReLU -> Linear(hidden, hidden) -> ReLU
        -> Linear(hidden, num_actions)``

    Attributes:
        fc1: First fully connected layer.
        fc2: Second fully connected layer.
        fc3: Output layer producing Q-values.
    """

    def __init__(self, state_dim: int, num_actions: int, hidden: int = 128) -> None:
        """Construct the Q-network.

        Args:
            state_dim: Dimensionality of the state input vector.
            num_actions: Number of discrete actions (node count).
            hidden: Width of hidden layers.
        """
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, num_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Batch of state vectors with shape ``(batch, state_dim)``.

        Returns:
            Q-values with shape ``(batch, num_actions)``.
        """
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


class DQNScheduler(BaseScheduler):
    """Deep Q-Network scheduler for task-to-node assignment.

    The scheduler learns a Q-function that maps system state to node
    selection quality.  It trains online from experience replay and uses
    epsilon-greedy exploration with exponential decay.

    Configuration keys (all optional, with sensible defaults):

    * ``hidden_dim`` (int): Hidden layer width. Default 128.
    * ``lr`` (float): Learning rate for Adam optimizer. Default 1e-3.
    * ``gamma`` (float): Discount factor. Default 0.99.
    * ``epsilon_start`` (float): Initial exploration rate. Default 1.0.
    * ``epsilon_end`` (float): Minimum exploration rate. Default 0.01.
    * ``epsilon_decay`` (float): Multiplicative decay per step. Default 0.995.
    * ``replay_buffer_size`` (int): Maximum replay buffer capacity. Default 10000.
    * ``batch_size`` (int): Mini-batch size for training. Default 64.
    * ``seed`` (int): Random seed for reproducibility. Default 0.
    * ``train_interval`` (int): Train every N scheduling calls. Default 1.
    * ``target_update_interval`` (int): Copy weights to target net every N
      training steps. Default 100.

    Example:
        >>> scheduler = DQNScheduler()
        >>> scheduler.initialize(nodes, topology, {"lr": 5e-4, "seed": 42})
        >>> results = scheduler.schedule(tasks, state)
        >>> loss = scheduler.train_step()
    """

    def __init__(self) -> None:
        """Construct an uninitialised DQNScheduler."""
        self._nodes: List[ComputeNode] = []
        self._node_map: Dict[str, ComputeNode] = {}
        self._node_ids: List[str] = []
        self._topology: Topology | None = None
        self._config: Dict[str, Any] = {}
        self._failed_nodes: set[str] = set()

        # Hyperparameters (set during initialize)
        self._hidden_dim: int = 128
        self._lr: float = 1e-3
        self._gamma: float = 0.99
        self._epsilon: float = 1.0
        self._epsilon_start: float = 1.0
        self._epsilon_end: float = 0.01
        self._epsilon_decay: float = 0.995
        self._batch_size: int = 64
        self._replay_buffer_size: int = 10000
        self._train_interval: int = 1
        self._target_update_interval: int = 100

        # Network components (initialised lazily)
        self._state_dim: int = 0
        self._num_actions: int = 0
        self._q_network: Optional[_QNetwork] = None
        self._target_network: Optional[_QNetwork] = None
        self._optimizer: Optional[optim.Adam] = None
        self._replay_buffer: Deque[Tuple[np.ndarray, int, float, np.ndarray, bool]] = deque()

        # Tracking
        self._tasks_scheduled: int = 0
        self._tasks_completed: int = 0
        self._schedule_calls: int = 0
        self._training_steps: int = 0
        self._cumulative_reward: float = 0.0
        self._episode_rewards: List[float] = []
        self._training_losses: List[float] = []
        self._pending_experiences: Dict[str, Tuple[np.ndarray, int]] = {}
        self._rng: random.Random = random.Random(0)

    # ------------------------------------------------------------------
    # State encoding
    # ------------------------------------------------------------------

    def _encode_node_features(self, state: Any) -> np.ndarray:
        """Encode all node utilization metrics into a flat vector.

        For each node (in a fixed order), the vector contains:
        ``[cpu_utilization, gpu_utilization, memory_utilization, queue_depth / 10]``.

        The queue depth is scaled by 0.1 for numerical stability.

        Args:
            state: System state object.

        Returns:
            Numpy array of shape ``(num_nodes * _NODE_FEATURES,)``.
        """
        node_states: Dict[str, Dict[str, Any]] = {}
        if hasattr(state, "node_states"):
            node_states = state.node_states
        elif hasattr(state, "get_all_node_states"):
            node_states = state.get_all_node_states()

        features = np.zeros(self._num_actions * _NODE_FEATURES, dtype=np.float32)
        for i, node_id in enumerate(self._node_ids):
            ns = node_states.get(node_id, {})
            base = i * _NODE_FEATURES
            node = self._node_map.get(node_id)
            features[base + 0] = ns.get(
                "cpu_utilization", node.cpu_utilization if node else 0.0
            )
            features[base + 1] = ns.get(
                "gpu_utilization", node.gpu_utilization if node else 0.0
            )
            features[base + 2] = ns.get(
                "memory_utilization", node.memory_utilization if node else 0.0
            )
            features[base + 3] = ns.get(
                "queue_depth", node.queue_depth if node else 0
            ) / 10.0
        return features

    @staticmethod
    def _encode_task_features(task: Task) -> np.ndarray:
        """Encode a single task into a feature vector.

        The vector contains:
        ``[one_hot_task_type (5), wcet_us / 1e6, deadline_us / 1e6, priority / 4]``.

        Args:
            task: The task to encode.

        Returns:
            Numpy array of shape ``(_NUM_TASK_TYPES + _TASK_SCALAR_FEATURES,)``.
        """
        one_hot = np.zeros(_NUM_TASK_TYPES, dtype=np.float32)
        idx = _TASK_TYPE_TO_INDEX.get(task.task_type, 0)
        one_hot[idx] = 1.0

        scalars = np.array(
            [
                task.wcet_us / 1e6,
                task.deadline_us / 1e6,
                int(task.priority) / 4.0,
            ],
            dtype=np.float32,
        )
        return np.concatenate([one_hot, scalars])

    def _encode_state(self, task: Task, state: Any) -> np.ndarray:
        """Encode the full state vector for a task-placement decision.

        The state concatenates node features with per-task features.

        Args:
            task: The task being scheduled.
            state: System state object.

        Returns:
            Numpy array of shape ``(state_dim,)``.
        """
        node_feats = self._encode_node_features(state)
        task_feats = self._encode_task_features(task)
        return np.concatenate([node_feats, task_feats])

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def _select_action(
        self,
        state_vec: np.ndarray,
        feasible_mask: np.ndarray,
    ) -> int:
        """Select an action using epsilon-greedy policy with feasibility mask.

        With probability epsilon, a random feasible action is chosen.
        Otherwise, the action with the highest Q-value among feasible
        actions is selected.

        Args:
            state_vec: Encoded state vector.
            feasible_mask: Boolean array where ``True`` indicates a feasible
                node action.

        Returns:
            Index of the selected node in ``self._node_ids``.
        """
        if not _TORCH_AVAILABLE or self._q_network is None:
            # Fallback: random among feasible
            feasible_indices = np.where(feasible_mask)[0]
            if len(feasible_indices) == 0:
                return 0
            return int(self._rng.choice(feasible_indices))

        if self._rng.random() < self._epsilon:
            # Explore: random feasible action
            feasible_indices = np.where(feasible_mask)[0]
            if len(feasible_indices) == 0:
                return 0
            return int(self._rng.choice(feasible_indices))

        # Exploit: best Q-value among feasible actions
        with torch.no_grad():
            state_tensor = torch.from_numpy(state_vec).unsqueeze(0)
            q_values = self._q_network(state_tensor).squeeze(0).numpy()

        # Mask infeasible actions with large negative value
        masked_q = np.where(feasible_mask, q_values, -1e9)
        return int(np.argmax(masked_q))

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train_step(self) -> float:
        """Perform one training step by sampling from the replay buffer.

        Samples a mini-batch from the replay buffer, computes the TD
        target using the target network, and performs a gradient descent
        step on the MSE loss.

        Returns:
            The scalar training loss for this step.  Returns ``0.0`` if
            PyTorch is unavailable or the buffer is too small.
        """
        if not _TORCH_AVAILABLE:
            return 0.0
        if self._q_network is None or self._target_network is None:
            return 0.0
        if len(self._replay_buffer) < self._batch_size:
            return 0.0

        # Sample mini-batch
        batch = self._rng.sample(list(self._replay_buffer), self._batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        state_batch = torch.from_numpy(np.array(states, dtype=np.float32))
        action_batch = torch.tensor(actions, dtype=torch.long).unsqueeze(1)
        reward_batch = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1)
        next_state_batch = torch.from_numpy(
            np.array(next_states, dtype=np.float32)
        )
        done_batch = torch.tensor(dones, dtype=torch.float32).unsqueeze(1)

        # Current Q-values for chosen actions
        current_q = self._q_network(state_batch).gather(1, action_batch)

        # Target Q-values
        with torch.no_grad():
            next_q = self._target_network(next_state_batch).max(dim=1, keepdim=True)[0]
            target_q = reward_batch + self._gamma * next_q * (1.0 - done_batch)

        # MSE loss
        loss = nn.functional.mse_loss(current_q, target_q)

        self._optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self._q_network.parameters(), 1.0)
        self._optimizer.step()

        loss_val = loss.item()
        self._training_steps += 1
        self._training_losses.append(loss_val)

        # Periodically update target network
        if self._training_steps % self._target_update_interval == 0:
            self._target_network.load_state_dict(self._q_network.state_dict())
            logger.debug(
                "DQN: target network updated at step %d.", self._training_steps
            )

        # Decay epsilon
        self._epsilon = max(
            self._epsilon_end,
            self._epsilon * self._epsilon_decay,
        )

        return loss_val

    def _store_experience(
        self,
        state_vec: np.ndarray,
        action: int,
        reward: float,
        next_state_vec: np.ndarray,
        done: bool,
    ) -> None:
        """Store a transition in the replay buffer.

        Args:
            state_vec: State vector at decision time.
            action: Action taken (node index).
            reward: Scalar reward received.
            next_state_vec: State vector after the transition.
            done: Whether the episode has ended.
        """
        self._replay_buffer.append(
            (state_vec, action, reward, next_state_vec, done)
        )

    # ------------------------------------------------------------------
    # BaseScheduler interface
    # ------------------------------------------------------------------

    def initialize(
        self,
        nodes: List[ComputeNode],
        topology: Topology,
        config: Dict[str, Any],
    ) -> None:
        """Initialize the DQN scheduler, building the neural network.

        Args:
            nodes: List of all compute nodes.
            topology: Network topology with precomputed paths.
            config: Configuration dictionary with DQN hyperparameters.

                Recognised keys: ``hidden_dim``, ``lr``, ``gamma``,
                ``epsilon_start``, ``epsilon_end``, ``epsilon_decay``,
                ``replay_buffer_size``, ``batch_size``, ``seed``,
                ``train_interval``, ``target_update_interval``.
        """
        self._nodes = list(nodes)
        self._node_map = {n.node_id: n for n in self._nodes}
        self._node_ids = [n.node_id for n in self._nodes]
        self._topology = topology
        self._config = config
        self._failed_nodes.clear()

        # Parse hyperparameters
        self._hidden_dim = int(config.get("hidden_dim", 128))
        self._lr = float(config.get("lr", 1e-3))
        self._gamma = float(config.get("gamma", 0.99))
        self._epsilon_start = float(config.get("epsilon_start", 1.0))
        self._epsilon_end = float(config.get("epsilon_end", 0.01))
        self._epsilon_decay = float(config.get("epsilon_decay", 0.995))
        self._epsilon = self._epsilon_start
        self._batch_size = int(config.get("batch_size", 64))
        self._replay_buffer_size = int(config.get("replay_buffer_size", 10000))
        self._train_interval = int(config.get("train_interval", 1))
        self._target_update_interval = int(
            config.get("target_update_interval", 100)
        )
        seed = int(config.get("seed", 0))
        self._rng = random.Random(seed)

        # Dimensions
        self._num_actions = len(self._nodes)
        task_feat_dim = _NUM_TASK_TYPES + _TASK_SCALAR_FEATURES
        self._state_dim = self._num_actions * _NODE_FEATURES + task_feat_dim

        # Replay buffer
        self._replay_buffer = deque(maxlen=self._replay_buffer_size)

        # Build networks
        if _TORCH_AVAILABLE:
            torch.manual_seed(seed)
            self._q_network = _QNetwork(
                self._state_dim, self._num_actions, self._hidden_dim
            )
            self._target_network = _QNetwork(
                self._state_dim, self._num_actions, self._hidden_dim
            )
            self._target_network.load_state_dict(self._q_network.state_dict())
            self._target_network.eval()
            self._optimizer = optim.Adam(
                self._q_network.parameters(), lr=self._lr
            )
            logger.info(
                "DQN: built Q-network with state_dim=%d, num_actions=%d, "
                "hidden=%d.",
                self._state_dim,
                self._num_actions,
                self._hidden_dim,
            )
        else:
            logger.warning(
                "DQN: PyTorch not available; falling back to random policy."
            )

        # Reset tracking
        self._tasks_scheduled = 0
        self._tasks_completed = 0
        self._schedule_calls = 0
        self._training_steps = 0
        self._cumulative_reward = 0.0
        self._episode_rewards.clear()
        self._training_losses.clear()
        self._pending_experiences.clear()

        logger.info(
            "DQNScheduler initialized with %d nodes, epsilon=%.2f->%.2f.",
            len(self._nodes),
            self._epsilon_start,
            self._epsilon_end,
        )

    def schedule(
        self,
        tasks: List[Task],
        state: Any,
    ) -> List[PlacementResult]:
        """Select nodes for tasks using the DQN policy.

        Each task is encoded into a state vector, and the Q-network (or
        epsilon-greedy random selection) chooses a node action.  The
        state-action pair is stored as a pending experience; the reward is
        filled in upon task completion.

        Training is triggered every ``train_interval`` scheduling calls.

        Args:
            tasks: Batch of pending tasks to schedule.
            state: Current system state providing node utilization data.

        Returns:
            List of placement results for successfully placed tasks.
        """
        if not self._nodes or not tasks:
            return []

        self._schedule_calls += 1
        results: List[PlacementResult] = []

        for task in tasks:
            # Build feasibility mask
            feasible_mask = np.array(
                [
                    (
                        node.node_id not in self._failed_nodes
                        and node.can_accept_task(task)
                    )
                    for node in self._nodes
                ],
                dtype=bool,
            )

            if not feasible_mask.any():
                logger.warning(
                    "DQN: unable to place task '%s' -- no feasible node.",
                    task.task_id,
                )
                continue

            # Encode state and select action
            state_vec = self._encode_state(task, state)
            action = self._select_action(state_vec, feasible_mask)

            # Ensure action maps to a feasible node
            if not feasible_mask[action]:
                feasible_indices = np.where(feasible_mask)[0]
                action = int(self._rng.choice(feasible_indices))

            chosen_node = self._nodes[action]

            result = PlacementResult(
                task_id=task.task_id,
                assigned_node_id=chosen_node.node_id,
                estimated_latency_us=task.wcet_us,
                estimated_energy_j=0.0,
                estimated_start_time_us=task.arrival_time_us,
                metadata={
                    "scheduler": "dqn",
                    "epsilon": self._epsilon,
                    "action_index": action,
                },
            )
            results.append(result)
            self._tasks_scheduled += 1

            # Store pending experience (reward will be set on completion)
            self._pending_experiences[task.task_id] = (state_vec, action)

        # Train periodically
        if self._schedule_calls % self._train_interval == 0:
            self.train_step()

        return results

    def on_task_complete(self, task_id: str, result: Dict[str, Any]) -> None:
        """Process task completion and store the experience with reward.

        The reward is computed as:
        * ``-latency_us / 1000`` if the deadline was met.
        * ``-10000`` if the deadline was missed.

        Args:
            task_id: Identifier of the completed task.
            result: Completion metadata.  Expected keys include
                ``actual_latency_us``, ``deadline_met``, and optionally
                ``completion_time_us``, ``arrival_time_us``, ``deadline_us``.
        """
        self._tasks_completed += 1

        pending = self._pending_experiences.pop(task_id, None)
        if pending is None:
            return

        state_vec, action = pending

        # Compute reward
        deadline_met = result.get("deadline_met", True)
        latency_us = result.get("actual_latency_us", 0)

        # Fallback latency computation from timestamps
        if latency_us == 0:
            completion = result.get("completion_time_us", 0)
            arrival = result.get("arrival_time_us", 0)
            if completion > 0 and arrival > 0:
                latency_us = completion - arrival

        if deadline_met:
            reward = -latency_us / 1000.0
        else:
            reward = -10000.0

        self._cumulative_reward += reward
        self._episode_rewards.append(reward)

        # Create a simple "next state" (zeros as terminal placeholder)
        next_state_vec = np.zeros_like(state_vec)
        done = True

        self._store_experience(state_vec, action, reward, next_state_vec, done)

    def on_node_failure(self, node_id: str) -> None:
        """Mark a node as failed and mask it out in future decisions.

        Args:
            node_id: Identifier of the failed node.
        """
        self._failed_nodes.add(node_id)
        logger.warning("DQN: node '%s' marked as failed.", node_id)

    def get_name(self) -> str:
        """Return the scheduler name.

        Returns:
            ``"DQN"``.
        """
        return "DQN"

    def get_metrics(self) -> Dict[str, Any]:
        """Return DQN training and scheduling metrics.

        Returns:
            Dictionary with task counts, training statistics, epsilon,
            replay buffer size, and cumulative reward.
        """
        avg_loss = 0.0
        if self._training_losses:
            recent = self._training_losses[-100:]
            avg_loss = sum(recent) / len(recent)

        avg_reward = 0.0
        if self._episode_rewards:
            recent = self._episode_rewards[-100:]
            avg_reward = sum(recent) / len(recent)

        return {
            "scheduler": self.get_name(),
            "tasks_scheduled": self._tasks_scheduled,
            "tasks_completed": self._tasks_completed,
            "training_steps": self._training_steps,
            "epsilon": self._epsilon,
            "replay_buffer_size": len(self._replay_buffer),
            "cumulative_reward": self._cumulative_reward,
            "avg_recent_loss": avg_loss,
            "avg_recent_reward": avg_reward,
            "total_training_losses": len(self._training_losses),
            "failed_nodes": len(self._failed_nodes),
        }
