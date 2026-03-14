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

"""Weighted round-robin baseline scheduler.

Assigns tasks in round-robin order, but nodes with higher static capacity
receive proportionally more tasks.  The weight for each node is computed as
``cpu_cores * cpu_freq_ghz``, so cloud nodes naturally receive more tasks
than fog nodes, and fog more than edge.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, TYPE_CHECKING

from src.scheduler.base_scheduler import BaseScheduler
from src.scheduler.common.placement_result import PlacementResult

if TYPE_CHECKING:
    from src.compute.node import ComputeNode
    from src.network.topology import Topology
    from src.workload.task import Task

logger = logging.getLogger(__name__)


class WeightedRoundRobinScheduler(BaseScheduler):
    """Weighted round-robin task placement based on static node capacity.

    Each node is assigned a weight equal to ``cpu_cores * cpu_freq_ghz``.
    The scheduler maintains a per-node counter that is decremented on each
    assignment.  When a node's counter reaches zero, the scheduler moves on
    to the next node and resets the counter.

    This provides a simple capacity-proportional distribution without any
    runtime load awareness.

    Example:
        >>> scheduler = WeightedRoundRobinScheduler()
        >>> scheduler.initialize(nodes, topology, {})
        >>> results = scheduler.schedule(tasks, state)
    """

    def __init__(self) -> None:
        """Construct an uninitialised WeightedRoundRobinScheduler."""
        self._nodes: List[ComputeNode] = []
        self._topology: Topology | None = None
        self._config: Dict[str, Any] = {}
        self._weights: Dict[str, int] = {}
        self._current_counters: Dict[str, int] = {}
        self._node_order: List[str] = []
        self._current_index: int = 0
        self._failed_nodes: set[str] = set()
        self._tasks_scheduled: int = 0
        self._tasks_completed: int = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_weight(self, node: ComputeNode) -> int:
        """Compute the integer weight for a node based on static capacity.

        The weight is ``max(1, int(cpu_cores * cpu_freq_ghz))``, ensuring
        that every node receives at least one task per round.

        Args:
            node: The compute node to weight.

        Returns:
            Positive integer weight.
        """
        raw = node.cpu_cores * node.cpu_freq_ghz
        return max(1, int(raw))

    def _reset_counters(self) -> None:
        """Reset all per-node counters to their full weight values."""
        for node_id in self._node_order:
            self._current_counters[node_id] = self._weights[node_id]

    def _next_node_id(self) -> str | None:
        """Advance the weighted round-robin pointer and return the next node ID.

        Skips failed nodes.  Returns ``None`` if no active node can be found
        within a full traversal of the node list.

        Returns:
            Node identifier of the next candidate, or ``None``.
        """
        if not self._node_order:
            return None

        num_nodes = len(self._node_order)
        full_passes = 0

        while full_passes < 2:
            node_id = self._node_order[self._current_index]

            if node_id not in self._failed_nodes:
                if self._current_counters.get(node_id, 0) > 0:
                    self._current_counters[node_id] -= 1
                    return node_id

            # Move to next node
            self._current_index = (self._current_index + 1) % num_nodes
            if self._current_index == 0:
                full_passes += 1
                self._reset_counters()

        return None

    # ------------------------------------------------------------------
    # BaseScheduler interface
    # ------------------------------------------------------------------

    def initialize(
        self,
        nodes: List[ComputeNode],
        topology: Topology,
        config: Dict[str, Any],
    ) -> None:
        """Initialize with node pool, computing static weights.

        Args:
            nodes: List of all compute nodes.
            topology: Network topology with precomputed paths.
            config: Configuration dictionary (unused).
        """
        self._nodes = list(nodes)
        self._topology = topology
        self._config = config
        self._failed_nodes.clear()

        self._node_order = [n.node_id for n in self._nodes]
        self._weights = {
            n.node_id: self._compute_weight(n) for n in self._nodes
        }
        self._current_counters = dict(self._weights)
        self._current_index = 0

        total_weight = sum(self._weights.values())
        logger.info(
            "WeightedRoundRobinScheduler initialized with %d nodes, "
            "total weight=%d.",
            len(self._nodes),
            total_weight,
        )
        for n in self._nodes:
            logger.debug(
                "  Node '%s' (%s): weight=%d",
                n.node_id,
                n.node_type.value,
                self._weights[n.node_id],
            )

    def schedule(
        self,
        tasks: List[Task],
        state: Any,
    ) -> List[PlacementResult]:
        """Assign tasks using weighted round-robin order.

        Each node receives tasks proportional to its weight before the
        pointer advances.  Failed nodes and nodes that cannot accept a
        given task are skipped.

        Args:
            tasks: Batch of pending tasks to schedule.
            state: Current system state (unused by weighted round-robin).

        Returns:
            List of placement results for successfully placed tasks.
        """
        if not self._nodes:
            return []

        results: List[PlacementResult] = []
        node_map: Dict[str, ComputeNode] = {n.node_id: n for n in self._nodes}

        for task in tasks:
            placed = False
            # Save state to detect a full cycle with no placement
            saved_index = self._current_index
            saved_counters = dict(self._current_counters)
            attempts = 0
            max_attempts = sum(self._weights.values()) + len(self._nodes)

            while attempts < max_attempts:
                node_id = self._next_node_id()
                if node_id is None:
                    break

                attempts += 1
                node = node_map.get(node_id)
                if node is None:
                    continue

                if not node.can_accept_task(task):
                    continue

                result = PlacementResult(
                    task_id=task.task_id,
                    assigned_node_id=node.node_id,
                    estimated_latency_us=task.wcet_us,
                    estimated_energy_j=0.0,
                    estimated_start_time_us=task.arrival_time_us,
                    metadata={"scheduler": "weighted_round_robin"},
                )
                results.append(result)
                self._tasks_scheduled += 1
                placed = True
                break

            if not placed:
                logger.warning(
                    "WeightedRoundRobin: unable to place task '%s'.",
                    task.task_id,
                )

        return results

    def on_task_complete(self, task_id: str, result: Dict[str, Any]) -> None:
        """Record task completion.

        Args:
            task_id: Identifier of the completed task.
            result: Completion metadata dictionary.
        """
        self._tasks_completed += 1

    def on_node_failure(self, node_id: str) -> None:
        """Mark a node as failed so it is excluded from future rotations.

        Args:
            node_id: Identifier of the failed node.
        """
        self._failed_nodes.add(node_id)
        logger.warning(
            "WeightedRoundRobin: node '%s' marked as failed.", node_id
        )

    def get_name(self) -> str:
        """Return the scheduler name.

        Returns:
            ``"Weighted Round Robin"``.
        """
        return "Weighted Round Robin"

    def get_metrics(self) -> Dict[str, Any]:
        """Return weighted round-robin scheduling metrics.

        Returns:
            Dictionary with task counts, weights, and failed-node count.
        """
        return {
            "scheduler": self.get_name(),
            "tasks_scheduled": self._tasks_scheduled,
            "tasks_completed": self._tasks_completed,
            "weights": dict(self._weights),
            "current_index": self._current_index,
            "failed_nodes": len(self._failed_nodes),
        }
