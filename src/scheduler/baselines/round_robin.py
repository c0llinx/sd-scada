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

"""Round-robin baseline scheduler.

Cycles through nodes in a fixed order, assigning one task per node before
advancing the pointer.  No load awareness or intelligence -- purely
rotational placement.  Failed nodes are skipped.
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


class RoundRobinScheduler(BaseScheduler):
    """Simple round-robin task placement across all available nodes.

    The scheduler maintains an internal index counter that advances by one
    after each placement.  When a node is failed (tracked via
    :meth:`on_node_failure`), it is skipped in the rotation.

    This is the simplest possible baseline and serves as a lower bound
    for scheduling quality.

    Example:
        >>> scheduler = RoundRobinScheduler()
        >>> scheduler.initialize(nodes, topology, {})
        >>> results = scheduler.schedule(tasks, state)
    """

    def __init__(self) -> None:
        """Construct an uninitialised RoundRobinScheduler."""
        self._nodes: List[ComputeNode] = []
        self._topology: Topology | None = None
        self._config: Dict[str, Any] = {}
        self._current_index: int = 0
        self._failed_nodes: set[str] = set()
        self._tasks_scheduled: int = 0
        self._tasks_completed: int = 0
        self._tasks_failed: int = 0

    # ------------------------------------------------------------------
    # BaseScheduler interface
    # ------------------------------------------------------------------

    def initialize(
        self,
        nodes: List[ComputeNode],
        topology: Topology,
        config: Dict[str, Any],
    ) -> None:
        """Initialize the scheduler with the node pool and topology.

        Args:
            nodes: List of all compute nodes in the system.
            topology: Network topology with precomputed paths.
            config: Configuration dictionary (unused by round-robin).
        """
        self._nodes = list(nodes)
        self._topology = topology
        self._config = config
        self._current_index = 0
        self._failed_nodes.clear()
        logger.info(
            "RoundRobinScheduler initialized with %d nodes.", len(self._nodes)
        )

    def schedule(
        self,
        tasks: List[Task],
        state: Any,
    ) -> List[PlacementResult]:
        """Assign each task to the next node in round-robin order.

        Failed nodes are skipped.  If a full rotation finds no viable node
        for a given task, that task is left unplaced.

        Args:
            tasks: Batch of pending tasks to schedule.
            state: Current system state (unused by round-robin).

        Returns:
            List of placement results for successfully placed tasks.
        """
        if not self._nodes:
            return []

        results: List[PlacementResult] = []
        num_nodes = len(self._nodes)

        for task in tasks:
            placed = False
            attempts = 0

            while attempts < num_nodes:
                node = self._nodes[self._current_index % num_nodes]
                self._current_index = (self._current_index + 1) % num_nodes
                attempts += 1

                if node.node_id in self._failed_nodes:
                    continue

                if not node.can_accept_task(task):
                    continue

                result = PlacementResult(
                    task_id=task.task_id,
                    assigned_node_id=node.node_id,
                    estimated_latency_us=task.wcet_us,
                    estimated_energy_j=0.0,
                    estimated_start_time_us=task.arrival_time_us,
                    metadata={"scheduler": "round_robin"},
                )
                results.append(result)
                self._tasks_scheduled += 1
                placed = True
                break

            if not placed:
                logger.warning(
                    "RoundRobin: unable to place task '%s' -- no feasible node.",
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
        """Mark a node as failed so it is skipped in future rotations.

        Args:
            node_id: Identifier of the failed node.
        """
        self._failed_nodes.add(node_id)
        logger.warning(
            "RoundRobin: node '%s' marked as failed; will be skipped.", node_id
        )

    def get_name(self) -> str:
        """Return the scheduler name.

        Returns:
            ``"Round Robin"``.
        """
        return "Round Robin"

    def get_metrics(self) -> Dict[str, Any]:
        """Return round-robin scheduling metrics.

        Returns:
            Dictionary with task counts and current rotation index.
        """
        return {
            "scheduler": self.get_name(),
            "tasks_scheduled": self._tasks_scheduled,
            "tasks_completed": self._tasks_completed,
            "tasks_failed": self._tasks_failed,
            "current_index": self._current_index,
            "failed_nodes": len(self._failed_nodes),
        }
