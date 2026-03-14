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

"""Least-loaded baseline scheduler.

Places each task on the node with the lowest current CPU utilization,
breaking ties by queue depth.  Nodes that lack required resources (GPU,
memory) are filtered out before selection.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

from src.scheduler.base_scheduler import BaseScheduler
from src.scheduler.common.placement_result import PlacementResult

if TYPE_CHECKING:
    from src.compute.node import ComputeNode
    from src.network.topology import Topology
    from src.workload.task import Task

logger = logging.getLogger(__name__)


class LeastLoadedScheduler(BaseScheduler):
    """Place tasks on the least-loaded feasible node.

    For each task the scheduler:

    1. Filters nodes by resource feasibility (``can_accept_task``), GPU
       requirement, and failure status.
    2. Queries the current CPU utilization from the system state.
    3. Selects the node with the lowest CPU utilization.
    4. Breaks ties by choosing the node with the smallest queue depth.

    This is a standard load-balancing heuristic.

    Example:
        >>> scheduler = LeastLoadedScheduler()
        >>> scheduler.initialize(nodes, topology, {})
        >>> results = scheduler.schedule(tasks, state)
    """

    def __init__(self) -> None:
        """Construct an uninitialised LeastLoadedScheduler."""
        self._nodes: List[ComputeNode] = []
        self._node_map: Dict[str, ComputeNode] = {}
        self._topology: Topology | None = None
        self._config: Dict[str, Any] = {}
        self._failed_nodes: set[str] = set()
        self._tasks_scheduled: int = 0
        self._tasks_completed: int = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_node_states(state: Any) -> Dict[str, Dict[str, Any]]:
        """Extract node-state dictionary from the state object.

        Supports both a ``SystemState``-style object with a ``node_states``
        attribute and a :class:`StateStore` with ``get_all_node_states()``.

        Args:
            state: The system state object passed to :meth:`schedule`.

        Returns:
            Dictionary mapping node IDs to their state dictionaries.
        """
        if hasattr(state, "node_states"):
            return state.node_states
        if hasattr(state, "get_all_node_states"):
            return state.get_all_node_states()
        return {}

    def _get_node_utilization(
        self,
        node: ComputeNode,
        node_states: Dict[str, Dict[str, Any]],
    ) -> Tuple[float, int]:
        """Return ``(cpu_utilization, queue_depth)`` for a node.

        Prefers data from the state snapshot; falls back to the node
        object's own properties.

        Args:
            node: The compute node to query.
            node_states: State dictionary from the system state.

        Returns:
            Tuple of (cpu_utilization, queue_depth).
        """
        ns = node_states.get(node.node_id, {})
        cpu_util = ns.get("cpu_utilization", node.cpu_utilization)
        queue_depth = ns.get("queue_depth", node.queue_depth)
        return float(cpu_util), int(queue_depth)

    # ------------------------------------------------------------------
    # BaseScheduler interface
    # ------------------------------------------------------------------

    def initialize(
        self,
        nodes: List[ComputeNode],
        topology: Topology,
        config: Dict[str, Any],
    ) -> None:
        """Initialize with the node pool.

        Args:
            nodes: List of all compute nodes.
            topology: Network topology with precomputed paths.
            config: Configuration dictionary (unused).
        """
        self._nodes = list(nodes)
        self._node_map = {n.node_id: n for n in self._nodes}
        self._topology = topology
        self._config = config
        self._failed_nodes.clear()
        logger.info(
            "LeastLoadedScheduler initialized with %d nodes.", len(self._nodes)
        )

    def schedule(
        self,
        tasks: List[Task],
        state: Any,
    ) -> List[PlacementResult]:
        """Place each task on the least-loaded feasible node.

        Args:
            tasks: Batch of pending tasks to schedule.
            state: Current system state providing node utilization data.

        Returns:
            List of placement results for successfully placed tasks.
        """
        if not self._nodes:
            return []

        node_states = self._extract_node_states(state)
        results: List[PlacementResult] = []

        for task in tasks:
            best_node: Optional[ComputeNode] = None
            best_cpu: float = float("inf")
            best_queue: int = int(1e9)

            for node in self._nodes:
                # Skip failed nodes
                if node.node_id in self._failed_nodes:
                    continue

                # Resource feasibility check
                if not node.can_accept_task(task):
                    continue

                cpu_util, queue_depth = self._get_node_utilization(
                    node, node_states
                )

                # Select by lowest CPU utilization, tie-break by queue depth
                if (cpu_util < best_cpu) or (
                    cpu_util == best_cpu and queue_depth < best_queue
                ):
                    best_cpu = cpu_util
                    best_queue = queue_depth
                    best_node = node

            if best_node is not None:
                result = PlacementResult(
                    task_id=task.task_id,
                    assigned_node_id=best_node.node_id,
                    estimated_latency_us=task.wcet_us,
                    estimated_energy_j=0.0,
                    estimated_start_time_us=task.arrival_time_us,
                    metadata={
                        "scheduler": "least_loaded",
                        "selected_cpu_util": best_cpu,
                        "selected_queue_depth": best_queue,
                    },
                )
                results.append(result)
                self._tasks_scheduled += 1
            else:
                logger.warning(
                    "LeastLoaded: unable to place task '%s' -- no feasible node.",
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
        """Mark a node as failed so it is excluded from selection.

        Args:
            node_id: Identifier of the failed node.
        """
        self._failed_nodes.add(node_id)
        logger.warning(
            "LeastLoaded: node '%s' marked as failed.", node_id
        )

    def get_name(self) -> str:
        """Return the scheduler name.

        Returns:
            ``"Least Loaded"``.
        """
        return "Least Loaded"

    def get_metrics(self) -> Dict[str, Any]:
        """Return least-loaded scheduling metrics.

        Returns:
            Dictionary with task counts and failed-node count.
        """
        return {
            "scheduler": self.get_name(),
            "tasks_scheduled": self._tasks_scheduled,
            "tasks_completed": self._tasks_completed,
            "failed_nodes": len(self._failed_nodes),
        }
