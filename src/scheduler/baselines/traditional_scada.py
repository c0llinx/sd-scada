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

"""Traditional SCADA baseline scheduler.

Models legacy fixed-polling SCADA behaviour where:

* All tasks are routed to centralised cloud nodes for processing.
* A fixed polling interval of 1 second (1,000,000 us) governs when new
  data is consumed.
* Tasks are processed in strict FIFO order on the cloud node(s).
* There is no dynamic redistribution, no edge/fog offloading, and no
  adaptation to load changes.

This baseline represents the "before SD-SCADA" world and is intended to
highlight the improvements achieved by software-defined scheduling.
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Any, Deque, Dict, List, Optional, TYPE_CHECKING

from src.scheduler.base_scheduler import BaseScheduler
from src.scheduler.common.placement_result import PlacementResult

if TYPE_CHECKING:
    from src.compute.node import ComputeNode
    from src.network.topology import Topology
    from src.workload.task import Task

logger = logging.getLogger(__name__)

# Fixed polling interval in microseconds (1 second).
_DEFAULT_POLLING_INTERVAL_US: int = 1_000_000


class TraditionalScadaScheduler(BaseScheduler):
    """Legacy centralised SCADA scheduler with fixed-polling semantics.

    All tasks are directed to cloud-tier nodes in a simple FIFO queue.
    If multiple cloud nodes exist, tasks are distributed round-robin among
    them.  No tasks are offloaded to edge or fog nodes.

    The polling interval controls the minimum spacing between task
    dispatches, simulating the scan-cycle delay of a traditional PLC-based
    SCADA system.

    Configuration keys:

    * ``polling_interval_us`` (int): Fixed polling interval in
      microseconds.  Default 1,000,000 (1 s).

    Example:
        >>> scheduler = TraditionalScadaScheduler()
        >>> scheduler.initialize(nodes, topology, {})
        >>> results = scheduler.schedule(tasks, state)
    """

    def __init__(self) -> None:
        """Construct an uninitialised TraditionalScadaScheduler."""
        self._nodes: List[ComputeNode] = []
        self._cloud_nodes: List[ComputeNode] = []
        self._cloud_node_ids: List[str] = []
        self._node_map: Dict[str, ComputeNode] = {}
        self._topology: Topology | None = None
        self._config: Dict[str, Any] = {}
        self._failed_nodes: set[str] = set()

        # Polling configuration
        self._polling_interval_us: int = _DEFAULT_POLLING_INTERVAL_US
        self._last_poll_time_us: int = 0

        # FIFO queues per cloud node
        self._fifo_queues: Dict[str, Deque[str]] = {}
        self._rr_index: int = 0

        # Metrics
        self._tasks_scheduled: int = 0
        self._tasks_completed: int = 0
        self._tasks_deferred: int = 0
        self._total_queuing_delay_us: int = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _select_cloud_node(self, task: Task) -> Optional[ComputeNode]:
        """Select the next cloud node in round-robin order.

        Only cloud nodes that are not failed and can accept the task are
        considered.

        Args:
            task: The task to be placed.

        Returns:
            A cloud :class:`ComputeNode`, or ``None`` if no cloud node can
            accept the task.
        """
        if not self._cloud_nodes:
            return None

        num_cloud = len(self._cloud_nodes)
        for offset in range(num_cloud):
            idx = (self._rr_index + offset) % num_cloud
            node = self._cloud_nodes[idx]
            if node.node_id in self._failed_nodes:
                continue
            if not node.can_accept_task(task):
                continue
            self._rr_index = (idx + 1) % num_cloud
            return node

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
        """Initialize the traditional SCADA scheduler.

        Identifies cloud nodes from the pool and sets up FIFO queues.

        Args:
            nodes: List of all compute nodes.
            topology: Network topology with precomputed paths.
            config: Configuration dictionary.  Recognised keys:

                * ``polling_interval_us`` (int): Polling interval.
        """
        from src.compute.node import NodeType

        self._nodes = list(nodes)
        self._node_map = {n.node_id: n for n in self._nodes}
        self._topology = topology
        self._config = config
        self._failed_nodes.clear()

        self._polling_interval_us = int(
            config.get("polling_interval_us", _DEFAULT_POLLING_INTERVAL_US)
        )

        # Identify cloud nodes
        self._cloud_nodes = [
            n for n in self._nodes if n.node_type == NodeType.CLOUD
        ]
        self._cloud_node_ids = [n.node_id for n in self._cloud_nodes]

        # Fallback: if no cloud nodes exist, use all nodes (degenerate case)
        if not self._cloud_nodes:
            logger.warning(
                "TraditionalSCADA: no cloud nodes found; "
                "falling back to all nodes."
            )
            self._cloud_nodes = list(self._nodes)
            self._cloud_node_ids = [n.node_id for n in self._cloud_nodes]

        self._fifo_queues = {nid: deque() for nid in self._cloud_node_ids}
        self._rr_index = 0
        self._last_poll_time_us = 0

        # Reset metrics
        self._tasks_scheduled = 0
        self._tasks_completed = 0
        self._tasks_deferred = 0
        self._total_queuing_delay_us = 0

        logger.info(
            "TraditionalScadaScheduler initialized: %d cloud nodes, "
            "polling_interval=%d us.",
            len(self._cloud_nodes),
            self._polling_interval_us,
        )

    def schedule(
        self,
        tasks: List[Task],
        state: Any,
    ) -> List[PlacementResult]:
        """Route all tasks to cloud nodes in FIFO order.

        Tasks are dispatched only at polling boundaries.  The scheduler
        computes the next available polling slot for each task and adds
        the corresponding queuing delay to the estimated start time.

        Args:
            tasks: Batch of pending tasks to schedule.
            state: Current system state (mostly unused -- centralised
                processing ignores edge/fog state).

        Returns:
            List of placement results for successfully placed tasks.
        """
        if not self._cloud_nodes or not tasks:
            return []

        results: List[PlacementResult] = []

        # Sort tasks in FIFO order by arrival time
        sorted_tasks = sorted(tasks, key=lambda t: t.arrival_time_us)

        for task in sorted_tasks:
            # Compute the next polling boundary at or after the task's arrival
            if task.arrival_time_us <= self._last_poll_time_us:
                poll_time = self._last_poll_time_us + self._polling_interval_us
            else:
                # Align to the next polling boundary
                elapsed = task.arrival_time_us - self._last_poll_time_us
                polls_needed = (elapsed // self._polling_interval_us) + 1
                poll_time = (
                    self._last_poll_time_us
                    + polls_needed * self._polling_interval_us
                )

            queuing_delay_us = max(0, poll_time - task.arrival_time_us)

            # Select a cloud node
            cloud_node = self._select_cloud_node(task)
            if cloud_node is None:
                logger.warning(
                    "TraditionalSCADA: unable to place task '%s' -- "
                    "all cloud nodes at capacity or failed.",
                    task.task_id,
                )
                self._tasks_deferred += 1
                continue

            # Update last poll time
            self._last_poll_time_us = poll_time

            # Add to FIFO queue tracking
            queue = self._fifo_queues.get(cloud_node.node_id)
            if queue is not None:
                queue.append(task.task_id)

            estimated_start = poll_time
            estimated_latency = queuing_delay_us + task.wcet_us

            result = PlacementResult(
                task_id=task.task_id,
                assigned_node_id=cloud_node.node_id,
                estimated_latency_us=estimated_latency,
                estimated_energy_j=0.0,
                estimated_start_time_us=estimated_start,
                metadata={
                    "scheduler": "traditional_scada",
                    "queuing_delay_us": queuing_delay_us,
                    "poll_time_us": poll_time,
                },
            )
            results.append(result)
            self._tasks_scheduled += 1
            self._total_queuing_delay_us += queuing_delay_us

        return results

    def on_task_complete(self, task_id: str, result: Dict[str, Any]) -> None:
        """Remove the completed task from FIFO queue tracking.

        Args:
            task_id: Identifier of the completed task.
            result: Completion metadata dictionary.
        """
        self._tasks_completed += 1

        # Remove from FIFO queues
        for queue in self._fifo_queues.values():
            if task_id in queue:
                queue.remove(task_id)
                break

    def on_node_failure(self, node_id: str) -> None:
        """Mark a cloud node as failed.

        Args:
            node_id: Identifier of the failed node.
        """
        self._failed_nodes.add(node_id)
        logger.warning(
            "TraditionalSCADA: node '%s' failed.", node_id
        )

    def get_name(self) -> str:
        """Return the scheduler name.

        Returns:
            ``"Traditional SCADA"``.
        """
        return "Traditional SCADA"

    def get_metrics(self) -> Dict[str, Any]:
        """Return traditional SCADA scheduling metrics.

        Returns:
            Dictionary with task counts, queuing statistics, cloud node
            count, and polling interval.
        """
        avg_queuing = 0.0
        if self._tasks_scheduled > 0:
            avg_queuing = self._total_queuing_delay_us / self._tasks_scheduled

        queue_depths = {
            nid: len(q) for nid, q in self._fifo_queues.items()
        }

        return {
            "scheduler": self.get_name(),
            "tasks_scheduled": self._tasks_scheduled,
            "tasks_completed": self._tasks_completed,
            "tasks_deferred": self._tasks_deferred,
            "polling_interval_us": self._polling_interval_us,
            "cloud_nodes": len(self._cloud_nodes),
            "avg_queuing_delay_us": avg_queuing,
            "total_queuing_delay_us": self._total_queuing_delay_us,
            "fifo_queue_depths": queue_depths,
            "failed_nodes": len(self._failed_nodes),
        }
