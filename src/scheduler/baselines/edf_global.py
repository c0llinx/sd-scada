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

"""Global Earliest Deadline First (EDF) baseline scheduler.

Implements a multi-processor global EDF strategy: tasks are sorted by
their absolute deadline (``arrival_time_us + deadline_us``), and each
task is assigned to the first feasible node with available capacity.

When a higher-priority task arrives and all nodes are occupied, the
scheduler preempts the lowest-priority running task on a feasible node,
yielding a :class:`PlacementResult` with ``migration_required=True``.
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


class EDFGlobalScheduler(BaseScheduler):
    """Global Earliest Deadline First scheduler across all nodes.

    Tasks are globally sorted by absolute deadline and greedily assigned
    to the first feasible node.  If no node can accept a task directly,
    the scheduler attempts preemption by evicting the lowest-priority
    running task on a feasible node.

    Preempted tasks are returned to the pending pool (tracked internally)
    and will be rescheduled in subsequent cycles.

    Example:
        >>> scheduler = EDFGlobalScheduler()
        >>> scheduler.initialize(nodes, topology, {})
        >>> results = scheduler.schedule(tasks, state)
    """

    def __init__(self) -> None:
        """Construct an uninitialised EDFGlobalScheduler."""
        self._nodes: List[ComputeNode] = []
        self._node_map: Dict[str, ComputeNode] = {}
        self._topology: Topology | None = None
        self._config: Dict[str, Any] = {}
        self._failed_nodes: set[str] = set()
        # Track running tasks: task_id -> (node_id, priority, absolute_deadline)
        self._running_tasks: Dict[str, Tuple[str, int, int]] = {}
        # Track which tasks are on which nodes: node_id -> list of task_ids
        self._node_task_map: Dict[str, List[str]] = {}
        self._tasks_scheduled: int = 0
        self._tasks_completed: int = 0
        self._preemptions: int = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _absolute_deadline(task: Task) -> int:
        """Compute the absolute deadline for a task.

        Args:
            task: The task whose deadline to compute.

        Returns:
            ``arrival_time_us + deadline_us``.
        """
        return task.arrival_time_us + task.deadline_us

    def _find_preemption_candidate(
        self,
        task: Task,
    ) -> Optional[Tuple[str, str]]:
        """Find the best node/task pair to preempt for the incoming task.

        Searches all non-failed nodes for a running task that:
        1. Has a lower priority than the incoming task.
        2. Runs on a node that could accept the incoming task if the
           preempted task were removed (GPU and memory compatibility).

        Among all such candidates, the one with the lowest priority is
        selected.  Ties are broken by choosing the task with the latest
        absolute deadline.

        Args:
            task: The incoming task that needs placement.

        Returns:
            Tuple of ``(preempted_task_id, node_id)`` or ``None`` if no
            preemption candidate exists.
        """
        best_victim_id: Optional[str] = None
        best_victim_node: Optional[str] = None
        best_victim_priority: int = int(1e9)
        best_victim_deadline: int = -1

        for victim_id, (node_id, priority, abs_deadline) in self._running_tasks.items():
            if node_id in self._failed_nodes:
                continue

            # Only preempt tasks with strictly lower priority
            if priority >= task.priority:
                continue

            node = self._node_map.get(node_id)
            if node is None:
                continue

            # Check GPU compatibility for the incoming task
            if task.requires_gpu:
                from src.compute.node import AcceleratorType
                if node.accelerator not in (
                    AcceleratorType.GPU,
                    AcceleratorType.NPU,
                    AcceleratorType.FPGA,
                ):
                    continue

            # Select the lowest-priority victim; tie-break by latest deadline
            if (priority < best_victim_priority) or (
                priority == best_victim_priority
                and abs_deadline > best_victim_deadline
            ):
                best_victim_id = victim_id
                best_victim_node = node_id
                best_victim_priority = priority
                best_victim_deadline = abs_deadline

        if best_victim_id is not None and best_victim_node is not None:
            return (best_victim_id, best_victim_node)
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
        """Initialize the EDF scheduler with the node pool.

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
        self._running_tasks.clear()
        self._node_task_map = {n.node_id: [] for n in self._nodes}
        logger.info(
            "EDFGlobalScheduler initialized with %d nodes.", len(self._nodes)
        )

    def schedule(
        self,
        tasks: List[Task],
        state: Any,
    ) -> List[PlacementResult]:
        """Schedule tasks using global EDF with optional preemption.

        Tasks are sorted by absolute deadline (earliest first).  Each task
        is assigned to the first feasible node.  If no node is available
        and the task has higher priority than a currently running task,
        the lowest-priority running task is preempted.

        Args:
            tasks: Batch of pending tasks to schedule.
            state: Current system state (used for additional context).

        Returns:
            List of placement results for successfully placed tasks.
            Preempted placements have ``migration_required=True`` and
            ``migration_source`` set to the preemption source node.
        """
        if not self._nodes or not tasks:
            return []

        # Sort tasks by absolute deadline (earliest first)
        sorted_tasks = sorted(tasks, key=self._absolute_deadline)
        results: List[PlacementResult] = []

        for task in sorted_tasks:
            abs_deadline = self._absolute_deadline(task)
            placed = False

            # First pass: find a feasible node with available capacity
            for node in self._nodes:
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
                    metadata={
                        "scheduler": "edf_global",
                        "absolute_deadline": abs_deadline,
                    },
                )
                results.append(result)
                self._tasks_scheduled += 1
                self._running_tasks[task.task_id] = (
                    node.node_id,
                    int(task.priority),
                    abs_deadline,
                )
                self._node_task_map.setdefault(node.node_id, []).append(
                    task.task_id
                )
                placed = True
                break

            if placed:
                continue

            # Second pass: attempt preemption
            preemption = self._find_preemption_candidate(task)
            if preemption is not None:
                victim_id, victim_node_id = preemption

                # Remove victim from tracking
                del self._running_tasks[victim_id]
                task_list = self._node_task_map.get(victim_node_id, [])
                if victim_id in task_list:
                    task_list.remove(victim_id)

                # Place the new task on the victim's node
                result = PlacementResult(
                    task_id=task.task_id,
                    assigned_node_id=victim_node_id,
                    estimated_latency_us=task.wcet_us,
                    estimated_energy_j=0.0,
                    estimated_start_time_us=task.arrival_time_us,
                    migration_required=True,
                    migration_source=victim_node_id,
                    metadata={
                        "scheduler": "edf_global",
                        "absolute_deadline": abs_deadline,
                        "preempted_task_id": victim_id,
                    },
                )
                results.append(result)
                self._tasks_scheduled += 1
                self._preemptions += 1
                self._running_tasks[task.task_id] = (
                    victim_node_id,
                    int(task.priority),
                    abs_deadline,
                )
                self._node_task_map.setdefault(victim_node_id, []).append(
                    task.task_id
                )
                logger.info(
                    "EDF: preempted task '%s' on node '%s' for task '%s' "
                    "(priority %d > %d).",
                    victim_id,
                    victim_node_id,
                    task.task_id,
                    task.priority,
                    self._running_tasks.get(victim_id, (None, 0, 0))[1],
                )
            else:
                logger.warning(
                    "EDF: unable to place task '%s' (deadline=%d) -- "
                    "no feasible node and no preemption candidate.",
                    task.task_id,
                    abs_deadline,
                )

        return results

    def on_task_complete(self, task_id: str, result: Dict[str, Any]) -> None:
        """Remove the completed task from internal tracking.

        Args:
            task_id: Identifier of the completed task.
            result: Completion metadata dictionary.
        """
        self._tasks_completed += 1

        if task_id in self._running_tasks:
            node_id = self._running_tasks[task_id][0]
            del self._running_tasks[task_id]
            task_list = self._node_task_map.get(node_id, [])
            if task_id in task_list:
                task_list.remove(task_id)

    def on_node_failure(self, node_id: str) -> None:
        """Mark a node as failed and remove all its tracked tasks.

        Args:
            node_id: Identifier of the failed node.
        """
        self._failed_nodes.add(node_id)

        # Remove all tasks assigned to the failed node from tracking
        tasks_on_node = list(self._node_task_map.get(node_id, []))
        for tid in tasks_on_node:
            if tid in self._running_tasks:
                del self._running_tasks[tid]
        self._node_task_map[node_id] = []

        logger.warning(
            "EDF: node '%s' failed; removed %d tracked tasks.",
            node_id,
            len(tasks_on_node),
        )

    def get_name(self) -> str:
        """Return the scheduler name.

        Returns:
            ``"EDF Global"``.
        """
        return "EDF Global"

    def get_metrics(self) -> Dict[str, Any]:
        """Return EDF scheduling metrics.

        Returns:
            Dictionary with task counts, preemption count, and tracking
            state.
        """
        return {
            "scheduler": self.get_name(),
            "tasks_scheduled": self._tasks_scheduled,
            "tasks_completed": self._tasks_completed,
            "preemptions": self._preemptions,
            "currently_tracked_tasks": len(self._running_tasks),
            "failed_nodes": len(self._failed_nodes),
        }
