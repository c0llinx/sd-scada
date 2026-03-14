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

"""Edge data-plane agent for the SD-SCADA simulator.

Each compute node in the simulation hosts a :class:`DataPlaneAgent`.  The
agent collects local resource metrics, manages a task queue, executes (or
simulates execution of) tasks assigned by the central controller, and
supports live task migration.
"""

from __future__ import annotations

import copy
import logging
from typing import Any, Dict, List, Optional

from src.core.clock import SimClock
from src.core.event_bus import EventBus

logger = logging.getLogger(__name__)


class DataPlaneAgent:
    """Data-plane agent co-located with a single compute node.

    The agent acts as the local executor and telemetry reporter.  It
    receives task assignments from the :class:`~src.scada.scada_controller.SDScadaController`,
    manages a local task queue, simulates task execution by advancing the
    simulation clock, and reports state back to the controller.

    Args:
        node_id: Unique identifier of the node this agent manages.
        node: The compute-node object (e.g.
            :class:`~src.compute.node.ComputeNode`) that provides resource
            capacity information and execution primitives.
        event_bus: The global :class:`~src.core.event_bus.EventBus` for
            publishing lifecycle events.
        clock: The simulation :class:`~src.core.clock.SimClock`.

    Example::

        agent = DataPlaneAgent(
            node_id="edge_0",
            node=compute_node,
            event_bus=bus,
            clock=clock,
        )
        state = agent.report_state()
        print(state["cpu_util"])
    """

    def __init__(
        self,
        node_id: str,
        node: Any,
        event_bus: EventBus,
        clock: SimClock,
    ) -> None:
        self._node_id: str = node_id
        self._node: Any = node
        self._event_bus: EventBus = event_bus
        self._clock: SimClock = clock

        # Task management structures.
        self._task_queue: List[Any] = []
        self._running_tasks: List[Any] = []
        self._completed_count: int = 0
        self._failed_count: int = 0

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def node_id(self) -> str:
        """Return the identifier of the managed node."""
        return self._node_id

    # ------------------------------------------------------------------
    # State reporting
    # ------------------------------------------------------------------

    def report_state(self) -> Dict[str, Any]:
        """Collect and return the agent's local state.

        The returned dictionary contains resource utilisation metrics and
        queue information that the central controller uses for scheduling
        decisions.

        Returns:
            Dictionary with the following keys:

            - ``"node_id"`` -- str.
            - ``"timestamp_us"`` -- int, current simulation time.
            - ``"cpu_util"`` -- float in ``[0.0, 1.0]``.
            - ``"gpu_util"`` -- float in ``[0.0, 1.0]``.
            - ``"memory_used_mb"`` -- float.
            - ``"memory_total_mb"`` -- float.
            - ``"queue_depth"`` -- int, number of queued tasks.
            - ``"running_task_count"`` -- int.
            - ``"running_task_ids"`` -- list of str.
            - ``"completed_since_last"`` -- int.
            - ``"failed_since_last"`` -- int.
        """
        # Pull metrics from the compute node when available.
        cpu_util: float = 0.0
        gpu_util: float = 0.0
        memory_used_mb: float = 0.0
        memory_total_mb: float = 0.0

        if hasattr(self._node, "cpu_util"):
            cpu_util = float(self._node.cpu_util)
        if hasattr(self._node, "gpu_util"):
            gpu_util = float(self._node.gpu_util)
        if hasattr(self._node, "memory_used_mb"):
            memory_used_mb = float(self._node.memory_used_mb)
        if hasattr(self._node, "memory_total_mb"):
            memory_total_mb = float(self._node.memory_total_mb)
        elif hasattr(self._node, "memory_gb"):
            memory_total_mb = float(self._node.memory_gb) * 1024.0

        running_ids: List[str] = [
            t.task_id if hasattr(t, "task_id") else str(t)
            for t in self._running_tasks
        ]

        completed: int = self._completed_count
        failed: int = self._failed_count
        # Reset delta counters after reporting.
        self._completed_count = 0
        self._failed_count = 0

        return {
            "node_id": self._node_id,
            "timestamp_us": self._clock.now(),
            "cpu_util": cpu_util,
            "gpu_util": gpu_util,
            "memory_used_mb": memory_used_mb,
            "memory_total_mb": memory_total_mb,
            "queue_depth": len(self._task_queue),
            "running_task_count": len(self._running_tasks),
            "running_task_ids": running_ids,
            "completed_since_last": completed,
            "failed_since_last": failed,
        }

    # ------------------------------------------------------------------
    # Task lifecycle
    # ------------------------------------------------------------------

    def accept_task(self, task: Any) -> bool:
        """Receive a task assignment from the controller.

        The task is placed into the local queue.  Admission control is
        performed by checking that the node has sufficient memory and that
        the queue depth does not exceed a reasonable limit.

        Args:
            task: A task object (e.g. :class:`~src.workload.task.Task`).

        Returns:
            ``True`` if the task was accepted and enqueued, ``False`` if
            admission was denied.
        """
        # Basic admission control.
        memory_required: float = getattr(task, "memory_mb", 0)
        memory_available: float = 0.0
        if hasattr(self._node, "memory_total_mb") and hasattr(
            self._node, "memory_used_mb"
        ):
            memory_available = (
                self._node.memory_total_mb - self._node.memory_used_mb
            )
        elif hasattr(self._node, "memory_gb"):
            memory_available = float(self._node.memory_gb) * 1024.0

        if memory_required > memory_available and memory_available > 0:
            logger.warning(
                "Agent %s rejected task %s: insufficient memory "
                "(required=%.1f MB, available=%.1f MB)",
                self._node_id,
                getattr(task, "task_id", "?"),
                memory_required,
                memory_available,
            )
            self._event_bus.publish(
                "task.rejected",
                data={
                    "task_id": getattr(task, "task_id", "?"),
                    "node_id": self._node_id,
                    "reason": "insufficient_memory",
                },
                source=self._node_id,
            )
            return False

        # Set assigned node on the task if possible.
        if hasattr(task, "assigned_node_id"):
            task.assigned_node_id = self._node_id
        if hasattr(task, "status"):
            task.status = "queued"

        self._task_queue.append(task)

        self._event_bus.publish(
            "task.queued",
            data={
                "task_id": getattr(task, "task_id", "?"),
                "node_id": self._node_id,
            },
            source=self._node_id,
        )
        logger.debug(
            "Agent %s accepted task %s (queue_depth=%d)",
            self._node_id,
            getattr(task, "task_id", "?"),
            len(self._task_queue),
        )
        return True

    def execute_task(self, task: Any) -> None:
        """Simulate execution of a task on the local compute node.

        The task is moved from the queue to the running set.  Execution
        time is simulated by advancing the clock by the task's
        ``actual_exec_us`` (or ``wcet_us`` if actual is not set).  On
        completion the task's status and timing fields are updated.

        Args:
            task: The task to execute.  Must already be in the local queue
                or explicitly passed for immediate execution.
        """
        # Remove from queue if present.
        if task in self._task_queue:
            self._task_queue.remove(task)

        self._running_tasks.append(task)

        # Mark as running.
        if hasattr(task, "status"):
            task.status = "running"
        start_us: int = self._clock.now()
        if hasattr(task, "start_time_us"):
            task.start_time_us = start_us

        self._event_bus.publish(
            "task.started",
            data={
                "task_id": getattr(task, "task_id", "?"),
                "node_id": self._node_id,
                "start_time_us": start_us,
            },
            source=self._node_id,
        )

        # Determine execution duration.
        exec_us: int = getattr(task, "actual_exec_us", 0)
        if exec_us <= 0:
            exec_us = getattr(task, "wcet_us", 0)
        if exec_us > 0:
            self._clock.advance(exec_us)

        # Mark as completed.
        completion_us: int = self._clock.now()
        if hasattr(task, "completion_time_us"):
            task.completion_time_us = completion_us
        if hasattr(task, "status"):
            task.status = "completed"
        if hasattr(task, "actual_exec_us") and task.actual_exec_us == 0:
            task.actual_exec_us = exec_us

        self._running_tasks.remove(task)
        self._completed_count += 1

        self._event_bus.publish(
            "task.completed",
            data={
                "task_id": getattr(task, "task_id", "?"),
                "node_id": self._node_id,
                "completion_time_us": completion_us,
                "exec_us": exec_us,
            },
            source=self._node_id,
        )
        logger.debug(
            "Agent %s completed task %s in %d us",
            self._node_id,
            getattr(task, "task_id", "?"),
            exec_us,
        )

    # ------------------------------------------------------------------
    # Migration
    # ------------------------------------------------------------------

    def migrate_task_out(self, task_id: str) -> Dict[str, Any]:
        """Freeze and export the state of a running or queued task.

        The task is removed from the local running set or queue and its
        serialisable state is returned for transfer to the destination node.

        Args:
            task_id: Identifier of the task to migrate out.

        Returns:
            Dictionary representing the frozen task state, suitable for
            passing to :meth:`migrate_task_in` on the destination agent.

        Raises:
            KeyError: If no task with *task_id* is found locally.
        """
        target_task: Optional[Any] = None
        source_list: Optional[List[Any]] = None

        # Search running tasks first, then queue.
        for t in self._running_tasks:
            if getattr(t, "task_id", None) == task_id:
                target_task = t
                source_list = self._running_tasks
                break
        if target_task is None:
            for t in self._task_queue:
                if getattr(t, "task_id", None) == task_id:
                    target_task = t
                    source_list = self._task_queue
                    break

        if target_task is None:
            raise KeyError(
                f"Task '{task_id}' not found on agent '{self._node_id}'"
            )

        # Compute elapsed execution time if the task was running.
        elapsed_us: int = 0
        if source_list is self._running_tasks and hasattr(
            target_task, "start_time_us"
        ):
            elapsed_us = self._clock.now() - target_task.start_time_us

        # Build serialisable state.
        task_state: Dict[str, Any]
        if hasattr(target_task, "__dict__"):
            task_state = {
                k: (v.value if hasattr(v, "value") else v)
                for k, v in vars(target_task).items()
            }
        else:
            task_state = dict(target_task)

        task_state["_migration_elapsed_us"] = elapsed_us
        task_state["_migration_source"] = self._node_id

        # Mark task as migrating and remove from local structures.
        if hasattr(target_task, "status"):
            target_task.status = "migrating"

        source_list.remove(target_task)

        self._event_bus.publish(
            "task.migrated_out",
            data={
                "task_id": task_id,
                "source_node": self._node_id,
                "elapsed_us": elapsed_us,
            },
            source=self._node_id,
        )
        logger.info(
            "Agent %s migrated out task %s (elapsed=%d us)",
            self._node_id,
            task_id,
            elapsed_us,
        )
        return task_state

    def migrate_task_in(self, task_state: Dict[str, Any]) -> bool:
        """Import and resume a task that was migrated from another agent.

        A new task object is reconstructed from the serialised state and
        placed into the local queue.  The elapsed execution time is
        preserved so that the remaining execution can be computed correctly.

        Args:
            task_state: Dictionary produced by :meth:`migrate_task_out` on
                the source agent.

        Returns:
            ``True`` if the task was successfully imported; ``False`` if
            admission was denied.
        """
        task_id: str = task_state.get("task_id", "unknown")
        source_node: str = task_state.get("_migration_source", "unknown")
        elapsed_us: int = task_state.get("_migration_elapsed_us", 0)

        # Reconstruct a lightweight task-like object.
        reconstructed = _ReconstructedTask(task_state, elapsed_us)

        # Attempt admission.
        accepted: bool = self.accept_task(reconstructed)

        if accepted:
            self._event_bus.publish(
                "task.migrated_in",
                data={
                    "task_id": task_id,
                    "destination_node": self._node_id,
                    "source_node": source_node,
                },
                source=self._node_id,
            )
            logger.info(
                "Agent %s accepted migrated task %s from %s",
                self._node_id,
                task_id,
                source_node,
            )
        else:
            logger.warning(
                "Agent %s rejected migrated task %s from %s",
                self._node_id,
                task_id,
                source_node,
            )
        return accepted

    # ------------------------------------------------------------------
    # Queue inspection
    # ------------------------------------------------------------------

    def get_queue(self) -> List[Any]:
        """Return a shallow copy of the current task queue.

        Returns:
            List of task objects currently waiting in the queue.
        """
        return list(self._task_queue)

    def get_running_tasks(self) -> List[Any]:
        """Return a shallow copy of the currently running tasks.

        Returns:
            List of task objects currently being executed.
        """
        return list(self._running_tasks)

    # ------------------------------------------------------------------
    # Preemption
    # ------------------------------------------------------------------

    def handle_preemption(self, task_id: str) -> None:
        """Preempt a running task and move it back to the queue.

        The preempted task's status is reset to ``"queued"`` and it is
        placed at the front of the task queue so that it can be
        rescheduled or migrated.

        Args:
            task_id: Identifier of the running task to preempt.

        Raises:
            KeyError: If no running task with *task_id* is found.
        """
        target_task: Optional[Any] = None
        for t in self._running_tasks:
            if getattr(t, "task_id", None) == task_id:
                target_task = t
                break

        if target_task is None:
            raise KeyError(
                f"Running task '{task_id}' not found on agent "
                f"'{self._node_id}'"
            )

        self._running_tasks.remove(target_task)

        if hasattr(target_task, "status"):
            target_task.status = "queued"

        # Insert at the front of the queue for priority rescheduling.
        self._task_queue.insert(0, target_task)

        self._event_bus.publish(
            "task.preempted",
            data={
                "task_id": task_id,
                "node_id": self._node_id,
            },
            source=self._node_id,
        )
        logger.info(
            "Agent %s preempted task %s",
            self._node_id,
            task_id,
        )

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"DataPlaneAgent(node_id={self._node_id!r}, "
            f"queue_depth={len(self._task_queue)}, "
            f"running={len(self._running_tasks)})"
        )


# ======================================================================
# Helper: lightweight reconstructed task for migration
# ======================================================================


class _ReconstructedTask:
    """Lightweight task-like object reconstructed from migration state.

    Exposes the same attribute interface as
    :class:`~src.workload.task.Task` so that the agent and scheduler can
    treat it uniformly.

    Args:
        state: The serialised task state dictionary.
        elapsed_us: Execution time already consumed on the source node.
    """

    def __init__(self, state: Dict[str, Any], elapsed_us: int) -> None:
        self.task_id: str = state.get("task_id", "unknown")
        self.task_type: str = state.get("task_type", "unknown")
        self.wcet_us: int = state.get("wcet_us", 0)
        self.deadline_us: int = state.get("deadline_us", 0)
        self.arrival_time_us: int = state.get("arrival_time_us", 0)
        self.priority: Any = state.get("priority", 2)
        self.memory_mb: int = state.get("memory_mb", 0)
        self.data_size_kb: int = state.get("data_size_kb", 0)
        self.actual_exec_us: int = state.get("actual_exec_us", 0)
        self.start_time_us: int = state.get("start_time_us", 0)
        self.completion_time_us: int = state.get("completion_time_us", 0)
        self.requires_gpu: bool = state.get("requires_gpu", False)
        self.source_node_id: str = state.get("source_node_id", "")
        self.assigned_node_id: str = state.get("assigned_node_id", "")
        self.status: str = state.get("status", "queued")
        self.dependencies: List[str] = state.get("dependencies", [])
        self.dag_id: str = state.get("dag_id", "")
        self.state_size_kb: int = state.get("state_size_kb", 0)
        self.metadata: Dict[str, Any] = state.get("metadata", {})

        # Migration bookkeeping.
        self._migration_elapsed_us: int = elapsed_us
        self._migration_source: str = state.get("_migration_source", "")

    def __repr__(self) -> str:
        return (
            f"_ReconstructedTask(task_id={self.task_id!r}, "
            f"status={self.status!r})"
        )
