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

"""SimPy-based compute execution simulation for SD-SCADA.

Models per-node CPU and GPU resources using SimPy PreemptiveResource objects.
Supports task execution with sampled execution times, preemption for higher-
priority tasks, node failure/recovery, and task migration between nodes.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, Dict, Generator, List, Optional, Set, TYPE_CHECKING

import numpy as np
import simpy

from src.workload.task import Task, TaskPriority, TaskStatus

if TYPE_CHECKING:
    from src.compute.node import ComputeNode

logger = logging.getLogger("sd_scada.simulation.compute")


class _NodeSimState:
    """Internal per-node simulation state.

    Wraps SimPy resources for CPU and GPU capacity, tracks running tasks,
    and maintains utilization counters.

    Args:
        env: The SimPy environment.
        node: The :class:`ComputeNode` model this state is attached to.
    """

    def __init__(
        self,
        env: simpy.Environment,
        node: "ComputeNode",
    ) -> None:
        self.env: simpy.Environment = env
        self.node: "ComputeNode" = node

        # PreemptiveResource allows higher-priority tasks to preempt lower
        # priority ones, matching real-time scheduling semantics.
        self.cpu_resource: simpy.PreemptiveResource = simpy.PreemptiveResource(
            env, capacity=max(1, node.cpu_cores),
        )

        # GPU resource (separate from CPU).
        gpu_slots = 1  # default: one GPU slot
        if node.gpu_tflops > 0:
            # More powerful GPUs can handle more concurrent tasks.
            gpu_slots = max(1, int(node.gpu_tflops / 10.0))
        self.gpu_resource: simpy.PreemptiveResource = simpy.PreemptiveResource(
            env, capacity=gpu_slots,
        )

        # Active task tracking.
        self.running_tasks: Dict[str, simpy.events.Process] = {}
        self.running_task_objects: Dict[str, Task] = {}

        # Counters.
        self.tasks_completed: int = 0
        self.tasks_failed: int = 0

        # Utilization sample history.
        self.utilization_samples: List[Dict[str, float]] = []
        self.queue_depth_samples: List[int] = []

        # Node health.
        self.is_failed: bool = False


class SimCompute:
    """SimPy-based compute execution simulator for SD-SCADA.

    Manages per-node CPU and GPU resources as SimPy PreemptiveResource
    objects. Tasks are executed as SimPy processes with sampled execution
    times drawn uniformly from ``[wcet * 0.5, wcet]``. Higher-priority
    tasks can preempt lower-priority ones.

    Args:
        env: The SimPy environment.
        nodes: List of all compute nodes in the system.
        config: Compute configuration dictionary.
        rng: NumPy random number generator for reproducibility.

    Example:
        >>> import simpy
        >>> env = simpy.Environment()
        >>> compute = SimCompute(env, nodes, config={}, rng=np.random.default_rng(42))
        >>> event = compute.execute_task(task, "edge_0")
    """

    def __init__(
        self,
        env: simpy.Environment,
        nodes: List["ComputeNode"],
        config: Dict[str, Any],
        rng: np.random.Generator,
    ) -> None:
        self._env: simpy.Environment = env
        self._nodes: Dict[str, "ComputeNode"] = {n.node_id: n for n in nodes}
        self._config: Dict[str, Any] = config
        self._rng: np.random.Generator = rng

        # Per-node simulation state.
        self._node_states: Dict[str, _NodeSimState] = {}
        for node in nodes:
            self._node_states[node.node_id] = _NodeSimState(env, node)

        # Global task registry for migration support.
        self._task_processes: Dict[str, simpy.events.Process] = {}

        logger.info("SimCompute initialized: %d nodes", len(nodes))

    # ------------------------------------------------------------------
    # Task execution
    # ------------------------------------------------------------------

    def execute_task(
        self,
        task: Task,
        node_id: str,
    ) -> simpy.events.Event:
        """Execute a task on the specified compute node.

        Returns a SimPy event that resolves when the task completes
        execution or is interrupted. The task's timing attributes
        (``start_time_us``, ``actual_exec_us``, ``completion_time_us``)
        are updated as a side-effect.

        The execution process:
        1. Requests a CPU slot (or GPU slot if ``requires_gpu``).
        2. Simulates execution for a time sampled from
           ``[wcet * 0.5, wcet]``, scaled by the node's processing speed
           factor.
        3. Releases the resource slot.
        4. Records metrics (start time, end time, wait time).

        Higher-priority tasks use preemption: if all resource slots are
        occupied by lower-priority tasks, one is interrupted.

        Args:
            task: The task to execute.
            node_id: Identifier of the target compute node.

        Returns:
            A SimPy process event that completes when the task finishes.

        Raises:
            KeyError: If *node_id* is not a known compute node.
            RuntimeError: If the node has failed.
        """
        if node_id not in self._node_states:
            raise KeyError(f"Unknown compute node: {node_id}")

        process = self._env.process(
            self._execute_task_process(task, node_id)
        )
        self._task_processes[task.task_id] = process
        return process

    def _execute_task_process(
        self,
        task: Task,
        node_id: str,
    ) -> Generator[simpy.events.Event, Any, None]:
        """Internal SimPy generator for task execution.

        Args:
            task: The task to execute.
            node_id: Target compute node identifier.
        """
        ns = self._node_states[node_id]

        # Check node health.
        if ns.is_failed:
            task.status = TaskStatus.FAILED
            task.completion_time_us = int(self._env.now)
            ns.tasks_failed += 1
            raise RuntimeError(f"Node {node_id} is failed")

        node = ns.node

        # Determine which resource to request.
        resource = ns.gpu_resource if task.requires_gpu else ns.cpu_resource

        # Map task priority to SimPy preemption priority (higher = more
        # important; SimPy uses lower numbers for higher priority).
        simpy_priority = 5 - task.priority.value  # CRITICAL=4 -> 1, LOW=1 -> 4

        queue_enter_time = int(self._env.now)
        task.status = TaskStatus.QUEUED

        # Register as running.
        ns.running_task_objects[task.task_id] = task

        try:
            # Request the resource with preemption priority.
            req = resource.request(priority=simpy_priority)
            yield req

            # Check for node failure while waiting.
            if ns.is_failed:
                resource.release(req)
                task.status = TaskStatus.FAILED
                task.completion_time_us = int(self._env.now)
                ns.tasks_failed += 1
                ns.running_task_objects.pop(task.task_id, None)
                return

            # Task starts executing.
            task.start_time_us = int(self._env.now)
            task.status = TaskStatus.RUNNING

            # Assign task to the logical node model.
            try:
                node.assign_task(task)
            except RuntimeError:
                pass  # Already assigned (e.g. retry).

            # Sample actual execution time.
            speed_factor = node.get_processing_speed(task.task_type)
            base_exec_time = self._rng.uniform(
                task.wcet_us * 0.5, float(task.wcet_us),
            )
            # Faster nodes complete tasks sooner.
            actual_exec_us = max(1, int(base_exec_time / max(speed_factor, 0.1)))
            task.actual_exec_us = actual_exec_us

            # Wait for execution to complete.
            yield self._env.timeout(actual_exec_us)

            # Execution complete.
            task.completion_time_us = int(self._env.now)
            task.status = TaskStatus.COMPLETED
            ns.tasks_completed += 1

            # Release logical node resources.
            try:
                node.release_task(task)
            except KeyError:
                pass  # Already released (e.g. migration).

            # Release SimPy resource.
            resource.release(req)

            # Record wait time.
            wait_time_us = task.start_time_us - queue_enter_time
            logger.debug(
                "Task %s completed on %s: exec=%d us, wait=%d us",
                task.task_id,
                node_id,
                actual_exec_us,
                wait_time_us,
            )

        except simpy.Interrupt:
            # Task was preempted or node failed.
            task.status = TaskStatus.FAILED
            task.completion_time_us = int(self._env.now)
            ns.tasks_failed += 1

            # Release logical node resources.
            try:
                node.release_task(task)
            except KeyError:
                pass

            try:
                resource.release(req)
            except Exception:
                pass

            logger.debug(
                "Task %s interrupted on %s",
                task.task_id,
                node_id,
            )
            raise

        finally:
            # Clean up.
            ns.running_task_objects.pop(task.task_id, None)
            self._task_processes.pop(task.task_id, None)

    # ------------------------------------------------------------------
    # Utilization queries
    # ------------------------------------------------------------------

    def get_node_utilization(self, node_id: str) -> float:
        """Return the current CPU utilization of a node.

        Utilization is computed as the ratio of in-use CPU resource slots
        to the total capacity.

        Args:
            node_id: Compute node identifier.

        Returns:
            Utilization ratio in ``[0.0, 1.0]``, or ``0.0`` if the
            node is unknown.
        """
        ns = self._node_states.get(node_id)
        if ns is None:
            return 0.0
        capacity = ns.cpu_resource.capacity
        in_use = len(ns.cpu_resource.users) if ns.cpu_resource.users else 0
        if capacity == 0:
            return 0.0
        return min(1.0, in_use / capacity)

    def get_queue_depth(self, node_id: str) -> int:
        """Return the number of tasks queued or running on a node.

        Args:
            node_id: Compute node identifier.

        Returns:
            Total number of tasks currently associated with this node.
        """
        ns = self._node_states.get(node_id)
        if ns is None:
            return 0
        cpu_queue = len(ns.cpu_resource.queue) if ns.cpu_resource.queue else 0
        cpu_users = len(ns.cpu_resource.users) if ns.cpu_resource.users else 0
        gpu_queue = len(ns.gpu_resource.queue) if ns.gpu_resource.queue else 0
        gpu_users = len(ns.gpu_resource.users) if ns.gpu_resource.users else 0
        return cpu_queue + cpu_users + gpu_queue + gpu_users

    def get_all_utilizations(self) -> Dict[str, Dict[str, float]]:
        """Return CPU and GPU utilization for all nodes.

        Returns:
            Dictionary mapping node_id to a dict with ``"cpu"`` and
            ``"gpu"`` utilization ratios.
        """
        result: Dict[str, Dict[str, float]] = {}
        for node_id, ns in self._node_states.items():
            cpu_cap = ns.cpu_resource.capacity
            cpu_use = len(ns.cpu_resource.users) if ns.cpu_resource.users else 0
            gpu_cap = ns.gpu_resource.capacity
            gpu_use = len(ns.gpu_resource.users) if ns.gpu_resource.users else 0

            result[node_id] = {
                "cpu": min(1.0, cpu_use / max(cpu_cap, 1)),
                "gpu": min(1.0, gpu_use / max(gpu_cap, 1)),
            }
        return result

    # ------------------------------------------------------------------
    # Node failure / recovery
    # ------------------------------------------------------------------

    def fail_node(self, node_id: str) -> None:
        """Mark a node as failed and abort all running tasks.

        Any SimPy processes executing on this node are interrupted. The
        node will reject new task submissions until :meth:`recover_node`
        is called.

        Args:
            node_id: Identifier of the node to fail.
        """
        ns = self._node_states.get(node_id)
        if ns is None:
            logger.warning("Cannot fail unknown node: %s", node_id)
            return

        ns.is_failed = True

        # Interrupt all running task processes.
        task_ids_to_abort = list(ns.running_task_objects.keys())
        for task_id in task_ids_to_abort:
            proc = self._task_processes.get(task_id)
            if proc is not None and proc.is_alive:
                proc.interrupt(cause=f"node_{node_id}_failed")

            task = ns.running_task_objects.get(task_id)
            if task is not None:
                task.status = TaskStatus.FAILED
                task.completion_time_us = int(self._env.now)
                ns.tasks_failed += 1

        ns.running_task_objects.clear()

        logger.warning(
            "Node %s failed: %d tasks aborted",
            node_id,
            len(task_ids_to_abort),
        )

    def recover_node(self, node_id: str) -> None:
        """Recover a previously failed node.

        The node is marked as healthy and will accept new task
        submissions.

        Args:
            node_id: Identifier of the node to recover.
        """
        ns = self._node_states.get(node_id)
        if ns is None:
            logger.warning("Cannot recover unknown node: %s", node_id)
            return

        ns.is_failed = False
        logger.info("Node %s recovered", node_id)

    # ------------------------------------------------------------------
    # Task migration
    # ------------------------------------------------------------------

    def migrate_task(
        self,
        task_id: str,
        src_id: str,
        dst_id: str,
        migration_delay_us: int,
    ) -> simpy.events.Event:
        """Migrate a task from one node to another.

        The migration process:
        1. Interrupt the task on the source node.
        2. Wait for the migration delay (state transfer overhead).
        3. Re-execute the task on the destination node.

        Args:
            task_id: Identifier of the task to migrate.
            src_id: Source node identifier.
            dst_id: Destination node identifier.
            migration_delay_us: Overhead for state transfer in
                microseconds.

        Returns:
            A SimPy event that completes when the migration and
            re-execution are finished.

        Raises:
            KeyError: If the task is not currently running on the
                source node.
        """
        process = self._env.process(
            self._migrate_task_process(task_id, src_id, dst_id, migration_delay_us)
        )
        return process

    def _migrate_task_process(
        self,
        task_id: str,
        src_id: str,
        dst_id: str,
        migration_delay_us: int,
    ) -> Generator[simpy.events.Event, Any, None]:
        """Internal SimPy generator for task migration.

        Args:
            task_id: Task identifier.
            src_id: Source node identifier.
            dst_id: Destination node identifier.
            migration_delay_us: State transfer overhead.
        """
        src_ns = self._node_states.get(src_id)
        dst_ns = self._node_states.get(dst_id)

        if src_ns is None:
            raise KeyError(f"Unknown source node: {src_id}")
        if dst_ns is None:
            raise KeyError(f"Unknown destination node: {dst_id}")

        task = src_ns.running_task_objects.get(task_id)
        if task is None:
            raise KeyError(
                f"Task {task_id} is not running on node {src_id}"
            )

        # Step 1: Interrupt the task on the source node.
        proc = self._task_processes.get(task_id)
        if proc is not None and proc.is_alive:
            proc.interrupt(cause=f"migration_to_{dst_id}")

        task.status = TaskStatus.MIGRATING

        # Step 2: Wait for migration delay.
        yield self._env.timeout(migration_delay_us)

        # Step 3: Re-execute on the destination node.
        task.assigned_node_id = dst_id
        task.status = TaskStatus.QUEUED

        # Compute remaining execution time.
        elapsed = int(self._env.now) - task.start_time_us
        remaining_wcet = max(1, task.wcet_us - elapsed)
        task.wcet_us = remaining_wcet  # Adjust for remaining work.

        yield self.execute_task(task, dst_id)

        logger.info(
            "Task %s migrated: %s -> %s (delay=%d us)",
            task_id,
            src_id,
            dst_id,
            migration_delay_us,
        )

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def get_stats(self) -> Dict[str, Dict[str, Any]]:
        """Return per-node execution statistics.

        Returns:
            Dictionary mapping node_id to a stats dict with
            ``tasks_completed``, ``tasks_failed``, ``cpu_utilization``,
            ``gpu_utilization``, ``queue_depth``, and ``is_failed``.
        """
        result: Dict[str, Dict[str, Any]] = {}
        for node_id, ns in self._node_states.items():
            cpu_cap = ns.cpu_resource.capacity
            cpu_use = len(ns.cpu_resource.users) if ns.cpu_resource.users else 0
            gpu_cap = ns.gpu_resource.capacity
            gpu_use = len(ns.gpu_resource.users) if ns.gpu_resource.users else 0

            result[node_id] = {
                "tasks_completed": ns.tasks_completed,
                "tasks_failed": ns.tasks_failed,
                "cpu_utilization": min(1.0, cpu_use / max(cpu_cap, 1)),
                "gpu_utilization": min(1.0, gpu_use / max(gpu_cap, 1)),
                "queue_depth": self.get_queue_depth(node_id),
                "is_failed": ns.is_failed,
                "running_tasks": len(ns.running_task_objects),
            }
        return result

    def get_total_completed(self) -> int:
        """Return the total number of completed tasks across all nodes.

        Returns:
            Integer count of completed tasks.
        """
        return sum(ns.tasks_completed for ns in self._node_states.values())

    def get_total_failed(self) -> int:
        """Return the total number of failed tasks across all nodes.

        Returns:
            Integer count of failed tasks.
        """
        return sum(ns.tasks_failed for ns in self._node_states.values())

    def __repr__(self) -> str:
        total_running = sum(
            len(ns.running_task_objects)
            for ns in self._node_states.values()
        )
        return (
            f"SimCompute(nodes={len(self._node_states)}, "
            f"running_tasks={total_running})"
        )
