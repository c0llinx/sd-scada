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

"""Pre/post step hooks for data collection during SD-SCADA simulation.

Provides a centralized set of callback hooks that record task lifecycle
events, node health transitions, control-cycle telemetry, and periodic
utilization snapshots into the :class:`MetricsCollector`.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from src.core.event_bus import EventBus
    from src.core.metrics_collector import MetricsCollector
    from src.workload.task import Task

logger = logging.getLogger("sd_scada.simulation.hooks")


class SimHooks:
    """Event hooks that bridge simulation events to the metrics collector.

    Each hook method corresponds to a specific simulation event. When called,
    it records the appropriate metric(s) into the :class:`MetricsCollector`
    and optionally publishes an :class:`Event` on the :class:`EventBus` so
    that other simulation components can react.

    Args:
        metrics_collector: The centralized metrics store for recording
            time-series samples.
        event_bus: The publish/subscribe event backbone for inter-component
            communication.

    Example:
        >>> from src.core.metrics_collector import MetricsCollector
        >>> from src.core.event_bus import EventBus
        >>> mc = MetricsCollector()
        >>> eb = EventBus()
        >>> hooks = SimHooks(mc, eb)
        >>> hooks.on_task_arrived(task)  # records arrival metric
    """

    def __init__(
        self,
        metrics_collector: "MetricsCollector",
        event_bus: "EventBus",
    ) -> None:
        self._metrics: "MetricsCollector" = metrics_collector
        self._event_bus: "EventBus" = event_bus

        # Internal counters for summary statistics.
        self._tasks_arrived: int = 0
        self._tasks_completed: int = 0
        self._tasks_failed: int = 0
        self._tasks_migrated: int = 0
        self._deadlines_missed: int = 0
        self._nodes_failed: int = 0
        self._nodes_recovered: int = 0
        self._control_cycles: int = 0

    # ------------------------------------------------------------------
    # Task lifecycle hooks
    # ------------------------------------------------------------------

    def on_task_arrived(self, task: "Task") -> None:
        """Record a task arrival event.

        Logs the arrival timestamp and task metadata into the metrics
        collector and publishes a ``task.arrived`` event on the event bus.

        Args:
            task: The task that has just arrived in the system.
        """
        self._tasks_arrived += 1
        self._metrics.record(
            metric_name="task_arrival",
            value=1.0,
            timestamp_us=task.arrival_time_us,
            tags={
                "task_id": task.task_id,
                "task_type": task.task_type,
                "priority": str(task.priority.value),
                "wcet_us": str(task.wcet_us),
                "deadline_us": str(task.deadline_us),
            },
        )
        self._event_bus.publish(
            event_type="task.arrived",
            data={"task_id": task.task_id, "task_type": task.task_type},
            source="sim_hooks",
        )
        logger.debug(
            "Task arrived: %s (type=%s, wcet=%d us, deadline=%d us)",
            task.task_id,
            task.task_type,
            task.wcet_us,
            task.deadline_us,
        )

    def on_task_scheduled(
        self,
        task: "Task",
        placement: Dict[str, Any],
    ) -> None:
        """Record a scheduling decision for a task.

        Captures the assigned node, estimated latency, and any migration
        metadata from the placement result.

        Args:
            task: The task that was just scheduled.
            placement: Dictionary containing placement details such as
                ``assigned_node_id``, ``estimated_latency_us``, and
                ``estimated_energy_j``.
        """
        timestamp_us = task.arrival_time_us
        assigned_node = placement.get("assigned_node_id", "unknown")
        estimated_latency = placement.get("estimated_latency_us", 0)

        self._metrics.record(
            metric_name="task_scheduled",
            value=float(estimated_latency),
            timestamp_us=timestamp_us,
            tags={
                "task_id": task.task_id,
                "task_type": task.task_type,
                "assigned_node_id": assigned_node,
                "migration_required": str(
                    placement.get("migration_required", False)
                ),
            },
        )
        self._event_bus.publish(
            event_type="task.scheduled",
            data={
                "task_id": task.task_id,
                "assigned_node_id": assigned_node,
                "estimated_latency_us": estimated_latency,
            },
            source="sim_hooks",
        )
        logger.debug(
            "Task scheduled: %s -> node %s (est. latency=%d us)",
            task.task_id,
            assigned_node,
            estimated_latency,
        )

    def on_task_started(self, task: "Task", node_id: str) -> None:
        """Record the start of task execution on a compute node.

        Args:
            task: The task that has begun executing.
            node_id: Identifier of the node where the task is running.
        """
        self._metrics.record(
            metric_name="task_started",
            value=1.0,
            timestamp_us=task.start_time_us,
            tags={
                "task_id": task.task_id,
                "task_type": task.task_type,
                "node_id": node_id,
            },
        )
        self._event_bus.publish(
            event_type="task.started",
            data={"task_id": task.task_id, "node_id": node_id},
            source="sim_hooks",
        )
        logger.debug(
            "Task started: %s on node %s at t=%d us",
            task.task_id,
            node_id,
            task.start_time_us,
        )

    def on_task_completed(self, task: "Task") -> None:
        """Record successful task completion and compute end-to-end latency.

        Computes the end-to-end latency as
        ``completion_time_us - arrival_time_us`` and records it as a
        ``task_e2e_latency_us`` metric. Also records whether the deadline
        was met.

        Args:
            task: The task that has just completed execution.
        """
        self._tasks_completed += 1
        e2e_latency_us = task.completion_time_us - task.arrival_time_us
        absolute_deadline = task.arrival_time_us + task.deadline_us
        deadline_met = task.completion_time_us <= absolute_deadline

        self._metrics.record(
            metric_name="task_e2e_latency_us",
            value=float(e2e_latency_us),
            timestamp_us=task.completion_time_us,
            tags={
                "task_id": task.task_id,
                "task_type": task.task_type,
                "node_id": task.assigned_node_id,
                "deadline_met": str(deadline_met),
            },
        )
        self._metrics.record(
            metric_name="task_completed",
            value=1.0,
            timestamp_us=task.completion_time_us,
            tags={
                "task_id": task.task_id,
                "task_type": task.task_type,
                "node_id": task.assigned_node_id,
            },
        )
        if task.actual_exec_us > 0:
            self._metrics.record(
                metric_name="task_exec_time_us",
                value=float(task.actual_exec_us),
                timestamp_us=task.completion_time_us,
                tags={
                    "task_id": task.task_id,
                    "task_type": task.task_type,
                    "node_id": task.assigned_node_id,
                },
            )

        self._event_bus.publish(
            event_type="task.completed",
            data={
                "task_id": task.task_id,
                "e2e_latency_us": e2e_latency_us,
                "deadline_met": deadline_met,
                "node_id": task.assigned_node_id,
            },
            source="sim_hooks",
        )
        logger.debug(
            "Task completed: %s (e2e=%d us, deadline_met=%s)",
            task.task_id,
            e2e_latency_us,
            deadline_met,
        )

    def on_task_failed(self, task: "Task", reason: str) -> None:
        """Record a task failure event.

        Args:
            task: The task that has failed.
            reason: Human-readable reason for the failure (e.g.
                ``"node_crashed"``, ``"timeout"``).
        """
        self._tasks_failed += 1
        timestamp_us = task.completion_time_us if task.completion_time_us > 0 else task.arrival_time_us

        self._metrics.record(
            metric_name="task_failed",
            value=1.0,
            timestamp_us=timestamp_us,
            tags={
                "task_id": task.task_id,
                "task_type": task.task_type,
                "reason": reason,
                "node_id": task.assigned_node_id,
            },
        )
        self._event_bus.publish(
            event_type="task.failed",
            data={
                "task_id": task.task_id,
                "reason": reason,
            },
            source="sim_hooks",
        )
        logger.warning(
            "Task failed: %s (reason=%s)", task.task_id, reason,
        )

    def on_task_migrated(
        self,
        task: "Task",
        src: str,
        dst: str,
        cost_us: int,
    ) -> None:
        """Record a task migration event.

        Args:
            task: The task being migrated.
            src: Source node identifier.
            dst: Destination node identifier.
            cost_us: Migration overhead in microseconds.
        """
        self._tasks_migrated += 1
        timestamp_us = int(task.start_time_us) if task.start_time_us > 0 else task.arrival_time_us

        self._metrics.record(
            metric_name="task_migration_cost_us",
            value=float(cost_us),
            timestamp_us=timestamp_us,
            tags={
                "task_id": task.task_id,
                "task_type": task.task_type,
                "src_node": src,
                "dst_node": dst,
            },
        )
        self._metrics.record(
            metric_name="task_migrated",
            value=1.0,
            timestamp_us=timestamp_us,
            tags={
                "task_id": task.task_id,
                "src_node": src,
                "dst_node": dst,
            },
        )
        self._event_bus.publish(
            event_type="task.migrated",
            data={
                "task_id": task.task_id,
                "src": src,
                "dst": dst,
                "cost_us": cost_us,
            },
            source="sim_hooks",
        )
        logger.info(
            "Task migrated: %s from %s to %s (cost=%d us)",
            task.task_id,
            src,
            dst,
            cost_us,
        )

    def on_deadline_missed(self, task: "Task") -> None:
        """Record a deadline-miss event for a task.

        Args:
            task: The task that has missed its deadline.
        """
        self._deadlines_missed += 1
        absolute_deadline = task.arrival_time_us + task.deadline_us
        overshoot_us = 0
        if task.completion_time_us > 0:
            overshoot_us = task.completion_time_us - absolute_deadline
        timestamp_us = task.completion_time_us if task.completion_time_us > 0 else absolute_deadline

        self._metrics.record(
            metric_name="deadline_missed",
            value=float(overshoot_us),
            timestamp_us=timestamp_us,
            tags={
                "task_id": task.task_id,
                "task_type": task.task_type,
                "priority": str(task.priority.value),
                "node_id": task.assigned_node_id,
            },
        )
        self._event_bus.publish(
            event_type="task.deadline_missed",
            data={
                "task_id": task.task_id,
                "overshoot_us": overshoot_us,
            },
            source="sim_hooks",
        )
        logger.warning(
            "Deadline missed: %s (overshoot=%d us)",
            task.task_id,
            overshoot_us,
        )

    # ------------------------------------------------------------------
    # Node lifecycle hooks
    # ------------------------------------------------------------------

    def on_node_failed(self, node_id: str, timestamp_us: int = 0) -> None:
        """Record a node-failure event.

        Args:
            node_id: Identifier of the node that has failed.
            timestamp_us: Simulation time at which the failure occurred.
        """
        self._nodes_failed += 1
        self._metrics.record(
            metric_name="node_failed",
            value=1.0,
            timestamp_us=timestamp_us,
            tags={"node_id": node_id},
        )
        self._event_bus.publish(
            event_type="node.failed",
            data={"node_id": node_id},
            source="sim_hooks",
        )
        logger.warning(
            "Node failed: %s at t=%d us", node_id, timestamp_us,
        )

    def on_node_recovered(self, node_id: str, timestamp_us: int = 0) -> None:
        """Record a node-recovery event.

        Args:
            node_id: Identifier of the node that has recovered.
            timestamp_us: Simulation time at which the recovery occurred.
        """
        self._nodes_recovered += 1
        self._metrics.record(
            metric_name="node_recovered",
            value=1.0,
            timestamp_us=timestamp_us,
            tags={"node_id": node_id},
        )
        self._event_bus.publish(
            event_type="node.recovered",
            data={"node_id": node_id},
            source="sim_hooks",
        )
        logger.info(
            "Node recovered: %s at t=%d us", node_id, timestamp_us,
        )

    # ------------------------------------------------------------------
    # Control-cycle hooks
    # ------------------------------------------------------------------

    def on_control_cycle(
        self,
        cycle_num: int,
        decision_time_us: int,
        num_decisions: int,
        timestamp_us: int = 0,
    ) -> None:
        """Record telemetry from a single SD-SCADA control cycle.

        Captures the scheduler's decision time and the number of placement
        decisions made during the cycle.

        Args:
            cycle_num: Monotonically increasing control-cycle counter.
            decision_time_us: Wall-clock time taken by the scheduler to
                produce all placements for this cycle, in microseconds.
            num_decisions: Number of tasks that received placement decisions
                during this cycle.
            timestamp_us: Simulation time at which the control cycle
                executed.
        """
        self._control_cycles += 1
        self._metrics.record(
            metric_name="control_cycle_decision_time_us",
            value=float(decision_time_us),
            timestamp_us=timestamp_us,
            tags={
                "cycle_num": str(cycle_num),
                "num_decisions": str(num_decisions),
            },
        )
        self._metrics.record(
            metric_name="control_cycle_decisions",
            value=float(num_decisions),
            timestamp_us=timestamp_us,
            tags={"cycle_num": str(cycle_num)},
        )
        self._event_bus.publish(
            event_type="control.cycle",
            data={
                "cycle_num": cycle_num,
                "decision_time_us": decision_time_us,
                "num_decisions": num_decisions,
            },
            source="sim_hooks",
        )
        logger.debug(
            "Control cycle %d: %d decisions in %d us",
            cycle_num,
            num_decisions,
            decision_time_us,
        )

    # ------------------------------------------------------------------
    # Periodic metrics sampling hook
    # ------------------------------------------------------------------

    def on_metrics_sample(
        self,
        timestamp_us: int,
        node_utilizations: Optional[Dict[str, Dict[str, float]]] = None,
        link_utilizations: Optional[Dict[str, float]] = None,
        queue_depths: Optional[Dict[str, int]] = None,
    ) -> None:
        """Perform a periodic sampling of all system utilizations.

        Called at regular intervals by the metrics-collection process to
        capture a snapshot of system health.

        Args:
            timestamp_us: Current simulation time in microseconds.
            node_utilizations: Per-node utilization dictionary mapping
                node_id to a dict with ``"cpu"``, ``"gpu"``, and
                ``"memory"`` keys.
            link_utilizations: Per-link utilization dictionary mapping
                link_id to a float utilization ratio.
            queue_depths: Per-node queue depth dictionary mapping node_id
                to the number of queued tasks.
        """
        # Record node utilizations.
        if node_utilizations:
            for node_id, utils in node_utilizations.items():
                cpu_util = utils.get("cpu", 0.0)
                gpu_util = utils.get("gpu", 0.0)
                mem_util = utils.get("memory", 0.0)

                self._metrics.record(
                    metric_name="node_cpu_utilization",
                    value=cpu_util,
                    timestamp_us=timestamp_us,
                    tags={"node_id": node_id},
                )
                self._metrics.record(
                    metric_name="node_gpu_utilization",
                    value=gpu_util,
                    timestamp_us=timestamp_us,
                    tags={"node_id": node_id},
                )
                self._metrics.record(
                    metric_name="node_memory_utilization",
                    value=mem_util,
                    timestamp_us=timestamp_us,
                    tags={"node_id": node_id},
                )

        # Record link utilizations.
        if link_utilizations:
            for link_id, util in link_utilizations.items():
                self._metrics.record(
                    metric_name="link_utilization",
                    value=util,
                    timestamp_us=timestamp_us,
                    tags={"link_id": link_id},
                )

        # Record queue depths.
        if queue_depths:
            for node_id, depth in queue_depths.items():
                self._metrics.record(
                    metric_name="node_queue_depth",
                    value=float(depth),
                    timestamp_us=timestamp_us,
                    tags={"node_id": node_id},
                )

        self._event_bus.publish(
            event_type="metrics.sample",
            data={"timestamp_us": timestamp_us},
            source="sim_hooks",
        )
        logger.debug("Metrics sample at t=%d us", timestamp_us)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def get_summary(self) -> Dict[str, int]:
        """Return a summary of all counters tracked by the hooks.

        Returns:
            Dictionary mapping counter names to their integer values.
        """
        return {
            "tasks_arrived": self._tasks_arrived,
            "tasks_completed": self._tasks_completed,
            "tasks_failed": self._tasks_failed,
            "tasks_migrated": self._tasks_migrated,
            "deadlines_missed": self._deadlines_missed,
            "nodes_failed": self._nodes_failed,
            "nodes_recovered": self._nodes_recovered,
            "control_cycles": self._control_cycles,
        }

    def reset(self) -> None:
        """Reset all internal counters to zero."""
        self._tasks_arrived = 0
        self._tasks_completed = 0
        self._tasks_failed = 0
        self._tasks_migrated = 0
        self._deadlines_missed = 0
        self._nodes_failed = 0
        self._nodes_recovered = 0
        self._control_cycles = 0

    def __repr__(self) -> str:
        return (
            f"SimHooks(arrived={self._tasks_arrived}, "
            f"completed={self._tasks_completed}, "
            f"failed={self._tasks_failed}, "
            f"migrated={self._tasks_migrated}, "
            f"deadline_misses={self._deadlines_missed})"
        )
