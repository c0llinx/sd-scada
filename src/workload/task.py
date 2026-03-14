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

"""Task data class for SD-SCADA workload modeling.

Defines the core task representation used throughout the SD-SCADA simulation,
including priority levels, lifecycle status, and timing properties for
real-time analysis.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Dict, List


class TaskPriority(enum.IntEnum):
    """Priority levels for SCADA tasks.

    Higher numeric values indicate higher urgency. CRITICAL tasks are
    safety-related and must meet their deadlines under all circumstances.

    Attributes:
        CRITICAL: Safety-critical tasks (e.g., emergency shutdown).
        HIGH: High-priority tasks (e.g., closed-loop actuation).
        MEDIUM: Medium-priority tasks (e.g., periodic sensing).
        LOW: Low-priority tasks (e.g., logging, diagnostics).
    """

    CRITICAL = 4
    HIGH = 3
    MEDIUM = 2
    LOW = 1


class TaskStatus(enum.Enum):
    """Lifecycle status of a task.

    Attributes:
        PENDING: Task has been created but not yet submitted to a scheduler.
        QUEUED: Task is waiting in a scheduler queue for execution.
        RUNNING: Task is currently executing on a compute node.
        MIGRATING: Task state is being transferred to another node.
        COMPLETED: Task has finished execution successfully.
        FAILED: Task execution failed due to an error.
        DROPPED: Task was discarded (e.g., deadline already passed).
    """

    PENDING = "pending"
    QUEUED = "queued"
    RUNNING = "running"
    MIGRATING = "migrating"
    COMPLETED = "completed"
    FAILED = "failed"
    DROPPED = "dropped"


@dataclass
class Task:
    """Representation of a single schedulable task in the SD-SCADA system.

    A task models a unit of computation that originates from a SCADA subsystem
    (sensing, perception, planning, actuation, or monitoring) and must be
    scheduled on a compute node within its deadline.

    Attributes:
        task_id: Globally unique identifier for this task.
        task_type: Category of the task. One of ``"sensing"``,
            ``"perception"``, ``"planning"``, ``"actuation"``, or
            ``"monitoring"``.
        wcet_us: Worst-case execution time in microseconds.
        actual_exec_us: Actual measured execution time in microseconds.
            Filled after execution completes.
        deadline_us: Absolute deadline measured from the arrival time in
            microseconds.
        arrival_time_us: Absolute arrival (release) time in microseconds.
        start_time_us: Absolute time at which execution began.
        completion_time_us: Absolute time at which execution completed.
        priority: Scheduling priority of the task.
        memory_mb: Memory requirement in megabytes.
        data_size_kb: Input/output data size in kilobytes.
        requires_gpu: Whether the task requires GPU acceleration.
        source_node_id: Identifier of the node that generated the task.
        assigned_node_id: Identifier of the node the task is assigned to.
        status: Current lifecycle status.
        dependencies: List of task IDs that must complete before this task
            can execute.
        dag_id: Identifier of the DAG (task graph) this task belongs to.
        state_size_kb: Size of task state in kilobytes, relevant for
            migration cost estimation.
        metadata: Arbitrary key-value metadata for extensibility.

    Example:
        >>> task = Task(
        ...     task_id="task_sensing_0",
        ...     task_type="sensing",
        ...     wcet_us=500,
        ...     deadline_us=2000,
        ...     arrival_time_us=0,
        ...     priority=TaskPriority.MEDIUM,
        ...     memory_mb=16,
        ...     data_size_kb=64,
        ... )
        >>> task.is_deadline_met(current_time_us=1500)
        True
    """

    task_id: str
    task_type: str
    wcet_us: int
    deadline_us: int
    arrival_time_us: int
    priority: TaskPriority
    memory_mb: int
    data_size_kb: int
    actual_exec_us: int = 0
    start_time_us: int = 0
    completion_time_us: int = 0
    requires_gpu: bool = False
    source_node_id: str = ""
    assigned_node_id: str = ""
    status: TaskStatus = TaskStatus.PENDING
    dependencies: List[str] = field(default_factory=list)
    dag_id: str = ""
    state_size_kb: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_deadline_met(self, current_time_us: int) -> bool:
        """Check whether the task can still meet its deadline.

        The absolute deadline is computed as ``arrival_time_us + deadline_us``.
        If the task has already completed, the check is performed against the
        recorded ``completion_time_us``.

        Args:
            current_time_us: The current simulation time in microseconds.

        Returns:
            ``True`` if the task has met (or can still meet) its deadline,
            ``False`` otherwise.
        """
        absolute_deadline = self.arrival_time_us + self.deadline_us
        if self.status == TaskStatus.COMPLETED:
            return self.completion_time_us <= absolute_deadline
        return current_time_us <= absolute_deadline

    def slack_us(self, current_time_us: int) -> int:
        """Compute the remaining slack time before the deadline.

        Slack is defined as the absolute deadline minus the current time minus
        the worst-case remaining execution time. A negative value indicates
        that the task cannot meet its deadline even under the best case.

        Args:
            current_time_us: The current simulation time in microseconds.

        Returns:
            Slack time in microseconds. Negative values indicate a deadline
            that has already been violated or is impossible to meet.
        """
        absolute_deadline = self.arrival_time_us + self.deadline_us
        if self.status == TaskStatus.RUNNING:
            # If running, estimate remaining execution time as WCET minus
            # elapsed execution so far.
            elapsed = current_time_us - self.start_time_us
            remaining = max(0, self.wcet_us - elapsed)
            return absolute_deadline - current_time_us - remaining
        return absolute_deadline - current_time_us - self.wcet_us

    @property
    def e2e_latency_us(self) -> int:
        """End-to-end latency from arrival to completion.

        Returns:
            Latency in microseconds. Returns ``0`` if the task has not yet
            completed.
        """
        if self.completion_time_us == 0:
            return 0
        return self.completion_time_us - self.arrival_time_us

    @property
    def response_time_us(self) -> int:
        """Response time from arrival to completion.

        This is equivalent to :pyattr:`e2e_latency_us` and is provided for
        naming consistency with real-time scheduling literature.

        Returns:
            Response time in microseconds. Returns ``0`` if the task has not
            yet completed.
        """
        if self.completion_time_us == 0:
            return 0
        return self.completion_time_us - self.arrival_time_us
