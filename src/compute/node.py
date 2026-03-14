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

"""Compute node model for the SD-SCADA simulator.

Defines node types (edge, fog, cloud), accelerator types, node lifecycle
states, and the ``ComputeNode`` class that tracks resource allocation,
running tasks, and current utilization.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Dict, List, TYPE_CHECKING

if TYPE_CHECKING:
    from src.workload.task import Task


class NodeType(enum.Enum):
    """Compute-node tier classification.

    Attributes:
        EDGE: Low-power edge device close to sensors/actuators.
        FOG: Mid-tier fog node with moderate resources.
        CLOUD: High-capacity cloud server with abundant resources.
    """

    EDGE = "edge"
    FOG = "fog"
    CLOUD = "cloud"


class AcceleratorType(enum.Enum):
    """Hardware accelerator type attached to a compute node.

    Attributes:
        NONE: No accelerator present.
        GPU: General-purpose GPU.
        FPGA: Field-programmable gate array.
        NPU: Neural processing unit.
    """

    NONE = "none"
    GPU = "gpu"
    FPGA = "fpga"
    NPU = "npu"


class NodeState(enum.Enum):
    """Lifecycle state of a compute node.

    Attributes:
        ACTIVE: Node is healthy and accepting tasks.
        OVERLOADED: Node is running but resource utilization exceeds threshold.
        FAILED: Node has crashed or is otherwise unreachable.
        RECOVERING: Node is in the process of coming back online.
    """

    ACTIVE = "active"
    OVERLOADED = "overloaded"
    FAILED = "failed"
    RECOVERING = "recovering"


# ---------------------------------------------------------------------------
# Speed multipliers per (NodeType, task_type) pair.  Higher means faster.
# ---------------------------------------------------------------------------

_PROCESSING_SPEED_FACTORS: Dict[str, Dict[str, float]] = {
    NodeType.EDGE.value: {
        "sensing": 1.0,
        "perception": 0.3,
        "planning": 0.4,
        "actuation": 1.0,
        "monitoring": 0.8,
    },
    NodeType.FOG.value: {
        "sensing": 1.2,
        "perception": 1.0,
        "planning": 1.0,
        "actuation": 0.9,
        "monitoring": 1.0,
    },
    NodeType.CLOUD.value: {
        "sensing": 1.5,
        "perception": 3.0,
        "planning": 2.5,
        "actuation": 0.7,
        "monitoring": 1.5,
    },
}


@dataclass
class ComputeNode:
    """Representation of a single compute node in the SD-SCADA system.

    A compute node belongs to one of three tiers (edge, fog, cloud) and
    exposes CPU, memory, and optional GPU/FPGA/NPU resources.  The class
    tracks which tasks are currently running, reserves and releases
    resources on task assignment/completion, and provides utilization
    properties for the scheduler.

    Attributes:
        node_id: Globally unique identifier for this node.
        node_type: Tier classification (edge, fog, cloud).
        cpu_cores: Total number of CPU cores.
        cpu_freq_ghz: CPU frequency in GHz.
        memory_gb: Total physical memory in gigabytes.
        accelerator: Type of hardware accelerator attached.
        gpu_tflops: Peak GPU throughput in TFLOPS (0.0 if no GPU).
        state: Current lifecycle state of the node.

    Example:
        >>> node = ComputeNode(
        ...     node_id="edge_0",
        ...     node_type=NodeType.EDGE,
        ...     cpu_cores=4,
        ...     cpu_freq_ghz=2.0,
        ...     memory_gb=8.0,
        ...     accelerator=AcceleratorType.NONE,
        ... )
        >>> node.cpu_utilization
        0.0
    """

    node_id: str
    node_type: NodeType
    cpu_cores: int
    cpu_freq_ghz: float
    memory_gb: float
    accelerator: AcceleratorType
    gpu_tflops: float = 0.0
    state: NodeState = NodeState.ACTIVE

    # -- internal bookkeeping (not part of the public constructor) ----------
    _running_tasks: Dict[str, "Task"] = field(
        default_factory=dict, repr=False, init=False,
    )
    _used_cpu_cores: int = field(default=0, repr=False, init=False)
    _used_memory_mb: float = field(default=0.0, repr=False, init=False)
    _used_gpu_share: float = field(default=0.0, repr=False, init=False)

    # -- utilization properties --------------------------------------------

    @property
    def cpu_utilization(self) -> float:
        """Current CPU utilization as a ratio in ``[0.0, 1.0]``.

        Returns:
            Fraction of CPU cores currently reserved by running tasks.
        """
        if self.cpu_cores == 0:
            return 0.0
        return min(self._used_cpu_cores / self.cpu_cores, 1.0)

    @property
    def gpu_utilization(self) -> float:
        """Current GPU utilization as a ratio in ``[0.0, 1.0]``.

        Returns:
            Fraction of GPU capacity currently reserved.  Always ``0.0`` if the
            node has no GPU accelerator.
        """
        if self.accelerator not in (AcceleratorType.GPU, AcceleratorType.NPU):
            return 0.0
        return min(self._used_gpu_share, 1.0)

    @property
    def memory_utilization(self) -> float:
        """Current memory utilization as a ratio in ``[0.0, 1.0]``.

        Returns:
            Fraction of total memory currently reserved by running tasks.
        """
        total_memory_mb = self.memory_gb * 1024.0
        if total_memory_mb == 0.0:
            return 0.0
        return min(self._used_memory_mb / total_memory_mb, 1.0)

    @property
    def queue_depth(self) -> int:
        """Number of tasks currently assigned to this node.

        Returns:
            Count of running tasks.
        """
        return len(self._running_tasks)

    # -- resource queries --------------------------------------------------

    def available_cpu_cores(self) -> int:
        """Return the number of CPU cores not currently reserved.

        Returns:
            Free CPU core count.
        """
        return max(0, self.cpu_cores - self._used_cpu_cores)

    def available_memory_gb(self) -> float:
        """Return the amount of unreserved memory in gigabytes.

        Returns:
            Available memory in GB.
        """
        free_mb = (self.memory_gb * 1024.0) - self._used_memory_mb
        return max(0.0, free_mb / 1024.0)

    # -- task lifecycle ----------------------------------------------------

    def can_accept_task(self, task: "Task") -> bool:
        """Check whether this node has sufficient resources for *task*.

        The check verifies CPU availability, memory headroom, accelerator
        compatibility, and node state.

        Args:
            task: The task to evaluate.

        Returns:
            ``True`` if the node can accept the task, ``False`` otherwise.
        """
        if self.state in (NodeState.FAILED, NodeState.RECOVERING):
            return False

        # CPU: each task needs at least one core
        if self._used_cpu_cores >= self.cpu_cores:
            return False

        # Memory
        total_memory_mb = self.memory_gb * 1024.0
        if self._used_memory_mb + task.memory_mb > total_memory_mb:
            return False

        # Accelerator requirement
        if task.requires_gpu and self.accelerator not in (
            AcceleratorType.GPU,
            AcceleratorType.NPU,
            AcceleratorType.FPGA,
        ):
            return False

        return True

    def assign_task(self, task: "Task") -> None:
        """Reserve resources and register a task as running on this node.

        Args:
            task: The task to assign.  Its ``assigned_node_id`` is updated.

        Raises:
            RuntimeError: If the task is already assigned to this node.
        """
        if task.task_id in self._running_tasks:
            raise RuntimeError(
                f"Task '{task.task_id}' is already assigned to node "
                f"'{self.node_id}'."
            )
        self._running_tasks[task.task_id] = task
        self._used_cpu_cores += 1
        self._used_memory_mb += task.memory_mb
        if task.requires_gpu:
            self._used_gpu_share += 0.25  # default per-task GPU share
        task.assigned_node_id = self.node_id

        # Transition to OVERLOADED when CPU utilization exceeds 90%
        if self.cpu_utilization > 0.9 and self.state == NodeState.ACTIVE:
            self.state = NodeState.OVERLOADED

    def release_task(self, task: "Task") -> None:
        """Free the resources reserved by *task* and remove it from this node.

        Args:
            task: The task to release.

        Raises:
            KeyError: If the task is not currently assigned to this node.
        """
        if task.task_id not in self._running_tasks:
            raise KeyError(
                f"Task '{task.task_id}' is not assigned to node "
                f"'{self.node_id}'."
            )
        del self._running_tasks[task.task_id]
        self._used_cpu_cores = max(0, self._used_cpu_cores - 1)
        self._used_memory_mb = max(0.0, self._used_memory_mb - task.memory_mb)
        if task.requires_gpu:
            self._used_gpu_share = max(0.0, self._used_gpu_share - 0.25)

        # Return to ACTIVE when utilization drops below threshold
        if self.cpu_utilization <= 0.9 and self.state == NodeState.OVERLOADED:
            self.state = NodeState.ACTIVE

    # -- helpers -----------------------------------------------------------

    def get_processing_speed(self, task_type: str) -> float:
        """Return a relative processing-speed factor for the given task type.

        The speed factor is a dimensionless multiplier used by the scheduler to
        estimate how fast this node processes tasks of a given category.
        Higher values indicate faster processing.

        Args:
            task_type: Category of the task (e.g. ``"sensing"``).

        Returns:
            Processing speed factor (``>= 0.1``).
        """
        tier_speeds = _PROCESSING_SPEED_FACTORS.get(self.node_type.value, {})
        return tier_speeds.get(task_type, 1.0)

    def get_state_snapshot(self) -> Dict[str, Any]:
        """Return a dictionary summarising the full current state of this node.

        The snapshot is suitable for monitoring, logging, or feeding into
        a scheduler's decision engine.

        Returns:
            Dictionary with node metadata, resource utilization, and a list
            of running task identifiers.
        """
        return {
            "node_id": self.node_id,
            "node_type": self.node_type.value,
            "state": self.state.value,
            "cpu_cores": self.cpu_cores,
            "cpu_freq_ghz": self.cpu_freq_ghz,
            "memory_gb": self.memory_gb,
            "accelerator": self.accelerator.value,
            "gpu_tflops": self.gpu_tflops,
            "cpu_utilization": self.cpu_utilization,
            "gpu_utilization": self.gpu_utilization,
            "memory_utilization": self.memory_utilization,
            "available_cpu_cores": self.available_cpu_cores(),
            "available_memory_gb": self.available_memory_gb(),
            "queue_depth": self.queue_depth,
            "running_task_ids": list(self._running_tasks.keys()),
        }

    def __repr__(self) -> str:
        return (
            f"ComputeNode(node_id={self.node_id!r}, "
            f"type={self.node_type.value}, "
            f"state={self.state.value}, "
            f"cpu={self._used_cpu_cores}/{self.cpu_cores}, "
            f"mem={self._used_memory_mb:.0f}/"
            f"{self.memory_gb * 1024:.0f}MB, "
            f"tasks={self.queue_depth})"
        )
