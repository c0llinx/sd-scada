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

"""Lightweight container abstraction for the SD-SCADA compute layer.

Each :class:`Container` models a resource-limited execution sandbox that runs
on a :class:`ComputeNode`.  It tracks CPU, memory, and GPU limits as well as
the set of tasks currently running inside it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class Container:
    """A lightweight container running on a compute node.

    The container enforces CPU, memory, and GPU resource limits and maintains
    a list of tasks that are currently executing within it.

    Attributes:
        container_id: Globally unique identifier for this container.
        node_id: Identifier of the compute node hosting this container.
        cpu_limit: Maximum CPU cores allocated to this container.
        memory_limit_mb: Maximum memory in megabytes allocated to this
            container.
        gpu_share: Fraction of the host GPU allocated to this container,
            in the range ``[0.0, 1.0]``.
        running_tasks: List of task identifiers currently running inside
            this container.

    Example:
        >>> c = Container(
        ...     container_id="ctr_0",
        ...     node_id="edge_0",
        ...     cpu_limit=2.0,
        ...     memory_limit_mb=512,
        ... )
        >>> c.start()
        >>> c.is_running
        True
    """

    container_id: str
    node_id: str
    cpu_limit: float
    memory_limit_mb: int
    gpu_share: float = 0.0
    running_tasks: List[str] = field(default_factory=list)

    # -- internal state (not part of the public constructor) ----------------
    _is_running: bool = field(default=False, repr=False, init=False)
    _cpu_used: float = field(default=0.0, repr=False, init=False)
    _memory_used_mb: float = field(default=0.0, repr=False, init=False)

    # -- lifecycle ---------------------------------------------------------

    @property
    def is_running(self) -> bool:
        """Whether the container is currently running.

        Returns:
            ``True`` if the container has been started and not yet stopped.
        """
        return self._is_running

    def start(self) -> None:
        """Start the container.

        Transitions the container from a stopped state to a running state.
        If the container is already running, this is a no-op.
        """
        self._is_running = True

    def stop(self) -> None:
        """Stop the container.

        Clears all running tasks and resets resource accounting.  If the
        container is already stopped, this is a no-op.
        """
        self._is_running = False
        self.running_tasks.clear()
        self._cpu_used = 0.0
        self._memory_used_mb = 0.0

    # -- resource tracking -------------------------------------------------

    def add_task(self, task_id: str, cpu_cores: float, memory_mb: float) -> bool:
        """Register a new task inside this container.

        Args:
            task_id: Identifier of the task to add.
            cpu_cores: CPU cores required by the task.
            memory_mb: Memory in megabytes required by the task.

        Returns:
            ``True`` if the task was accepted (resources available),
            ``False`` otherwise.
        """
        if not self._is_running:
            return False
        if self._cpu_used + cpu_cores > self.cpu_limit:
            return False
        if self._memory_used_mb + memory_mb > self.memory_limit_mb:
            return False

        self.running_tasks.append(task_id)
        self._cpu_used += cpu_cores
        self._memory_used_mb += memory_mb
        return True

    def remove_task(self, task_id: str, cpu_cores: float, memory_mb: float) -> None:
        """Remove a completed or failed task from this container.

        Args:
            task_id: Identifier of the task to remove.
            cpu_cores: CPU cores that were reserved by the task.
            memory_mb: Memory in megabytes that were reserved by the task.

        Raises:
            ValueError: If the task is not found in this container.
        """
        if task_id not in self.running_tasks:
            raise ValueError(
                f"Task '{task_id}' is not running in container "
                f"'{self.container_id}'."
            )
        self.running_tasks.remove(task_id)
        self._cpu_used = max(0.0, self._cpu_used - cpu_cores)
        self._memory_used_mb = max(0.0, self._memory_used_mb - memory_mb)

    # -- utilization -------------------------------------------------------

    def get_utilization(self) -> Dict[str, Any]:
        """Return the current resource utilization of this container.

        Returns:
            Dictionary with keys ``"container_id"``, ``"node_id"``,
            ``"is_running"``, ``"cpu_utilization"``, ``"memory_utilization"``,
            ``"gpu_share"``, ``"num_tasks"``, and ``"running_tasks"``.
        """
        cpu_util = (
            self._cpu_used / self.cpu_limit if self.cpu_limit > 0.0 else 0.0
        )
        mem_util = (
            self._memory_used_mb / self.memory_limit_mb
            if self.memory_limit_mb > 0
            else 0.0
        )
        return {
            "container_id": self.container_id,
            "node_id": self.node_id,
            "is_running": self._is_running,
            "cpu_utilization": min(cpu_util, 1.0),
            "memory_utilization": min(mem_util, 1.0),
            "gpu_share": self.gpu_share,
            "num_tasks": len(self.running_tasks),
            "running_tasks": list(self.running_tasks),
        }

    def __repr__(self) -> str:
        status = "running" if self._is_running else "stopped"
        return (
            f"Container(id={self.container_id!r}, node={self.node_id!r}, "
            f"status={status}, tasks={len(self.running_tasks)})"
        )
