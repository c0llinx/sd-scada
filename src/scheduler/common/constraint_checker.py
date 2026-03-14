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

"""Constraint checking for task placement feasibility.

:class:`ConstraintChecker` evaluates whether a candidate compute node
satisfies all hard constraints (resource capacity, deadline feasibility,
accelerator compatibility, node health) for a given task.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from src.compute.node import ComputeNode
    from src.scada.state_store import StateStore
    from src.workload.task import Task


class ConstraintChecker:
    """Stateless constraint checker for task-to-node feasibility.

    The checker aggregates multiple hard-constraint tests and returns both
    a boolean verdict and a list of human-readable violation reasons for
    debugging and logging.

    Example:
        >>> checker = ConstraintChecker()
        >>> feasible, reasons = checker.check_all_constraints(task, node, state)
        >>> if not feasible:
        ...     print("Violations:", reasons)
    """

    def check_resource_feasibility(
        self,
        task: "Task",
        node: "ComputeNode",
    ) -> bool:
        """Check whether *node* has sufficient CPU, memory, and GPU resources.

        Args:
            task: The task requiring resources.
            node: The candidate compute node.

        Returns:
            ``True`` if the node has enough free resources to accept the
            task, ``False`` otherwise.
        """
        from src.compute.node import AcceleratorType, NodeState

        # Node must be in an operational state.
        if node.state in (NodeState.FAILED, NodeState.RECOVERING):
            return False

        # CPU: each task needs at least one core.
        if node.available_cpu_cores() < 1:
            return False

        # Memory: task's memory requirement in MB must fit.
        total_memory_mb = node.memory_gb * 1024.0
        used_memory_mb = node._used_memory_mb
        if used_memory_mb + task.memory_mb > total_memory_mb:
            return False

        # GPU: if the task requires GPU, the node must have one and
        # have capacity remaining.
        if task.requires_gpu:
            if node.accelerator not in (
                AcceleratorType.GPU,
                AcceleratorType.NPU,
                AcceleratorType.FPGA,
            ):
                return False
            if node.gpu_utilization >= 1.0:
                return False

        return True

    def check_deadline_feasibility(
        self,
        task: "Task",
        node: "ComputeNode",
        estimated_latency_us: int,
    ) -> bool:
        """Check whether the task can meet its deadline on the node.

        The check compares the estimated total latency against the task's
        absolute deadline relative to its arrival time.

        Args:
            task: The task to evaluate.
            node: The candidate compute node.
            estimated_latency_us: Pre-computed estimated end-to-end latency
                in microseconds (including network, queuing, and execution).

        Returns:
            ``True`` if the estimated latency fits within the task's
            deadline, ``False`` otherwise.
        """
        # The task's absolute deadline measured from arrival.
        return estimated_latency_us <= task.deadline_us

    def check_all_constraints(
        self,
        task: "Task",
        node: "ComputeNode",
        state: "StateStore",
    ) -> Tuple[bool, List[str]]:
        """Evaluate all hard constraints and return detailed violations.

        Checks performed:

        1. **Node health** -- node must not be failed or recovering.
        2. **CPU capacity** -- at least one free core.
        3. **Memory capacity** -- sufficient free memory.
        4. **Accelerator compatibility** -- GPU available if required.
        5. **Deadline feasibility** -- estimated response time within
           deadline.

        Args:
            task: The task to evaluate.
            node: The candidate compute node.
            state: Current system state.

        Returns:
            A tuple ``(feasible, violations)`` where *feasible* is ``True``
            when all constraints are satisfied and *violations* is a list of
            human-readable strings describing each violated constraint.
        """
        from src.compute.node import AcceleratorType, NodeState

        violations: List[str] = []

        # 1. Node health.
        if node.state == NodeState.FAILED:
            violations.append(
                f"Node '{node.node_id}' is in FAILED state."
            )
        elif node.state == NodeState.RECOVERING:
            violations.append(
                f"Node '{node.node_id}' is RECOVERING."
            )

        # 2. CPU capacity.
        if node.available_cpu_cores() < 1:
            violations.append(
                f"Node '{node.node_id}' has no available CPU cores "
                f"({node._used_cpu_cores}/{node.cpu_cores} in use)."
            )

        # 3. Memory capacity.
        total_memory_mb = node.memory_gb * 1024.0
        if node._used_memory_mb + task.memory_mb > total_memory_mb:
            violations.append(
                f"Node '{node.node_id}' has insufficient memory: "
                f"need {task.memory_mb}MB, "
                f"available {total_memory_mb - node._used_memory_mb:.0f}MB."
            )

        # 4. Accelerator compatibility.
        if task.requires_gpu:
            if node.accelerator not in (
                AcceleratorType.GPU,
                AcceleratorType.NPU,
                AcceleratorType.FPGA,
            ):
                violations.append(
                    f"Node '{node.node_id}' has no GPU/NPU/FPGA accelerator "
                    f"(has {node.accelerator.value}), but task requires GPU."
                )
            elif node.gpu_utilization >= 1.0:
                violations.append(
                    f"Node '{node.node_id}' GPU is fully utilized "
                    f"({node.gpu_utilization:.2f})."
                )

        # 5. Deadline feasibility (simple estimate).
        speed_factor = max(node.get_processing_speed(task.task_type), 0.1)
        exec_time_us = task.wcet_us / speed_factor
        rho = min(node.cpu_utilization, 0.99)
        queue_delay_us = node.queue_depth * (task.wcet_us / speed_factor)
        if rho > 0.0:
            queue_delay_us *= 1.0 / (1.0 - rho)
        estimated_latency_us = int(exec_time_us + queue_delay_us)

        if not self.check_deadline_feasibility(task, node, estimated_latency_us):
            violations.append(
                f"Estimated latency {estimated_latency_us}us exceeds "
                f"task deadline {task.deadline_us}us on node '{node.node_id}'."
            )

        feasible = len(violations) == 0
        return feasible, violations

    def get_feasible_nodes(
        self,
        task: "Task",
        nodes: List["ComputeNode"],
        state: "StateStore",
    ) -> List["ComputeNode"]:
        """Filter a list of nodes to those that satisfy all constraints.

        Args:
            task: The task to be placed.
            nodes: Candidate compute nodes to evaluate.
            state: Current system state.

        Returns:
            List of nodes that pass all constraint checks.  The ordering
            is preserved from the input list.
        """
        feasible_nodes: List["ComputeNode"] = []
        for node in nodes:
            ok, _ = self.check_all_constraints(task, node, state)
            if ok:
                feasible_nodes.append(node)
        return feasible_nodes
