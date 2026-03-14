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

"""Standardised placement result produced by every scheduler.

:class:`PlacementResult` captures the full output of a scheduling decision
for a single task, including the assigned node, estimated performance
metrics, migration metadata, and SDN flow-rule directives.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class PlacementResult:
    """Immutable record describing where and how a task has been placed.

    Every scheduler -- whether the proposed SD-SCADA algorithm or a baseline
    -- must emit one :class:`PlacementResult` per successfully placed task.
    The experiment harness consumes these objects to execute the placement,
    install flow rules, and record metrics.

    Attributes:
        task_id: Unique identifier of the task being placed.
        assigned_node_id: Identifier of the compute node that will execute
            the task.
        estimated_latency_us: Predicted end-to-end latency in microseconds
            as estimated by the scheduler's latency model.
        estimated_energy_j: Predicted energy consumption in joules for the
            execution of this task on the assigned node.
        estimated_start_time_us: Predicted absolute start time in
            microseconds (simulation clock).
        migration_required: ``True`` if the task must be migrated from
            another node rather than placed fresh.
        migration_source: If *migration_required* is ``True``, the
            identifier of the source node from which the task is being
            migrated.  Empty string otherwise.
        flow_rules: List of SDN flow-rule dictionaries to be installed on
            switches along the data path.  Each dictionary typically
            contains keys such as ``"switch_id"``, ``"match_fields"``,
            ``"actions"``, and ``"priority"``.
        metadata: Arbitrary key-value metadata for extensibility.  May
            include fields such as ``"partition_id"``,
            ``"optimization_score"``, ``"decision_time_ns"``, etc.

    Example:
        >>> pr = PlacementResult(
        ...     task_id="task_sensing_0",
        ...     assigned_node_id="edge_3",
        ...     estimated_latency_us=450,
        ...     estimated_energy_j=0.002,
        ...     estimated_start_time_us=10050,
        ... )
        >>> pr.migration_required
        False
    """

    task_id: str
    assigned_node_id: str
    estimated_latency_us: int
    estimated_energy_j: float
    estimated_start_time_us: int
    migration_required: bool = False
    migration_source: str = ""
    flow_rules: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the placement result to a plain dictionary.

        Returns:
            Dictionary representation suitable for JSON serialization or
            logging.
        """
        return {
            "task_id": self.task_id,
            "assigned_node_id": self.assigned_node_id,
            "estimated_latency_us": self.estimated_latency_us,
            "estimated_energy_j": self.estimated_energy_j,
            "estimated_start_time_us": self.estimated_start_time_us,
            "migration_required": self.migration_required,
            "migration_source": self.migration_source,
            "flow_rules": list(self.flow_rules),
            "metadata": dict(self.metadata),
        }

    def __repr__(self) -> str:
        mig = f", migration={self.migration_source}" if self.migration_required else ""
        return (
            f"PlacementResult(task={self.task_id!r}, "
            f"node={self.assigned_node_id!r}, "
            f"latency={self.estimated_latency_us}us, "
            f"energy={self.estimated_energy_j:.4f}J"
            f"{mig})"
        )
