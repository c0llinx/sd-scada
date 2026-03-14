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

"""Static partition baseline scheduler.

Assigns task types to fixed node groups based on a predefined mapping:

* ``sensing`` / ``actuation`` -> edge nodes
* ``perception`` -> fog or cloud nodes that have a GPU accelerator
* ``planning`` -> fog nodes
* ``monitoring`` -> any node

There is no dynamic adaptation or rebalancing.  Within each partition,
tasks are assigned in round-robin order.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, TYPE_CHECKING

from src.scheduler.base_scheduler import BaseScheduler
from src.scheduler.common.placement_result import PlacementResult

if TYPE_CHECKING:
    from src.compute.node import ComputeNode
    from src.network.topology import Topology
    from src.workload.task import Task

logger = logging.getLogger(__name__)


class StaticPartitionScheduler(BaseScheduler):
    """Fixed task-type-to-node-group mapping with no dynamic rebalancing.

    At initialization, nodes are partitioned into groups based on their
    ``node_type`` and ``accelerator`` attributes.  Each task type is mapped
    to a specific group, and tasks are assigned round-robin within the
    group.

    This baseline represents a traditional static allocation strategy where
    each workload class is hard-coded to a specific tier.

    Example:
        >>> scheduler = StaticPartitionScheduler()
        >>> scheduler.initialize(nodes, topology, {})
        >>> results = scheduler.schedule(tasks, state)
    """

    def __init__(self) -> None:
        """Construct an uninitialised StaticPartitionScheduler."""
        self._nodes: List[ComputeNode] = []
        self._topology: Topology | None = None
        self._config: Dict[str, Any] = {}
        # Partition: task_type -> list of eligible node IDs
        self._partitions: Dict[str, List[str]] = {}
        # Round-robin index per task type
        self._rr_indices: Dict[str, int] = {}
        self._node_map: Dict[str, ComputeNode] = {}
        self._failed_nodes: set[str] = set()
        self._tasks_scheduled: int = 0
        self._tasks_completed: int = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_partitions(self) -> None:
        """Partition nodes into groups by task type affinity.

        The mapping is:

        * ``sensing`` -> edge nodes
        * ``actuation`` -> edge nodes
        * ``perception`` -> fog/cloud nodes with GPU/NPU/FPGA accelerator
        * ``planning`` -> fog nodes
        * ``monitoring`` -> all nodes

        If a partition ends up empty, all nodes are used as a fallback.
        """
        from src.compute.node import NodeType, AcceleratorType

        edge_nodes: List[str] = []
        fog_nodes: List[str] = []
        cloud_nodes: List[str] = []
        gpu_nodes: List[str] = []
        all_node_ids: List[str] = []

        for node in self._nodes:
            all_node_ids.append(node.node_id)
            if node.node_type == NodeType.EDGE:
                edge_nodes.append(node.node_id)
            elif node.node_type == NodeType.FOG:
                fog_nodes.append(node.node_id)
            elif node.node_type == NodeType.CLOUD:
                cloud_nodes.append(node.node_id)

            if node.accelerator in (
                AcceleratorType.GPU,
                AcceleratorType.NPU,
                AcceleratorType.FPGA,
            ):
                gpu_nodes.append(node.node_id)

        # Perception targets fog/cloud nodes with GPU; fallback to all
        perception_candidates = [
            nid
            for nid in gpu_nodes
            if self._node_map[nid].node_type in (NodeType.FOG, NodeType.CLOUD)
        ]

        self._partitions = {
            "sensing": edge_nodes if edge_nodes else all_node_ids,
            "actuation": edge_nodes if edge_nodes else all_node_ids,
            "perception": perception_candidates if perception_candidates else all_node_ids,
            "planning": fog_nodes if fog_nodes else all_node_ids,
            "monitoring": all_node_ids,
        }

        self._rr_indices = {tt: 0 for tt in self._partitions}

        for task_type, node_ids in self._partitions.items():
            logger.debug(
                "  Partition '%s': %d nodes -> %s",
                task_type,
                len(node_ids),
                node_ids,
            )

    # ------------------------------------------------------------------
    # BaseScheduler interface
    # ------------------------------------------------------------------

    def initialize(
        self,
        nodes: List[ComputeNode],
        topology: Topology,
        config: Dict[str, Any],
    ) -> None:
        """Initialize the scheduler and build static partitions.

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
        self._build_partitions()
        logger.info(
            "StaticPartitionScheduler initialized with %d nodes, %d partitions.",
            len(self._nodes),
            len(self._partitions),
        )

    def schedule(
        self,
        tasks: List[Task],
        state: Any,
    ) -> List[PlacementResult]:
        """Assign tasks to their statically partitioned node groups.

        Within each partition, tasks are distributed round-robin.  Failed
        nodes and nodes that cannot accept the task are skipped.

        Args:
            tasks: Batch of pending tasks to schedule.
            state: Current system state (unused by static partition).

        Returns:
            List of placement results for successfully placed tasks.
        """
        if not self._nodes:
            return []

        results: List[PlacementResult] = []

        for task in tasks:
            task_type = task.task_type
            # Fallback for unknown task types: use monitoring partition (all)
            partition = self._partitions.get(
                task_type, self._partitions.get("monitoring", [])
            )

            if not partition:
                logger.warning(
                    "StaticPartition: no partition for task type '%s', "
                    "task '%s' cannot be placed.",
                    task_type,
                    task.task_id,
                )
                continue

            num_candidates = len(partition)
            start_index = self._rr_indices.get(task_type, 0)
            placed = False

            for offset in range(num_candidates):
                idx = (start_index + offset) % num_candidates
                node_id = partition[idx]

                if node_id in self._failed_nodes:
                    continue

                node = self._node_map.get(node_id)
                if node is None:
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
                        "scheduler": "static_partition",
                        "partition": task_type,
                    },
                )
                results.append(result)
                self._tasks_scheduled += 1
                self._rr_indices[task_type] = (idx + 1) % num_candidates
                placed = True
                break

            if not placed:
                logger.warning(
                    "StaticPartition: unable to place task '%s' "
                    "(type='%s') -- no feasible node in partition.",
                    task.task_id,
                    task_type,
                )

        return results

    def on_task_complete(self, task_id: str, result: Dict[str, Any]) -> None:
        """Record task completion.

        Args:
            task_id: Identifier of the completed task.
            result: Completion metadata dictionary.
        """
        self._tasks_completed += 1

    def on_node_failure(self, node_id: str) -> None:
        """Mark a node as failed so it is excluded from its partition.

        Args:
            node_id: Identifier of the failed node.
        """
        self._failed_nodes.add(node_id)
        logger.warning(
            "StaticPartition: node '%s' marked as failed.", node_id
        )

    def get_name(self) -> str:
        """Return the scheduler name.

        Returns:
            ``"Static Partition"``.
        """
        return "Static Partition"

    def get_metrics(self) -> Dict[str, Any]:
        """Return static partition scheduling metrics.

        Returns:
            Dictionary with task counts, partition sizes, and failed nodes.
        """
        return {
            "scheduler": self.get_name(),
            "tasks_scheduled": self._tasks_scheduled,
            "tasks_completed": self._tasks_completed,
            "partition_sizes": {
                tt: len(nodes) for tt, nodes in self._partitions.items()
            },
            "failed_nodes": len(self._failed_nodes),
        }
