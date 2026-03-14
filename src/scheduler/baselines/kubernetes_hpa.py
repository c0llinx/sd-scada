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

"""Kubernetes HPA-inspired baseline scheduler.

Implements a threshold-based horizontal scaling strategy inspired by the
Kubernetes Horizontal Pod Autoscaler.  An "active set" of nodes expands
or contracts based on average CPU utilization:

* If average utilization > 80 %: scale up (add more nodes to the active set).
* If average utilization < 30 %: scale down (remove nodes from the active set).

A cooldown period prevents oscillatory scaling decisions.  Within the
active set, tasks are placed on the least-loaded node.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from src.scheduler.base_scheduler import BaseScheduler
from src.scheduler.common.placement_result import PlacementResult

if TYPE_CHECKING:
    from src.compute.node import ComputeNode
    from src.network.topology import Topology
    from src.workload.task import Task

logger = logging.getLogger(__name__)

# Default scaling thresholds and cooldown.
_DEFAULT_SCALE_UP_THRESHOLD: float = 0.80
_DEFAULT_SCALE_DOWN_THRESHOLD: float = 0.30
_DEFAULT_COOLDOWN_SECONDS: float = 30.0
_DEFAULT_MIN_ACTIVE_NODES: int = 1


class KubernetesHPAScheduler(BaseScheduler):
    """Threshold-based horizontal autoscaler inspired by Kubernetes HPA.

    The scheduler maintains an "active node set" whose size is adjusted
    based on average CPU utilization.  Scaling decisions are gated by a
    configurable cooldown period to prevent flapping.

    Within the active set, each task is placed on the node with the
    lowest CPU utilization (least-loaded policy).

    Configuration keys:

    * ``scale_up_threshold`` (float): Upper utilization trigger.
      Default 0.80.
    * ``scale_down_threshold`` (float): Lower utilization trigger.
      Default 0.30.
    * ``cooldown_seconds`` (float): Minimum time between scaling events.
      Default 30.0.
    * ``min_active_nodes`` (int): Floor for the active node count.
      Default 1.

    Example:
        >>> scheduler = KubernetesHPAScheduler()
        >>> scheduler.initialize(nodes, topology, {"cooldown_seconds": 15})
        >>> results = scheduler.schedule(tasks, state)
    """

    def __init__(self) -> None:
        """Construct an uninitialised KubernetesHPAScheduler."""
        self._nodes: List[ComputeNode] = []
        self._node_map: Dict[str, ComputeNode] = {}
        self._topology: Topology | None = None
        self._config: Dict[str, Any] = {}
        self._failed_nodes: set[str] = set()

        # Scaling parameters
        self._scale_up_threshold: float = _DEFAULT_SCALE_UP_THRESHOLD
        self._scale_down_threshold: float = _DEFAULT_SCALE_DOWN_THRESHOLD
        self._cooldown_seconds: float = _DEFAULT_COOLDOWN_SECONDS
        self._min_active_nodes: int = _DEFAULT_MIN_ACTIVE_NODES

        # Active node management
        self._active_node_count: int = 0
        self._active_node_ids: List[str] = []
        self._last_scale_time: float = 0.0

        # Metrics tracking
        self._tasks_scheduled: int = 0
        self._tasks_completed: int = 0
        self._scale_up_events: int = 0
        self._scale_down_events: int = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_node_states(state: Any) -> Dict[str, Dict[str, Any]]:
        """Extract node-state dictionary from the state object.

        Supports both ``SystemState``-style and ``StateStore``-style
        interfaces.

        Args:
            state: System state object.

        Returns:
            Mapping of node IDs to state dictionaries.
        """
        if hasattr(state, "node_states"):
            return state.node_states
        if hasattr(state, "get_all_node_states"):
            return state.get_all_node_states()
        return {}

    def _compute_avg_utilization(
        self,
        node_states: Dict[str, Dict[str, Any]],
    ) -> float:
        """Compute average CPU utilization across active, non-failed nodes.

        Args:
            node_states: State dictionary from the system state.

        Returns:
            Average CPU utilization in ``[0.0, 1.0]``, or ``0.0`` if there
            are no active nodes to measure.
        """
        total = 0.0
        count = 0
        for node_id in self._active_node_ids:
            if node_id in self._failed_nodes:
                continue
            ns = node_states.get(node_id, {})
            node = self._node_map.get(node_id)
            cpu_util = ns.get(
                "cpu_utilization", node.cpu_utilization if node else 0.0
            )
            total += cpu_util
            count += 1
        if count == 0:
            return 0.0
        return total / count

    def _maybe_scale(
        self,
        avg_util: float,
        current_time: float,
    ) -> None:
        """Evaluate scaling triggers and adjust the active node set.

        Scaling is only performed if the cooldown period has elapsed since
        the last scaling event.

        * **Scale up**: increase active count by 1 (up to total non-failed
          node count).
        * **Scale down**: decrease active count by 1 (down to
          ``min_active_nodes``).

        Args:
            avg_util: Current average CPU utilization of active nodes.
            current_time: Wall-clock time (``time.monotonic()``).
        """
        if current_time - self._last_scale_time < self._cooldown_seconds:
            return

        # Count total available (non-failed) nodes
        available_count = sum(
            1
            for n in self._nodes
            if n.node_id not in self._failed_nodes
        )

        if avg_util > self._scale_up_threshold:
            if self._active_node_count < available_count:
                self._active_node_count = min(
                    self._active_node_count + 1, available_count
                )
                self._rebuild_active_set()
                self._last_scale_time = current_time
                self._scale_up_events += 1
                logger.info(
                    "K8s-HPA: scale UP -> %d active nodes (avg_util=%.2f).",
                    self._active_node_count,
                    avg_util,
                )

        elif avg_util < self._scale_down_threshold:
            if self._active_node_count > self._min_active_nodes:
                self._active_node_count = max(
                    self._active_node_count - 1, self._min_active_nodes
                )
                self._rebuild_active_set()
                self._last_scale_time = current_time
                self._scale_down_events += 1
                logger.info(
                    "K8s-HPA: scale DOWN -> %d active nodes (avg_util=%.2f).",
                    self._active_node_count,
                    avg_util,
                )

    def _rebuild_active_set(self) -> None:
        """Rebuild the list of active node IDs from the target count.

        Non-failed nodes are selected in the original order up to
        ``active_node_count``.
        """
        active: List[str] = []
        for node in self._nodes:
            if node.node_id in self._failed_nodes:
                continue
            active.append(node.node_id)
            if len(active) >= self._active_node_count:
                break
        self._active_node_ids = active

    # ------------------------------------------------------------------
    # BaseScheduler interface
    # ------------------------------------------------------------------

    def initialize(
        self,
        nodes: List[ComputeNode],
        topology: Topology,
        config: Dict[str, Any],
    ) -> None:
        """Initialize with scaling thresholds and cooldown from config.

        Args:
            nodes: List of all compute nodes.
            topology: Network topology with precomputed paths.
            config: Configuration dictionary.  Recognised keys:

                * ``scale_up_threshold`` (float)
                * ``scale_down_threshold`` (float)
                * ``cooldown_seconds`` (float)
                * ``min_active_nodes`` (int)
        """
        self._nodes = list(nodes)
        self._node_map = {n.node_id: n for n in self._nodes}
        self._topology = topology
        self._config = config
        self._failed_nodes.clear()

        self._scale_up_threshold = float(
            config.get("scale_up_threshold", _DEFAULT_SCALE_UP_THRESHOLD)
        )
        self._scale_down_threshold = float(
            config.get("scale_down_threshold", _DEFAULT_SCALE_DOWN_THRESHOLD)
        )
        self._cooldown_seconds = float(
            config.get("cooldown_seconds", _DEFAULT_COOLDOWN_SECONDS)
        )
        self._min_active_nodes = max(
            1, int(config.get("min_active_nodes", _DEFAULT_MIN_ACTIVE_NODES))
        )

        # Start with minimum active nodes
        self._active_node_count = max(
            self._min_active_nodes, math.ceil(len(self._nodes) / 2)
        )
        self._rebuild_active_set()
        self._last_scale_time = time.monotonic()

        # Reset metrics
        self._tasks_scheduled = 0
        self._tasks_completed = 0
        self._scale_up_events = 0
        self._scale_down_events = 0

        logger.info(
            "KubernetesHPAScheduler initialized with %d nodes, "
            "active=%d, thresholds=(%.2f, %.2f), cooldown=%.1fs.",
            len(self._nodes),
            self._active_node_count,
            self._scale_down_threshold,
            self._scale_up_threshold,
            self._cooldown_seconds,
        )

    def schedule(
        self,
        tasks: List[Task],
        state: Any,
    ) -> List[PlacementResult]:
        """Place tasks using least-loaded policy within the active node set.

        Before placement, the autoscaler evaluates whether to scale the
        active set up or down based on average utilization.

        Args:
            tasks: Batch of pending tasks to schedule.
            state: Current system state providing node utilization data.

        Returns:
            List of placement results for successfully placed tasks.
        """
        if not self._nodes or not tasks:
            return []

        node_states = self._extract_node_states(state)
        current_time = time.monotonic()

        # Evaluate scaling decision
        avg_util = self._compute_avg_utilization(node_states)
        self._maybe_scale(avg_util, current_time)

        results: List[PlacementResult] = []

        for task in tasks:
            best_node: Optional[ComputeNode] = None
            best_cpu: float = float("inf")
            best_queue: int = int(1e9)

            for node_id in self._active_node_ids:
                if node_id in self._failed_nodes:
                    continue

                node = self._node_map.get(node_id)
                if node is None:
                    continue

                if not node.can_accept_task(task):
                    continue

                ns = node_states.get(node_id, {})
                cpu_util = float(
                    ns.get("cpu_utilization", node.cpu_utilization)
                )
                queue_depth = int(ns.get("queue_depth", node.queue_depth))

                if (cpu_util < best_cpu) or (
                    cpu_util == best_cpu and queue_depth < best_queue
                ):
                    best_cpu = cpu_util
                    best_queue = queue_depth
                    best_node = node

            if best_node is not None:
                result = PlacementResult(
                    task_id=task.task_id,
                    assigned_node_id=best_node.node_id,
                    estimated_latency_us=task.wcet_us,
                    estimated_energy_j=0.0,
                    estimated_start_time_us=task.arrival_time_us,
                    metadata={
                        "scheduler": "kubernetes_hpa",
                        "active_nodes": self._active_node_count,
                        "avg_utilization": avg_util,
                    },
                )
                results.append(result)
                self._tasks_scheduled += 1
            else:
                logger.warning(
                    "K8s-HPA: unable to place task '%s' -- "
                    "no feasible node in active set (%d nodes).",
                    task.task_id,
                    self._active_node_count,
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
        """Mark a node as failed and rebuild the active set.

        Args:
            node_id: Identifier of the failed node.
        """
        self._failed_nodes.add(node_id)
        self._rebuild_active_set()
        logger.warning(
            "K8s-HPA: node '%s' failed; active set rebuilt to %d nodes.",
            node_id,
            len(self._active_node_ids),
        )

    def get_name(self) -> str:
        """Return the scheduler name.

        Returns:
            ``"Kubernetes HPA"``.
        """
        return "Kubernetes HPA"

    def get_metrics(self) -> Dict[str, Any]:
        """Return HPA scheduling and scaling metrics.

        Returns:
            Dictionary with task counts, active node count, and scaling
            event counts.
        """
        return {
            "scheduler": self.get_name(),
            "tasks_scheduled": self._tasks_scheduled,
            "tasks_completed": self._tasks_completed,
            "active_node_count": self._active_node_count,
            "total_nodes": len(self._nodes),
            "scale_up_events": self._scale_up_events,
            "scale_down_events": self._scale_down_events,
            "scale_up_threshold": self._scale_up_threshold,
            "scale_down_threshold": self._scale_down_threshold,
            "cooldown_seconds": self._cooldown_seconds,
            "failed_nodes": len(self._failed_nodes),
        }
