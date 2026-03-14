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

"""REST-like northbound API abstraction for the SD-SCADA controller.

Provides a programmatic interface that mimics a REST API without requiring
an actual HTTP server.  External management tools, dashboards, and
experiment scripts interact with the running simulation through method calls
on the :class:`NorthboundAPI` instance.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class NorthboundAPI:
    """Simulated REST-like northbound API for the SD-SCADA controller.

    Each public method corresponds to an API endpoint.  Return values are
    plain dictionaries that would map directly to JSON response bodies in a
    real deployment.

    Args:
        scada_controller: The :class:`~src.scada.scada_controller.SDScadaController`
            instance that this API exposes.

    Example::

        api = NorthboundAPI(controller)
        status = api.get_system_status()
        print(status["total_nodes"])
    """

    def __init__(self, scada_controller: Any) -> None:
        """Initialise the northbound API.

        Args:
            scada_controller: The central SD-SCADA controller object.
        """
        self._controller: Any = scada_controller

    # ------------------------------------------------------------------
    # System-level endpoints
    # ------------------------------------------------------------------

    def get_system_status(self) -> Dict[str, Any]:
        """Return overall system health and summary statistics.

        Corresponds to ``GET /api/v1/system/status``.

        Returns:
            Dictionary with the following keys:

            - ``"status"`` -- str, one of ``"healthy"``, ``"degraded"``,
              ``"critical"``.
            - ``"timestamp_us"`` -- int, current simulation time.
            - ``"total_nodes"`` -- int, number of known compute nodes.
            - ``"active_tasks"`` -- int, number of running/queued tasks.
            - ``"pending_tasks"`` -- int, tasks awaiting scheduling.
            - ``"completed_tasks"`` -- int, tasks completed since last
              report.
            - ``"failed_tasks"`` -- int, tasks failed since last report.
            - ``"scheduler"`` -- str, name of the active scheduler.
            - ``"control_cycle_avg_us"`` -- float, average control-cycle
              duration.
        """
        system_state = self._controller.get_system_state()
        metrics = self._controller.get_control_metrics()

        total_nodes: int = len(system_state.node_states)
        active_count: int = len(system_state.active_tasks)
        pending_count: int = len(system_state.pending_tasks)

        # Determine health status.
        status: str = "healthy"
        if system_state.failed_tasks_since_last > 0:
            status = "degraded"

        # Check for high utilisation across nodes.
        for node_state in system_state.node_states.values():
            cpu_util = node_state.get("cpu_util", 0.0) if isinstance(
                node_state, dict
            ) else 0.0
            if cpu_util > 0.95:
                status = "critical"
                break

        scheduler = self._controller.get_scheduler()
        scheduler_name: str = (
            type(scheduler).__name__ if scheduler is not None else "none"
        )

        return {
            "status": status,
            "timestamp_us": system_state.timestamp_us,
            "total_nodes": total_nodes,
            "active_tasks": active_count,
            "pending_tasks": pending_count,
            "completed_tasks": system_state.completed_tasks_since_last,
            "failed_tasks": system_state.failed_tasks_since_last,
            "scheduler": scheduler_name,
            "control_cycle_avg_us": metrics.get("avg_cycle_us", 0.0),
        }

    # ------------------------------------------------------------------
    # Node endpoints
    # ------------------------------------------------------------------

    def get_node_status(self, node_id: str) -> Dict[str, Any]:
        """Return the detailed status of a single compute node.

        Corresponds to ``GET /api/v1/nodes/{node_id}``.

        Args:
            node_id: Identifier of the node to query.

        Returns:
            Dictionary with node resource utilisation, queue depth, and
            running task identifiers.  Returns an ``"error"`` key if the
            node is unknown.
        """
        state_store = getattr(self._controller, "_state_store", None)
        if state_store is None:
            return {"error": "state store unavailable"}

        node_state: Optional[Dict[str, Any]] = state_store.get_node_state(
            node_id
        )
        if node_state is None:
            return {"error": f"node '{node_id}' not found", "node_id": node_id}

        return {
            "node_id": node_id,
            **node_state,
        }

    # ------------------------------------------------------------------
    # Task endpoints
    # ------------------------------------------------------------------

    def get_task_status(self, task_id: str) -> Dict[str, Any]:
        """Return the status of a single task.

        Corresponds to ``GET /api/v1/tasks/{task_id}``.

        Args:
            task_id: Identifier of the task to query.

        Returns:
            Dictionary with the task's current state.  Returns an
            ``"error"`` key if the task is unknown.
        """
        state_store = getattr(self._controller, "_state_store", None)
        if state_store is None:
            return {"error": "state store unavailable"}

        task_state: Optional[Dict[str, Any]] = state_store.get_task_state(
            task_id
        )
        if task_state is None:
            return {"error": f"task '{task_id}' not found", "task_id": task_id}

        return {
            "task_id": task_id,
            **task_state,
        }

    def submit_task(self, task_spec: Dict[str, Any]) -> str:
        """Submit a new task to the system for scheduling.

        Corresponds to ``POST /api/v1/tasks``.

        A task identifier is generated if the caller does not supply one.
        The task specification is forwarded to the controller's event bus
        so that it is picked up in the next control cycle.

        Args:
            task_spec: Dictionary describing the task.  At minimum should
                contain ``"task_type"``, ``"wcet_us"``, ``"deadline_us"``,
                ``"priority"``, ``"memory_mb"``, and ``"data_size_kb"``.

        Returns:
            The ``task_id`` assigned to the submitted task.
        """
        task_id: str = task_spec.get("task_id", f"task_{uuid.uuid4().hex[:12]}")
        task_spec["task_id"] = task_id

        # Publish the submission event for the controller to pick up.
        event_bus = getattr(self._controller, "_event_bus", None)
        if event_bus is not None:
            event_bus.publish(
                "task.submitted",
                data=task_spec,
                source="northbound_api",
            )

        logger.info("NorthboundAPI: submitted task %s", task_id)
        return task_id

    # ------------------------------------------------------------------
    # Policy endpoint
    # ------------------------------------------------------------------

    def set_policy(self, policy_name: str, params: Dict[str, Any]) -> bool:
        """Set or update a control policy at runtime.

        Corresponds to ``PUT /api/v1/policies/{policy_name}``.

        Args:
            policy_name: Name of the policy to create or update.
            params: Policy parameters.  Must include ``"type"`` (a
                :class:`~src.scada.policy_engine.PolicyType` value string)
                and may include ``"priority"`` and any override weights.

        Returns:
            ``True`` if the policy was successfully installed; ``False``
            otherwise.
        """
        from src.scada.policy_engine import Policy, PolicyType

        policy_type_str: str = params.get("type", "balanced")
        try:
            policy_type = PolicyType(policy_type_str)
        except ValueError:
            logger.error(
                "NorthboundAPI: unknown policy type '%s'", policy_type_str
            )
            return False

        priority: int = params.get("priority", 0)
        policy = Policy(
            name=policy_name,
            type=policy_type,
            parameters=params,
            priority=priority,
        )

        policy_engine = getattr(self._controller, "_policy_engine", None)
        if policy_engine is None:
            logger.error("NorthboundAPI: policy engine unavailable")
            return False

        policy_engine.add_policy(policy)
        logger.info(
            "NorthboundAPI: installed policy '%s' (type=%s, priority=%d)",
            policy_name,
            policy_type_str,
            priority,
        )
        return True

    # ------------------------------------------------------------------
    # Metrics endpoint
    # ------------------------------------------------------------------

    def get_metrics(
        self, metric_name: str, start_us: int, end_us: int
    ) -> Dict[str, Any]:
        """Return time-series metric data within a time window.

        Corresponds to ``GET /api/v1/metrics/{metric_name}?start=...&end=...``.

        The method queries the state store for historical records matching
        *metric_name* within ``[start_us, end_us]``.

        Args:
            metric_name: The entity identifier or metric key to query
                (e.g. a node_id or link_id whose history contains the
                desired metric).
            start_us: Start of the time window in simulation microseconds.
            end_us: End of the time window in simulation microseconds.

        Returns:
            Dictionary with ``"metric_name"``, ``"start_us"``,
            ``"end_us"``, and ``"data_points"`` (list of dicts).
        """
        state_store = getattr(self._controller, "_state_store", None)
        if state_store is None:
            return {
                "metric_name": metric_name,
                "start_us": start_us,
                "end_us": end_us,
                "data_points": [],
                "error": "state store unavailable",
            }

        window_us: int = end_us - start_us
        history: List[Dict[str, Any]] = state_store.get_history(
            metric_name, window_us
        )

        # Filter to the exact [start_us, end_us] range.
        filtered: List[Dict[str, Any]] = [
            entry
            for entry in history
            if start_us <= entry.get("timestamp_us", 0) <= end_us
        ]

        return {
            "metric_name": metric_name,
            "start_us": start_us,
            "end_us": end_us,
            "data_points": filtered,
        }

    # ------------------------------------------------------------------
    # Topology endpoint
    # ------------------------------------------------------------------

    def get_topology(self) -> Dict[str, Any]:
        """Return a summary of the network topology.

        Corresponds to ``GET /api/v1/topology``.

        Returns:
            Dictionary with ``"switches"``, ``"links"``, and ``"hosts"``
            lists extracted from the controller's topology object.
        """
        topology = getattr(self._controller, "_topology", None)
        if topology is None:
            return {"switches": [], "links": [], "hosts": []}

        switches: List[str] = []
        if hasattr(topology, "get_switches"):
            switches = topology.get_switches()

        hosts: List[str] = []
        if hasattr(topology, "get_hosts"):
            hosts = topology.get_hosts()

        # Extract link information from the graph.
        links: List[Dict[str, Any]] = []
        if hasattr(topology, "graph"):
            for u, v, data in topology.graph.edges(data=True):
                link_info: Dict[str, Any] = {
                    "src": u,
                    "dst": v,
                    "bandwidth_mbps": data.get("bandwidth_mbps", 0),
                    "base_latency_us": data.get("base_latency_us", 0),
                    "utilization": data.get("utilization", 0.0),
                }
                links.append(link_info)

        return {
            "switches": switches,
            "links": links,
            "hosts": hosts,
        }

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        ctrl_type = type(self._controller).__name__
        return f"NorthboundAPI(controller={ctrl_type})"
