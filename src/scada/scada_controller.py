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

"""Central SD-SCADA controller -- the brain of the simulation.

Implements the closed control loop that periodically collects state from
every data-plane agent, updates the global state store, invokes the active
scheduler, pushes flow rules through the SDN controller, and dispatches
task assignments back to agents.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional

from src.core.clock import SimClock
from src.core.event_bus import EventBus
from src.scada.state_store import StateStore

logger = logging.getLogger(__name__)


# ======================================================================
# SystemState dataclass
# ======================================================================


@dataclass
class SystemState:
    """Aggregate snapshot of the entire SD-SCADA system at a single point in time.

    This is the primary input to every scheduler: it contains everything
    the scheduling algorithm needs to make placement, migration, and
    preemption decisions.

    Attributes:
        timestamp_us: Simulation time in microseconds when this snapshot
            was taken.
        node_states: Per-node state dictionaries keyed by node identifier.
            Each dictionary typically contains ``cpu_util``, ``gpu_util``,
            ``memory_used_mb``, ``memory_total_mb``, ``queue_depth``,
            ``running_task_count``, and ``running_task_ids``.
        link_states: Per-link state dictionaries keyed by link identifier
            (e.g. ``"edge_0->agg_0"``).  Each dictionary typically
            contains ``utilization``, ``latency_us``, and
            ``packet_loss``.
        active_tasks: List of task state dictionaries for tasks that are
            currently running or queued on a node.
        pending_tasks: List of task state dictionaries for tasks that have
            been submitted but not yet assigned to any node.
        completed_tasks_since_last: Number of tasks that completed since
            the previous control cycle.
        failed_tasks_since_last: Number of tasks that failed since the
            previous control cycle.
    """

    timestamp_us: int = 0
    node_states: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    link_states: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    active_tasks: List[Dict[str, Any]] = field(default_factory=list)
    pending_tasks: List[Dict[str, Any]] = field(default_factory=list)
    completed_tasks_since_last: int = 0
    failed_tasks_since_last: int = 0


# ======================================================================
# SDScadaController
# ======================================================================


class SDScadaController:
    """Central controller that orchestrates the SD-SCADA control loop.

    The controller is the single point of intelligence in the system.  On
    every control cycle it:

    1. Collects state reports from all data-plane agents.
    2. Updates the global :class:`~src.scada.state_store.StateStore`.
    3. Invokes the active scheduler to produce task placements and
       migration decisions.
    4. Pushes flow rules to the SDN controller for network path setup.
    5. Pushes task assignments to the responsible data-plane agents.
    6. Logs all decisions for post-hoc analysis.

    Args:
        config: Dictionary of controller configuration parameters.  Expected
            keys include ``"control_interval_ms"`` and
            ``"state_sync_interval_ms"``.
        topology: The network :class:`~src.network.topology.Topology`.
        sdn_controller: The :class:`~src.network.sdn_controller.SDNController`.
        state_store: The global :class:`StateStore`.
        event_bus: The simulation :class:`~src.core.event_bus.EventBus`.
        clock: The simulation :class:`~src.core.clock.SimClock`.

    Example::

        controller = SDScadaController(
            config={"control_interval_ms": 10},
            topology=topo,
            sdn_controller=sdn,
            state_store=store,
            event_bus=bus,
            clock=clock,
        )
        controller.set_scheduler(my_scheduler)
        controller.start()
    """

    # Maximum number of control-cycle timing samples to retain.
    _MAX_TIMING_SAMPLES: int = 1000

    def __init__(
        self,
        config: Dict[str, Any],
        topology: Any,
        sdn_controller: Any,
        state_store: StateStore,
        event_bus: EventBus,
        clock: SimClock,
    ) -> None:
        self._config: Dict[str, Any] = config
        self._topology: Any = topology
        self._sdn_controller: Any = sdn_controller
        self._state_store: StateStore = state_store
        self._event_bus: EventBus = event_bus
        self._clock: SimClock = clock

        # Active scheduling algorithm.
        self._scheduler: Optional[Any] = None

        # Policy engine (optional; may be attached later).
        self._policy_engine: Optional[Any] = None

        # Registry of data-plane agents keyed by node_id.
        self._agents: Dict[str, Any] = {}

        # Pending tasks buffer: tasks submitted but not yet scheduled.
        self._pending_tasks: List[Any] = []

        # Running state.
        self._running: bool = False
        self._cycle_count: int = 0

        # Delta counters (reset each cycle).
        self._completed_since_last: int = 0
        self._failed_since_last: int = 0

        # Control-cycle timing history.
        self._cycle_times_us: Deque[int] = deque(
            maxlen=self._MAX_TIMING_SAMPLES
        )

        # Subscribe to lifecycle events.
        self._event_bus.subscribe("task.submitted", self._on_task_submitted)
        self._event_bus.subscribe("task.completed", self._on_task_completed)
        self._event_bus.subscribe("task.failed", self._on_task_failed)
        self._event_bus.subscribe("node.failed", self._on_node_failed)
        self._event_bus.subscribe("node.recovered", self._on_node_recovered)

    # ------------------------------------------------------------------
    # Agent registration
    # ------------------------------------------------------------------

    def register_agent(self, node_id: str, agent: Any) -> None:
        """Register a data-plane agent with the controller.

        Args:
            node_id: Identifier of the node the agent manages.
            agent: The :class:`~src.scada.data_plane_agent.DataPlaneAgent`
                instance.
        """
        self._agents[node_id] = agent
        logger.info("Controller registered agent for node %s", node_id)

    def unregister_agent(self, node_id: str) -> None:
        """Remove a data-plane agent from the controller's registry.

        Args:
            node_id: Identifier of the node whose agent should be removed.
        """
        self._agents.pop(node_id, None)
        logger.info("Controller unregistered agent for node %s", node_id)

    # ------------------------------------------------------------------
    # Start / stop
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Begin the control loop.

        After calling this method the controller is considered *running*.
        The caller is responsible for invoking :meth:`control_cycle`
        periodically (e.g. driven by the simulation engine's main loop).
        """
        self._running = True
        self._cycle_count = 0
        self._event_bus.publish(
            "controller.started", data={}, source="controller"
        )
        logger.info("SDScadaController started")

    def stop(self) -> None:
        """Stop the control loop.

        The controller transitions to a stopped state.  Any in-progress
        control cycle is allowed to complete, but no further cycles will
        execute.
        """
        self._running = False
        self._event_bus.publish(
            "controller.stopped",
            data={"total_cycles": self._cycle_count},
            source="controller",
        )
        logger.info(
            "SDScadaController stopped after %d cycles", self._cycle_count
        )

    # ------------------------------------------------------------------
    # Control cycle
    # ------------------------------------------------------------------

    def control_cycle(self) -> Dict[str, Any]:
        """Execute one iteration of the SD-SCADA control loop.

        The cycle proceeds through six phases:

        1. **Collect** -- gather state reports from all data-plane agents.
        2. **Update** -- push collected state into the global state store.
        3. **Schedule** -- invoke the active scheduler to produce
           assignments and flow rules.
        4. **Flow push** -- install flow rules via the SDN controller.
        5. **Dispatch** -- send task assignments to the target agents.
        6. **Log** -- publish an event summarising the cycle's decisions.

        Returns:
            Dictionary containing:

            - ``"cycle_num"`` -- int, monotonic cycle counter.
            - ``"timestamp_us"`` -- int, simulation time at cycle start.
            - ``"cycle_duration_us"`` -- int, wall-clock time of cycle.
            - ``"tasks_assigned"`` -- int.
            - ``"flows_installed"`` -- int.
            - ``"migrations_initiated"`` -- int.
            - ``"decisions"`` -- dict, raw scheduler output.
        """
        if not self._running:
            return {"error": "controller not running"}

        cycle_start_wall: float = time.monotonic()
        cycle_start_us: int = self._clock.now()
        self._cycle_count += 1

        # -- Phase 1: Collect state from all agents -----------------------
        agent_states: Dict[str, Dict[str, Any]] = {}
        for node_id, agent in self._agents.items():
            try:
                agent_states[node_id] = agent.report_state()
            except Exception:
                logger.exception(
                    "Failed to collect state from agent %s", node_id
                )

        # -- Phase 2: Update global state store ---------------------------
        for node_id, state in agent_states.items():
            self._state_store.update_node_state(
                node_id, state, state.get("timestamp_us", cycle_start_us)
            )

        # Build aggregate system state.
        system_state: SystemState = self.get_system_state()

        # -- Phase 3: Invoke scheduler ------------------------------------
        decisions: Dict[str, Any] = {}
        if self._scheduler is not None:
            try:
                decisions = self._invoke_scheduler(system_state)
            except Exception:
                logger.exception("Scheduler raised an exception")

        # -- Phase 4: Push flow rules -------------------------------------
        flows_installed: int = self._push_flow_rules(
            decisions.get("flow_rules", [])
        )

        # -- Phase 5: Dispatch task assignments ---------------------------
        tasks_assigned: int = self._dispatch_assignments(
            decisions.get("assignments", [])
        )

        # -- Phase 5b: Initiate migrations --------------------------------
        migrations_initiated: int = self._initiate_migrations(
            decisions.get("migrations", [])
        )

        # -- Phase 6: Log decisions ---------------------------------------
        cycle_end_wall: float = time.monotonic()
        cycle_duration_us: int = int(
            (cycle_end_wall - cycle_start_wall) * 1_000_000
        )
        self._cycle_times_us.append(cycle_duration_us)

        # Reset delta counters.
        completed = self._completed_since_last
        failed = self._failed_since_last
        self._completed_since_last = 0
        self._failed_since_last = 0

        cycle_summary: Dict[str, Any] = {
            "cycle_num": self._cycle_count,
            "timestamp_us": cycle_start_us,
            "cycle_duration_us": cycle_duration_us,
            "tasks_assigned": tasks_assigned,
            "flows_installed": flows_installed,
            "migrations_initiated": migrations_initiated,
            "completed_tasks": completed,
            "failed_tasks": failed,
            "decisions": decisions,
        }

        self._event_bus.publish(
            "controller.cycle_complete",
            data=cycle_summary,
            source="controller",
        )
        logger.debug(
            "Control cycle %d completed in %d us "
            "(assigned=%d, flows=%d, migrations=%d)",
            self._cycle_count,
            cycle_duration_us,
            tasks_assigned,
            flows_installed,
            migrations_initiated,
        )
        return cycle_summary

    # ------------------------------------------------------------------
    # Scheduler management
    # ------------------------------------------------------------------

    def set_scheduler(self, scheduler: Any) -> None:
        """Replace the active scheduler.

        Args:
            scheduler: A scheduler instance that exposes a ``schedule``
                method accepting a :class:`SystemState` and returning a
                dict with ``"assignments"``, ``"flow_rules"``, and
                ``"migrations"`` keys.
        """
        old_name: str = (
            type(self._scheduler).__name__
            if self._scheduler is not None
            else "none"
        )
        self._scheduler = scheduler
        new_name: str = type(scheduler).__name__
        self._event_bus.publish(
            "controller.scheduler_changed",
            data={"old": old_name, "new": new_name},
            source="controller",
        )
        logger.info("Scheduler changed: %s -> %s", old_name, new_name)

    def get_scheduler(self) -> Optional[Any]:
        """Return the currently active scheduler, or ``None``.

        Returns:
            The active scheduler instance.
        """
        return self._scheduler

    # ------------------------------------------------------------------
    # System state aggregation
    # ------------------------------------------------------------------

    def get_system_state(self) -> SystemState:
        """Aggregate state from the state store into a :class:`SystemState`.

        Returns:
            A freshly constructed :class:`SystemState` snapshot.
        """
        node_states: Dict[str, Dict[str, Any]] = (
            self._state_store.get_all_node_states()
        )
        link_states: Dict[str, Dict[str, Any]] = (
            self._state_store.get_all_link_states()
        )
        active_tasks: List[Dict[str, Any]] = (
            self._state_store.get_active_tasks()
        )

        # Build pending task list from the internal buffer.
        pending_tasks: List[Dict[str, Any]] = []
        for task in self._pending_tasks:
            if hasattr(task, "__dict__"):
                pending_tasks.append(
                    {
                        k: (v.value if hasattr(v, "value") else v)
                        for k, v in vars(task).items()
                    }
                )
            elif isinstance(task, dict):
                pending_tasks.append(dict(task))

        return SystemState(
            timestamp_us=self._clock.now(),
            node_states=node_states,
            link_states=link_states,
            active_tasks=active_tasks,
            pending_tasks=pending_tasks,
            completed_tasks_since_last=self._completed_since_last,
            failed_tasks_since_last=self._failed_since_last,
        )

    # ------------------------------------------------------------------
    # Failure handling
    # ------------------------------------------------------------------

    def handle_node_failure(self, node_id: str) -> None:
        """React to a compute-node failure.

        Marks the node as failed in the state store, removes it from the
        scheduler's resource pool, and attempts to reschedule any tasks
        that were assigned to the failed node.

        Args:
            node_id: Identifier of the failed node.
        """
        logger.warning("Handling node failure: %s", node_id)

        self._state_store.update_node_state(
            node_id,
            {"status": "failed", "cpu_util": 0.0, "gpu_util": 0.0},
            self._clock.now(),
        )

        # Collect tasks that were running on the failed node and mark them
        # as pending for rescheduling.
        active_tasks = self._state_store.get_active_tasks()
        rescheduled: int = 0
        for task_state in active_tasks:
            if task_state.get("assigned_node_id") == node_id:
                task_state["status"] = "pending"
                task_state["assigned_node_id"] = ""
                self._state_store.update_task_state(
                    task_state.get("task_id", "unknown"),
                    task_state,
                    self._clock.now(),
                )
                # Add a lightweight dict task to pending buffer.
                self._pending_tasks.append(task_state)
                rescheduled += 1

        self._event_bus.publish(
            "controller.node_failure_handled",
            data={
                "node_id": node_id,
                "tasks_rescheduled": rescheduled,
            },
            source="controller",
        )
        logger.info(
            "Node %s failure handled: %d tasks rescheduled",
            node_id,
            rescheduled,
        )

    def handle_node_recovery(self, node_id: str) -> None:
        """React to a compute-node recovery.

        Marks the node as available in the state store so that subsequent
        scheduling cycles can assign tasks to it again.

        Args:
            node_id: Identifier of the recovered node.
        """
        logger.info("Handling node recovery: %s", node_id)

        self._state_store.update_node_state(
            node_id,
            {"status": "available", "cpu_util": 0.0, "gpu_util": 0.0},
            self._clock.now(),
        )

        self._event_bus.publish(
            "controller.node_recovery_handled",
            data={"node_id": node_id},
            source="controller",
        )

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    def get_control_metrics(self) -> Dict[str, Any]:
        """Return control-cycle timing statistics.

        Returns:
            Dictionary with the following keys:

            - ``"total_cycles"`` -- int.
            - ``"avg_cycle_us"`` -- float, arithmetic mean of cycle
              durations.
            - ``"min_cycle_us"`` -- int.
            - ``"max_cycle_us"`` -- int.
            - ``"last_cycle_us"`` -- int (or 0 if no cycles ran).
            - ``"p99_cycle_us"`` -- int, 99th-percentile cycle duration.
        """
        n: int = len(self._cycle_times_us)
        if n == 0:
            return {
                "total_cycles": self._cycle_count,
                "avg_cycle_us": 0.0,
                "min_cycle_us": 0,
                "max_cycle_us": 0,
                "last_cycle_us": 0,
                "p99_cycle_us": 0,
            }

        sorted_times: List[int] = sorted(self._cycle_times_us)
        p99_index: int = min(int(n * 0.99), n - 1)

        return {
            "total_cycles": self._cycle_count,
            "avg_cycle_us": sum(sorted_times) / n,
            "min_cycle_us": sorted_times[0],
            "max_cycle_us": sorted_times[-1],
            "last_cycle_us": self._cycle_times_us[-1],
            "p99_cycle_us": sorted_times[p99_index],
        }

    # ------------------------------------------------------------------
    # Internal: scheduler invocation
    # ------------------------------------------------------------------

    def _invoke_scheduler(
        self, system_state: SystemState
    ) -> Dict[str, Any]:
        """Call the active scheduler with the current system state.

        The scheduler is expected to return a dictionary with the keys:

        - ``"assignments"`` -- list of ``(task, target_node_id)`` tuples.
        - ``"flow_rules"`` -- list of flow-rule objects for the SDN
          controller.
        - ``"migrations"`` -- list of ``(task_id, src, dst)`` tuples.

        Missing keys default to empty lists.

        Args:
            system_state: The aggregated :class:`SystemState`.

        Returns:
            Scheduler decision dictionary.
        """
        if self._scheduler is None:
            return {}

        # The scheduler may accept the system state as a positional arg or
        # as keyword ``state``.
        if hasattr(self._scheduler, "schedule"):
            result = self._scheduler.schedule(system_state)
        else:
            logger.warning(
                "Scheduler %s does not expose a 'schedule' method",
                type(self._scheduler).__name__,
            )
            return {}

        if not isinstance(result, dict):
            result = {}

        result.setdefault("assignments", [])
        result.setdefault("flow_rules", [])
        result.setdefault("migrations", [])

        return result

    # ------------------------------------------------------------------
    # Internal: flow rule push
    # ------------------------------------------------------------------

    def _push_flow_rules(self, flow_rules: List[Any]) -> int:
        """Install flow rules via the SDN controller.

        Args:
            flow_rules: List of flow-rule objects.

        Returns:
            Number of flow rules successfully installed.
        """
        installed: int = 0
        for rule in flow_rules:
            try:
                if hasattr(self._sdn_controller, "install_flow"):
                    self._sdn_controller.install_flow(rule)
                    installed += 1
                elif hasattr(self._sdn_controller, "install_rule"):
                    self._sdn_controller.install_rule(rule)
                    installed += 1
                else:
                    logger.warning(
                        "SDN controller does not expose an install method"
                    )
            except Exception:
                logger.exception("Failed to install flow rule")
        return installed

    # ------------------------------------------------------------------
    # Internal: task dispatch
    # ------------------------------------------------------------------

    def _dispatch_assignments(
        self, assignments: List[Any]
    ) -> int:
        """Send task assignments to data-plane agents.

        Each assignment is a ``(task, target_node_id)`` tuple.

        Args:
            assignments: List of ``(task, node_id)`` tuples.

        Returns:
            Number of tasks successfully assigned.
        """
        assigned: int = 0
        for entry in assignments:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                task, target_node = entry[0], entry[1]
            else:
                continue

            agent = self._agents.get(str(target_node))
            if agent is None:
                logger.warning(
                    "No agent registered for node %s; cannot assign task",
                    target_node,
                )
                continue

            accepted: bool = agent.accept_task(task)
            if accepted:
                # Remove from pending buffer.
                task_id = getattr(task, "task_id", None)
                if task_id is not None:
                    self._pending_tasks = [
                        t
                        for t in self._pending_tasks
                        if getattr(t, "task_id", None) != task_id
                        and (not isinstance(t, dict) or t.get("task_id") != task_id)
                    ]
                # Update task state in the store.
                self._state_store.update_task_state(
                    getattr(task, "task_id", "unknown"),
                    {
                        "status": "queued",
                        "assigned_node_id": str(target_node),
                    },
                    self._clock.now(),
                )
                assigned += 1
            else:
                logger.warning(
                    "Agent %s rejected task %s",
                    target_node,
                    getattr(task, "task_id", "?"),
                )

        return assigned

    # ------------------------------------------------------------------
    # Internal: migration
    # ------------------------------------------------------------------

    def _initiate_migrations(
        self, migrations: List[Any]
    ) -> int:
        """Initiate task migrations between agents.

        Each migration is a ``(task_id, src_node, dst_node)`` tuple.

        Args:
            migrations: List of ``(task_id, src, dst)`` tuples.

        Returns:
            Number of migrations successfully initiated.
        """
        initiated: int = 0
        for entry in migrations:
            if isinstance(entry, (list, tuple)) and len(entry) >= 3:
                task_id, src_node, dst_node = entry[0], entry[1], entry[2]
            else:
                continue

            src_agent = self._agents.get(str(src_node))
            dst_agent = self._agents.get(str(dst_node))

            if src_agent is None or dst_agent is None:
                logger.warning(
                    "Cannot migrate task %s: missing agent (src=%s, dst=%s)",
                    task_id,
                    src_node,
                    dst_node,
                )
                continue

            try:
                task_state: Dict[str, Any] = src_agent.migrate_task_out(
                    str(task_id)
                )
                accepted: bool = dst_agent.migrate_task_in(task_state)
                if accepted:
                    self._state_store.update_task_state(
                        str(task_id),
                        {
                            "status": "queued",
                            "assigned_node_id": str(dst_node),
                        },
                        self._clock.now(),
                    )
                    initiated += 1
                else:
                    logger.warning(
                        "Destination agent %s rejected migrated task %s",
                        dst_node,
                        task_id,
                    )
            except Exception:
                logger.exception(
                    "Migration of task %s from %s to %s failed",
                    task_id,
                    src_node,
                    dst_node,
                )

        return initiated

    # ------------------------------------------------------------------
    # Event callbacks
    # ------------------------------------------------------------------

    def _on_task_submitted(self, event: Any) -> None:
        """Handle a ``task.submitted`` event by buffering the task.

        Args:
            event: An :class:`~src.core.event_bus.Event`.
        """
        task_data = event.data if hasattr(event, "data") else event
        if task_data is not None:
            self._pending_tasks.append(task_data)

    def _on_task_completed(self, event: Any) -> None:
        """Handle a ``task.completed`` event by incrementing the counter.

        Args:
            event: An :class:`~src.core.event_bus.Event`.
        """
        self._completed_since_last += 1

    def _on_task_failed(self, event: Any) -> None:
        """Handle a ``task.failed`` event by incrementing the counter.

        Args:
            event: An :class:`~src.core.event_bus.Event`.
        """
        self._failed_since_last += 1

    def _on_node_failed(self, event: Any) -> None:
        """Handle a ``node.failed`` event by delegating to :meth:`handle_node_failure`.

        Args:
            event: An :class:`~src.core.event_bus.Event`.
        """
        data = event.data if hasattr(event, "data") else {}
        node_id: str = data.get("node_id", "") if isinstance(data, dict) else ""
        if node_id:
            self.handle_node_failure(node_id)

    def _on_node_recovered(self, event: Any) -> None:
        """Handle a ``node.recovered`` event by delegating to :meth:`handle_node_recovery`.

        Args:
            event: An :class:`~src.core.event_bus.Event`.
        """
        data = event.data if hasattr(event, "data") else {}
        node_id: str = data.get("node_id", "") if isinstance(data, dict) else ""
        if node_id:
            self.handle_node_recovery(node_id)

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        scheduler_name: str = (
            type(self._scheduler).__name__
            if self._scheduler is not None
            else "none"
        )
        return (
            f"SDScadaController(running={self._running}, "
            f"cycle={self._cycle_count}, "
            f"agents={len(self._agents)}, "
            f"scheduler={scheduler_name})"
        )
