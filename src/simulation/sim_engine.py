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

"""SimPy-based discrete-event simulation engine for SD-SCADA.

Wraps a :class:`simpy.Environment` with SD-SCADA-specific processes for task
arrival, control-cycle scheduling, state synchronization, fault injection,
and periodic metrics collection.  All internal time is tracked in
microseconds for high-precision real-time analysis.
"""

from __future__ import annotations

import logging
import time as wall_time
from typing import Any, Callable, Dict, Generator, List, Optional, TYPE_CHECKING

import numpy as np
import simpy

from src.core.clock import SimClock
from src.core.event_bus import EventBus
from src.core.metrics_collector import MetricsCollector
from src.simulation.sim_hooks import SimHooks
from src.workload.task import Task, TaskPriority, TaskStatus

if TYPE_CHECKING:
    from src.compute.node import ComputeNode
    from src.network.topology import Topology
    from src.scada.state_store import StateStore
    from src.scheduler.base_scheduler import BaseScheduler
    from src.simulation.sim_compute import SimCompute
    from src.simulation.sim_network import SimNetwork
    from src.workload.workload_generator import WorkloadGenerator

logger = logging.getLogger("sd_scada.simulation.engine")


class SimEngine:
    """SimPy-based discrete-event simulation engine for SD-SCADA experiments.

    The engine orchestrates the entire simulation lifecycle: wiring components
    together, spawning SimPy processes for task arrival, scheduling control
    cycles, state synchronization, fault injection, and metrics sampling.

    Time resolution is microsecond-level. SimPy's ``env.now`` (a float) is
    used internally, but all values stored in metrics and exposed via the
    public API are converted to ``int`` microseconds.

    Args:
        config: Configuration dictionary (typically derived from
            :class:`FullConfig`).
        rng_seed: Seed for the NumPy random number generator, ensuring
            reproducibility across trials.

    Example:
        >>> engine = SimEngine(config={"experiment": {"sim_duration_s": 60}}, rng_seed=42)
        >>> engine.setup(topology, nodes, scheduler, workload_gen)
        >>> results = engine.run(duration_s=60.0, warmup_s=5.0)
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None, rng_seed: Optional[int] = None) -> None:
        if config is None:
            config = {}
        if rng_seed is None:
            rng_seed = int(config.get("experiment", {}).get("seed", 42))
        self._config: Dict[str, Any] = config
        self._rng_seed: int = rng_seed
        self._rng: np.random.Generator = np.random.default_rng(rng_seed)

        # SimPy environment (time unit = microseconds).
        self.env: simpy.Environment = simpy.Environment()

        # Core infrastructure.
        self.clock: SimClock = SimClock(start_time_us=0)
        self.event_bus: EventBus = EventBus(history_size=50_000)
        self.metrics: MetricsCollector = MetricsCollector()
        self.hooks: SimHooks = SimHooks(self.metrics, self.event_bus)

        # Components set during setup().
        self._topology: Optional["Topology"] = None
        self._nodes: List["ComputeNode"] = []
        self._scheduler: Optional["BaseScheduler"] = None
        self._workload_gen: Optional["WorkloadGenerator"] = None
        self._sim_network: Optional["SimNetwork"] = None
        self._sim_compute: Optional["SimCompute"] = None
        self._state_store: Optional["StateStore"] = None

        # Control flags.
        self._paused: bool = False
        self._pause_event: Optional[simpy.Event] = None
        self._is_setup: bool = False

        # Internal state.
        self._pending_tasks: List[Task] = []
        self._all_tasks: Dict[str, Task] = {}
        self._control_cycle_count: int = 0
        self._warmup_us: int = 0

        # Configuration shortcuts.
        exp_cfg = config.get("experiment", {})
        sd_scada_cfg = config.get("sd_scada", {})
        workload_cfg = config.get("workload", {})
        fault_cfg = config.get("faults", {})

        self._control_interval_us: int = int(
            sd_scada_cfg.get("control_interval_ms", 10) * 1000
        )
        self._state_sync_interval_us: int = int(
            sd_scada_cfg.get("state_sync_interval_ms", 5) * 1000
        )
        self._arrival_rate_hz: float = float(
            workload_cfg.get("arrival_rate_hz", 500)
        )
        self._burst_probability: float = float(
            workload_cfg.get("burst_probability", 0.05)
        )
        self._burst_multiplier: int = int(
            workload_cfg.get("burst_multiplier", 10)
        )
        self._metrics_sample_interval_us: int = int(
            exp_cfg.get("metrics_sample_interval_us", 100_000)
        )
        self._faults_enabled: bool = bool(fault_cfg.get("enabled", True))
        self._node_crash_rate: float = float(
            fault_cfg.get("node_crash_rate_per_hour", 0.5)
        )
        self._link_failure_rate: float = float(
            fault_cfg.get("link_failure_rate_per_hour", 0.2)
        )
        self._recovery_time_range_us: List[int] = [
            int(v * 1000) for v in fault_cfg.get("recovery_time_ms", [50, 500])
        ]

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup(
        self,
        topology: "Topology",
        nodes: List["ComputeNode"],
        scheduler: "BaseScheduler",
        workload_gen: "WorkloadGenerator",
        sim_network: Optional["SimNetwork"] = None,
        sim_compute: Optional["SimCompute"] = None,
        state_store: Optional["StateStore"] = None,
    ) -> None:
        """Wire all simulation components together.

        Must be called before :meth:`run`. Sets up the topology, compute
        nodes, scheduler, workload generator, and optionally the SimPy-level
        network and compute simulators.

        Args:
            topology: The network topology graph.
            nodes: List of all compute nodes (edge, fog, cloud).
            scheduler: The scheduler instance to use for task placement.
            workload_gen: The workload generator for task creation.
            sim_network: Optional SimPy-level network simulator. If
                ``None``, network delays are estimated analytically.
            sim_compute: Optional SimPy-level compute simulator. If
                ``None``, a default one is created.
            state_store: Optional global state store. If ``None``, a new
                :class:`StateStore` is created.
        """
        self._topology = topology
        self._nodes = list(nodes)
        self._scheduler = scheduler
        self._workload_gen = workload_gen
        self._sim_network = sim_network
        self._sim_compute = sim_compute

        # Lazy import to avoid circular dependencies.
        if state_store is None:
            from src.scada.state_store import StateStore
            self._state_store = StateStore()
        else:
            self._state_store = state_store

        # Initialize the scheduler with the topology and node pool.
        scheduler.initialize(
            nodes=self._nodes,
            topology=topology,
            config=self._config,
        )

        # Initialize node states in the state store.
        for node in self._nodes:
            self._state_store.update_node_state(
                node.node_id,
                node.get_state_snapshot(),
                timestamp_us=0,
            )

        self._is_setup = True
        logger.info(
            "SimEngine setup complete: %d nodes, scheduler=%s",
            len(self._nodes),
            scheduler.get_name(),
        )

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def run(
        self,
        duration_s: float,
        warmup_s: float = 0.0,
    ) -> Dict[str, Any]:
        """Run the simulation for the specified duration.

        Spawns all internal SimPy processes and advances the SimPy
        environment. After the warmup period, metrics collection begins.
        Returns a summary dictionary of all collected statistics.

        Args:
            duration_s: Total simulation duration in seconds.
            warmup_s: Duration of the warmup period in seconds. Metrics
                collected during warmup are excluded from the final results.

        Returns:
            Dictionary containing summary statistics including latency
            percentiles, throughput, deadline-miss ratios, utilization
            averages, and hook counters.

        Raises:
            RuntimeError: If :meth:`setup` has not been called.
        """
        if not self._is_setup:
            raise RuntimeError(
                "SimEngine.setup() must be called before run()."
            )

        duration_us = int(duration_s * 1_000_000)
        self._warmup_us = int(warmup_s * 1_000_000)

        logger.info(
            "Starting simulation: duration=%.1f s, warmup=%.1f s, seed=%d",
            duration_s,
            warmup_s,
            self._rng_seed,
        )

        wall_start = wall_time.monotonic()

        # Spawn all SimPy processes.
        self.env.process(self._task_arrival_process(duration_us))
        self.env.process(self._control_cycle_process(duration_us))
        self.env.process(self._state_sync_process(duration_us))
        self.env.process(self._metrics_collection_process(duration_us))
        if self._faults_enabled:
            self.env.process(self._fault_injection_process(duration_us))

        # Run the simulation.
        self.env.run(until=duration_us)

        wall_elapsed = wall_time.monotonic() - wall_start

        # Synchronize the logical clock.
        self.clock.advance(duration_us)

        logger.info(
            "Simulation complete: wall_time=%.2f s, sim_time=%.1f s",
            wall_elapsed,
            duration_s,
        )

        return self._collect_summary(duration_us, wall_elapsed)

    # ------------------------------------------------------------------
    # Pause / Resume
    # ------------------------------------------------------------------

    def pause(self) -> None:
        """Pause the simulation.

        Creates a pending SimPy event that blocks all processes until
        :meth:`resume` is called. Useful for interactive debugging.
        """
        if not self._paused:
            self._paused = True
            self._pause_event = self.env.event()
            logger.info("Simulation paused at t=%d us", self.get_current_time_us())

    def resume(self) -> None:
        """Resume a paused simulation.

        Triggers the pending pause event so that all blocked processes
        can continue.
        """
        if self._paused and self._pause_event is not None:
            self._paused = False
            self._pause_event.succeed()
            self._pause_event = None
            logger.info("Simulation resumed at t=%d us", self.get_current_time_us())

    # ------------------------------------------------------------------
    # Time helpers
    # ------------------------------------------------------------------

    def get_current_time_us(self) -> int:
        """Return the current simulation time in microseconds.

        Returns:
            Integer microsecond timestamp derived from the SimPy
            environment clock.
        """
        return int(self.env.now)

    # ------------------------------------------------------------------
    # Process management
    # ------------------------------------------------------------------

    def add_process(
        self, generator: Generator[simpy.events.Event, Any, Any],
    ) -> simpy.events.Process:
        """Register an external SimPy generator as a process.

        Args:
            generator: A Python generator that yields SimPy events.

        Returns:
            The :class:`simpy.events.Process` wrapping the generator.
        """
        return self.env.process(generator)

    def schedule_event(
        self, delay_us: int, callback: Callable[[], None],
    ) -> None:
        """Schedule a one-shot callback after a delay.

        Creates a SimPy process that waits for ``delay_us`` microseconds
        then invokes the callback.

        Args:
            delay_us: Delay in microseconds before the callback fires.
            callback: Zero-argument callable to invoke.
        """
        def _deferred() -> Generator[simpy.events.Event, Any, None]:
            yield self.env.timeout(delay_us)
            callback()

        self.env.process(_deferred())

    # ------------------------------------------------------------------
    # Internal SimPy processes
    # ------------------------------------------------------------------

    def _maybe_wait_for_resume(self) -> Generator[simpy.events.Event, Any, None]:
        """Yield if the simulation is paused, blocking until resume."""
        if self._paused and self._pause_event is not None:
            yield self._pause_event

    def _task_arrival_process(
        self, duration_us: int,
    ) -> Generator[simpy.events.Event, Any, None]:
        """SimPy process that generates tasks according to workload config.

        Uses Poisson arrivals with optional burst behavior. Each arriving
        task is added to the pending queue and a ``task.arrived`` event is
        published.

        Args:
            duration_us: Total simulation duration in microseconds.
        """
        if self._arrival_rate_hz <= 0:
            return

        mean_interarrival_us = 1_000_000.0 / self._arrival_rate_hz
        task_counter = 0
        task_profiles = list(
            self._config.get("workload", {}).get(
                "task_profiles", {}
            ).keys()
        )
        if not task_profiles:
            task_profiles = [
                "sensing", "perception", "planning",
                "actuation", "monitoring",
            ]

        # Probability distribution for task type selection.
        type_weights = {
            "sensing": 0.30,
            "perception": 0.15,
            "planning": 0.15,
            "actuation": 0.20,
            "monitoring": 0.20,
        }
        # Normalize for available profiles.
        weights = np.array(
            [type_weights.get(p, 1.0 / len(task_profiles)) for p in task_profiles],
            dtype=np.float64,
        )
        weights /= weights.sum()

        while self.env.now < duration_us:
            yield from self._maybe_wait_for_resume()

            # Sample inter-arrival time (exponential for Poisson process).
            interarrival = max(1.0, self._rng.exponential(mean_interarrival_us))
            yield self.env.timeout(interarrival)

            if self.env.now >= duration_us:
                break

            # Determine if this is a burst event.
            is_burst = self._rng.random() < self._burst_probability
            num_tasks = self._burst_multiplier if is_burst else 1

            for _ in range(num_tasks):
                # Select task type.
                task_type = self._rng.choice(task_profiles, p=weights)

                # Get task profile configuration.
                profiles_cfg = self._config.get("workload", {}).get(
                    "task_profiles", {}
                )
                profile = profiles_cfg.get(task_type, {})

                # Sample WCET from profile range.
                wcet_range = profile.get("wcet_us", [100, 500])
                if isinstance(wcet_range, list) and len(wcet_range) == 2:
                    wcet = int(self._rng.integers(wcet_range[0], wcet_range[1] + 1))
                else:
                    wcet = int(wcet_range) if not isinstance(wcet_range, list) else 500

                # Map priority string to TaskPriority enum.
                priority_str = profile.get("priority", "medium")
                priority_map = {
                    "critical": TaskPriority.CRITICAL,
                    "high": TaskPriority.HIGH,
                    "medium": TaskPriority.MEDIUM,
                    "low": TaskPriority.LOW,
                }
                priority = priority_map.get(priority_str.lower(), TaskPriority.MEDIUM)

                task = Task(
                    task_id=f"task_{task_type}_{task_counter}",
                    task_type=task_type,
                    wcet_us=wcet,
                    deadline_us=profile.get("deadline_us", 1000),
                    arrival_time_us=int(self.env.now),
                    priority=priority,
                    memory_mb=profile.get("memory_mb", 10),
                    data_size_kb=profile.get("data_size_kb", 50),
                    requires_gpu=profile.get("requires_gpu", False),
                )

                task_counter += 1
                self._pending_tasks.append(task)
                self._all_tasks[task.task_id] = task

                # Fire arrival hook (skip during warmup for metric recording
                # but still generate tasks).
                self.hooks.on_task_arrived(task)

    def _control_cycle_process(
        self, duration_us: int,
    ) -> Generator[simpy.events.Event, Any, None]:
        """SimPy process implementing the periodic SD-SCADA control loop.

        Each cycle:
        1. Collects pending tasks.
        2. Invokes the scheduler.
        3. Dispatches placement results to the compute simulator.
        4. Records control-cycle metrics.

        Args:
            duration_us: Total simulation duration in microseconds.
        """
        while self.env.now < duration_us:
            yield self.env.timeout(self._control_interval_us)
            yield from self._maybe_wait_for_resume()

            if self.env.now >= duration_us:
                break

            self._control_cycle_count += 1
            cycle_start = wall_time.monotonic()

            # Gather pending tasks for this cycle.
            batch = list(self._pending_tasks)
            self._pending_tasks.clear()

            if not batch or self._scheduler is None or self._state_store is None:
                continue

            # Invoke the scheduler.
            try:
                placements = self._scheduler.schedule(batch, self._state_store)
            except Exception as exc:
                logger.error(
                    "Scheduler error in cycle %d: %s",
                    self._control_cycle_count,
                    exc,
                )
                # Put tasks back into pending queue for next cycle.
                self._pending_tasks.extend(batch)
                continue

            decision_time_us = int(
                (wall_time.monotonic() - cycle_start) * 1_000_000
            )

            # Dispatch each placement.
            placed_task_ids = set()
            for placement in placements:
                task_id = placement.task_id
                placed_task_ids.add(task_id)
                task = self._all_tasks.get(task_id)
                if task is None:
                    continue

                task.assigned_node_id = placement.assigned_node_id
                task.status = TaskStatus.QUEUED

                # Record scheduling event.
                self.hooks.on_task_scheduled(task, placement.to_dict())

                # Update task state in state store.
                self._state_store.update_task_state(
                    task_id,
                    {
                        "status": task.status.value,
                        "assigned_node_id": task.assigned_node_id,
                    },
                    timestamp_us=int(self.env.now),
                )

                # Dispatch to compute simulator if available.
                if self._sim_compute is not None:
                    self.env.process(
                        self._execute_task_process(task, placement.assigned_node_id)
                    )

            # Tasks not placed go back to pending.
            for task in batch:
                if task.task_id not in placed_task_ids:
                    # Check if deadline already passed.
                    if task.is_deadline_met(int(self.env.now)):
                        self._pending_tasks.append(task)
                    else:
                        task.status = TaskStatus.DROPPED
                        self.hooks.on_deadline_missed(task)

            # Record control cycle metrics.
            self.hooks.on_control_cycle(
                cycle_num=self._control_cycle_count,
                decision_time_us=decision_time_us,
                num_decisions=len(placements),
                timestamp_us=int(self.env.now),
            )

    def _execute_task_process(
        self, task: Task, node_id: str,
    ) -> Generator[simpy.events.Event, Any, None]:
        """SimPy process that executes a task on the compute simulator.

        Handles network transfer delay (if SimNetwork is available),
        compute execution, and task completion/failure recording.

        Args:
            task: The task to execute.
            node_id: Target compute node identifier.
        """
        current_time = int(self.env.now)

        # Simulate network transfer delay for sending task data.
        if (
            self._sim_network is not None
            and task.source_node_id
            and task.source_node_id != node_id
        ):
            try:
                transfer_event = self._sim_network.send_packet(
                    src=task.source_node_id,
                    dst=node_id,
                    size_bytes=task.data_size_kb * 1024,
                    priority=task.priority.value,
                )
                yield transfer_event
            except Exception as exc:
                logger.warning(
                    "Network transfer failed for task %s: %s",
                    task.task_id,
                    exc,
                )
                task.status = TaskStatus.FAILED
                self.hooks.on_task_failed(task, f"network_error: {exc}")
                return

        # Execute on compute simulator.
        if self._sim_compute is not None:
            try:
                exec_event = self._sim_compute.execute_task(task, node_id)
                yield exec_event
            except simpy.Interrupt:
                task.status = TaskStatus.FAILED
                task.completion_time_us = int(self.env.now)
                self.hooks.on_task_failed(task, "preempted")
                return
            except Exception as exc:
                task.status = TaskStatus.FAILED
                task.completion_time_us = int(self.env.now)
                self.hooks.on_task_failed(task, f"compute_error: {exc}")
                return
        else:
            # Fallback: simulate execution with a simple timeout.
            exec_time = int(self._rng.uniform(task.wcet_us * 0.5, task.wcet_us))
            task.start_time_us = int(self.env.now)
            self.hooks.on_task_started(task, node_id)
            yield self.env.timeout(exec_time)
            task.actual_exec_us = exec_time
            task.completion_time_us = int(self.env.now)

        # Check completion status.
        if task.status not in (TaskStatus.FAILED, TaskStatus.DROPPED):
            task.status = TaskStatus.COMPLETED

            # Record completion.
            self.hooks.on_task_completed(task)

            # Check deadline.
            if not task.is_deadline_met(task.completion_time_us):
                self.hooks.on_deadline_missed(task)

            # Notify scheduler.
            if self._scheduler is not None:
                self._scheduler.on_task_complete(
                    task.task_id,
                    {
                        "actual_exec_us": task.actual_exec_us,
                        "completion_time_us": task.completion_time_us,
                        "assigned_node_id": task.assigned_node_id,
                    },
                )

            # Update state store.
            if self._state_store is not None:
                self._state_store.update_task_state(
                    task.task_id,
                    {
                        "status": task.status.value,
                        "completion_time_us": task.completion_time_us,
                        "actual_exec_us": task.actual_exec_us,
                    },
                    timestamp_us=task.completion_time_us,
                )

    def _state_sync_process(
        self, duration_us: int,
    ) -> Generator[simpy.events.Event, Any, None]:
        """SimPy process for periodic state synchronization.

        Updates the global state store with fresh snapshots of all node
        states at regular intervals.

        Args:
            duration_us: Total simulation duration in microseconds.
        """
        while self.env.now < duration_us:
            yield self.env.timeout(self._state_sync_interval_us)
            yield from self._maybe_wait_for_resume()

            if self.env.now >= duration_us:
                break

            current_time = int(self.env.now)

            if self._state_store is None:
                continue

            # Sync node states.
            for node in self._nodes:
                self._state_store.update_node_state(
                    node.node_id,
                    node.get_state_snapshot(),
                    timestamp_us=current_time,
                )

            # Sync link states if network simulator is available.
            if self._sim_network is not None and self._topology is not None:
                link_utils = self._sim_network.get_all_link_utilizations()
                for link_id, util in link_utils.items():
                    self._state_store.update_link_state(
                        link_id,
                        {"utilization": util},
                        timestamp_us=current_time,
                    )

    def _fault_injection_process(
        self, duration_us: int,
    ) -> Generator[simpy.events.Event, Any, None]:
        """SimPy process that injects faults according to the fault schedule.

        Simulates node crashes and link failures using exponential
        inter-failure times derived from the configured rates. After
        a failure, a recovery event is scheduled after a random delay.

        Args:
            duration_us: Total simulation duration in microseconds.
        """
        if not self._faults_enabled:
            return

        # Compute mean inter-failure times in microseconds.
        us_per_hour = 3_600_000_000.0

        node_mean_interarrival_us = (
            us_per_hour / max(self._node_crash_rate, 1e-12)
            if self._node_crash_rate > 0
            else float("inf")
        )
        link_mean_interarrival_us = (
            us_per_hour / max(self._link_failure_rate, 1e-12)
            if self._link_failure_rate > 0
            else float("inf")
        )

        # Schedule node failures.
        if self._node_crash_rate > 0 and len(self._nodes) > 0:
            self.env.process(
                self._node_fault_loop(duration_us, node_mean_interarrival_us)
            )

        # Schedule link failures.
        if self._link_failure_rate > 0 and self._topology is not None:
            self.env.process(
                self._link_fault_loop(duration_us, link_mean_interarrival_us)
            )

        # Yield to keep this as a valid SimPy process.
        yield self.env.timeout(duration_us)

    def _node_fault_loop(
        self,
        duration_us: int,
        mean_interarrival_us: float,
    ) -> Generator[simpy.events.Event, Any, None]:
        """Sub-process that periodically crashes and recovers nodes.

        Args:
            duration_us: Total simulation duration.
            mean_interarrival_us: Mean time between node failures.
        """
        from src.compute.node import NodeState

        while self.env.now < duration_us:
            delay = max(1.0, self._rng.exponential(mean_interarrival_us))
            yield self.env.timeout(delay)

            if self.env.now >= duration_us:
                break

            # Pick a random active node to crash.
            active_nodes = [
                n for n in self._nodes
                if n.state == NodeState.ACTIVE or n.state == NodeState.OVERLOADED
            ]
            if not active_nodes:
                continue

            victim = self._rng.choice(active_nodes)
            victim.state = NodeState.FAILED
            current_time = int(self.env.now)

            self.hooks.on_node_failed(victim.node_id, current_time)

            # Notify scheduler.
            if self._scheduler is not None:
                self._scheduler.on_node_failure(victim.node_id)

            # Notify compute simulator.
            if self._sim_compute is not None:
                self._sim_compute.fail_node(victim.node_id)

            # Schedule recovery.
            recovery_delay = int(self._rng.integers(
                self._recovery_time_range_us[0],
                self._recovery_time_range_us[1] + 1,
            ))

            def _recover(node: "ComputeNode" = victim) -> None:
                node.state = NodeState.ACTIVE
                recover_time = int(self.env.now)
                self.hooks.on_node_recovered(node.node_id, recover_time)
                if self._sim_compute is not None:
                    self._sim_compute.recover_node(node.node_id)

            self.schedule_event(recovery_delay, _recover)

    def _link_fault_loop(
        self,
        duration_us: int,
        mean_interarrival_us: float,
    ) -> Generator[simpy.events.Event, Any, None]:
        """Sub-process that periodically fails and recovers links.

        Args:
            duration_us: Total simulation duration.
            mean_interarrival_us: Mean time between link failures.
        """
        while self.env.now < duration_us:
            delay = max(1.0, self._rng.exponential(mean_interarrival_us))
            yield self.env.timeout(delay)

            if self.env.now >= duration_us or self._topology is None:
                break

            # Pick a random link to fail.
            edges = list(self._topology.graph.edges())
            if not edges:
                continue

            idx = int(self._rng.integers(0, len(edges)))
            src, dst = edges[idx]

            if self._sim_network is not None:
                self._sim_network.fail_link(src, dst)

            current_time = int(self.env.now)
            self.event_bus.publish(
                event_type="link.failed",
                data={"src": src, "dst": dst},
                source="fault_injector",
            )

            # Schedule recovery.
            recovery_delay = int(self._rng.integers(
                self._recovery_time_range_us[0],
                self._recovery_time_range_us[1] + 1,
            ))

            def _recover_link(s: str = src, d: str = dst) -> None:
                if self._sim_network is not None:
                    self._sim_network.recover_link(s, d)
                self.event_bus.publish(
                    event_type="link.recovered",
                    data={"src": s, "dst": d},
                    source="fault_injector",
                )

            self.schedule_event(recovery_delay, _recover_link)

    def _metrics_collection_process(
        self, duration_us: int,
    ) -> Generator[simpy.events.Event, Any, None]:
        """SimPy process that periodically samples system-wide metrics.

        Collects CPU/GPU/memory utilization for all nodes, link
        utilizations, and queue depths at configurable intervals.

        Args:
            duration_us: Total simulation duration in microseconds.
        """
        while self.env.now < duration_us:
            yield self.env.timeout(self._metrics_sample_interval_us)
            yield from self._maybe_wait_for_resume()

            if self.env.now >= duration_us:
                break

            current_time = int(self.env.now)

            # Skip metrics recording during warmup.
            if current_time < self._warmup_us:
                continue

            # Collect node utilizations.
            node_utils: Dict[str, Dict[str, float]] = {}
            queue_depths: Dict[str, int] = {}
            for node in self._nodes:
                node_utils[node.node_id] = {
                    "cpu": node.cpu_utilization,
                    "gpu": node.gpu_utilization,
                    "memory": node.memory_utilization,
                }
                queue_depths[node.node_id] = node.queue_depth

            # Collect link utilizations.
            link_utils: Dict[str, float] = {}
            if self._sim_network is not None:
                link_utils = self._sim_network.get_all_link_utilizations()

            self.hooks.on_metrics_sample(
                timestamp_us=current_time,
                node_utilizations=node_utils,
                link_utilizations=link_utils,
                queue_depths=queue_depths,
            )

    # ------------------------------------------------------------------
    # Results collection
    # ------------------------------------------------------------------

    def _collect_summary(
        self,
        duration_us: int,
        wall_elapsed: float,
    ) -> Dict[str, Any]:
        """Aggregate all metrics into a summary dictionary.

        Only includes metrics recorded after the warmup period.

        Args:
            duration_us: Total simulation duration in microseconds.
            wall_elapsed: Wall-clock elapsed time in seconds.

        Returns:
            Dictionary with summary statistics.
        """
        warmup = self._warmup_us

        # Latency statistics.
        latency_mean = self.metrics.get_aggregate(
            "task_e2e_latency_us", stat="mean", start_us=warmup,
        )
        latency_p50 = self.metrics.get_aggregate(
            "task_e2e_latency_us", stat="p50", start_us=warmup,
        )
        latency_p95 = self.metrics.get_aggregate(
            "task_e2e_latency_us", stat="p95", start_us=warmup,
        )
        latency_p99 = self.metrics.get_aggregate(
            "task_e2e_latency_us", stat="p99", start_us=warmup,
        )
        latency_max = self.metrics.get_aggregate(
            "task_e2e_latency_us", stat="max", start_us=warmup,
        )

        # Throughput.
        completed_count = self.metrics.get_aggregate(
            "task_completed", stat="count", start_us=warmup,
        )
        effective_duration_s = (duration_us - warmup) / 1_000_000.0
        throughput = (
            completed_count / effective_duration_s
            if effective_duration_s > 0
            else 0.0
        )

        # Deadline miss ratio.
        deadline_miss_count = self.metrics.get_aggregate(
            "deadline_missed", stat="count", start_us=warmup,
        )
        total_tasks = self.metrics.get_aggregate(
            "task_arrival", stat="count", start_us=warmup,
        )
        deadline_miss_ratio = (
            deadline_miss_count / total_tasks
            if total_tasks > 0 and not np.isnan(total_tasks)
            else 0.0
        )

        # Task failure count.
        failure_count = self.metrics.get_aggregate(
            "task_failed", stat="count", start_us=warmup,
        )

        # Average CPU utilization.
        avg_cpu_util = self.metrics.get_aggregate(
            "node_cpu_utilization", stat="mean", start_us=warmup,
        )

        # Control cycle decision time.
        avg_decision_time = self.metrics.get_aggregate(
            "control_cycle_decision_time_us", stat="mean", start_us=warmup,
        )

        # Migration count.
        migration_count = self.metrics.get_aggregate(
            "task_migrated", stat="count", start_us=warmup,
        )

        hook_summary = self.hooks.get_summary()

        # Scheduler-specific metrics.
        scheduler_metrics: Dict[str, Any] = {}
        if self._scheduler is not None:
            scheduler_metrics = self._scheduler.get_metrics()

        return {
            # Latency.
            "latency_mean_us": latency_mean,
            "latency_p50_us": latency_p50,
            "latency_p95_us": latency_p95,
            "latency_p99_us": latency_p99,
            "latency_max_us": latency_max,
            # Throughput.
            "throughput_tasks_per_sec": throughput,
            "tasks_completed": completed_count,
            # Deadline.
            "deadline_miss_ratio": deadline_miss_ratio,
            "deadline_misses": deadline_miss_count,
            # Failures.
            "tasks_failed": failure_count,
            # Utilization.
            "avg_cpu_utilization": avg_cpu_util,
            # Control cycle.
            "avg_decision_time_us": avg_decision_time,
            "control_cycles": self._control_cycle_count,
            # Migration.
            "migrations": migration_count,
            # Timing.
            "wall_time_s": wall_elapsed,
            "sim_duration_us": duration_us,
            "warmup_us": self._warmup_us,
            "rng_seed": self._rng_seed,
            # Hook counters.
            "hook_summary": hook_summary,
            # Scheduler metrics.
            "scheduler_metrics": scheduler_metrics,
        }

    def __repr__(self) -> str:
        status = "setup" if self._is_setup else "not_setup"
        return (
            f"SimEngine(status={status}, "
            f"time={self.get_current_time_us()} us, "
            f"seed={self._rng_seed})"
        )
