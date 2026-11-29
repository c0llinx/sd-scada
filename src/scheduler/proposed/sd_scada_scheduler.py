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

"""SD-SCADA 7-stage scheduling algorithm -- THE CORE CONTRIBUTION.

Implements a complete control-loop-aware scheduling pipeline for
Software-Defined SCADA systems running on heterogeneous edge/fog/cloud
infrastructure.  The scheduler integrates:

Stage 1: **State Collection** -- aggregate per-node and per-link telemetry
    from the :class:`StateStore`.
Stage 2: **Load Prediction** -- LSTM-based time-series forecast of future
    node utilization.
Stage 3: **Graph Partitioning** -- adaptive METIS-inspired partitioning
    triggered when load imbalance exceeds a threshold.
Stage 4: **Multi-Objective Placement** -- NSGA-II (batch) or weighted-sum
    (single task) optimization over latency, energy, and reliability.
Stage 5: **Migration Decision** -- evaluate running tasks for beneficial
    live migration to less-loaded nodes.
Stage 6: **Feedback Control** -- PID-based admission-rate regulation per
    partition to prevent queue saturation.
Stage 7: **Commit** -- package final placement decisions with SDN flow
    rules into :class:`PlacementResult` objects.

All stages are instrumented with ``time.perf_counter_ns()`` for
decision-time profiling.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from src.scheduler.base_scheduler import BaseScheduler
from src.scheduler.common.constraint_checker import ConstraintChecker
from src.scheduler.common.placement_result import PlacementResult
from src.scheduler.proposed.feedback_controller import FeedbackController
from src.scheduler.proposed.latency_estimator import LatencyEstimator
from src.scheduler.proposed.load_predictor import LoadPredictor
from src.scheduler.proposed.migration_engine import MigrationEngine
from src.scheduler.proposed.multi_objective_optimizer import MultiObjectiveOptimizer
from src.scheduler.proposed.partition_manager import PartitionManager
from src.scheduler.proposed.reinforcement_agent import ReinforcementAgent

if TYPE_CHECKING:
    from src.compute.node import ComputeNode
    from src.network.topology import Topology
    from src.scada.state_store import StateStore
    from src.workload.task import Task

logger = logging.getLogger(__name__)


class SDScadaScheduler(BaseScheduler):
    """7-stage scheduling pipeline for Software-Defined SCADA systems.

    This is the central algorithmic contribution of the SD-SCADA paper.

    Args:
        config: Full configuration dictionary.  The scheduler extracts
            sub-keys ``"predictor"``, ``"partitioner"``, ``"migration"``,
            ``"optimizer"``, ``"feedback"``, and ``"rl"`` from the
            ``"proposed"`` section.

    Example:
        >>> scheduler = SDScadaScheduler(config)
        >>> scheduler.initialize(nodes, topology, config)
        >>> placements = scheduler.schedule(tasks, state)
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        if config is None:
            config = {}
        proposed_cfg = config.get("proposed", config)

        self._config: Dict[str, Any] = config
        self._proposed_cfg: Dict[str, Any] = proposed_cfg

        # Component instances (initialized lazily in `initialize()`).
        self._load_predictor: Optional[LoadPredictor] = None
        self._partition_manager: Optional[PartitionManager] = None
        self._migration_engine: Optional[MigrationEngine] = None
        self._latency_estimator: Optional[LatencyEstimator] = None
        self._optimizer: Optional[MultiObjectiveOptimizer] = None
        self._feedback_controller: Optional[FeedbackController] = None
        self._rl_agent: Optional[ReinforcementAgent] = None
        self._constraint_checker: ConstraintChecker = ConstraintChecker()

        # Node and topology references.
        self._nodes: List["ComputeNode"] = []
        self._node_map: Dict[str, "ComputeNode"] = {}
        self._topology: Optional["Topology"] = None
        self._energy_model: Optional[Any] = None

        # Internal state.
        self._initialized: bool = False
        self._cycle_count: int = 0
        self._task_placements: Dict[str, PlacementResult] = {}
        self._failure_history: Dict[str, List[float]] = {}

        # Performance counters.
        self._total_decision_time_ns: int = 0
        self._total_decisions: int = 0
        self._total_migrations: int = 0
        self._total_tasks_placed: int = 0
        self._total_tasks_dropped: int = 0
        self._stage_times_ns: Dict[str, int] = {
            "state_collection": 0,
            "load_prediction": 0,
            "graph_partitioning": 0,
            "multi_objective_placement": 0,
            "migration_decision": 0,
            "feedback_control": 0,
            "commit": 0,
        }

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def initialize(
        self,
        nodes: List["ComputeNode"],
        topology: "Topology",
        config: Dict[str, Any],
    ) -> None:
        """Initialize the scheduler with system topology and configuration.

        Creates instances of all pipeline components (predictor, partitioner,
        migration engine, latency estimator, optimizer, feedback controller,
        RL agent) and performs the initial graph partitioning.

        Args:
            nodes: All compute nodes in the system.
            topology: Network topology with pre-computed paths.
            config: Configuration dictionary.
        """
        self._nodes = list(nodes)
        self._node_map = {n.node_id: n for n in nodes}
        self._topology = topology
        self._config = config

        proposed_cfg = config.get("proposed", config)
        self._proposed_cfg = proposed_cfg

        # Try to get the energy model from config if provided.
        self._energy_model = config.get("_energy_model", None)

        # 1. Load Predictor.
        self._load_predictor = LoadPredictor(
            config=proposed_cfg, num_nodes=len(nodes)
        )

        # 2. Partition Manager.
        self._partition_manager = PartitionManager(config=proposed_cfg)

        # 3. Migration Engine.
        self._migration_engine = MigrationEngine(config=proposed_cfg)

        # 4. Latency Estimator.
        self._latency_estimator = LatencyEstimator(
            topology=topology, config=proposed_cfg
        )

        # 5. Multi-Objective Optimizer.
        self._optimizer = MultiObjectiveOptimizer(config=proposed_cfg)

        # 6. Feedback Controller.
        self._feedback_controller = FeedbackController(config=proposed_cfg)

        # 7. RL Agent (optional).
        self._rl_agent = ReinforcementAgent(config=proposed_cfg)

        # Initial partitioning with uniform loads.
        initial_loads = {n.node_id: 0.0 for n in nodes}
        self._partition_manager.partition(nodes, topology, initial_loads)

        self._initialized = True
        logger.info(
            "SDScadaScheduler initialized with %d nodes, %d partitions.",
            len(nodes),
            self._partition_manager.get_num_partitions(),
        )

    # ------------------------------------------------------------------
    # Main scheduling pipeline
    # ------------------------------------------------------------------

    def schedule(
        self,
        tasks: List["Task"],
        state: "StateStore",
    ) -> List[PlacementResult]:
        """Execute the 7-stage scheduling pipeline.

        This is the main method called every control cycle.

        Args:
            tasks: Batch of pending tasks awaiting placement.
            state: Current system state.

        Returns:
            List of :class:`PlacementResult` for placed tasks.
        """
        if not self._initialized:
            raise RuntimeError(
                "SDScadaScheduler.schedule() called before initialize()."
            )

        pipeline_start_ns = time.perf_counter_ns()
        self._cycle_count += 1

        # ============================================================
        # Stage 1: State Collection
        # ============================================================
        t0 = time.perf_counter_ns()

        node_states = state.get_all_node_states()
        node_loads: Dict[str, float] = {}
        for nid, ns in node_states.items():
            node_loads[nid] = ns.get("cpu_utilization", 0.0)

        # Ensure all nodes have load entries.
        for node in self._nodes:
            if node.node_id not in node_loads:
                node_loads[node.node_id] = node.cpu_utilization

        self._stage_times_ns["state_collection"] += time.perf_counter_ns() - t0

        # ============================================================
        # Stage 2: Load Prediction
        # ============================================================
        t0 = time.perf_counter_ns()

        assert self._load_predictor is not None
        # Feed current observations to the predictor.
        current_time_us = 0
        for nid, load in node_loads.items():
            ns = node_states.get(nid, {})
            ts = ns.get("timestamp_us", 0)
            current_time_us = max(current_time_us, ts)
            self._load_predictor.update(nid, load, ts)

        # Predict future loads.
        predicted_loads = self._load_predictor.predict_all(horizon=10)
        # Use the mean of predicted loads as the expected load.
        expected_loads: Dict[str, float] = {}
        for nid, pred_arr in predicted_loads.items():
            if len(pred_arr) > 0:
                expected_loads[nid] = float(pred_arr.mean())
            else:
                expected_loads[nid] = node_loads.get(nid, 0.0)

        self._stage_times_ns["load_prediction"] += time.perf_counter_ns() - t0

        # ============================================================
        # Stage 3: Graph Partitioning
        # ============================================================
        t0 = time.perf_counter_ns()

        assert self._partition_manager is not None
        assert self._topology is not None
        if self._partition_manager.should_repartition(expected_loads):
            self._partition_manager.partition(
                self._nodes, self._topology, expected_loads
            )
            # Reset feedback controller on repartition.
            assert self._feedback_controller is not None
            self._feedback_controller.reset_all()
            logger.debug(
                "Repartitioned into %d partitions (imbalance=%.3f).",
                self._partition_manager.get_num_partitions(),
                self._partition_manager.get_imbalance(),
            )

        self._stage_times_ns["graph_partitioning"] += time.perf_counter_ns() - t0

        # ============================================================
        # Stage 4: Multi-Objective Placement
        # ============================================================
        t0 = time.perf_counter_ns()

        assert self._optimizer is not None
        assert self._latency_estimator is not None
        assert self._feedback_controller is not None

        # Group tasks by partition affinity (source node's partition).
        partition_task_groups: Dict[int, List["Task"]] = {}
        unassigned_tasks: List["Task"] = []

        for task in tasks:
            src_nid = task.source_node_id
            try:
                pid = self._partition_manager.get_partition_for_node(src_nid)
                partition_task_groups.setdefault(pid, []).append(task)
            except KeyError:
                unassigned_tasks.append(task)

        # Assign unassigned tasks to the least-loaded partition.
        if unassigned_tasks:
            num_p = self._partition_manager.get_num_partitions()
            partition_loads_sum: Dict[int, float] = {}
            for pid in range(num_p):
                p_nodes = self._partition_manager.get_nodes_in_partition(pid)
                partition_loads_sum[pid] = sum(
                    expected_loads.get(nid, 0.0) for nid in p_nodes
                )
            for task in unassigned_tasks:
                min_pid = min(
                    partition_loads_sum, key=lambda p: partition_loads_sum.get(p, 0.0)
                ) if partition_loads_sum else 0
                partition_task_groups.setdefault(min_pid, []).append(task)

        # Run placement per partition.
        all_placements: List[PlacementResult] = []

        for pid, p_tasks in partition_task_groups.items():
            # Get admission rate from feedback controller.
            admission_rate = self._feedback_controller.get_admission_rate(pid)

            # Apply admission control: probabilistically drop excess tasks.
            admitted_tasks: List["Task"] = []
            for task in p_tasks:
                # Critical tasks are always admitted.
                from src.workload.task import TaskPriority
                if task.priority == TaskPriority.CRITICAL:
                    admitted_tasks.append(task)
                elif admission_rate >= 1.0:
                    admitted_tasks.append(task)
                else:
                    # Stochastic admission based on rate and priority.
                    import random
                    priority_boost = task.priority.value / 4.0  # [0.25, 1.0]
                    effective_rate = min(1.0, admission_rate + (1.0 - admission_rate) * priority_boost * 0.5)
                    if random.random() < effective_rate:
                        admitted_tasks.append(task)
                    else:
                        self._total_tasks_dropped += 1

            if not admitted_tasks:
                continue

            # Get candidate nodes for this partition.
            p_node_ids = self._partition_manager.get_nodes_in_partition(pid)
            p_nodes = [
                self._node_map[nid]
                for nid in p_node_ids
                if nid in self._node_map
            ]

            # Also include nodes from neighbouring partitions with low load
            # to handle overflow.
            overflow_nodes: List["ComputeNode"] = []
            for nid, load in expected_loads.items():
                if nid not in set(p_node_ids) and load < 0.5:
                    if nid in self._node_map:
                        overflow_nodes.append(self._node_map[nid])
            # Limit overflow candidates to top 10 least-loaded.
            overflow_nodes.sort(key=lambda n: expected_loads.get(n.node_id, 1.0))
            candidate_nodes = p_nodes + overflow_nodes[:10]

            if not candidate_nodes:
                continue

            # Optionally apply RL agent adjustments.
            if self._rl_agent is not None and self._rl_agent._enabled:
                rl_state = self._rl_agent.get_state_vector(state)
                rl_action = self._rl_agent.select_action(rl_state)
                # RL action could bias node selection weights (future use).

            # Run the multi-objective optimizer.
            placements = self._optimizer.optimize(
                admitted_tasks,
                candidate_nodes,
                state,
                self._latency_estimator,
                self._energy_model,
            )

            all_placements.extend(placements)

        self._stage_times_ns["multi_objective_placement"] += time.perf_counter_ns() - t0

        # ============================================================
        # Stage 5: Migration Decision
        # ============================================================
        t0 = time.perf_counter_ns()

        assert self._migration_engine is not None
        migration_placements: List[PlacementResult] = []

        # Evaluate running tasks for beneficial migration.
        active_tasks = state.get_active_tasks()
        for task_info in active_tasks:
            task_id = task_info.get("task_id", "")
            assigned_nid = task_info.get("assigned_node_id", "")
            status = task_info.get("status", "")

            if status != "running":
                continue
            if not assigned_nid or assigned_nid not in self._node_map:
                continue

            current_node = self._node_map[assigned_nid]

            # Only consider migration if the node is overloaded.
            if current_node.cpu_utilization < 0.85:
                continue

            # Build a dummy Task object for the migration evaluation.
            from src.workload.task import Task, TaskPriority, TaskStatus
            task_for_eval = Task(
                task_id=task_id,
                task_type=task_info.get("task_type", "monitoring"),
                wcet_us=int(task_info.get("wcet_us", 500)),
                deadline_us=int(task_info.get("deadline_us", 10000)),
                arrival_time_us=int(task_info.get("arrival_time_us", 0)),
                priority=TaskPriority.MEDIUM,
                memory_mb=int(task_info.get("memory_mb", 64)),
                data_size_kb=int(task_info.get("data_size_kb", 32)),
                state_size_kb=int(task_info.get("state_size_kb", 16)),
                source_node_id=task_info.get("source_node_id", ""),
                assigned_node_id=assigned_nid,
                status=TaskStatus.RUNNING,
            )

            # Find candidate nodes with lower load.
            migration_candidates = [
                n for n in self._nodes
                if n.node_id != assigned_nid
                and n.cpu_utilization < 0.7
                and n.can_accept_task(task_for_eval)
            ]

            result = self._migration_engine.evaluate_migration(
                task_for_eval,
                current_node,
                migration_candidates,
                state,
                self._topology,
            )

            if result is not None:
                dst_node_id, benefit = result
                success = self._migration_engine.execute_migration(
                    task_id, assigned_nid, dst_node_id
                )
                if success:
                    migration_cost_us = self._migration_engine.get_migration_cost_us(
                        task_for_eval, assigned_nid, dst_node_id, self._topology
                    )
                    latency_us = self._latency_estimator.estimate(
                        task_for_eval, self._node_map[dst_node_id], state
                    )
                    migration_placements.append(PlacementResult(
                        task_id=task_id,
                        assigned_node_id=dst_node_id,
                        estimated_latency_us=latency_us,
                        estimated_energy_j=0.0,
                        estimated_start_time_us=current_time_us,
                        migration_required=True,
                        migration_source=assigned_nid,
                        metadata={
                            "migration_benefit_us": benefit,
                            "migration_cost_us": migration_cost_us,
                        },
                    ))
                    self._total_migrations += 1
                    self._migration_engine.complete_migration(task_id, success=True)

        all_placements.extend(migration_placements)

        self._stage_times_ns["migration_decision"] += time.perf_counter_ns() - t0

        # ============================================================
        # Stage 6: Feedback Control
        # ============================================================
        t0 = time.perf_counter_ns()

        # Compute per-partition utilization and run PID update.
        num_partitions = self._partition_manager.get_num_partitions()
        dt_s = 0.01  # control interval (from config, default 10ms)
        control_interval_ms = self._config.get("sd_scada", {})
        if isinstance(control_interval_ms, dict):
            dt_s = control_interval_ms.get("control_interval_ms", 10) / 1000.0

        for pid in range(num_partitions):
            p_node_ids = self._partition_manager.get_nodes_in_partition(pid)
            if not p_node_ids:
                continue
            avg_util = sum(
                expected_loads.get(nid, 0.0) for nid in p_node_ids
            ) / len(p_node_ids)
            self._feedback_controller.update(pid, avg_util, dt_s)

        self._stage_times_ns["feedback_control"] += time.perf_counter_ns() - t0

        # ============================================================
        # Stage 7: Commit (flow-rule generation)
        # ============================================================
        t0 = time.perf_counter_ns()

        for pr in all_placements:
            # Generate flow rules for the data path.
            flow_rules = self._generate_flow_rules(pr, state)
            pr.flow_rules = flow_rules

            # Record placement.
            self._task_placements[pr.task_id] = pr
            self._total_tasks_placed += 1

        self._stage_times_ns["commit"] += time.perf_counter_ns() - t0

        # ============================================================
        # Pipeline timing
        # ============================================================
        pipeline_elapsed_ns = time.perf_counter_ns() - pipeline_start_ns
        self._total_decision_time_ns += pipeline_elapsed_ns
        self._total_decisions += 1

        # Annotate each placement with decision time.
        for pr in all_placements:
            pr.metadata["decision_time_ns"] = pipeline_elapsed_ns
            pr.metadata["cycle"] = self._cycle_count

        logger.debug(
            "Cycle %d: placed %d tasks, %d migrations, decision_time=%.2fus",
            self._cycle_count,
            len(all_placements) - len(migration_placements),
            len(migration_placements),
            pipeline_elapsed_ns / 1_000,
        )

        return all_placements

    # ------------------------------------------------------------------
    # Event callbacks
    # ------------------------------------------------------------------

    def on_task_complete(self, task_id: str, result: Dict[str, Any]) -> None:
        """Handle task completion notification.

        Updates the load predictor and migration engine with completion
        data.

        Args:
            task_id: Identifier of the completed task.
            result: Dictionary with ``"actual_exec_us"``,
                ``"completion_time_us"``, ``"assigned_node_id"``, etc.
        """
        # Update placement records.
        if task_id in self._task_placements:
            del self._task_placements[task_id]

        # Feed completion data back to the load predictor.
        assigned_nid = result.get("assigned_node_id", "")
        if assigned_nid and self._load_predictor is not None:
            node = self._node_map.get(assigned_nid)
            if node is not None:
                self._load_predictor.update(
                    assigned_nid,
                    node.cpu_utilization,
                    result.get("completion_time_us", 0),
                )

        # Complete any active migration for this task.
        if self._migration_engine is not None:
            self._migration_engine.complete_migration(task_id, success=True)

        # RL feedback if enabled.
        if self._rl_agent is not None and self._rl_agent._enabled:
            reward = self._rl_agent.compute_reward(
                [{"task_id": task_id, "estimated_latency_us": result.get("actual_exec_us", 0)}],
                [{"task_id": task_id, "actual_latency_us": result.get("actual_exec_us", 0), "deadline_met": True}],
            )
            state_vec = self._rl_agent.get_state_vector.__wrapped__  # not practical here; skip
            # RL updates happen asynchronously in practice.

    def on_node_failure(self, node_id: str) -> None:
        """Handle node failure: trigger emergency rescheduling.

        Marks all tasks assigned to the failed node as requiring migration
        and records the failure in the history for reliability scoring.

        Args:
            node_id: Identifier of the failed node.
        """
        from src.compute.node import NodeState

        logger.warning("Node failure detected: %s", node_id)

        # Record failure in history.
        if node_id not in self._failure_history:
            self._failure_history[node_id] = []
        self._failure_history[node_id].append(time.time())

        # Mark node as failed.
        node = self._node_map.get(node_id)
        if node is not None:
            node.state = NodeState.FAILED

        # Identify affected tasks and mark for rescheduling.
        affected_tasks: List[str] = []
        for tid, pr in list(self._task_placements.items()):
            if pr.assigned_node_id == node_id:
                affected_tasks.append(tid)

        if affected_tasks:
            logger.info(
                "Emergency rescheduling %d tasks from failed node %s.",
                len(affected_tasks),
                node_id,
            )
            # Remove affected placements -- they will be rescheduled in
            # the next control cycle when the simulation re-submits them.
            for tid in affected_tasks:
                del self._task_placements[tid]

    # ------------------------------------------------------------------
    # Flow-rule generation
    # ------------------------------------------------------------------

    def _generate_flow_rules(
        self,
        placement: PlacementResult,
        state: "StateStore",
    ) -> List[Dict[str, Any]]:
        """Generate SDN flow rules for a placement's data path.

        Computes the shortest path from the task's source to the assigned
        node and creates a forwarding rule for each switch along the path.

        Args:
            placement: The placement result.
            state: Current system state.

        Returns:
            List of flow-rule dictionaries.
        """
        flow_rules: List[Dict[str, Any]] = []

        if self._topology is None:
            return flow_rules

        # Look up the source node from the task placement metadata or
        # state store.
        task_state = state.get_task_state(placement.task_id)
        src_node = ""
        if task_state is not None:
            src_node = task_state.get("source_node_id", "")

        dst_node = placement.assigned_node_id

        if not src_node or src_node == dst_node:
            return flow_rules

        try:
            path = self._topology.get_path(src_node, dst_node)
        except Exception:
            return flow_rules

        for i, switch_id in enumerate(path):
            # Determine output action.
            if i < len(path) - 1:
                next_hop = path[i + 1]
            else:
                next_hop = dst_node

            rule: Dict[str, Any] = {
                "switch_id": switch_id,
                "match_fields": {
                    "src_node": src_node,
                    "dst_node": dst_node,
                    "task_id": placement.task_id,
                },
                "actions": [f"output:{next_hop}"],
                "priority": 100,
                "timeout_s": 60,
            }
            flow_rules.append(rule)

        return flow_rules

    # ------------------------------------------------------------------
    # Metrics and introspection
    # ------------------------------------------------------------------

    def get_name(self) -> str:
        """Return the human-readable scheduler name.

        Returns:
            ``"SD-SCADA Proposed (7-Stage Pipeline)"``.
        """
        return "SD-SCADA Proposed (7-Stage Pipeline)"

    def get_metrics(self) -> Dict[str, Any]:
        """Return comprehensive scheduler performance metrics.

        Returns:
            Dictionary with keys including:
            - ``"total_decisions"`` -- number of schedule() calls.
            - ``"total_tasks_placed"`` -- cumulative placed tasks.
            - ``"total_tasks_dropped"`` -- tasks dropped by admission ctrl.
            - ``"total_migrations"`` -- completed migrations.
            - ``"avg_decision_time_us"`` -- mean pipeline latency.
            - ``"prediction_error"`` -- per-node RMSE from load predictor.
            - ``"partition_imbalance"`` -- current load imbalance.
            - ``"migration_stats"`` -- from migration engine.
            - ``"pareto_front_size"`` -- from optimizer.
            - ``"hypervolume"`` -- from optimizer.
            - ``"stage_times_us"`` -- per-stage cumulative time.
            - ``"feedback_admission_rates"`` -- per-partition rates.
        """
        avg_decision_us = 0.0
        if self._total_decisions > 0:
            avg_decision_us = (
                self._total_decision_time_ns / self._total_decisions / 1_000
            )

        # Prediction error.
        prediction_error: Dict[str, Any] = {}
        if self._load_predictor is not None:
            prediction_error = self._load_predictor.get_prediction_error()

        # Partition imbalance.
        partition_imbalance = 0.0
        num_partitions = 0
        if self._partition_manager is not None:
            partition_imbalance = self._partition_manager.get_imbalance()
            num_partitions = self._partition_manager.get_num_partitions()

        # Migration stats.
        migration_stats: Dict[str, Any] = {}
        if self._migration_engine is not None:
            migration_stats = self._migration_engine.get_migration_stats()

        # Optimizer stats.
        pareto_front_size = 0
        hypervolume = 0.0
        if self._optimizer is not None:
            pareto_front_size = len(self._optimizer.get_pareto_front())
            hypervolume = self._optimizer.get_hypervolume()

        # Stage times in microseconds.
        stage_times_us: Dict[str, float] = {}
        for stage_name, ns_total in self._stage_times_ns.items():
            stage_times_us[stage_name] = ns_total / 1_000

        # Feedback admission rates.
        admission_rates: Dict[int, float] = {}
        if self._feedback_controller is not None:
            for pid in range(num_partitions):
                admission_rates[pid] = (
                    self._feedback_controller.get_admission_rate(pid)
                )

        # RL stats.
        rl_stats: Dict[str, Any] = {}
        if self._rl_agent is not None:
            rl_stats = self._rl_agent.get_training_stats()

        return {
            "scheduler_name": self.get_name(),
            "total_decisions": self._total_decisions,
            "total_cycles": self._cycle_count,
            "total_tasks_placed": self._total_tasks_placed,
            "total_tasks_dropped": self._total_tasks_dropped,
            "total_migrations": self._total_migrations,
            "avg_decision_time_us": avg_decision_us,
            "total_decision_time_us": self._total_decision_time_ns / 1_000,
            "prediction_error": prediction_error,
            "num_partitions": num_partitions,
            "partition_imbalance": partition_imbalance,
            "migration_stats": migration_stats,
            "pareto_front_size": pareto_front_size,
            "hypervolume": hypervolume,
            "stage_times_us": stage_times_us,
            "feedback_admission_rates": admission_rates,
            "rl_stats": rl_stats,
            "active_placements": len(self._task_placements),
            "failure_history": {
                nid: len(events)
                for nid, events in self._failure_history.items()
            },
        }

    def __repr__(self) -> str:
        return (
            f"SDScadaScheduler(initialized={self._initialized}, "
            f"cycles={self._cycle_count}, "
            f"placed={self._total_tasks_placed}, "
            f"migrated={self._total_migrations})"
        )
