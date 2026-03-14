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

"""Tests for the proposed SD-SCADA scheduling algorithm.

Covers initialization, single-task and batch scheduling, deadline feasibility,
GPU-aware placement, node-failure handling, decision latency, and
deterministic reproducibility.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List

import pytest

from src.compute.node import AcceleratorType, ComputeNode, NodeState, NodeType
from src.core.config import FullConfig
from src.network.topology import Topology
from src.scada.state_store import StateStore
from src.scheduler.base_scheduler import BaseScheduler
from src.scheduler.common.placement_result import PlacementResult
from src.workload.task import Task, TaskPriority, TaskStatus


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_task(
    task_id: str,
    task_type: str = "sensing",
    wcet_us: int = 300,
    deadline_us: int = 5000,
    requires_gpu: bool = False,
    memory_mb: int = 64,
) -> Task:
    """Create a minimal Task for testing.

    Args:
        task_id: Unique task identifier.
        task_type: Category of the task.
        wcet_us: Worst-case execution time in microseconds.
        deadline_us: Relative deadline in microseconds.
        requires_gpu: Whether GPU acceleration is required.
        memory_mb: Memory requirement in megabytes.

    Returns:
        A ``Task`` instance with sensible defaults.
    """
    return Task(
        task_id=task_id,
        task_type=task_type,
        wcet_us=wcet_us,
        deadline_us=deadline_us,
        arrival_time_us=0,
        priority=TaskPriority.MEDIUM,
        memory_mb=memory_mb,
        data_size_kb=32,
        requires_gpu=requires_gpu,
    )


def _build_small_system():
    """Build a small system with topology, nodes, state, and config dict.

    Returns:
        Tuple of (nodes, topology, state, config_dict).
    """
    topo = Topology()
    topo.build_fat_tree(num_edge=4, num_agg=2, num_core=1)
    topo.precompute_paths()

    nodes: List[ComputeNode] = []
    for i in range(4):
        nodes.append(
            ComputeNode(
                node_id=f"edge_{i}",
                node_type=NodeType.EDGE,
                cpu_cores=4,
                cpu_freq_ghz=2.0,
                memory_gb=8.0,
                accelerator=AcceleratorType.NONE,
            )
        )
    nodes.append(
        ComputeNode(
            node_id="fog_0",
            node_type=NodeType.FOG,
            cpu_cores=16,
            cpu_freq_ghz=3.0,
            memory_gb=64.0,
            accelerator=AcceleratorType.GPU,
            gpu_tflops=10.0,
        )
    )
    nodes.append(
        ComputeNode(
            node_id="cloud_0",
            node_type=NodeType.CLOUD,
            cpu_cores=64,
            cpu_freq_ghz=3.5,
            memory_gb=256.0,
            accelerator=AcceleratorType.GPU,
            gpu_tflops=100.0,
        )
    )

    state = StateStore()
    for node in nodes:
        state.update_node_state(
            node.node_id,
            node.get_state_snapshot(),
            timestamp_us=0,
        )

    config: Dict[str, Any] = {
        "proposed": {
            "predictor": {
                "model": "lstm",
                "lookback_window": 10,
                "prediction_horizon": 5,
                "hidden_size": 32,
                "num_layers": 1,
                "learning_rate": 0.001,
                "retrain_interval": 50,
            },
            "migration": {
                "enabled": True,
                "max_concurrent_migrations": 2,
                "migration_overhead_us": 500,
                "cooldown_ms": 50,
            },
            "optimizer": {
                "method": "weighted_sum",
                "objectives": ["latency", "energy", "reliability"],
                "weights": [0.6, 0.2, 0.2],
            },
            "feedback": {
                "type": "pid",
                "kp": 0.8,
                "ki": 0.1,
                "kd": 0.05,
                "setpoint_utilization": 0.7,
            },
        },
        "experiment": {"seed": 42},
    }

    return nodes, topo, state, config


def _get_scheduler():
    """Import and return the SDScadaScheduler class.

    Returns:
        The SDScadaScheduler class.

    Raises:
        pytest.skip: If the module is not yet implemented.
    """
    try:
        from src.scheduler.proposed.sd_scada_scheduler import SDScadaScheduler
        return SDScadaScheduler
    except (ImportError, ModuleNotFoundError):
        pytest.skip("SDScadaScheduler not yet implemented")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestInitialize:
    """Tests for scheduler initialization."""

    def test_initialize(self) -> None:
        """Verify that initialize completes without error and the scheduler
        implements the BaseScheduler interface.
        """
        SDScadaScheduler = _get_scheduler()
        scheduler = SDScadaScheduler()
        nodes, topo, state, config = _build_small_system()

        scheduler.initialize(nodes, topo, config)

        assert isinstance(scheduler, BaseScheduler)
        assert scheduler.get_name() is not None
        assert len(scheduler.get_name()) > 0


class TestScheduleSingleTask:
    """Tests for scheduling a single task."""

    def test_schedule_single_task(self) -> None:
        """Scheduling one task should return exactly one PlacementResult."""
        SDScadaScheduler = _get_scheduler()
        scheduler = SDScadaScheduler()
        nodes, topo, state, config = _build_small_system()
        scheduler.initialize(nodes, topo, config)

        task = _make_task("task_0", task_type="sensing", wcet_us=200, deadline_us=5000)
        results = scheduler.schedule([task], state)

        assert len(results) == 1
        assert isinstance(results[0], PlacementResult)
        assert results[0].task_id == "task_0"
        assert results[0].assigned_node_id != ""


class TestScheduleBatch:
    """Tests for batch scheduling."""

    def test_schedule_batch(self) -> None:
        """Scheduling a batch of 5 tasks should place most or all of them."""
        SDScadaScheduler = _get_scheduler()
        scheduler = SDScadaScheduler()
        nodes, topo, state, config = _build_small_system()
        scheduler.initialize(nodes, topo, config)

        tasks = [
            _make_task(f"task_{i}", task_type="sensing", wcet_us=200)
            for i in range(5)
        ]
        results = scheduler.schedule(tasks, state)

        assert len(results) >= 1, "At least one task should be placed"
        placed_ids = {r.task_id for r in results}
        # Verify no duplicates
        assert len(placed_ids) == len(results)


class TestDeadlineFeasibility:
    """Tests for deadline feasibility handling."""

    def test_deadline_feasibility(self) -> None:
        """A task with an extremely tight deadline (impossible) should either
        be placed with high urgency or not placed at all (dropped).
        """
        SDScadaScheduler = _get_scheduler()
        scheduler = SDScadaScheduler()
        nodes, topo, state, config = _build_small_system()
        scheduler.initialize(nodes, topo, config)

        # Task with 1us deadline -- practically impossible to meet
        tight_task = _make_task(
            "tight_deadline",
            task_type="actuation",
            wcet_us=5000,
            deadline_us=1,
        )
        results = scheduler.schedule([tight_task], state)

        # Scheduler may either place it (best effort) or drop it
        # Either outcome is acceptable -- key is no crash
        assert isinstance(results, list)


class TestGpuTaskPlacement:
    """Tests for GPU-aware task placement."""

    def test_gpu_task_placement(self) -> None:
        """A GPU-requiring task should be placed on a node with a GPU."""
        SDScadaScheduler = _get_scheduler()
        scheduler = SDScadaScheduler()
        nodes, topo, state, config = _build_small_system()
        scheduler.initialize(nodes, topo, config)

        gpu_task = _make_task(
            "gpu_task",
            task_type="perception",
            wcet_us=2000,
            deadline_us=10000,
            requires_gpu=True,
            memory_mb=500,
        )
        results = scheduler.schedule([gpu_task], state)

        if len(results) > 0:
            assigned_id = results[0].assigned_node_id
            # Must be fog_0 or cloud_0 (nodes with GPU)
            gpu_node_ids = {n.node_id for n in nodes if n.accelerator != AcceleratorType.NONE}
            assert assigned_id in gpu_node_ids, (
                f"GPU task placed on non-GPU node {assigned_id}"
            )


class TestOnNodeFailure:
    """Tests for node failure handling."""

    def test_on_node_failure(self) -> None:
        """After a node failure, the scheduler should not crash and should
        still be able to schedule tasks.
        """
        SDScadaScheduler = _get_scheduler()
        scheduler = SDScadaScheduler()
        nodes, topo, state, config = _build_small_system()
        scheduler.initialize(nodes, topo, config)

        # Simulate node failure
        scheduler.on_node_failure("edge_0")

        # Schedule a task after the failure -- should not crash
        task = _make_task("post_failure", task_type="sensing", wcet_us=200)
        results = scheduler.schedule([task], state)
        assert isinstance(results, list)


class TestDecisionTime:
    """Tests for scheduling decision latency."""

    def test_decision_time(self) -> None:
        """Scheduling 5 tasks on a small setup should complete in under 100ms.

        For a small system (6 nodes, 5 tasks) the scheduler should be fast.
        We use a generous 100ms bound to avoid flaky CI failures.
        """
        SDScadaScheduler = _get_scheduler()
        scheduler = SDScadaScheduler()
        nodes, topo, state, config = _build_small_system()
        scheduler.initialize(nodes, topo, config)

        tasks = [
            _make_task(f"perf_{i}", task_type="sensing", wcet_us=200)
            for i in range(5)
        ]

        start = time.perf_counter()
        scheduler.schedule(tasks, state)
        elapsed_ms = (time.perf_counter() - start) * 1000

        assert elapsed_ms < 100, (
            f"Scheduling took {elapsed_ms:.1f}ms, expected < 100ms"
        )


class TestDeterministic:
    """Tests for deterministic reproducibility."""

    def test_deterministic(self) -> None:
        """Two identical runs with the same seed must produce the same placements."""
        SDScadaScheduler = _get_scheduler()

        results_list = []
        for _ in range(2):
            scheduler = SDScadaScheduler()
            nodes, topo, state, config = _build_small_system()
            scheduler.initialize(nodes, topo, config)

            tasks = [
                _make_task(f"det_{i}", task_type="sensing", wcet_us=200)
                for i in range(3)
            ]
            results = scheduler.schedule(tasks, state)
            results_list.append(
                [(r.task_id, r.assigned_node_id) for r in results]
            )

        assert results_list[0] == results_list[1], (
            "Same seed should produce identical scheduling decisions"
        )


class TestGetMetrics:
    """Tests for scheduler metrics reporting."""

    def test_get_metrics(self) -> None:
        """get_metrics should return a dictionary after scheduling."""
        SDScadaScheduler = _get_scheduler()
        scheduler = SDScadaScheduler()
        nodes, topo, state, config = _build_small_system()
        scheduler.initialize(nodes, topo, config)

        task = _make_task("metrics_test", task_type="sensing")
        scheduler.schedule([task], state)

        metrics = scheduler.get_metrics()
        assert isinstance(metrics, dict)
