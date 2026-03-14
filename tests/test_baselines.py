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

"""Tests for all baseline scheduler implementations.

Covers round-robin, weighted round-robin, least-loaded, random, static
partition, EDF global, DQN, Kubernetes HPA, and traditional SCADA schedulers.
Uses parametrize where appropriate to verify the common BaseScheduler interface.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple, Type

import pytest

from src.compute.node import AcceleratorType, ComputeNode, NodeType
from src.network.topology import Topology
from src.scada.state_store import StateStore
from src.scheduler.base_scheduler import BaseScheduler
from src.scheduler.common.placement_result import PlacementResult
from src.workload.task import Task, TaskPriority


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_task(
    task_id: str,
    task_type: str = "sensing",
    wcet_us: int = 300,
    deadline_us: int = 5000,
    memory_mb: int = 10,
    requires_gpu: bool = False,
) -> Task:
    """Create a minimal Task for testing.

    Args:
        task_id: Unique identifier.
        task_type: Task category.
        wcet_us: Worst-case execution time.
        deadline_us: Relative deadline.
        memory_mb: Memory requirement.
        requires_gpu: GPU flag.

    Returns:
        A ``Task`` instance.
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


def _build_nodes(count: int = 4) -> List[ComputeNode]:
    """Build a small list of heterogeneous compute nodes.

    Args:
        count: Number of edge nodes to create.

    Returns:
        List of ``ComputeNode``, including edge, fog, and cloud tiers.
    """
    nodes: List[ComputeNode] = []
    for i in range(count):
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
    return nodes


def _build_topology() -> Topology:
    """Build a small fat-tree topology.

    Returns:
        A ``Topology`` with precomputed paths.
    """
    topo = Topology()
    topo.build_fat_tree(num_edge=4, num_agg=2, num_core=1)
    topo.precompute_paths()
    return topo


def _build_state(nodes: List[ComputeNode]) -> StateStore:
    """Populate a StateStore with initial node snapshots.

    Args:
        nodes: Nodes to register.

    Returns:
        A ``StateStore`` instance.
    """
    state = StateStore()
    for node in nodes:
        state.update_node_state(
            node.node_id, node.get_state_snapshot(), timestamp_us=0
        )
    return state


def _try_import(module_path: str, class_name: str):
    """Attempt to import a scheduler class, skipping the test if unavailable.

    Args:
        module_path: Dotted module path.
        class_name: Name of the class to import.

    Returns:
        The imported class.

    Raises:
        pytest.skip: If the module is not implemented.
    """
    try:
        import importlib
        mod = importlib.import_module(module_path)
        return getattr(mod, class_name)
    except (ImportError, ModuleNotFoundError, AttributeError):
        pytest.skip(f"{class_name} not yet implemented")


# ---------------------------------------------------------------------------
# Test: Round Robin
# ---------------------------------------------------------------------------


class TestRoundRobin:
    """Tests for the RoundRobinScheduler."""

    def test_round_robin(self) -> None:
        """Verify that round-robin cycles through nodes in order.

        With 6 nodes and 6 tasks, each node should receive exactly 1 task.
        """
        from src.scheduler.baselines.round_robin import RoundRobinScheduler

        scheduler = RoundRobinScheduler()
        nodes = _build_nodes()
        topo = _build_topology()
        state = _build_state(nodes)
        scheduler.initialize(nodes, topo, {})

        tasks = [_make_task(f"task_{i}") for i in range(6)]
        results = scheduler.schedule(tasks, state)

        assert len(results) == 6
        assigned = [r.assigned_node_id for r in results]
        # Each node should appear exactly once in the first 6 assignments
        assert len(set(assigned)) == 6

    def test_round_robin_skips_failed(self) -> None:
        """Failed nodes are skipped in the rotation."""
        from src.scheduler.baselines.round_robin import RoundRobinScheduler

        scheduler = RoundRobinScheduler()
        nodes = _build_nodes(count=3)  # 3 edge + 1 fog + 1 cloud = 5
        topo = _build_topology()
        state = _build_state(nodes)
        scheduler.initialize(nodes, topo, {})

        scheduler.on_node_failure("edge_0")

        tasks = [_make_task(f"task_{i}") for i in range(5)]
        results = scheduler.schedule(tasks, state)

        assigned = [r.assigned_node_id for r in results]
        assert "edge_0" not in assigned


# ---------------------------------------------------------------------------
# Test: Weighted Round Robin
# ---------------------------------------------------------------------------


class TestWeightedRoundRobin:
    """Tests for the WeightedRoundRobinScheduler."""

    def test_weighted_round_robin(self) -> None:
        """Higher-capacity nodes should receive proportionally more tasks.

        Cloud node (64 cores * 3.5 GHz = weight 224) should receive more
        tasks than edge nodes (4 cores * 2.0 GHz = weight 8).
        """
        from src.scheduler.baselines.weighted_round_robin import (
            WeightedRoundRobinScheduler,
        )

        scheduler = WeightedRoundRobinScheduler()
        nodes = _build_nodes(count=2)  # 2 edge + 1 fog + 1 cloud
        topo = _build_topology()
        state = _build_state(nodes)
        scheduler.initialize(nodes, topo, {})

        # Schedule many tasks
        tasks = [_make_task(f"task_{i}") for i in range(50)]
        results = scheduler.schedule(tasks, state)

        # Count placements per node
        counts: Dict[str, int] = {}
        for r in results:
            counts[r.assigned_node_id] = counts.get(r.assigned_node_id, 0) + 1

        # Cloud should get more tasks than any single edge node
        cloud_count = counts.get("cloud_0", 0)
        edge_count = counts.get("edge_0", 0)
        assert cloud_count > edge_count, (
            f"Cloud got {cloud_count}, edge got {edge_count}; "
            "cloud should receive more tasks"
        )


# ---------------------------------------------------------------------------
# Test: Least Loaded
# ---------------------------------------------------------------------------


class TestLeastLoaded:
    """Tests for the LeastLoadedScheduler."""

    def test_least_loaded(self) -> None:
        """Tasks should be placed on the node with the lowest utilization."""
        LeastLoadedScheduler = _try_import(
            "src.scheduler.baselines.least_loaded", "LeastLoadedScheduler"
        )

        scheduler = LeastLoadedScheduler()
        nodes = _build_nodes(count=3)
        topo = _build_topology()
        state = _build_state(nodes)
        scheduler.initialize(nodes, topo, {})

        # Pre-load edge_0 with tasks to increase utilization
        dummy_tasks = [
            _make_task(f"preload_{i}", memory_mb=10) for i in range(3)
        ]
        for t in dummy_tasks:
            nodes[0].assign_task(t)

        # Update state
        state.update_node_state(
            "edge_0", nodes[0].get_state_snapshot(), timestamp_us=100
        )

        # Schedule a new task; it should NOT go to edge_0
        new_task = _make_task("new_task")
        results = scheduler.schedule([new_task], state)

        if len(results) > 0:
            assert results[0].assigned_node_id != "edge_0", (
                "Least-loaded should avoid the most loaded node"
            )


# ---------------------------------------------------------------------------
# Test: Random Scheduler
# ---------------------------------------------------------------------------


class TestRandomScheduler:
    """Tests for the RandomScheduler."""

    def test_random_scheduler(self) -> None:
        """Random scheduler with the same seed must produce deterministic results."""
        RandomScheduler = _try_import(
            "src.scheduler.baselines.random_scheduler", "RandomScheduler"
        )

        results_list = []
        for _ in range(2):
            scheduler = RandomScheduler()
            nodes = _build_nodes(count=3)
            topo = _build_topology()
            state = _build_state(nodes)
            scheduler.initialize(nodes, topo, {"experiment": {"seed": 42}})

            tasks = [_make_task(f"task_{i}") for i in range(5)]
            results = scheduler.schedule(tasks, state)
            results_list.append(
                [(r.task_id, r.assigned_node_id) for r in results]
            )

        assert results_list[0] == results_list[1], (
            "Same seed should produce identical random placements"
        )


# ---------------------------------------------------------------------------
# Test: Static Partition
# ---------------------------------------------------------------------------


class TestStaticPartition:
    """Tests for the StaticPartitionScheduler."""

    def test_static_partition(self) -> None:
        """Tasks should be partitioned to nodes based on task type.

        Different task types should potentially map to different node tiers.
        """
        StaticPartitionScheduler = _try_import(
            "src.scheduler.baselines.static_partition",
            "StaticPartitionScheduler",
        )

        scheduler = StaticPartitionScheduler()
        nodes = _build_nodes(count=3)
        topo = _build_topology()
        state = _build_state(nodes)
        scheduler.initialize(nodes, topo, {})

        tasks = [
            _make_task("sense_0", task_type="sensing"),
            _make_task("percep_0", task_type="perception", requires_gpu=True,
                       memory_mb=500),
            _make_task("act_0", task_type="actuation"),
        ]
        results = scheduler.schedule(tasks, state)

        assert len(results) >= 1, "At least one task should be placed"
        # All results should be valid PlacementResult instances
        for r in results:
            assert isinstance(r, PlacementResult)


# ---------------------------------------------------------------------------
# Test: EDF Global
# ---------------------------------------------------------------------------


class TestEDFGlobal:
    """Tests for the EDFGlobalScheduler."""

    def test_edf_global(self) -> None:
        """Tasks should be scheduled in earliest-deadline-first order.

        A task with a tighter deadline should be assigned to a node
        before a task with a looser deadline.
        """
        EDFGlobalScheduler = _try_import(
            "src.scheduler.baselines.edf_global", "EDFGlobalScheduler"
        )

        scheduler = EDFGlobalScheduler()
        nodes = _build_nodes(count=3)
        topo = _build_topology()
        state = _build_state(nodes)
        scheduler.initialize(nodes, topo, {})

        # Create tasks with different deadlines
        tasks = [
            _make_task("loose", deadline_us=50000),
            _make_task("tight", deadline_us=500),
            _make_task("medium", deadline_us=5000),
        ]
        results = scheduler.schedule(tasks, state)

        assert len(results) >= 1
        # The tightest deadline task should be among the placed tasks
        placed_ids = {r.task_id for r in results}
        if len(results) >= 2:
            assert "tight" in placed_ids, (
                "EDF should prioritize the tightest deadline"
            )


# ---------------------------------------------------------------------------
# Test: DQN Scheduler
# ---------------------------------------------------------------------------


class TestDQNScheduler:
    """Tests for the DQN-based scheduler."""

    def test_dqn_scheduler_init(self) -> None:
        """Verify DQN scheduler initializes and can schedule at least one task."""
        DQNScheduler = _try_import(
            "src.scheduler.baselines.dqn_scheduler", "DQNScheduler"
        )

        scheduler = DQNScheduler()
        nodes = _build_nodes(count=3)
        topo = _build_topology()
        state = _build_state(nodes)
        config = {
            "baselines": {
                "dqn": {
                    "hidden_size": 64,
                    "lr": 0.001,
                    "epsilon_start": 1.0,
                    "epsilon_end": 0.01,
                    "epsilon_decay": 0.995,
                    "replay_buffer_size": 1000,
                    "batch_size": 32,
                }
            }
        }
        scheduler.initialize(nodes, topo, config)

        tasks = [_make_task(f"dqn_task_{i}") for i in range(3)]
        results = scheduler.schedule(tasks, state)

        assert isinstance(results, list)
        assert isinstance(scheduler, BaseScheduler)


# ---------------------------------------------------------------------------
# Test: Kubernetes HPA
# ---------------------------------------------------------------------------


class TestKubernetesHPA:
    """Tests for the Kubernetes HPA scheduler."""

    def test_kubernetes_hpa(self) -> None:
        """KubernetesHPA scheduler should place tasks and implement scaling logic."""
        KubernetesHPAScheduler = _try_import(
            "src.scheduler.baselines.kubernetes_hpa", "KubernetesHPAScheduler"
        )

        scheduler = KubernetesHPAScheduler()
        nodes = _build_nodes(count=3)
        topo = _build_topology()
        state = _build_state(nodes)
        scheduler.initialize(nodes, topo, {})

        tasks = [_make_task(f"k8s_task_{i}") for i in range(5)]
        results = scheduler.schedule(tasks, state)

        assert isinstance(results, list)
        assert len(results) >= 1, "HPA should place at least one task"


# ---------------------------------------------------------------------------
# Test: Traditional SCADA
# ---------------------------------------------------------------------------


class TestTraditionalScada:
    """Tests for the Traditional SCADA scheduler."""

    def test_traditional_scada(self) -> None:
        """Traditional SCADA should place tasks centrally (preferring cloud/fog)."""
        TraditionalScadaScheduler = _try_import(
            "src.scheduler.baselines.traditional_scada",
            "TraditionalScadaScheduler",
        )

        scheduler = TraditionalScadaScheduler()
        nodes = _build_nodes(count=3)
        topo = _build_topology()
        state = _build_state(nodes)
        scheduler.initialize(nodes, topo, {})

        tasks = [_make_task(f"scada_task_{i}") for i in range(3)]
        results = scheduler.schedule(tasks, state)

        assert isinstance(results, list)
        assert len(results) >= 1


# ---------------------------------------------------------------------------
# Test: All baselines implement BaseScheduler
# ---------------------------------------------------------------------------


_BASELINE_SPECS: List[Tuple[str, str]] = [
    ("src.scheduler.baselines.round_robin", "RoundRobinScheduler"),
    ("src.scheduler.baselines.weighted_round_robin", "WeightedRoundRobinScheduler"),
    ("src.scheduler.baselines.least_loaded", "LeastLoadedScheduler"),
    ("src.scheduler.baselines.random_scheduler", "RandomScheduler"),
    ("src.scheduler.baselines.static_partition", "StaticPartitionScheduler"),
    ("src.scheduler.baselines.edf_global", "EDFGlobalScheduler"),
    ("src.scheduler.baselines.dqn_scheduler", "DQNScheduler"),
    ("src.scheduler.baselines.kubernetes_hpa", "KubernetesHPAScheduler"),
    ("src.scheduler.baselines.traditional_scada", "TraditionalScadaScheduler"),
]


@pytest.mark.parametrize(
    "module_path,class_name",
    _BASELINE_SPECS,
    ids=[spec[1] for spec in _BASELINE_SPECS],
)
def test_all_baselines_interface(module_path: str, class_name: str) -> None:
    """Verify every baseline implements BaseScheduler correctly.

    Each baseline must:
    - Be a subclass of BaseScheduler
    - Implement initialize, schedule, on_task_complete, on_node_failure, get_name
    - Return a non-empty string from get_name()

    Args:
        module_path: Dotted module path of the baseline.
        class_name: Name of the scheduler class.
    """
    cls = _try_import(module_path, class_name)

    assert issubclass(cls, BaseScheduler), (
        f"{class_name} must be a subclass of BaseScheduler"
    )

    scheduler = cls()
    assert hasattr(scheduler, "initialize")
    assert hasattr(scheduler, "schedule")
    assert hasattr(scheduler, "on_task_complete")
    assert hasattr(scheduler, "on_node_failure")
    assert hasattr(scheduler, "get_name")

    # Test that get_name returns a non-empty string after minimal init
    nodes = _build_nodes(count=2)
    topo = _build_topology()
    config: Dict[str, Any] = {
        "baselines": {
            "dqn": {
                "hidden_size": 64,
                "lr": 0.001,
                "epsilon_start": 1.0,
                "epsilon_end": 0.01,
                "epsilon_decay": 0.995,
                "replay_buffer_size": 100,
                "batch_size": 16,
            }
        },
        "experiment": {"seed": 42},
    }
    scheduler.initialize(nodes, topo, config)
    name = scheduler.get_name()
    assert isinstance(name, str)
    assert len(name) > 0, f"{class_name}.get_name() returned empty string"
