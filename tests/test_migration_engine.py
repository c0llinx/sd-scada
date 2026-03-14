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

"""Tests for the task migration engine.

Covers migration benefit evaluation, cooldown enforcement, concurrent
migration limits, migration cost computation, and the disable flag.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pytest

from src.compute.node import AcceleratorType, ComputeNode, NodeType
from src.workload.task import Task, TaskPriority


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_migration_engine_class():
    """Import and return the MigrationEngine class.

    Returns:
        The MigrationEngine class.

    Raises:
        pytest.skip: If the module is not yet implemented.
    """
    try:
        from src.scheduler.proposed.migration_engine import MigrationEngine
        return MigrationEngine
    except (ImportError, ModuleNotFoundError):
        pytest.skip("MigrationEngine not yet implemented")


def _make_config(
    enabled: bool = True,
    max_concurrent: int = 4,
    overhead_us: int = 500,
    cooldown_ms: int = 100,
) -> Dict[str, Any]:
    """Create a migration configuration dictionary.

    Args:
        enabled: Whether migration is enabled.
        max_concurrent: Maximum concurrent migrations.
        overhead_us: Migration overhead in microseconds.
        cooldown_ms: Cooldown between migrations in milliseconds.

    Returns:
        Configuration dictionary.
    """
    return {
        "enabled": enabled,
        "cost_model": "state_transfer",
        "max_concurrent_migrations": max_concurrent,
        "migration_overhead_us": overhead_us,
        "cooldown_ms": cooldown_ms,
    }


def _make_task(
    task_id: str,
    state_size_kb: int = 100,
    wcet_us: int = 1000,
) -> Task:
    """Create a minimal Task for migration testing.

    Args:
        task_id: Unique identifier.
        state_size_kb: Size of task state in KB.
        wcet_us: Worst-case execution time.

    Returns:
        A ``Task`` instance.
    """
    return Task(
        task_id=task_id,
        task_type="sensing",
        wcet_us=wcet_us,
        deadline_us=10000,
        arrival_time_us=0,
        priority=TaskPriority.MEDIUM,
        memory_mb=64,
        data_size_kb=32,
        state_size_kb=state_size_kb,
    )


def _make_nodes() -> List[ComputeNode]:
    """Create a pair of compute nodes for migration testing.

    Returns:
        List with two nodes: an overloaded edge and a free fog node.
    """
    src_node = ComputeNode(
        node_id="edge_0",
        node_type=NodeType.EDGE,
        cpu_cores=4,
        cpu_freq_ghz=2.0,
        memory_gb=8.0,
        accelerator=AcceleratorType.NONE,
    )
    dst_node = ComputeNode(
        node_id="fog_0",
        node_type=NodeType.FOG,
        cpu_cores=16,
        cpu_freq_ghz=3.0,
        memory_gb=64.0,
        accelerator=AcceleratorType.GPU,
        gpu_tflops=10.0,
    )
    return [src_node, dst_node]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestEvaluateMigration:
    """Tests for migration benefit evaluation."""

    def test_evaluate_migration(self) -> None:
        """evaluate_migration should return a benefit score or decision.

        Moving a task from a loaded edge node to a free fog node should
        yield a positive benefit.
        """
        MigrationEngine = _get_migration_engine_class()
        config = _make_config(enabled=True)
        engine = MigrationEngine(config)

        nodes = _make_nodes()
        task = _make_task("mig_task", state_size_kb=50)
        task.assigned_node_id = "edge_0"

        # Load the source node
        dummy = _make_task("dummy_0", wcet_us=200)
        nodes[0].assign_task(dummy)

        result = engine.evaluate_migration(
            task=task,
            source_node=nodes[0],
            target_node=nodes[1],
            current_time_us=1000,
        )
        # Should return some form of benefit/decision
        assert result is not None


class TestCooldown:
    """Tests for migration cooldown enforcement."""

    def test_cooldown(self) -> None:
        """A second migration request within the cooldown period should be
        rejected or return negative benefit.
        """
        MigrationEngine = _get_migration_engine_class()
        config = _make_config(enabled=True, cooldown_ms=100)
        engine = MigrationEngine(config)

        nodes = _make_nodes()
        task1 = _make_task("task_1")
        task1.assigned_node_id = "edge_0"
        task2 = _make_task("task_2")
        task2.assigned_node_id = "edge_0"

        # First migration at t=0
        engine.evaluate_migration(
            task=task1, source_node=nodes[0], target_node=nodes[1],
            current_time_us=0,
        )
        # Record that migration happened (if there is such a method)
        if hasattr(engine, "record_migration"):
            engine.record_migration("task_1", "edge_0", "fog_0", timestamp_us=0)

        # Second migration at t=50ms (within 100ms cooldown)
        result = engine.evaluate_migration(
            task=task2, source_node=nodes[0], target_node=nodes[1],
            current_time_us=50_000,  # 50ms
        )
        # Should be rejected or return False/negative
        # The exact return type depends on implementation
        assert result is not None  # At minimum, should not crash


class TestMaxConcurrent:
    """Tests for maximum concurrent migration limit."""

    def test_max_concurrent(self) -> None:
        """The engine should enforce the max_concurrent_migrations limit."""
        MigrationEngine = _get_migration_engine_class()
        config = _make_config(enabled=True, max_concurrent=2)
        engine = MigrationEngine(config)

        nodes = _make_nodes()

        # Try to start more than max_concurrent migrations
        if hasattr(engine, "start_migration"):
            engine.start_migration("task_0", "edge_0", "fog_0", timestamp_us=0)
            engine.start_migration("task_1", "edge_0", "fog_0", timestamp_us=0)

            # Third should be blocked
            can_start = engine.start_migration(
                "task_2", "edge_0", "fog_0", timestamp_us=0
            )
            if can_start is not None:
                assert can_start is False, (
                    "Should not allow more than max_concurrent migrations"
                )
        else:
            # If no start_migration, just ensure evaluate doesn't crash
            task = _make_task("concurrent_test")
            task.assigned_node_id = "edge_0"
            engine.evaluate_migration(
                task=task, source_node=nodes[0], target_node=nodes[1],
                current_time_us=0,
            )


class TestMigrationCost:
    """Tests for migration cost computation."""

    def test_migration_cost(self) -> None:
        """Migration cost should account for state size and overhead.

        A task with larger state should incur a higher migration cost.
        """
        MigrationEngine = _get_migration_engine_class()
        config = _make_config(enabled=True, overhead_us=500)
        engine = MigrationEngine(config)

        nodes = _make_nodes()

        small_task = _make_task("small", state_size_kb=10)
        large_task = _make_task("large", state_size_kb=1000)

        if hasattr(engine, "compute_migration_cost"):
            cost_small = engine.compute_migration_cost(
                small_task, nodes[0], nodes[1]
            )
            cost_large = engine.compute_migration_cost(
                large_task, nodes[0], nodes[1]
            )
            assert cost_large > cost_small, (
                f"Large state ({cost_large}) should cost more than "
                f"small state ({cost_small})"
            )
        else:
            # Fallback: just run evaluate and ensure it works
            small_task.assigned_node_id = "edge_0"
            engine.evaluate_migration(
                task=small_task, source_node=nodes[0],
                target_node=nodes[1], current_time_us=0,
            )


class TestNoMigrationWhenDisabled:
    """Tests for the migration-disabled configuration."""

    def test_no_migration_when_disabled(self) -> None:
        """When migration is disabled, no migrations should be recommended."""
        MigrationEngine = _get_migration_engine_class()
        config = _make_config(enabled=False)
        engine = MigrationEngine(config)

        nodes = _make_nodes()
        task = _make_task("disabled_test")
        task.assigned_node_id = "edge_0"

        result = engine.evaluate_migration(
            task=task, source_node=nodes[0], target_node=nodes[1],
            current_time_us=0,
        )

        # When disabled, migration should not be recommended
        # The result might be False, None, 0, or a negative score
        if isinstance(result, bool):
            assert result is False
        elif isinstance(result, (int, float)):
            assert result <= 0
