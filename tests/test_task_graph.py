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

"""Tests for the DAG-based task graph module.

Covers task and dependency management, critical path computation, ready-task
queries, topological sorting, cycle detection, parallelism measurement, and
the TaskGraphBuilder factory methods (pipeline, fork-join, random DAG).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.workload.task import Task, TaskPriority, TaskStatus
from src.workload.task_graph import TaskGraph, TaskGraphBuilder


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_task(task_id: str, wcet_us: int = 100, task_type: str = "sensing") -> Task:
    """Create a minimal Task for testing purposes.

    Args:
        task_id: Unique task identifier.
        wcet_us: Worst-case execution time in microseconds.
        task_type: Category of the task.

    Returns:
        A ``Task`` instance with sensible defaults.
    """
    return Task(
        task_id=task_id,
        task_type=task_type,
        wcet_us=wcet_us,
        deadline_us=5000,
        arrival_time_us=0,
        priority=TaskPriority.MEDIUM,
        memory_mb=64,
        data_size_kb=32,
    )


# ---------------------------------------------------------------------------
# Test: add_task / add_dependency
# ---------------------------------------------------------------------------


class TestAddTaskAndDependency:
    """Tests for adding tasks and dependency edges to a TaskGraph."""

    def test_add_task_and_dependency(self) -> None:
        """Adding tasks and a dependency should create the correct DAG structure."""
        tg = TaskGraph(dag_id="test_dag")
        t_a = _make_task("A", wcet_us=100)
        t_b = _make_task("B", wcet_us=200)

        tg.add_task(t_a)
        tg.add_task(t_b)
        tg.add_dependency("A", "B")

        assert len(tg) == 2
        assert "A" in tg
        assert "B" in tg
        assert tg.get_predecessors("B") == ["A"]
        assert tg.get_successors("A") == ["B"]
        assert t_b.dag_id == "test_dag"

    def test_duplicate_task_raises(self) -> None:
        """Adding a task with a duplicate ID must raise ValueError."""
        tg = TaskGraph(dag_id="dup_test")
        t = _make_task("X")
        tg.add_task(t)
        with pytest.raises(ValueError, match="already exists"):
            tg.add_task(_make_task("X"))

    def test_dependency_missing_task_raises(self) -> None:
        """Adding a dependency referencing a non-existent task must raise KeyError."""
        tg = TaskGraph()
        tg.add_task(_make_task("A"))
        with pytest.raises(KeyError, match="not found"):
            tg.add_dependency("A", "MISSING")


# ---------------------------------------------------------------------------
# Test: critical path
# ---------------------------------------------------------------------------


class TestCriticalPath:
    """Tests for critical path computation."""

    def test_critical_path(self, sample_task_graph: TaskGraph) -> None:
        """Verify the critical path in a diamond DAG.

        Diamond: T0(200) -> T1(500) -> T3(100)
                 T0(200) -> T2(300) -> T3(100)

        Critical path by WCET: T0 -> T1 -> T3 = 200 + 500 + 100 = 800us
        """
        cp = sample_task_graph.get_critical_path()
        assert len(cp) == 3, f"Expected 3-task critical path, got {len(cp)}"

        cp_length = sample_task_graph.get_critical_path_length_us()
        assert cp_length == 800, f"Expected CP length 800us, got {cp_length}"

    def test_critical_path_linear(self) -> None:
        """In a linear chain, the critical path is the entire chain."""
        TaskGraphBuilder.reset_counter()
        tg = TaskGraphBuilder.build_pipeline(
            task_types=["sensing", "planning", "actuation"],
            wcet_us_list=[100, 200, 50],
            deadline_us=5000,
        )
        cp = tg.get_critical_path()
        assert len(cp) == 3
        assert tg.get_critical_path_length_us() == 350

    def test_critical_path_empty_graph(self) -> None:
        """An empty graph should return an empty critical path."""
        tg = TaskGraph()
        assert tg.get_critical_path() == []


# ---------------------------------------------------------------------------
# Test: ready tasks
# ---------------------------------------------------------------------------


class TestReadyTasks:
    """Tests for querying tasks whose dependencies are satisfied."""

    def test_ready_tasks(self, sample_task_graph: TaskGraph) -> None:
        """With no completions, only the root task should be ready."""
        ready = sample_task_graph.get_ready_tasks(completed=set())
        # Only the source node (T0) should be ready
        assert len(ready) == 1

    def test_ready_tasks_after_root(self, sample_task_graph: TaskGraph) -> None:
        """After completing the root, the two middle tasks should be ready."""
        topo_order = sample_task_graph.topological_sort()
        root_id = topo_order[0]

        ready = sample_task_graph.get_ready_tasks(completed={root_id})
        # Both T1 and T2 should become ready
        assert len(ready) == 2

    def test_ready_tasks_all_complete(self, sample_task_graph: TaskGraph) -> None:
        """After completing all tasks, no tasks should be ready."""
        all_ids = set(sample_task_graph.topological_sort())
        ready = sample_task_graph.get_ready_tasks(completed=all_ids)
        assert len(ready) == 0


# ---------------------------------------------------------------------------
# Test: topological sort
# ---------------------------------------------------------------------------


class TestTopologicalSort:
    """Tests for topological sorting."""

    def test_topological_sort(self, sample_task_graph: TaskGraph) -> None:
        """Topological sort must respect all dependency edges.

        For every edge (u, v), u must appear before v in the sorted order.
        """
        order = sample_task_graph.topological_sort()
        assert len(order) == 4

        positions = {tid: idx for idx, tid in enumerate(order)}
        for u, v in sample_task_graph.graph.edges():
            assert positions[u] < positions[v], (
                f"Dependency {u} -> {v} violated in topological sort"
            )


# ---------------------------------------------------------------------------
# Test: cycle detection / validate
# ---------------------------------------------------------------------------


class TestCycleDetection:
    """Tests for DAG validation and cycle detection."""

    def test_cycle_detection(self) -> None:
        """Adding an edge that creates a cycle must raise ValueError."""
        tg = TaskGraph()
        tg.add_task(_make_task("A"))
        tg.add_task(_make_task("B"))
        tg.add_task(_make_task("C"))

        tg.add_dependency("A", "B")
        tg.add_dependency("B", "C")

        with pytest.raises(ValueError, match="cycle"):
            tg.add_dependency("C", "A")

    def test_validate_valid_dag(self, sample_task_graph: TaskGraph) -> None:
        """A correctly constructed DAG should validate successfully."""
        assert sample_task_graph.validate() is True

    def test_validate_catches_missing_task_data(self) -> None:
        """A graph node without a task object should fail validation."""
        tg = TaskGraph()
        tg.graph.add_node("orphan")  # no "task" attribute
        assert tg.validate() is False


# ---------------------------------------------------------------------------
# Test: parallelism
# ---------------------------------------------------------------------------


class TestParallelism:
    """Tests for maximum width (parallelism) computation."""

    def test_parallelism(self, sample_task_graph: TaskGraph) -> None:
        """The diamond DAG should have parallelism of 2 (the middle level)."""
        parallelism = sample_task_graph.get_parallelism()
        assert parallelism == 2

    def test_parallelism_linear(self) -> None:
        """A linear pipeline has parallelism of 1."""
        TaskGraphBuilder.reset_counter()
        tg = TaskGraphBuilder.build_pipeline(
            task_types=["a", "b", "c"],
            wcet_us_list=[100, 100, 100],
            deadline_us=5000,
        )
        assert tg.get_parallelism() == 1

    def test_parallelism_empty(self) -> None:
        """An empty graph has parallelism of 0."""
        tg = TaskGraph()
        assert tg.get_parallelism() == 0


# ---------------------------------------------------------------------------
# Test: TaskGraphBuilder factories
# ---------------------------------------------------------------------------


class TestBuildPipeline:
    """Tests for ``TaskGraphBuilder.build_pipeline``."""

    def test_build_pipeline(self) -> None:
        """A pipeline of 4 tasks should form a linear chain."""
        TaskGraphBuilder.reset_counter()
        tg = TaskGraphBuilder.build_pipeline(
            task_types=["sensing", "perception", "planning", "actuation"],
            wcet_us_list=[100, 400, 300, 50],
            deadline_us=2000,
        )
        assert len(tg) == 4
        assert tg.graph.number_of_edges() == 3
        assert tg.validate() is True

        # The topological order should have exactly 4 nodes in sequence
        order = tg.topological_sort()
        assert len(order) == 4

    def test_build_pipeline_length_mismatch(self) -> None:
        """Mismatched task_types and wcet_us_list lengths must raise ValueError."""
        TaskGraphBuilder.reset_counter()
        with pytest.raises(ValueError, match="length"):
            TaskGraphBuilder.build_pipeline(
                task_types=["a", "b"],
                wcet_us_list=[100],
                deadline_us=1000,
            )


class TestBuildForkJoin:
    """Tests for ``TaskGraphBuilder.build_fork_join``."""

    def test_build_fork_join(self) -> None:
        """A fork-join with 3 parallel branches should have 5 nodes and 6 edges."""
        TaskGraphBuilder.reset_counter()
        tg = TaskGraphBuilder.build_fork_join(
            fork_task_type="sensing",
            fork_wcet_us=100,
            parallel_task_types=["perception", "planning", "monitoring"],
            parallel_wcet_us_list=[500, 300, 200],
            join_task_type="actuation",
            join_wcet_us=50,
            deadline_us=5000,
        )
        assert len(tg) == 5  # 1 fork + 3 parallel + 1 join
        assert tg.graph.number_of_edges() == 6  # 3 fork->parallel + 3 parallel->join
        assert tg.validate() is True
        assert tg.get_parallelism() == 3


class TestBuildRandomDag:
    """Tests for ``TaskGraphBuilder.build_random_dag``."""

    def test_build_random_dag(self) -> None:
        """A random DAG with edge_prob=0.5 should be a valid DAG with some edges."""
        TaskGraphBuilder.reset_counter()
        rng = np.random.default_rng(123)
        tg = TaskGraphBuilder.build_random_dag(
            num_tasks=10,
            edge_prob=0.5,
            rng=rng,
            deadline_us=10000,
        )
        assert len(tg) == 10
        assert tg.validate() is True
        # With 10 nodes and 0.5 probability, we expect some edges
        assert tg.graph.number_of_edges() > 0

    def test_build_random_dag_deterministic(self) -> None:
        """Two random DAGs built with the same seed must be identical."""
        TaskGraphBuilder.reset_counter()
        rng1 = np.random.default_rng(99)
        tg1 = TaskGraphBuilder.build_random_dag(
            num_tasks=8, edge_prob=0.3, rng=rng1, deadline_us=5000,
        )

        TaskGraphBuilder.reset_counter()
        rng2 = np.random.default_rng(99)
        tg2 = TaskGraphBuilder.build_random_dag(
            num_tasks=8, edge_prob=0.3, rng=rng2, deadline_us=5000,
        )

        assert list(tg1.graph.edges()) == list(tg2.graph.edges())
