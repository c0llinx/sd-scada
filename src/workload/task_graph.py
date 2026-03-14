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

"""DAG-based task graph representation and critical path analysis.

Provides :class:`TaskGraph` for modelling directed acyclic graphs of dependent
tasks and :class:`TaskGraphBuilder` with factory methods for common graph
topologies (pipeline, fork-join, diamond, random DAG).
"""

from __future__ import annotations

import uuid
from typing import Dict, List, Optional, Set

import networkx as nx
import numpy as np

from sd_scada_workload.src.workload.task import Task, TaskPriority, TaskStatus


class TaskGraph:
    """Directed acyclic graph of dependent tasks.

    Internally backed by a :class:`networkx.DiGraph` where each node stores
    the full :class:`Task` object and edges encode precedence constraints.

    Attributes:
        dag_id: Unique identifier for this task graph.
        graph: The underlying NetworkX directed graph.

    Example:
        >>> tg = TaskGraph(dag_id="dag_0")
        >>> tg.add_task(task_a)
        >>> tg.add_task(task_b)
        >>> tg.add_dependency(task_a.task_id, task_b.task_id)
        >>> tg.validate()
        True
    """

    def __init__(self, dag_id: Optional[str] = None) -> None:
        """Initialise a new task graph.

        Args:
            dag_id: Optional unique identifier. If not provided, a UUID is
                generated.
        """
        self.dag_id: str = dag_id if dag_id is not None else f"dag_{uuid.uuid4().hex[:8]}"
        self.graph: nx.DiGraph = nx.DiGraph()

    # ------------------------------------------------------------------
    # Mutation helpers
    # ------------------------------------------------------------------

    def add_task(self, task: Task) -> None:
        """Add a task as a node in the graph.

        The task's ``dag_id`` attribute is set to this graph's ``dag_id``.

        Args:
            task: The task to add.

        Raises:
            ValueError: If a task with the same ``task_id`` already exists.
        """
        if task.task_id in self.graph:
            raise ValueError(
                f"Task '{task.task_id}' already exists in DAG '{self.dag_id}'."
            )
        task.dag_id = self.dag_id
        self.graph.add_node(task.task_id, task=task)

    def add_dependency(self, from_task_id: str, to_task_id: str) -> None:
        """Add a precedence edge from *from_task_id* to *to_task_id*.

        This means *from_task_id* must complete before *to_task_id* can start.
        The dependency is also recorded in the ``to_task``'s ``dependencies``
        list.

        Args:
            from_task_id: The predecessor task identifier.
            to_task_id: The successor task identifier.

        Raises:
            KeyError: If either task identifier is not in the graph.
            ValueError: If adding the edge would create a cycle.
        """
        if from_task_id not in self.graph:
            raise KeyError(
                f"Predecessor task '{from_task_id}' not found in DAG '{self.dag_id}'."
            )
        if to_task_id not in self.graph:
            raise KeyError(
                f"Successor task '{to_task_id}' not found in DAG '{self.dag_id}'."
            )

        # Tentatively add the edge and check for cycles.
        self.graph.add_edge(from_task_id, to_task_id)
        if not nx.is_directed_acyclic_graph(self.graph):
            self.graph.remove_edge(from_task_id, to_task_id)
            raise ValueError(
                f"Adding edge ({from_task_id} -> {to_task_id}) would create a "
                f"cycle in DAG '{self.dag_id}'."
            )

        # Record in the successor's dependency list.
        to_task: Task = self.graph.nodes[to_task_id]["task"]
        if from_task_id not in to_task.dependencies:
            to_task.dependencies.append(from_task_id)

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def get_task(self, task_id: str) -> Task:
        """Retrieve the :class:`Task` object for a given identifier.

        Args:
            task_id: The task identifier.

        Returns:
            The corresponding :class:`Task`.

        Raises:
            KeyError: If the task is not in the graph.
        """
        if task_id not in self.graph:
            raise KeyError(f"Task '{task_id}' not found in DAG '{self.dag_id}'.")
        return self.graph.nodes[task_id]["task"]

    def get_critical_path(self) -> List[str]:
        """Compute the critical path of the DAG by WCET.

        The critical path is the longest path through the DAG where the
        path length is the sum of ``wcet_us`` of the nodes along the path.

        Returns:
            Ordered list of task IDs on the critical path, from source to
            sink.
        """
        if len(self.graph) == 0:
            return []

        # Use dynamic programming on the topological order.
        topo_order = list(nx.topological_sort(self.graph))
        dist: Dict[str, int] = {}
        predecessor: Dict[str, Optional[str]] = {}

        for node in topo_order:
            task: Task = self.graph.nodes[node]["task"]
            dist[node] = task.wcet_us
            predecessor[node] = None

        for node in topo_order:
            task_wcet: int = self.graph.nodes[node]["task"].wcet_us
            for succ in self.graph.successors(node):
                succ_wcet: int = self.graph.nodes[succ]["task"].wcet_us
                candidate = dist[node] + succ_wcet
                if candidate > dist[succ]:
                    dist[succ] = candidate
                    predecessor[succ] = node

        # Find the sink with the largest distance.
        end_node = max(topo_order, key=lambda n: dist[n])

        # Trace back.
        path: List[str] = []
        current: Optional[str] = end_node
        while current is not None:
            path.append(current)
            current = predecessor[current]
        path.reverse()
        return path

    def get_critical_path_length_us(self) -> int:
        """Return the total WCET along the critical path.

        Returns:
            Sum of ``wcet_us`` for all tasks on the critical path, in
            microseconds.
        """
        path = self.get_critical_path()
        return sum(self.graph.nodes[tid]["task"].wcet_us for tid in path)

    def get_ready_tasks(self, completed: Set[str]) -> List[str]:
        """Return tasks whose dependencies have all been satisfied.

        A task is *ready* if every predecessor in the graph is contained
        in the *completed* set and the task itself has not yet completed.

        Args:
            completed: Set of task IDs that have finished execution.

        Returns:
            List of task IDs that are ready to execute.
        """
        ready: List[str] = []
        for node in self.graph.nodes:
            if node in completed:
                continue
            preds = set(self.graph.predecessors(node))
            if preds.issubset(completed):
                ready.append(node)
        return ready

    def get_predecessors(self, task_id: str) -> List[str]:
        """Return direct predecessors of a task.

        Args:
            task_id: The task identifier.

        Returns:
            List of predecessor task IDs.

        Raises:
            KeyError: If the task is not in the graph.
        """
        if task_id not in self.graph:
            raise KeyError(f"Task '{task_id}' not found in DAG '{self.dag_id}'.")
        return list(self.graph.predecessors(task_id))

    def get_successors(self, task_id: str) -> List[str]:
        """Return direct successors of a task.

        Args:
            task_id: The task identifier.

        Returns:
            List of successor task IDs.

        Raises:
            KeyError: If the task is not in the graph.
        """
        if task_id not in self.graph:
            raise KeyError(f"Task '{task_id}' not found in DAG '{self.dag_id}'.")
        return list(self.graph.successors(task_id))

    def get_depth(self, task_id: str) -> int:
        """Return the depth of a task in the DAG.

        Depth is defined as the length of the longest path from any source
        node to *task_id* (number of edges, not nodes).

        Args:
            task_id: The task identifier.

        Returns:
            Depth as a non-negative integer.

        Raises:
            KeyError: If the task is not in the graph.
        """
        if task_id not in self.graph:
            raise KeyError(f"Task '{task_id}' not found in DAG '{self.dag_id}'.")

        topo_order = list(nx.topological_sort(self.graph))
        depth: Dict[str, int] = {n: 0 for n in topo_order}

        for node in topo_order:
            for succ in self.graph.successors(node):
                depth[succ] = max(depth[succ], depth[node] + 1)

        return depth[task_id]

    def topological_sort(self) -> List[str]:
        """Return a topological ordering of task IDs.

        Returns:
            List of task IDs in topological order.

        Raises:
            networkx.NetworkXUnfeasible: If the graph contains a cycle.
        """
        return list(nx.topological_sort(self.graph))

    def validate(self) -> bool:
        """Validate that the graph is a proper DAG.

        Checks:
            - The graph is directed and acyclic.
            - Every node has an associated :class:`Task` object.

        Returns:
            ``True`` if the graph is a valid DAG, ``False`` otherwise.
        """
        if not nx.is_directed_acyclic_graph(self.graph):
            return False
        for node in self.graph.nodes:
            if "task" not in self.graph.nodes[node]:
                return False
        return True

    def get_parallelism(self) -> int:
        """Compute the maximum width (parallelism) of the DAG.

        The width at a given depth level is the number of tasks at that
        depth. The maximum across all levels is the parallelism.

        Returns:
            Maximum number of concurrently executable tasks.
        """
        if len(self.graph) == 0:
            return 0

        topo_order = list(nx.topological_sort(self.graph))
        depth: Dict[str, int] = {n: 0 for n in topo_order}

        for node in topo_order:
            for succ in self.graph.successors(node):
                depth[succ] = max(depth[succ], depth[node] + 1)

        # Count tasks at each depth level.
        level_counts: Dict[int, int] = {}
        for d in depth.values():
            level_counts[d] = level_counts.get(d, 0) + 1

        return max(level_counts.values()) if level_counts else 0

    def __len__(self) -> int:
        """Return the number of tasks in the graph."""
        return len(self.graph)

    def __contains__(self, task_id: str) -> bool:
        """Check whether a task ID exists in the graph."""
        return task_id in self.graph

    def __repr__(self) -> str:
        return (
            f"TaskGraph(dag_id='{self.dag_id}', "
            f"tasks={len(self.graph)}, "
            f"edges={self.graph.number_of_edges()})"
        )


class TaskGraphBuilder:
    """Factory class for constructing common task graph topologies.

    All factory methods produce fully wired :class:`TaskGraph` instances with
    tasks created according to the provided parameters.

    Example:
        >>> builder = TaskGraphBuilder()
        >>> pipeline = builder.build_pipeline(
        ...     task_types=["sensing", "perception", "planning", "actuation"],
        ...     wcet_us_list=[100, 400, 300, 50],
        ...     deadline_us=2000,
        ...     arrival_time_us=0,
        ...     priority=TaskPriority.MEDIUM,
        ... )
    """

    _counter: int = 0

    @classmethod
    def _next_id(cls, task_type: str) -> str:
        """Generate a unique task ID.

        Args:
            task_type: The task type string to embed in the ID.

        Returns:
            A unique task ID of the form ``task_{type}_{counter}``.
        """
        tid = f"task_{task_type}_{cls._counter}"
        cls._counter += 1
        return tid

    @classmethod
    def reset_counter(cls) -> None:
        """Reset the global task ID counter to zero."""
        cls._counter = 0

    @classmethod
    def _make_task(
        cls,
        task_type: str,
        wcet_us: int,
        deadline_us: int,
        arrival_time_us: int,
        priority: TaskPriority,
        memory_mb: int = 64,
        data_size_kb: int = 32,
        requires_gpu: bool = False,
        dag_id: str = "",
    ) -> Task:
        """Internal helper to construct a :class:`Task`.

        Args:
            task_type: Task category.
            wcet_us: Worst-case execution time in microseconds.
            deadline_us: Relative deadline in microseconds.
            arrival_time_us: Arrival time in microseconds.
            priority: Task priority.
            memory_mb: Memory requirement in MB.
            data_size_kb: Data size in KB.
            requires_gpu: GPU requirement flag.
            dag_id: DAG identifier.

        Returns:
            A new :class:`Task` instance.
        """
        return Task(
            task_id=cls._next_id(task_type),
            task_type=task_type,
            wcet_us=wcet_us,
            deadline_us=deadline_us,
            arrival_time_us=arrival_time_us,
            priority=priority,
            memory_mb=memory_mb,
            data_size_kb=data_size_kb,
            requires_gpu=requires_gpu,
            dag_id=dag_id,
        )

    # ------------------------------------------------------------------
    # Topology factories
    # ------------------------------------------------------------------

    @classmethod
    def build_pipeline(
        cls,
        task_types: List[str],
        wcet_us_list: List[int],
        deadline_us: int,
        arrival_time_us: int = 0,
        priority: TaskPriority = TaskPriority.MEDIUM,
        memory_mb: int = 64,
        data_size_kb: int = 32,
        dag_id: Optional[str] = None,
    ) -> TaskGraph:
        """Build a linear pipeline task graph.

        Creates a chain ``T0 -> T1 -> ... -> Tn`` where each task must
        complete before the next one starts.

        Args:
            task_types: Ordered list of task type strings.
            wcet_us_list: WCET in microseconds for each task. Must have the
                same length as *task_types*.
            deadline_us: End-to-end deadline for the entire pipeline.
            arrival_time_us: Arrival time for all tasks.
            priority: Priority for all tasks.
            memory_mb: Memory requirement per task.
            data_size_kb: Data size per task.
            dag_id: Optional DAG identifier.

        Returns:
            A :class:`TaskGraph` representing the pipeline.

        Raises:
            ValueError: If *task_types* and *wcet_us_list* differ in length.
        """
        if len(task_types) != len(wcet_us_list):
            raise ValueError(
                f"task_types length ({len(task_types)}) must match "
                f"wcet_us_list length ({len(wcet_us_list)})."
            )

        tg = TaskGraph(dag_id=dag_id)
        tasks: List[Task] = []
        for ttype, wcet in zip(task_types, wcet_us_list):
            t = cls._make_task(
                task_type=ttype,
                wcet_us=wcet,
                deadline_us=deadline_us,
                arrival_time_us=arrival_time_us,
                priority=priority,
                memory_mb=memory_mb,
                data_size_kb=data_size_kb,
                dag_id=tg.dag_id,
            )
            tg.add_task(t)
            tasks.append(t)

        for i in range(len(tasks) - 1):
            tg.add_dependency(tasks[i].task_id, tasks[i + 1].task_id)

        return tg

    @classmethod
    def build_fork_join(
        cls,
        fork_task_type: str,
        fork_wcet_us: int,
        parallel_task_types: List[str],
        parallel_wcet_us_list: List[int],
        join_task_type: str,
        join_wcet_us: int,
        deadline_us: int,
        arrival_time_us: int = 0,
        priority: TaskPriority = TaskPriority.MEDIUM,
        memory_mb: int = 64,
        data_size_kb: int = 32,
        dag_id: Optional[str] = None,
    ) -> TaskGraph:
        """Build a fork-join task graph.

        Topology::

            fork -> [p1, p2, ..., pN] -> join

        The fork task fans out to N parallel tasks which all converge into
        a single join task.

        Args:
            fork_task_type: Task type of the fork (source) task.
            fork_wcet_us: WCET of the fork task.
            parallel_task_types: Task types of the parallel branch tasks.
            parallel_wcet_us_list: WCETs of the parallel branch tasks.
            join_task_type: Task type of the join (sink) task.
            join_wcet_us: WCET of the join task.
            deadline_us: End-to-end deadline.
            arrival_time_us: Arrival time for all tasks.
            priority: Priority for all tasks.
            memory_mb: Memory requirement per task.
            data_size_kb: Data size per task.
            dag_id: Optional DAG identifier.

        Returns:
            A :class:`TaskGraph` representing the fork-join pattern.

        Raises:
            ValueError: If parallel lists differ in length.
        """
        if len(parallel_task_types) != len(parallel_wcet_us_list):
            raise ValueError(
                f"parallel_task_types length ({len(parallel_task_types)}) must "
                f"match parallel_wcet_us_list length ({len(parallel_wcet_us_list)})."
            )

        tg = TaskGraph(dag_id=dag_id)

        fork = cls._make_task(
            task_type=fork_task_type,
            wcet_us=fork_wcet_us,
            deadline_us=deadline_us,
            arrival_time_us=arrival_time_us,
            priority=priority,
            memory_mb=memory_mb,
            data_size_kb=data_size_kb,
            dag_id=tg.dag_id,
        )
        tg.add_task(fork)

        parallel_tasks: List[Task] = []
        for ttype, wcet in zip(parallel_task_types, parallel_wcet_us_list):
            pt = cls._make_task(
                task_type=ttype,
                wcet_us=wcet,
                deadline_us=deadline_us,
                arrival_time_us=arrival_time_us,
                priority=priority,
                memory_mb=memory_mb,
                data_size_kb=data_size_kb,
                dag_id=tg.dag_id,
            )
            tg.add_task(pt)
            parallel_tasks.append(pt)

        join = cls._make_task(
            task_type=join_task_type,
            wcet_us=join_wcet_us,
            deadline_us=deadline_us,
            arrival_time_us=arrival_time_us,
            priority=priority,
            memory_mb=memory_mb,
            data_size_kb=data_size_kb,
            dag_id=tg.dag_id,
        )
        tg.add_task(join)

        for pt in parallel_tasks:
            tg.add_dependency(fork.task_id, pt.task_id)
            tg.add_dependency(pt.task_id, join.task_id)

        return tg

    @classmethod
    def build_diamond(
        cls,
        task_types: List[str],
        wcet_us_list: List[int],
        deadline_us: int,
        arrival_time_us: int = 0,
        priority: TaskPriority = TaskPriority.MEDIUM,
        memory_mb: int = 64,
        data_size_kb: int = 32,
        dag_id: Optional[str] = None,
    ) -> TaskGraph:
        """Build a diamond-shaped task graph with four tasks.

        Topology::

                 T0
                / \\
              T1   T2
                \\ /
                 T3

        Args:
            task_types: Four task type strings ``[top, left, right, bottom]``.
            wcet_us_list: Four WCET values corresponding to each task.
            deadline_us: End-to-end deadline.
            arrival_time_us: Arrival time for all tasks.
            priority: Priority for all tasks.
            memory_mb: Memory requirement per task.
            data_size_kb: Data size per task.
            dag_id: Optional DAG identifier.

        Returns:
            A :class:`TaskGraph` representing the diamond topology.

        Raises:
            ValueError: If exactly four tasks are not provided.
        """
        if len(task_types) != 4 or len(wcet_us_list) != 4:
            raise ValueError(
                "Diamond topology requires exactly 4 task types and 4 WCETs."
            )

        tg = TaskGraph(dag_id=dag_id)
        tasks: List[Task] = []
        for ttype, wcet in zip(task_types, wcet_us_list):
            t = cls._make_task(
                task_type=ttype,
                wcet_us=wcet,
                deadline_us=deadline_us,
                arrival_time_us=arrival_time_us,
                priority=priority,
                memory_mb=memory_mb,
                data_size_kb=data_size_kb,
                dag_id=tg.dag_id,
            )
            tg.add_task(t)
            tasks.append(t)

        # top -> left, top -> right
        tg.add_dependency(tasks[0].task_id, tasks[1].task_id)
        tg.add_dependency(tasks[0].task_id, tasks[2].task_id)
        # left -> bottom, right -> bottom
        tg.add_dependency(tasks[1].task_id, tasks[3].task_id)
        tg.add_dependency(tasks[2].task_id, tasks[3].task_id)

        return tg

    @classmethod
    def build_random_dag(
        cls,
        num_tasks: int,
        edge_prob: float,
        rng: np.random.Generator,
        task_types: Optional[List[str]] = None,
        wcet_range_us: tuple[int, int] = (50, 1000),
        deadline_us: int = 5000,
        arrival_time_us: int = 0,
        priority: TaskPriority = TaskPriority.MEDIUM,
        memory_mb: int = 64,
        data_size_kb: int = 32,
        dag_id: Optional[str] = None,
    ) -> TaskGraph:
        """Build a random DAG using the Erdos-Renyi-like method.

        Tasks are assigned indices ``0 .. num_tasks-1``. An edge from
        task *i* to task *j* (where ``i < j``) is added with probability
        *edge_prob*, ensuring the graph remains acyclic by construction.

        Args:
            num_tasks: Number of tasks in the DAG.
            edge_prob: Probability of an edge between any ordered pair
                ``(i, j)`` with ``i < j``.
            rng: NumPy random generator for reproducibility.
            task_types: Optional list of task types to sample from. Defaults
                to ``["sensing", "perception", "planning", "actuation",
                "monitoring"]``.
            wcet_range_us: Tuple of ``(min_wcet, max_wcet)`` in microseconds.
            deadline_us: End-to-end deadline for the DAG.
            arrival_time_us: Arrival time for all tasks.
            priority: Priority for all tasks.
            memory_mb: Memory requirement per task.
            data_size_kb: Data size per task.
            dag_id: Optional DAG identifier.

        Returns:
            A :class:`TaskGraph` with a random acyclic structure.
        """
        if task_types is None:
            task_types = ["sensing", "perception", "planning", "actuation", "monitoring"]

        tg = TaskGraph(dag_id=dag_id)
        tasks: List[Task] = []

        for _ in range(num_tasks):
            ttype = task_types[int(rng.integers(0, len(task_types)))]
            wcet = int(rng.integers(wcet_range_us[0], wcet_range_us[1] + 1))
            t = cls._make_task(
                task_type=ttype,
                wcet_us=wcet,
                deadline_us=deadline_us,
                arrival_time_us=arrival_time_us,
                priority=priority,
                memory_mb=memory_mb,
                data_size_kb=data_size_kb,
                dag_id=tg.dag_id,
            )
            tg.add_task(t)
            tasks.append(t)

        # Add edges respecting topological order (i < j only).
        for i in range(num_tasks):
            for j in range(i + 1, num_tasks):
                if rng.random() < edge_prob:
                    tg.add_dependency(tasks[i].task_id, tasks[j].task_id)

        return tg
