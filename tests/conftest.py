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

"""Shared pytest fixtures for the SD-SCADA test suite.

Provides reusable, realistic but small-scale test objects for topology,
compute nodes, tasks, task graphs, simulation clock, event bus, metrics
collector, and system state store.
"""

from __future__ import annotations

import os
from typing import List

import numpy as np
import pytest

from src.core.clock import SimClock
from src.core.config import FullConfig, load_config
from src.core.event_bus import EventBus
from src.core.metrics_collector import MetricsCollector
from src.compute.node import AcceleratorType, ComputeNode, NodeType
from src.network.topology import Topology
from src.scada.state_store import StateStore
from src.workload.task import Task, TaskPriority, TaskStatus
from src.workload.task_graph import TaskGraph, TaskGraphBuilder


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

_CONFIGS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "configs",
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def default_config() -> FullConfig:
    """Load the default configuration from ``configs/default.yaml``.

    Returns:
        A fully validated ``FullConfig`` instance.
    """
    config_path = os.path.join(_CONFIGS_DIR, "default.yaml")
    return load_config(config_path)


@pytest.fixture
def rng() -> np.random.Generator:
    """Create a NumPy random generator seeded at 42 for reproducibility.

    Returns:
        A ``numpy.random.Generator`` with seed 42.
    """
    return np.random.default_rng(42)


@pytest.fixture
def sample_topology() -> Topology:
    """Build a small fat-tree topology with 4 edge, 2 agg, and 1 core switch.

    Returns:
        A ``Topology`` with precomputed shortest paths.
    """
    topo = Topology()
    topo.build_fat_tree(num_edge=4, num_agg=2, num_core=1)
    topo.precompute_paths()
    return topo


@pytest.fixture
def sample_nodes() -> List[ComputeNode]:
    """Create a list of 11 compute nodes: 8 edge, 2 fog, 1 cloud.

    Returns:
        List of ``ComputeNode`` instances with realistic resource specs.
    """
    nodes: List[ComputeNode] = []

    # 8 edge nodes
    for i in range(8):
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

    # 2 fog nodes
    for i in range(2):
        nodes.append(
            ComputeNode(
                node_id=f"fog_{i}",
                node_type=NodeType.FOG,
                cpu_cores=16,
                cpu_freq_ghz=3.0,
                memory_gb=64.0,
                accelerator=AcceleratorType.GPU,
                gpu_tflops=10.0,
            )
        )

    # 1 cloud node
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


@pytest.fixture
def sample_tasks() -> List[Task]:
    """Create a list of 10 mixed tasks spanning all five task types.

    Returns:
        List of ``Task`` instances with varying resource requirements and
        deadlines.
    """
    task_defs = [
        ("sensing", 300, 1000, TaskPriority.HIGH, 10, 50, False),
        ("sensing", 200, 1000, TaskPriority.HIGH, 10, 50, False),
        ("perception", 2000, 10000, TaskPriority.HIGH, 500, 2000, True),
        ("perception", 3000, 10000, TaskPriority.HIGH, 500, 2000, True),
        ("planning", 5000, 20000, TaskPriority.MEDIUM, 200, 100, False),
        ("planning", 3000, 20000, TaskPriority.MEDIUM, 200, 100, False),
        ("actuation", 100, 500, TaskPriority.CRITICAL, 5, 1, False),
        ("actuation", 150, 500, TaskPriority.CRITICAL, 5, 1, False),
        ("monitoring", 500, 50000, TaskPriority.LOW, 50, 500, False),
        ("monitoring", 800, 50000, TaskPriority.LOW, 50, 500, False),
    ]

    tasks: List[Task] = []
    for idx, (ttype, wcet, deadline, prio, mem, data, gpu) in enumerate(task_defs):
        tasks.append(
            Task(
                task_id=f"task_{ttype}_{idx}",
                task_type=ttype,
                wcet_us=wcet,
                deadline_us=deadline,
                arrival_time_us=idx * 100,
                priority=prio,
                memory_mb=mem,
                data_size_kb=data,
                requires_gpu=gpu,
            )
        )
    return tasks


@pytest.fixture
def sample_task_graph() -> TaskGraph:
    """Build a simple 4-task diamond DAG.

    Topology::

             T0 (sensing, 200us)
            /  \\
        T1      T2  (perception 500us, planning 300us)
            \\  /
             T3 (actuation, 100us)

    Returns:
        A ``TaskGraph`` with four tasks and four dependency edges.
    """
    TaskGraphBuilder.reset_counter()
    tg = TaskGraphBuilder.build_diamond(
        task_types=["sensing", "perception", "planning", "actuation"],
        wcet_us_list=[200, 500, 300, 100],
        deadline_us=5000,
        arrival_time_us=0,
        priority=TaskPriority.MEDIUM,
        dag_id="test_diamond",
    )
    return tg


@pytest.fixture
def sim_clock() -> SimClock:
    """Create a simulation clock starting at time zero.

    Returns:
        A ``SimClock`` instance with ``start_time_us=0``.
    """
    return SimClock(start_time_us=0)


@pytest.fixture
def event_bus() -> EventBus:
    """Create an event bus with a 1000-event history buffer.

    Returns:
        An ``EventBus`` instance.
    """
    return EventBus(history_size=1000)


@pytest.fixture
def metrics_collector() -> MetricsCollector:
    """Create a fresh metrics collector.

    Returns:
        A ``MetricsCollector`` instance with no recorded samples.
    """
    return MetricsCollector()


@pytest.fixture
def system_state() -> StateStore:
    """Create a state store with default history length.

    Returns:
        A ``StateStore`` instance with no recorded state.
    """
    return StateStore()
