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

"""Random baseline scheduler.

Selects a feasible node uniformly at random for each task.  Uses a
seeded ``numpy.random.Generator`` for reproducible results across
experiment runs.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, TYPE_CHECKING

import numpy as np

from src.scheduler.base_scheduler import BaseScheduler
from src.scheduler.common.placement_result import PlacementResult

if TYPE_CHECKING:
    from src.compute.node import ComputeNode
    from src.network.topology import Topology
    from src.workload.task import Task

logger = logging.getLogger(__name__)


class RandomScheduler(BaseScheduler):
    """Uniform random placement among feasible nodes.

    For each task the scheduler builds a list of nodes that can accept the
    task (``can_accept_task`` returns ``True`` and the node is not failed),
    then samples one uniformly at random using a ``numpy.random.Generator``
    seeded from the configuration.

    This baseline quantifies the value of intelligent placement -- any
    reasonable scheduler should outperform random selection.

    Example:
        >>> scheduler = RandomScheduler()
        >>> scheduler.initialize(nodes, topology, {"seed": 42})
        >>> results = scheduler.schedule(tasks, state)
    """

    def __init__(self) -> None:
        """Construct an uninitialised RandomScheduler."""
        self._nodes: List[ComputeNode] = []
        self._topology: Topology | None = None
        self._config: Dict[str, Any] = {}
        self._rng: np.random.Generator = np.random.default_rng(seed=0)
        self._seed: int = 0
        self._failed_nodes: set[str] = set()
        self._tasks_scheduled: int = 0
        self._tasks_completed: int = 0

    # ------------------------------------------------------------------
    # BaseScheduler interface
    # ------------------------------------------------------------------

    def initialize(
        self,
        nodes: List[ComputeNode],
        topology: Topology,
        config: Dict[str, Any],
    ) -> None:
        """Initialize the scheduler with nodes and a random seed.

        The seed is read from ``config["seed"]`` (default ``0``).

        Args:
            nodes: List of all compute nodes.
            topology: Network topology with precomputed paths.
            config: Configuration dictionary.  Recognised keys:

                * ``seed`` (int): RNG seed for reproducibility.
        """
        self._nodes = list(nodes)
        self._topology = topology
        self._config = config
        self._seed = int(config.get("seed", 0))
        self._rng = np.random.default_rng(seed=self._seed)
        self._failed_nodes.clear()
        logger.info(
            "RandomScheduler initialized with %d nodes, seed=%d.",
            len(self._nodes),
            self._seed,
        )

    def schedule(
        self,
        tasks: List[Task],
        state: Any,
    ) -> List[PlacementResult]:
        """Assign each task to a uniformly random feasible node.

        Args:
            tasks: Batch of pending tasks to schedule.
            state: Current system state (unused by random scheduler).

        Returns:
            List of placement results for successfully placed tasks.
        """
        if not self._nodes:
            return []

        results: List[PlacementResult] = []

        for task in tasks:
            feasible: List[ComputeNode] = [
                n
                for n in self._nodes
                if n.node_id not in self._failed_nodes
                and n.can_accept_task(task)
            ]

            if not feasible:
                logger.warning(
                    "Random: unable to place task '%s' -- no feasible node.",
                    task.task_id,
                )
                continue

            chosen_index: int = int(self._rng.integers(0, len(feasible)))
            chosen_node = feasible[chosen_index]

            result = PlacementResult(
                task_id=task.task_id,
                assigned_node_id=chosen_node.node_id,
                estimated_latency_us=task.wcet_us,
                estimated_energy_j=0.0,
                estimated_start_time_us=task.arrival_time_us,
                metadata={"scheduler": "random", "seed": self._seed},
            )
            results.append(result)
            self._tasks_scheduled += 1

        return results

    def on_task_complete(self, task_id: str, result: Dict[str, Any]) -> None:
        """Record task completion.

        Args:
            task_id: Identifier of the completed task.
            result: Completion metadata dictionary.
        """
        self._tasks_completed += 1

    def on_node_failure(self, node_id: str) -> None:
        """Mark a node as failed so it is excluded from random selection.

        Args:
            node_id: Identifier of the failed node.
        """
        self._failed_nodes.add(node_id)
        logger.warning("Random: node '%s' marked as failed.", node_id)

    def get_name(self) -> str:
        """Return the scheduler name.

        Returns:
            ``"Random"``.
        """
        return "Random"

    def get_metrics(self) -> Dict[str, Any]:
        """Return random scheduling metrics.

        Returns:
            Dictionary with task counts, seed, and failed-node count.
        """
        return {
            "scheduler": self.get_name(),
            "tasks_scheduled": self._tasks_scheduled,
            "tasks_completed": self._tasks_completed,
            "seed": self._seed,
            "failed_nodes": len(self._failed_nodes),
        }
