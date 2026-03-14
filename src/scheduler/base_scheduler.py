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

"""Abstract base class for all SD-SCADA schedulers.

Every scheduler implementation -- the proposed SD-SCADA algorithm as well as
each baseline -- must extend :class:`BaseScheduler` so that the experiment
harness can treat them uniformly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, TYPE_CHECKING

if TYPE_CHECKING:
    from src.compute.node import ComputeNode
    from src.network.topology import Topology
    from src.scada.state_store import StateStore
    from src.scheduler.common.placement_result import PlacementResult
    from src.workload.task import Task


class BaseScheduler(ABC):
    """Abstract interface that every SD-SCADA scheduler must implement.

    The lifecycle of a scheduler is:

    1. Construction (``__init__``).
    2. :meth:`initialize` -- called once with the full system topology, node
       pool, and configuration dictionary.
    3. :meth:`schedule` -- called every control cycle with a batch of pending
       tasks and the current :class:`StateStore` snapshot.
    4. :meth:`on_task_complete` / :meth:`on_node_failure` -- event-driven
       callbacks that keep internal bookkeeping in sync.

    Sub-classes **must** implement every ``@abstractmethod``.  The optional
    :meth:`get_metrics` hook can be overridden to expose scheduler-specific
    telemetry.
    """

    @abstractmethod
    def initialize(
        self,
        nodes: List["ComputeNode"],
        topology: "Topology",
        config: Dict[str, Any],
    ) -> None:
        """Initialize the scheduler with the system topology and configuration.

        Called exactly once before the first :meth:`schedule` invocation.

        Args:
            nodes: List of all compute nodes in the system (edge, fog, cloud).
            topology: The :class:`Topology` object representing the network
                graph with pre-computed shortest paths.
            config: A dictionary (typically derived from
                :class:`FullConfig`) with algorithm-specific parameters.
        """
        ...

    @abstractmethod
    def schedule(
        self,
        tasks: List["Task"],
        state: "StateStore",
    ) -> List["PlacementResult"]:
        """Schedule a batch of tasks given the current system state.

        This is the main entry-point invoked every control cycle.  The
        implementation must decide, for each task, which node to place it on
        (or whether to drop / defer it) and return a list of
        :class:`PlacementResult` objects.

        Args:
            tasks: Batch of pending tasks awaiting placement.
            state: Current system state (node utilization, link state,
                task status) from the :class:`StateStore`.

        Returns:
            A list of :class:`PlacementResult` -- one per placed task.
            Tasks that cannot be placed may be omitted from the list.
        """
        ...

    @abstractmethod
    def on_task_complete(self, task_id: str, result: Dict[str, Any]) -> None:
        """Callback invoked when a task completes execution.

        Implementations should use this to update internal models (e.g. the
        load predictor, migration engine cooldowns, etc.).

        Args:
            task_id: Unique identifier of the completed task.
            result: Dictionary containing completion details such as
                ``actual_exec_us``, ``completion_time_us``, and
                ``assigned_node_id``.
        """
        ...

    @abstractmethod
    def on_node_failure(self, node_id: str) -> None:
        """Handle a node-failure notification.

        Implementations should trigger emergency rescheduling or migration
        of any tasks assigned to the failed node.

        Args:
            node_id: Identifier of the node that has failed.
        """
        ...

    @abstractmethod
    def get_name(self) -> str:
        """Return a human-readable name for this scheduler.

        Returns:
            Short descriptive string (e.g. ``"SD-SCADA Proposed"``).
        """
        ...

    def get_metrics(self) -> Dict[str, Any]:
        """Return scheduler-specific performance metrics.

        Override this in sub-classes to expose metrics such as prediction
        RMSE, migration counts, decision latency, Pareto-front hyper-volume,
        etc.

        Returns:
            Dictionary of metric-name to metric-value pairs.  The default
            implementation returns an empty dictionary.
        """
        return {}
