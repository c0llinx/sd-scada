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

"""Global network and device state database for the SD-SCADA simulator.

Maintains an in-memory, timestamp-indexed history of node, link, and task
states.  Designed for fast look-ups during every control cycle while also
providing windowed history queries for trend analysis and anomaly detection.
"""

from __future__ import annotations

import copy
import threading
from collections import defaultdict, deque
from typing import Any, Deque, Dict, List, Optional, Tuple


# Maximum number of historical snapshots to retain per entity.
_DEFAULT_HISTORY_MAXLEN: int = 1000


class StateStore:
    """In-memory state store with per-entity timestamped history.

    The store maintains three namespaces -- *node*, *link*, and *task* -- each
    backed by a dictionary mapping entity identifiers to their latest state
    and a bounded :class:`~collections.deque` of historical snapshots.

    All public methods are thread-safe.

    Example::

        store = StateStore()
        store.update_node_state("edge_0", {"cpu_util": 0.45}, timestamp_us=1000)
        print(store.get_node_state("edge_0"))
    """

    def __init__(self, history_maxlen: int = _DEFAULT_HISTORY_MAXLEN) -> None:
        """Initialise the state store.

        Args:
            history_maxlen: Maximum number of historical snapshots to keep
                per entity.  Older entries are automatically discarded when
                this limit is exceeded.
        """
        self._lock = threading.Lock()
        self._history_maxlen: int = max(history_maxlen, 1)

        # Latest state per entity.
        self._node_states: Dict[str, Dict[str, Any]] = {}
        self._link_states: Dict[str, Dict[str, Any]] = {}
        self._task_states: Dict[str, Dict[str, Any]] = {}

        # Timestamp-indexed history per entity.
        self._node_history: Dict[str, Deque[Dict[str, Any]]] = defaultdict(
            lambda: deque(maxlen=self._history_maxlen)
        )
        self._link_history: Dict[str, Deque[Dict[str, Any]]] = defaultdict(
            lambda: deque(maxlen=self._history_maxlen)
        )
        self._task_history: Dict[str, Deque[Dict[str, Any]]] = defaultdict(
            lambda: deque(maxlen=self._history_maxlen)
        )

    # ------------------------------------------------------------------
    # Node state
    # ------------------------------------------------------------------

    def update_node_state(
        self, node_id: str, state: Dict[str, Any], timestamp_us: int
    ) -> None:
        """Insert or update the state of a compute node.

        Args:
            node_id: Unique identifier of the node (e.g. ``"edge_0"``).
            state: Dictionary of state attributes such as ``cpu_util``,
                ``gpu_util``, ``memory_used_mb``, ``queue_depth``, etc.
            timestamp_us: Simulation time in microseconds at which the state
                was observed.
        """
        record: Dict[str, Any] = {
            "timestamp_us": timestamp_us,
            **copy.deepcopy(state),
        }
        with self._lock:
            self._node_states[node_id] = record
            self._node_history[node_id].append(record)

    def get_node_state(self, node_id: str) -> Optional[Dict[str, Any]]:
        """Return the latest state for *node_id*, or ``None`` if unknown.

        Args:
            node_id: Identifier of the node to query.

        Returns:
            A copy of the latest state dictionary, or ``None`` if no state
            has been recorded for this node.
        """
        with self._lock:
            state = self._node_states.get(node_id)
            return copy.deepcopy(state) if state is not None else None

    def get_all_node_states(self) -> Dict[str, Dict[str, Any]]:
        """Return the latest state for every known node.

        Returns:
            Dictionary mapping node identifiers to their latest state
            dictionaries.
        """
        with self._lock:
            return copy.deepcopy(self._node_states)

    # ------------------------------------------------------------------
    # Link state
    # ------------------------------------------------------------------

    def update_link_state(
        self, link_id: str, state: Dict[str, Any], timestamp_us: int
    ) -> None:
        """Insert or update the state of a network link.

        Args:
            link_id: Unique identifier of the link (e.g.
                ``"edge_0->agg_0"``).
            state: Dictionary of state attributes such as ``utilization``,
                ``latency_us``, ``packet_loss``, etc.
            timestamp_us: Simulation time in microseconds at which the state
                was observed.
        """
        record: Dict[str, Any] = {
            "timestamp_us": timestamp_us,
            **copy.deepcopy(state),
        }
        with self._lock:
            self._link_states[link_id] = record
            self._link_history[link_id].append(record)

    def get_link_state(self, link_id: str) -> Optional[Dict[str, Any]]:
        """Return the latest state for *link_id*, or ``None`` if unknown.

        Args:
            link_id: Identifier of the link to query.

        Returns:
            A copy of the latest state dictionary, or ``None`` if no state
            has been recorded for this link.
        """
        with self._lock:
            state = self._link_states.get(link_id)
            return copy.deepcopy(state) if state is not None else None

    def get_all_link_states(self) -> Dict[str, Dict[str, Any]]:
        """Return the latest state for every known link.

        Returns:
            Dictionary mapping link identifiers to their latest state
            dictionaries.
        """
        with self._lock:
            return copy.deepcopy(self._link_states)

    # ------------------------------------------------------------------
    # Task state
    # ------------------------------------------------------------------

    def update_task_state(
        self, task_id: str, state: Dict[str, Any], timestamp_us: int
    ) -> None:
        """Insert or update the state of a task.

        Args:
            task_id: Unique identifier of the task.
            state: Dictionary of task attributes such as ``status``,
                ``assigned_node_id``, ``progress``, etc.
            timestamp_us: Simulation time in microseconds at which the state
                was observed.
        """
        record: Dict[str, Any] = {
            "timestamp_us": timestamp_us,
            **copy.deepcopy(state),
        }
        with self._lock:
            self._task_states[task_id] = record
            self._task_history[task_id].append(record)

    def get_task_state(self, task_id: str) -> Optional[Dict[str, Any]]:
        """Return the latest state for *task_id*, or ``None`` if unknown.

        Args:
            task_id: Identifier of the task to query.

        Returns:
            A copy of the latest state dictionary, or ``None`` if no state
            has been recorded for this task.
        """
        with self._lock:
            state = self._task_states.get(task_id)
            return copy.deepcopy(state) if state is not None else None

    def get_active_tasks(self) -> List[Dict[str, Any]]:
        """Return all tasks whose status is ``"running"`` or ``"queued"``.

        Returns:
            List of state dictionaries for currently active tasks, each
            augmented with a ``"task_id"`` key.
        """
        active_statuses = {"running", "queued", "migrating"}
        with self._lock:
            results: List[Dict[str, Any]] = []
            for task_id, state in self._task_states.items():
                if state.get("status") in active_statuses:
                    entry = copy.deepcopy(state)
                    entry["task_id"] = task_id
                    results.append(entry)
            return results

    # ------------------------------------------------------------------
    # Snapshots and history
    # ------------------------------------------------------------------

    def get_snapshot(self, timestamp_us: int) -> Dict[str, Any]:
        """Return a full system snapshot tagged with *timestamp_us*.

        The snapshot includes the latest states of all nodes, links, and
        tasks.

        Args:
            timestamp_us: Simulation time to tag the snapshot with.

        Returns:
            Dictionary with keys ``"timestamp_us"``, ``"nodes"``,
            ``"links"``, and ``"tasks"``.
        """
        with self._lock:
            return {
                "timestamp_us": timestamp_us,
                "nodes": copy.deepcopy(self._node_states),
                "links": copy.deepcopy(self._link_states),
                "tasks": copy.deepcopy(self._task_states),
            }

    def get_history(
        self, entity_id: str, window_us: int
    ) -> List[Dict[str, Any]]:
        """Return historical state entries for *entity_id* within a time window.

        The method searches across all three namespaces (node, link, task)
        and returns entries whose ``timestamp_us`` falls within
        ``[latest_timestamp - window_us, latest_timestamp]``.

        Args:
            entity_id: Identifier of the entity whose history is requested.
            window_us: Width of the look-back window in microseconds.

        Returns:
            List of state dictionaries ordered from oldest to newest.  An
            empty list is returned if no history exists for *entity_id*.
        """
        with self._lock:
            # Determine which namespace contains the entity.
            history: Optional[Deque[Dict[str, Any]]] = None
            if entity_id in self._node_history:
                history = self._node_history[entity_id]
            elif entity_id in self._link_history:
                history = self._link_history[entity_id]
            elif entity_id in self._task_history:
                history = self._task_history[entity_id]

            if history is None or len(history) == 0:
                return []

            latest_ts: int = history[-1].get("timestamp_us", 0)
            cutoff: int = latest_ts - window_us

            return [
                copy.deepcopy(entry)
                for entry in history
                if entry.get("timestamp_us", 0) >= cutoff
            ]

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        with self._lock:
            return (
                f"StateStore(nodes={len(self._node_states)}, "
                f"links={len(self._link_states)}, "
                f"tasks={len(self._task_states)}, "
                f"history_maxlen={self._history_maxlen})"
            )
