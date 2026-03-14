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

"""Live task migration engine with state-transfer cost modelling.

Evaluates whether migrating a running task to a different node yields a net
latency benefit after accounting for the state-transfer cost.  Enforces
per-task cooldown and a system-wide cap on concurrent migrations to avoid
migration storms.

Migration protocol:

1. **Freeze** -- pause the task on the source node.
2. **Snapshot** -- capture the task's in-memory state.
3. **Transfer** -- send the state over the network to the destination.
4. **Restore** -- resume the task from the snapshot on the destination.
5. **Verify** -- confirm the task is running correctly.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from src.compute.node import ComputeNode
    from src.network.topology import Topology
    from src.scada.state_store import StateStore
    from src.workload.task import Task


class MigrationEngine:
    """Live task migration engine with cost-benefit analysis.

    Args:
        config: Dictionary with migration parameters.  Expected keys
            (all optional with defaults):

            * ``max_concurrent_migrations`` (int): Maximum number of
              migrations in flight simultaneously.  Default ``4``.
            * ``migration_overhead_us`` (int): Fixed overhead per
              migration (freeze/restore) in microseconds.  Default ``500``.
            * ``cooldown_ms`` (int): Minimum time between successive
              migrations of the same task, in milliseconds.  Default ``100``.
            * ``enabled`` (bool): Whether migration is enabled.
              Default ``True``.

    Example:
        >>> eng = MigrationEngine({"max_concurrent_migrations": 4})
        >>> result = eng.evaluate_migration(task, node, candidates, state, topo)
        >>> if result is not None:
        ...     dst_node_id, benefit = result
        ...     eng.execute_migration(task.task_id, node.node_id, dst_node_id)
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        migration_cfg = config.get("migration", config)

        self._enabled: bool = bool(migration_cfg.get("enabled", True))
        self._max_concurrent: int = int(
            migration_cfg.get("max_concurrent_migrations", 4)
        )
        self._overhead_us: int = int(
            migration_cfg.get("migration_overhead_us", 500)
        )
        self._cooldown_ms: int = int(
            migration_cfg.get("cooldown_ms", 100)
        )

        # Active migrations: task_id -> {"src", "dst", "start_time_ns"}.
        self._active_migrations: Dict[str, Dict[str, Any]] = {}

        # Cooldown tracker: task_id -> last migration completion timestamp
        # in nanoseconds.
        self._cooldown_tracker: Dict[str, int] = {}

        # Statistics.
        self._total_migrations: int = 0
        self._successful_migrations: int = 0
        self._total_cost_us: int = 0

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate_migration(
        self,
        task: "Task",
        current_node: "ComputeNode",
        candidate_nodes: List["ComputeNode"],
        state: "StateStore",
        topology: "Topology",
    ) -> Optional[Tuple[str, float]]:
        """Evaluate whether migrating *task* from *current_node* is beneficial.

        For each candidate node the method computes:

        * **Latency gain** -- estimated reduction in remaining response time.
        * **Migration cost** -- state transfer time plus fixed overhead.
        * **Net benefit** -- ``latency_gain - migration_cost``.

        Only candidates with a positive net benefit are considered.

        Args:
            task: The running task to consider migrating.
            current_node: The node currently executing the task.
            candidate_nodes: Potential destination nodes.
            state: Current system state.
            topology: Network topology for bandwidth look-ups.

        Returns:
            A tuple ``(best_destination_node_id, net_benefit_us)`` if
            a beneficial migration exists, or ``None`` otherwise.
        """
        if not self._enabled:
            return None

        if not self.can_migrate(task.task_id):
            return None

        if not candidate_nodes:
            return None

        best_dst: Optional[str] = None
        best_benefit: float = 0.0

        # Estimate remaining latency on the current node.
        current_speed = max(
            current_node.get_processing_speed(task.task_type), 0.1
        )
        current_remaining_us = task.wcet_us / current_speed

        # Factor in current node congestion.
        rho_current = min(current_node.cpu_utilization, 0.99)
        if rho_current > 0:
            current_remaining_us *= 1.0 / (1.0 - rho_current)

        for candidate in candidate_nodes:
            if candidate.node_id == current_node.node_id:
                continue

            # Skip nodes that cannot accept the task.
            if not candidate.can_accept_task(task):
                continue

            # Estimate remaining latency on the candidate.
            cand_speed = max(
                candidate.get_processing_speed(task.task_type), 0.1
            )
            cand_remaining_us = task.wcet_us / cand_speed

            rho_cand = min(candidate.cpu_utilization, 0.99)
            if rho_cand > 0:
                cand_remaining_us *= 1.0 / (1.0 - rho_cand)

            # Latency gain from moving to a less loaded / faster node.
            latency_gain = current_remaining_us - cand_remaining_us

            # Migration cost.
            migration_cost_us = self.get_migration_cost_us(
                task, current_node.node_id, candidate.node_id, topology
            )

            net_benefit = latency_gain - migration_cost_us

            if net_benefit > best_benefit:
                best_benefit = net_benefit
                best_dst = candidate.node_id

        if best_dst is not None and best_benefit > 0:
            return (best_dst, best_benefit)

        return None

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def execute_migration(
        self,
        task_id: str,
        src_node_id: str,
        dst_node_id: str,
    ) -> bool:
        """Execute a live migration (simulated).

        The five-phase protocol (freeze, snapshot, transfer, restore,
        verify) is modelled as a single logical operation.

        Args:
            task_id: Identifier of the task being migrated.
            src_node_id: Source node identifier.
            dst_node_id: Destination node identifier.

        Returns:
            ``True`` if the migration was accepted and recorded,
            ``False`` if it was rejected (e.g. concurrent limit reached,
            cooldown active, or migration disabled).
        """
        if not self._enabled:
            return False

        if not self.can_migrate(task_id):
            return False

        # Record active migration.
        self._active_migrations[task_id] = {
            "src": src_node_id,
            "dst": dst_node_id,
            "start_time_ns": time.perf_counter_ns(),
        }

        self._total_migrations += 1
        return True

    def complete_migration(self, task_id: str, success: bool = True) -> None:
        """Mark a migration as completed.

        Updates statistics and cooldown tracker.

        Args:
            task_id: Identifier of the migrated task.
            success: Whether the migration succeeded.
        """
        if task_id in self._active_migrations:
            migration_info = self._active_migrations.pop(task_id)
            start_ns = migration_info.get("start_time_ns", 0)
            elapsed_us = (time.perf_counter_ns() - start_ns) // 1_000
            self._total_cost_us += elapsed_us

            if success:
                self._successful_migrations += 1

            # Record cooldown.
            self._cooldown_tracker[task_id] = time.perf_counter_ns()

    # ------------------------------------------------------------------
    # Guards
    # ------------------------------------------------------------------

    def can_migrate(self, task_id: str) -> bool:
        """Check whether a migration is allowed for a task.

        A migration is blocked if:
        - Migration is globally disabled.
        - The concurrent migration limit is reached.
        - The task is within its cooldown period.
        - The task is already being migrated.

        Args:
            task_id: Identifier of the task.

        Returns:
            ``True`` if migration is permitted.
        """
        if not self._enabled:
            return False

        # Concurrent limit.
        if len(self._active_migrations) >= self._max_concurrent:
            return False

        # Already migrating.
        if task_id in self._active_migrations:
            return False

        # Cooldown check.
        if task_id in self._cooldown_tracker:
            last_ns = self._cooldown_tracker[task_id]
            elapsed_ms = (time.perf_counter_ns() - last_ns) / 1e6
            if elapsed_ms < self._cooldown_ms:
                return False

        return True

    # ------------------------------------------------------------------
    # Cost model
    # ------------------------------------------------------------------

    def get_migration_cost_us(
        self,
        task: "Task",
        src: str,
        dst: str,
        topology: "Topology",
    ) -> int:
        """Estimate the total migration cost in microseconds.

        Cost = state_transfer_time + fixed_overhead

        where ``state_transfer_time = state_size_bytes / bandwidth``.

        Args:
            task: The task to migrate.
            src: Source node identifier.
            dst: Destination node identifier.
            topology: Network topology for path/bandwidth look-up.

        Returns:
            Estimated migration cost in microseconds.
        """
        state_size_bytes = task.state_size_kb * 1024
        if state_size_bytes <= 0:
            # Estimate state size from memory footprint.
            state_size_bytes = task.memory_mb * 1024 * 256  # ~25% of mem

        # Look up bandwidth along the path.
        bandwidth_mbps: float = 1000.0  # default fallback
        try:
            path = topology.get_path(src, dst)
            if len(path) > 1:
                link_data = topology.get_link(path[0], path[1])
                if link_data is not None:
                    bandwidth_mbps = link_data.get("bandwidth_mbps", 1000.0)
        except Exception:
            pass

        # Transfer time in microseconds.
        bandwidth_bytes_per_us = (bandwidth_mbps * 1e6) / (8.0 * 1e6)
        if bandwidth_bytes_per_us > 0:
            transfer_us = int(state_size_bytes / bandwidth_bytes_per_us)
        else:
            transfer_us = 10_000  # pessimistic fallback

        return transfer_us + self._overhead_us

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_active_migrations(self) -> List[Dict[str, Any]]:
        """Return information about all in-flight migrations.

        Returns:
            List of dictionaries with keys ``"task_id"``, ``"src"``,
            ``"dst"``, and ``"elapsed_us"``.
        """
        now_ns = time.perf_counter_ns()
        result: List[Dict[str, Any]] = []
        for task_id, info in self._active_migrations.items():
            elapsed_us = (now_ns - info.get("start_time_ns", now_ns)) // 1_000
            result.append({
                "task_id": task_id,
                "src": info["src"],
                "dst": info["dst"],
                "elapsed_us": elapsed_us,
            })
        return result

    def get_migration_stats(self) -> Dict[str, Any]:
        """Return aggregate migration statistics.

        Returns:
            Dictionary with keys ``"total"``, ``"successful"``,
            ``"success_rate"``, ``"avg_cost_us"``, and ``"active"``.
        """
        success_rate = 0.0
        if self._total_migrations > 0:
            success_rate = self._successful_migrations / self._total_migrations

        avg_cost = 0
        if self._successful_migrations > 0:
            avg_cost = self._total_cost_us // self._successful_migrations

        return {
            "total": self._total_migrations,
            "successful": self._successful_migrations,
            "success_rate": success_rate,
            "avg_cost_us": avg_cost,
            "active": len(self._active_migrations),
        }

    def __repr__(self) -> str:
        return (
            f"MigrationEngine(enabled={self._enabled}, "
            f"max_concurrent={self._max_concurrent}, "
            f"active={len(self._active_migrations)}, "
            f"total={self._total_migrations})"
        )
