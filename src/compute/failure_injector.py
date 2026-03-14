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

"""Fault injection engine for the SD-SCADA simulator.

Supports node crashes, link failures, Byzantine faults, network partitions,
and cascading failures.  Failure schedules are generated using a Poisson
process with configurable rates.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np


class FailureType(enum.Enum):
    """Classification of injectable failure types.

    Attributes:
        NODE_CRASH: A compute node crashes and becomes unreachable.
        LINK_FAILURE: A network link goes down for a specified duration.
        BYZANTINE: A node exhibits arbitrary (Byzantine) behaviour.
        NETWORK_PARTITION: Two groups of nodes cannot communicate.
        CASCADE: A failure propagates from one node to its neighbours.
    """

    NODE_CRASH = "node_crash"
    LINK_FAILURE = "link_failure"
    BYZANTINE = "byzantine"
    NETWORK_PARTITION = "network_partition"
    CASCADE = "cascade"


@dataclass
class FailureEvent:
    """An individual failure event scheduled by the injector.

    Attributes:
        failure_type: Category of the failure.
        target_id: Identifier of the primary target (node or link).
        timestamp_us: Simulation time at which the failure occurs, in
            microseconds.
        duration_us: Duration of the failure in microseconds.  A value of
            ``0`` indicates a permanent failure (e.g. node crash with no
            automatic recovery).
        metadata: Additional failure-specific data (e.g. partition groups,
            cascade probability).
    """

    failure_type: FailureType
    target_id: str
    timestamp_us: int
    duration_us: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


class FailureInjector:
    """Engine that generates and injects faults during simulation.

    Failure events are generated stochastically using a Poisson process
    with rates drawn from the configuration dictionary.  The injector also
    provides deterministic helpers for injecting specific faults at chosen
    times.

    Args:
        config: Dictionary of fault-injection parameters.  Expected keys:

            * ``node_crash_rate_per_hour`` (float) -- mean crashes / hour.
            * ``link_failure_rate_per_hour`` (float) -- mean link failures / hour.
            * ``byzantine_rate_per_hour`` (float) -- mean Byzantine faults / hour.
            * ``cascade_probability`` (float) -- probability that a crash
              cascades to each neighbour.
            * ``recovery_time_ms`` (list[int]) -- ``[min_ms, max_ms]``
              range for recovery time.
            * ``node_ids`` (list[str]) -- pool of node identifiers that
              may be targeted.
            * ``link_pairs`` (list[list[str]]) -- pool of ``[src, dst]``
              link pairs that may be targeted.

        rng: A :class:`numpy.random.Generator` instance for reproducible
            randomness.

    Example:
        >>> import numpy as np
        >>> rng = np.random.default_rng(42)
        >>> config = {
        ...     "node_crash_rate_per_hour": 1.0,
        ...     "link_failure_rate_per_hour": 0.5,
        ...     "byzantine_rate_per_hour": 0.0,
        ...     "cascade_probability": 0.1,
        ...     "recovery_time_ms": [50, 500],
        ...     "node_ids": ["edge_0", "edge_1"],
        ...     "link_pairs": [["edge_0", "edge_1"]],
        ... }
        >>> fi = FailureInjector(config, rng)
        >>> schedule = fi.generate_failure_schedule(duration_s=60.0)
    """

    def __init__(self, config: Dict[str, Any], rng: np.random.Generator) -> None:
        self._config: Dict[str, Any] = config
        self._rng: np.random.Generator = rng

        # Extract rates (convert per-hour to per-second for Poisson).
        self._node_crash_rate: float = config.get(
            "node_crash_rate_per_hour", 0.5
        ) / 3600.0
        self._link_failure_rate: float = config.get(
            "link_failure_rate_per_hour", 0.2
        ) / 3600.0
        self._byzantine_rate: float = config.get(
            "byzantine_rate_per_hour", 0.0
        ) / 3600.0
        self._cascade_prob: float = config.get("cascade_probability", 0.1)

        # Recovery time range in microseconds.
        recovery_ms = config.get("recovery_time_ms", [50, 500])
        self._recovery_min_us: int = recovery_ms[0] * 1000
        self._recovery_max_us: int = recovery_ms[1] * 1000

        # Target pools.
        self._node_ids: List[str] = config.get("node_ids", [])
        self._link_pairs: List[List[str]] = config.get("link_pairs", [])

    # -- schedule generation -----------------------------------------------

    def generate_failure_schedule(
        self,
        duration_s: float,
    ) -> List[FailureEvent]:
        """Generate a stochastic failure schedule using Poisson arrival.

        Inter-arrival times for each failure type are drawn from an
        exponential distribution whose rate equals the configured per-second
        rate.

        Args:
            duration_s: Total simulation duration in seconds.

        Returns:
            List of :class:`FailureEvent` instances sorted by timestamp.
        """
        events: List[FailureEvent] = []
        duration_us = int(duration_s * 1_000_000)

        # -- node crashes --------------------------------------------------
        if self._node_crash_rate > 0.0 and self._node_ids:
            events.extend(
                self._generate_poisson_events(
                    rate_per_s=self._node_crash_rate,
                    duration_us=duration_us,
                    failure_type=FailureType.NODE_CRASH,
                    targets=self._node_ids,
                )
            )

        # -- link failures -------------------------------------------------
        if self._link_failure_rate > 0.0 and self._link_pairs:
            events.extend(
                self._generate_poisson_link_events(
                    rate_per_s=self._link_failure_rate,
                    duration_us=duration_us,
                )
            )

        # -- Byzantine faults ----------------------------------------------
        if self._byzantine_rate > 0.0 and self._node_ids:
            events.extend(
                self._generate_poisson_events(
                    rate_per_s=self._byzantine_rate,
                    duration_us=duration_us,
                    failure_type=FailureType.BYZANTINE,
                    targets=self._node_ids,
                )
            )

        events.sort(key=lambda e: e.timestamp_us)
        return events

    # -- deterministic injectors -------------------------------------------

    def inject_node_crash(
        self,
        node_id: str,
        timestamp_us: int,
    ) -> FailureEvent:
        """Create a node crash event at a specific time.

        Args:
            node_id: Identifier of the node to crash.
            timestamp_us: Simulation time of the crash in microseconds.

        Returns:
            The generated :class:`FailureEvent`.
        """
        recovery_us = self.get_recovery_time_us()
        return FailureEvent(
            failure_type=FailureType.NODE_CRASH,
            target_id=node_id,
            timestamp_us=timestamp_us,
            duration_us=recovery_us,
            metadata={"recovery_time_us": recovery_us},
        )

    def inject_link_failure(
        self,
        src: str,
        dst: str,
        timestamp_us: int,
        duration_us: int,
    ) -> FailureEvent:
        """Create a link failure event between two nodes.

        Args:
            src: Source endpoint of the link.
            dst: Destination endpoint of the link.
            timestamp_us: Simulation time of the failure in microseconds.
            duration_us: Duration of the link outage in microseconds.

        Returns:
            The generated :class:`FailureEvent`.
        """
        return FailureEvent(
            failure_type=FailureType.LINK_FAILURE,
            target_id=f"{src}->{dst}",
            timestamp_us=timestamp_us,
            duration_us=duration_us,
            metadata={"src": src, "dst": dst},
        )

    def inject_network_partition(
        self,
        group_a: List[str],
        group_b: List[str],
        timestamp_us: int,
        duration_us: int,
    ) -> FailureEvent:
        """Create a network partition between two groups of nodes.

        All links between nodes in *group_a* and nodes in *group_b* become
        unreachable for the specified duration.

        Args:
            group_a: First group of node identifiers.
            group_b: Second group of node identifiers.
            timestamp_us: Simulation time of the partition in microseconds.
            duration_us: Duration of the partition in microseconds.

        Returns:
            The generated :class:`FailureEvent`.
        """
        return FailureEvent(
            failure_type=FailureType.NETWORK_PARTITION,
            target_id=f"partition_{timestamp_us}",
            timestamp_us=timestamp_us,
            duration_us=duration_us,
            metadata={"group_a": list(group_a), "group_b": list(group_b)},
        )

    def inject_cascade(
        self,
        initial_node: str,
        cascade_prob: float,
        timestamp_us: int,
    ) -> List[FailureEvent]:
        """Inject a cascading failure starting from an initial node.

        Each node in the configured pool has a probability of
        *cascade_prob* of failing as a consequence of the initial crash.
        The cascade events are offset by 1 ms from the initial failure.

        Args:
            initial_node: Node that triggers the cascade.
            cascade_prob: Probability that each other node also fails.
            timestamp_us: Simulation time of the initial crash.

        Returns:
            List of :class:`FailureEvent` instances including the initial
            crash and all cascaded failures.
        """
        events: List[FailureEvent] = []

        # Initial node crash.
        events.append(self.inject_node_crash(initial_node, timestamp_us))

        # Cascade to other nodes.
        cascade_delay_us = 1000  # 1 ms cascade propagation delay
        for node_id in self._node_ids:
            if node_id == initial_node:
                continue
            if self._rng.random() < cascade_prob:
                events.append(
                    FailureEvent(
                        failure_type=FailureType.CASCADE,
                        target_id=node_id,
                        timestamp_us=timestamp_us + cascade_delay_us,
                        duration_us=self.get_recovery_time_us(),
                        metadata={
                            "triggered_by": initial_node,
                            "cascade_probability": cascade_prob,
                        },
                    )
                )
                cascade_delay_us += 500  # stagger subsequent cascades

        return events

    # -- helpers -----------------------------------------------------------

    def get_recovery_time_us(self) -> int:
        """Sample a random recovery time from the configured range.

        Returns:
            Recovery time in microseconds, uniformly distributed between
            the configured minimum and maximum.
        """
        return int(
            self._rng.integers(self._recovery_min_us, self._recovery_max_us + 1)
        )

    # -- internal Poisson generators ---------------------------------------

    def _generate_poisson_events(
        self,
        rate_per_s: float,
        duration_us: int,
        failure_type: FailureType,
        targets: List[str],
    ) -> List[FailureEvent]:
        """Generate events via Poisson process for node-targeted failures.

        Args:
            rate_per_s: Mean arrivals per second.
            duration_us: Simulation duration in microseconds.
            failure_type: Type of failure to generate.
            targets: Pool of target node identifiers.

        Returns:
            List of :class:`FailureEvent` instances.
        """
        events: List[FailureEvent] = []
        current_us = 0

        while current_us < duration_us:
            # Inter-arrival time (exponential, in microseconds).
            inter_arrival_us = int(
                self._rng.exponential(1.0 / rate_per_s) * 1_000_000
            )
            current_us += inter_arrival_us
            if current_us >= duration_us:
                break

            target = self._rng.choice(targets)
            recovery_us = self.get_recovery_time_us()
            events.append(
                FailureEvent(
                    failure_type=failure_type,
                    target_id=str(target),
                    timestamp_us=current_us,
                    duration_us=recovery_us,
                    metadata={"recovery_time_us": recovery_us},
                )
            )

        return events

    def _generate_poisson_link_events(
        self,
        rate_per_s: float,
        duration_us: int,
    ) -> List[FailureEvent]:
        """Generate link failure events via Poisson process.

        Args:
            rate_per_s: Mean arrivals per second.
            duration_us: Simulation duration in microseconds.

        Returns:
            List of :class:`FailureEvent` instances.
        """
        events: List[FailureEvent] = []
        current_us = 0

        while current_us < duration_us:
            inter_arrival_us = int(
                self._rng.exponential(1.0 / rate_per_s) * 1_000_000
            )
            current_us += inter_arrival_us
            if current_us >= duration_us:
                break

            pair_idx = int(self._rng.integers(0, len(self._link_pairs)))
            src, dst = self._link_pairs[pair_idx]
            failure_duration_us = self.get_recovery_time_us()
            events.append(
                FailureEvent(
                    failure_type=FailureType.LINK_FAILURE,
                    target_id=f"{src}->{dst}",
                    timestamp_us=current_us,
                    duration_us=failure_duration_us,
                    metadata={"src": src, "dst": dst},
                )
            )

        return events

    def __repr__(self) -> str:
        return (
            f"FailureInjector(node_rate={self._node_crash_rate * 3600:.2f}/h, "
            f"link_rate={self._link_failure_rate * 3600:.2f}/h, "
            f"byzantine_rate={self._byzantine_rate * 3600:.2f}/h)"
        )
