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

"""QoS class definitions and per-link bandwidth enforcement.

Implements strict-priority queuing with weighted fair queuing (WFQ) for
flows sharing the same priority level.
"""

from __future__ import annotations

import enum
from typing import Any, Dict, List


class QoSClass(enum.Enum):
    """Quality-of-Service classification tiers.

    Higher numeric values denote higher priority.  The integer values also
    serve as the default strict-priority queue indices.

    Attributes:
        CRITICAL: Safety-critical real-time traffic (e.g. emergency stops).
        HIGH: High-priority SCADA polling / control-loop data.
        MEDIUM: Standard telemetry and periodic reports.
        LOW: Bulk data transfers and firmware updates.
        BEST_EFFORT: Background traffic with no delivery guarantees.
    """

    CRITICAL = 4
    HIGH = 3
    MEDIUM = 2
    LOW = 1
    BEST_EFFORT = 0


# Mapping from human-readable task priority strings to QoS classes.
_PRIORITY_MAP: Dict[str, QoSClass] = {
    "critical": QoSClass.CRITICAL,
    "high": QoSClass.HIGH,
    "medium": QoSClass.MEDIUM,
    "low": QoSClass.LOW,
    "best_effort": QoSClass.BEST_EFFORT,
}

# Default bandwidth weight per QoS class (used in WFQ among same-priority
# queues when strict priority is not the differentiator).
_DEFAULT_WEIGHTS: Dict[QoSClass, float] = {
    QoSClass.CRITICAL: 40.0,
    QoSClass.HIGH: 30.0,
    QoSClass.MEDIUM: 15.0,
    QoSClass.LOW: 10.0,
    QoSClass.BEST_EFFORT: 5.0,
}


class QoSManager:
    """Manages QoS classification, queue prioritisation, and rate limiting.

    The manager maintains per-link bandwidth allocations that split the
    available capacity among QoS classes.  By default the allocation uses
    weighted fair queuing proportions derived from ``_DEFAULT_WEIGHTS``.

    Example::

        qos = QoSManager(num_priority_queues=8)
        cls = qos.classify("critical")
        qos.enforce_rate_limit("link_0_1", QoSClass.CRITICAL, rate_mbps=500.0)
        alloc = qos.get_bandwidth_allocation("link_0_1")
    """

    def __init__(self, num_priority_queues: int = 8) -> None:
        """Initialise the QoS manager.

        Args:
            num_priority_queues: Number of hardware priority queues
                available on each switch port.  Must be at least
                ``len(QoSClass)`` (currently 5).

        Raises:
            ValueError: If *num_priority_queues* is less than the number
                of QoS classes.
        """
        num_classes = len(QoSClass)
        if num_priority_queues < num_classes:
            raise ValueError(
                f"num_priority_queues ({num_priority_queues}) must be >= "
                f"number of QoS classes ({num_classes})."
            )

        self._num_priority_queues: int = num_priority_queues

        # Map each QoS class to a hardware queue index.  Classes with
        # higher enum values get higher queue indices (strict priority).
        self._queue_map: Dict[QoSClass, int] = {
            cls: cls.value for cls in QoSClass
        }

        # Per-link rate limits: link_id -> QoSClass -> rate_mbps.
        self._rate_limits: Dict[str, Dict[QoSClass, float]] = {}

        # Per-link WFQ weights (initialised on first access).
        self._weights: Dict[QoSClass, float] = dict(_DEFAULT_WEIGHTS)

    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------

    def classify(self, task_priority: str) -> QoSClass:
        """Map a human-readable task priority string to a :class:`QoSClass`.

        Recognised priority strings (case-insensitive): ``"critical"``,
        ``"high"``, ``"medium"``, ``"low"``, ``"best_effort"``.

        Args:
            task_priority: Priority label for the task.

        Returns:
            Corresponding :class:`QoSClass`.

        Raises:
            ValueError: If *task_priority* is not recognised.
        """
        key = task_priority.strip().lower()
        if key not in _PRIORITY_MAP:
            raise ValueError(
                f"Unknown task priority '{task_priority}'. "
                f"Expected one of: {list(_PRIORITY_MAP.keys())}"
            )
        return _PRIORITY_MAP[key]

    # ------------------------------------------------------------------
    # Queue mapping
    # ------------------------------------------------------------------

    def get_queue_priority(self, qos_class: QoSClass) -> int:
        """Return the hardware queue index assigned to a QoS class.

        Higher queue indices correspond to higher strict priority.

        Args:
            qos_class: The QoS class to look up.

        Returns:
            Integer queue index in ``[0, num_priority_queues)``.
        """
        return self._queue_map[qos_class]

    # ------------------------------------------------------------------
    # Rate limiting
    # ------------------------------------------------------------------

    def enforce_rate_limit(
        self,
        link_id: str,
        qos_class: QoSClass,
        rate_mbps: float,
    ) -> None:
        """Set an explicit bandwidth cap for a QoS class on a given link.

        Args:
            link_id: Unique identifier of the link (e.g. ``"edge_0->agg_1"``).
            qos_class: The QoS class whose rate is being limited.
            rate_mbps: Maximum bandwidth in megabits per second allocated
                to this class on the link.

        Raises:
            ValueError: If *rate_mbps* is negative.
        """
        if rate_mbps < 0:
            raise ValueError(f"rate_mbps must be non-negative, got {rate_mbps}")

        if link_id not in self._rate_limits:
            self._rate_limits[link_id] = {}
        self._rate_limits[link_id][qos_class] = rate_mbps

    def get_bandwidth_allocation(self, link_id: str) -> Dict[QoSClass, float]:
        """Return the bandwidth allocation for all QoS classes on a link.

        If explicit rate limits have been set via :meth:`enforce_rate_limit`
        those values are returned.  For classes without an explicit limit the
        allocation is computed from the default WFQ weights, normalised to
        produce fractional shares (summing to 1.0 across unset classes).

        Args:
            link_id: Unique link identifier.

        Returns:
            Dictionary mapping each :class:`QoSClass` to its allocated
            bandwidth in Mbps (for explicitly limited classes) or a
            fractional weight (for weight-based classes).
        """
        explicit: Dict[QoSClass, float] = self._rate_limits.get(link_id, {})
        allocation: Dict[QoSClass, float] = {}

        # Classes with explicit limits.
        for cls in QoSClass:
            if cls in explicit:
                allocation[cls] = explicit[cls]

        # Classes without explicit limits -- normalised WFQ weights.
        remaining_classes = [cls for cls in QoSClass if cls not in explicit]
        if remaining_classes:
            total_weight = sum(self._weights[cls] for cls in remaining_classes)
            for cls in remaining_classes:
                if total_weight > 0:
                    allocation[cls] = self._weights[cls] / total_weight
                else:
                    allocation[cls] = 1.0 / len(remaining_classes)

        return allocation

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def num_priority_queues(self) -> int:
        """Number of hardware priority queues."""
        return self._num_priority_queues
