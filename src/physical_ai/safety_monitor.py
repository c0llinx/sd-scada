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

"""Safety envelope monitor and watchdog for the SD-SCADA simulator.

The :class:`SafetyMonitor` enforces hard real-time constraints by
checking whether observed latencies and deadline-miss ratios remain
within a configurable safety envelope.  Violations are recorded and
an emergency-stop flag can be raised when the system is deemed unsafe.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class SafetyMonitor:
    """Safety-envelope checker and violation recorder.

    The monitor defines two primary safety boundaries:

    * **Maximum latency** -- any individual task latency exceeding this
      threshold is a violation.
    * **Maximum deadline-miss ratio (DMR)** -- the fraction of tasks that
      miss their deadline; exceeding this ratio is a violation.

    Violations are accumulated and can be queried at any time.  The
    :meth:`is_safe` method returns ``False`` once the system has entered
    an unsafe state or an emergency stop has been triggered.

    Args:
        max_latency_us: Maximum tolerable end-to-end latency in
            microseconds.
        max_deadline_miss_ratio: Maximum tolerable fraction of tasks
            missing their deadlines (e.g. ``0.001`` = 0.1 %).

    Example:
        >>> sm = SafetyMonitor(max_latency_us=5000,
        ...                    max_deadline_miss_ratio=0.01)
        >>> sm.check_latency(4000)
        True
        >>> sm.check_latency(6000)
        False
        >>> sm.get_violation_count()
        1
    """

    max_latency_us: int
    max_deadline_miss_ratio: float

    # -- internal state ----------------------------------------------------
    _violations: List[Dict[str, Any]] = field(
        default_factory=list, repr=False, init=False,
    )
    _emergency_stopped: bool = field(default=False, repr=False, init=False)

    # -- checks ------------------------------------------------------------

    def check_latency(self, latency_us: int) -> bool:
        """Check whether an observed latency is within the safety envelope.

        If the latency exceeds :attr:`max_latency_us`, a violation is
        recorded automatically.

        Args:
            latency_us: Observed end-to-end latency in microseconds.

        Returns:
            ``True`` if the latency is within the envelope, ``False``
            otherwise.
        """
        if latency_us <= self.max_latency_us:
            return True

        self.record_violation(
            violation_type="latency_exceeded",
            details={
                "observed_latency_us": latency_us,
                "max_latency_us": self.max_latency_us,
            },
        )
        return False

    def check_deadline_miss_ratio(self, dmr: float) -> bool:
        """Check whether the deadline-miss ratio is within the safety envelope.

        If the DMR exceeds :attr:`max_deadline_miss_ratio`, a violation is
        recorded automatically.

        Args:
            dmr: Observed deadline-miss ratio in ``[0.0, 1.0]``.

        Returns:
            ``True`` if the DMR is within the envelope, ``False`` otherwise.
        """
        if dmr <= self.max_deadline_miss_ratio:
            return True

        self.record_violation(
            violation_type="deadline_miss_ratio_exceeded",
            details={
                "observed_dmr": dmr,
                "max_dmr": self.max_deadline_miss_ratio,
            },
        )
        return False

    # -- violation management ----------------------------------------------

    def record_violation(
        self,
        violation_type: str,
        details: Dict[str, Any],
    ) -> None:
        """Record a safety violation.

        Args:
            violation_type: Short string categorising the violation (e.g.
                ``"latency_exceeded"``, ``"deadline_miss_ratio_exceeded"``).
            details: Arbitrary dictionary with violation context.
        """
        self._violations.append(
            {
                "type": violation_type,
                "details": dict(details),
                "index": len(self._violations),
            }
        )

    def get_violation_count(self) -> int:
        """Return the total number of recorded violations.

        Returns:
            Non-negative integer count.
        """
        return len(self._violations)

    def get_violations(self) -> List[Dict[str, Any]]:
        """Return all recorded violations.

        Returns:
            List of violation dictionaries, each containing ``"type"``,
            ``"details"``, and ``"index"`` keys.
        """
        return list(self._violations)

    # -- overall safety status ---------------------------------------------

    def is_safe(self) -> bool:
        """Return the overall safety status of the monitored system.

        The system is considered **unsafe** if an emergency stop has been
        triggered or if any violations have been recorded.

        Returns:
            ``True`` if no violations exist and no emergency stop has been
            triggered, ``False`` otherwise.
        """
        if self._emergency_stopped:
            return False
        return len(self._violations) == 0

    def trigger_emergency_stop(self) -> None:
        """Activate the emergency-stop flag.

        Once triggered, :meth:`is_safe` will always return ``False``
        regardless of the violation list.  This cannot be undone.
        """
        self._emergency_stopped = True
        self.record_violation(
            violation_type="emergency_stop",
            details={"message": "Emergency stop triggered by safety monitor."},
        )

    # -- dunder ------------------------------------------------------------

    def __repr__(self) -> str:
        status = "SAFE" if self.is_safe() else "UNSAFE"
        return (
            f"SafetyMonitor(status={status}, "
            f"max_latency_us={self.max_latency_us}, "
            f"max_dmr={self.max_deadline_miss_ratio}, "
            f"violations={len(self._violations)})"
        )
