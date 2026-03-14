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

"""PID-based feedback controller for per-partition queue stabilisation.

Each partition in the SD-SCADA system runs an independent PID loop that
adjusts the task admission rate to keep average CPU utilization near a
configurable setpoint.  Anti-windup clamping on the integral term prevents
oscillation after prolonged saturation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class _PartitionState:
    """Internal per-partition PID state.

    Attributes:
        integral: Accumulated integral of the error signal.
        prev_error: Error from the previous update step (for derivative).
        admission_rate: Current admission rate in ``[0.0, 1.0]``.
    """

    integral: float = 0.0
    prev_error: float = 0.0
    admission_rate: float = 1.0


class FeedbackController:
    """PID feedback controller for per-partition admission-rate regulation.

    The controller maintains independent PID state for each partition and
    outputs a control signal that modulates the admission rate.

    The PID law is:

        u(t) = Kp * e(t) + Ki * integral(e) + Kd * de/dt

    where ``e(t) = setpoint - current_utilization``.  A positive error
    means the partition is under-utilized (admit more), a negative error
    means the partition is over-utilized (throttle).

    The admission rate is updated as:

        rate = clamp(base_rate + u(t), 0.0, 1.0)

    with ``base_rate = 1.0`` (full admission).

    Anti-windup: the integral accumulator is clamped to ``[-1.0, 1.0]``.

    Args:
        config: Dictionary with keys ``"kp"``, ``"ki"``, ``"kd"``, and
            ``"setpoint_utilization"``.  Missing keys fall back to defaults.

    Example:
        >>> ctrl = FeedbackController({"kp": 0.8, "ki": 0.1, "kd": 0.05,
        ...                            "setpoint_utilization": 0.7})
        >>> signal = ctrl.update(partition_id=0, current_utilization=0.85,
        ...                      dt_s=0.01)
        >>> ctrl.get_admission_rate(0)  # will be < 1.0
    """

    # Anti-windup bounds for the integral term.
    _INTEGRAL_MIN: float = -1.0
    _INTEGRAL_MAX: float = 1.0

    def __init__(self, config: Dict[str, Any]) -> None:
        feedback_cfg = config.get("feedback", config)
        self._kp: float = float(feedback_cfg.get("kp", 0.8))
        self._ki: float = float(feedback_cfg.get("ki", 0.1))
        self._kd: float = float(feedback_cfg.get("kd", 0.05))
        self._setpoint: float = float(
            feedback_cfg.get("setpoint_utilization", 0.7)
        )

        # Per-partition PID state.
        self._states: Dict[int, _PartitionState] = {}

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_or_create(self, partition_id: int) -> _PartitionState:
        """Return (or lazily create) the PID state for a partition.

        Args:
            partition_id: Integer identifier of the partition.

        Returns:
            The mutable :class:`_PartitionState` for this partition.
        """
        if partition_id not in self._states:
            self._states[partition_id] = _PartitionState()
        return self._states[partition_id]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self,
        partition_id: int,
        current_utilization: float,
        dt_s: float,
    ) -> float:
        """Run one PID update step and return the raw control signal.

        The admission rate for the partition is adjusted as a side-effect.

        Args:
            partition_id: Identifier of the partition being controlled.
            current_utilization: Measured average CPU utilization of the
                partition in ``[0.0, 1.0]``.
            dt_s: Time elapsed since the last update, in seconds.  Must be
                positive.

        Returns:
            The raw PID control signal ``u(t)``.  Positive values indicate
            that more tasks should be admitted; negative values indicate
            throttling.
        """
        ps = self._get_or_create(partition_id)

        # Error: positive means under-utilised, negative means over-utilised.
        error = self._setpoint - current_utilization

        # Proportional term.
        p_term = self._kp * error

        # Integral term with anti-windup clamping.
        if dt_s > 0:
            ps.integral += error * dt_s
        ps.integral = max(
            self._INTEGRAL_MIN, min(self._INTEGRAL_MAX, ps.integral)
        )
        i_term = self._ki * ps.integral

        # Derivative term.
        if dt_s > 0:
            d_term = self._kd * (error - ps.prev_error) / dt_s
        else:
            d_term = 0.0

        ps.prev_error = error

        # PID output.
        u = p_term + i_term + d_term

        # Update admission rate.
        base_rate = 1.0
        ps.admission_rate = max(0.0, min(1.0, base_rate + u))

        return u

    def get_admission_rate(self, partition_id: int) -> float:
        """Return the current admission rate for a partition.

        The admission rate is a value in ``[0.0, 1.0]`` that modulates
        how many tasks are admitted into the partition per control cycle.

        Args:
            partition_id: Identifier of the partition.

        Returns:
            Admission rate.  Returns ``1.0`` (full admission) if the
            partition has never been updated.
        """
        if partition_id not in self._states:
            return 1.0
        return self._states[partition_id].admission_rate

    def reset(self, partition_id: int) -> None:
        """Reset PID state for a single partition.

        Clears the integral accumulator, derivative memory, and resets the
        admission rate to ``1.0``.

        Args:
            partition_id: Identifier of the partition to reset.
        """
        if partition_id in self._states:
            self._states[partition_id] = _PartitionState()

    def reset_all(self) -> None:
        """Reset PID state for all partitions."""
        self._states.clear()

    def get_controller_state(self, partition_id: int) -> Dict[str, Any]:
        """Return the full internal PID state for debugging.

        Args:
            partition_id: Identifier of the partition.

        Returns:
            Dictionary with keys ``"kp"``, ``"ki"``, ``"kd"``,
            ``"setpoint"``, ``"integral"``, ``"prev_error"``, and
            ``"admission_rate"``.
        """
        ps = self._get_or_create(partition_id)
        return {
            "partition_id": partition_id,
            "kp": self._kp,
            "ki": self._ki,
            "kd": self._kd,
            "setpoint": self._setpoint,
            "integral": ps.integral,
            "prev_error": ps.prev_error,
            "admission_rate": ps.admission_rate,
        }

    def __repr__(self) -> str:
        return (
            f"FeedbackController(kp={self._kp}, ki={self._ki}, "
            f"kd={self._kd}, setpoint={self._setpoint}, "
            f"partitions={len(self._states)})"
        )
