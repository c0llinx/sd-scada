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

"""DVFS-aware power consumption model for compute nodes.

Implements a linear interpolation energy model that accounts for dynamic
voltage and frequency scaling (DVFS).  Power at a given utilization and
DVFS level is computed as::

    P = P_idle + (P_peak - P_idle) * utilization * dvfs_factor

where ``dvfs_factor = (level + 1) / dvfs_levels`` ranges from a minimum
at level 0 to 1.0 at the highest level.
"""

from __future__ import annotations

from typing import List, Tuple


class EnergyModel:
    """DVFS-aware power and energy model for a single compute node.

    The model uses linear interpolation between idle and peak power,
    modulated by a DVFS scaling factor.  It also provides helpers to
    compute energy in Joules for individual tasks and to integrate a
    power trace over time.

    Args:
        idle_power_w: Power consumption in watts when the node is idle.
        peak_power_w: Power consumption in watts at full utilization and
            maximum DVFS level.
        dvfs_levels: Number of discrete DVFS levels (1-indexed).  Level 0
            is the lowest frequency/voltage; level ``dvfs_levels - 1`` is
            the highest.

    Example:
        >>> em = EnergyModel(idle_power_w=5.0, peak_power_w=15.0, dvfs_levels=5)
        >>> em.get_power_at_utilization(0.5)
        10.0
        >>> em.get_dvfs_factor(4)
        1.0
    """

    def __init__(
        self,
        idle_power_w: float,
        peak_power_w: float,
        dvfs_levels: int,
    ) -> None:
        if idle_power_w < 0:
            raise ValueError(f"idle_power_w must be >= 0, got {idle_power_w}")
        if peak_power_w < idle_power_w:
            raise ValueError(
                f"peak_power_w ({peak_power_w}) must be >= idle_power_w "
                f"({idle_power_w})"
            )
        if dvfs_levels < 1:
            raise ValueError(
                f"dvfs_levels must be >= 1, got {dvfs_levels}"
            )

        self._idle_power_w: float = idle_power_w
        self._peak_power_w: float = peak_power_w
        self._dvfs_levels: int = dvfs_levels

    # -- DVFS helpers ------------------------------------------------------

    def get_dvfs_factor(self, level: int) -> float:
        """Return the voltage/frequency scaling factor for a DVFS level.

        The factor is defined as ``(level + 1) / dvfs_levels``, so level 0
        yields the smallest factor and level ``dvfs_levels - 1`` yields 1.0.

        Args:
            level: DVFS level in the range ``[0, dvfs_levels - 1]``.

        Returns:
            Scaling factor in ``(0.0, 1.0]``.

        Raises:
            ValueError: If *level* is out of range.
        """
        if level < 0 or level >= self._dvfs_levels:
            raise ValueError(
                f"DVFS level {level} is out of range "
                f"[0, {self._dvfs_levels - 1}]"
            )
        return (level + 1) / self._dvfs_levels

    # -- power computation -------------------------------------------------

    def get_power_at_utilization(
        self,
        utilization: float,
        dvfs_level: int = -1,
    ) -> float:
        """Compute instantaneous power in watts.

        Uses linear interpolation between idle and peak power, scaled by
        the DVFS factor::

            P = P_idle + (P_peak - P_idle) * utilization * dvfs_factor

        Args:
            utilization: CPU utilization ratio in ``[0.0, 1.0]``.
            dvfs_level: DVFS level.  If ``-1`` (default), the highest
                level is used (factor = 1.0).

        Returns:
            Power consumption in watts.
        """
        utilization = max(0.0, min(1.0, utilization))

        if dvfs_level == -1:
            dvfs_factor = 1.0
        else:
            dvfs_factor = self.get_dvfs_factor(dvfs_level)

        dynamic_power = (
            (self._peak_power_w - self._idle_power_w)
            * utilization
            * dvfs_factor
        )
        return self._idle_power_w + dynamic_power

    # -- energy computation ------------------------------------------------

    def get_energy_for_task(
        self,
        task_exec_us: int,
        utilization: float,
        dvfs_level: int,
    ) -> float:
        """Compute energy consumed by a single task in Joules.

        Assumes constant power over the task's execution time.

        Args:
            task_exec_us: Task execution time in microseconds.
            utilization: Average CPU utilization during task execution.
            dvfs_level: DVFS level during task execution.

        Returns:
            Energy consumption in Joules.
        """
        power_w = self.get_power_at_utilization(utilization, dvfs_level)
        duration_s = task_exec_us / 1_000_000.0
        return power_w * duration_s

    def get_total_energy(
        self,
        power_trace: List[Tuple[int, float]],
    ) -> float:
        """Integrate a power trace over time to compute total energy.

        Each entry in the trace is ``(duration_us, power_w)``.  The
        returned value is the sum of ``power * duration`` over all entries,
        converted to Joules.

        Args:
            power_trace: List of ``(duration_us, power_w)`` tuples.

        Returns:
            Total energy in Joules.
        """
        total_joules = 0.0
        for duration_us, power_w in power_trace:
            total_joules += power_w * (duration_us / 1_000_000.0)
        return total_joules

    # -- DVFS optimisation -------------------------------------------------

    def get_optimal_dvfs_level(
        self,
        utilization: float,
        deadline_slack_us: int,
    ) -> int:
        """Select the lowest DVFS level that still meets the deadline.

        The idea is that if there is positive slack, the frequency can be
        lowered to save energy.  The method finds the minimum DVFS level
        such that scaling the execution time by the inverse DVFS factor
        does not exceed the available slack.

        Heuristic: at level *l* the execution time scales approximately by
        ``1 / dvfs_factor(l)`` relative to the maximum level.  We select the
        lowest level where the stretched execution time still fits within
        the original execution time plus the slack.

        Args:
            utilization: Current CPU utilization (used as a proxy for how
                compute-bound the task is).
            deadline_slack_us: Remaining time to the deadline minus the
                expected execution time, in microseconds.

        Returns:
            Optimal DVFS level in ``[0, dvfs_levels - 1]``.
        """
        if deadline_slack_us <= 0:
            # No slack -- run at maximum speed.
            return self._dvfs_levels - 1

        # Walk from lowest to highest; pick the first level where the
        # slowdown ratio is acceptable given the slack.
        max_factor = 1.0  # factor at highest level
        for level in range(self._dvfs_levels):
            factor = self.get_dvfs_factor(level)
            # Time stretch ratio vs. running at max frequency.
            stretch = max_factor / factor
            # A stretch of 2x means the task takes twice as long.  The
            # extra time must not exceed the slack.  We assume the base
            # execution time equals the sampling interval, but since we
            # only have utilization, we use a proportional heuristic.
            if stretch <= 1.0 + (deadline_slack_us / max(1, 1_000_000)):
                return level

        return self._dvfs_levels - 1

    # -- dunder ------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"EnergyModel(idle={self._idle_power_w}W, "
            f"peak={self._peak_power_w}W, "
            f"dvfs_levels={self._dvfs_levels})"
        )
