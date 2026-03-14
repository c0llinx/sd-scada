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

"""Tests for the DVFS-aware energy model.

Covers idle power, peak power, linear interpolation, DVFS factor
computation, per-task energy computation, and optimal DVFS level selection.
"""

from __future__ import annotations

import math

import pytest

from src.compute.energy_model import EnergyModel


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def model() -> EnergyModel:
    """Create an EnergyModel with known parameters.

    Returns:
        EnergyModel with idle=5W, peak=15W, 5 DVFS levels.
    """
    return EnergyModel(idle_power_w=5.0, peak_power_w=15.0, dvfs_levels=5)


@pytest.fixture
def large_model() -> EnergyModel:
    """Create an EnergyModel mimicking a cloud server.

    Returns:
        EnergyModel with idle=200W, peak=800W, 5 DVFS levels.
    """
    return EnergyModel(idle_power_w=200.0, peak_power_w=800.0, dvfs_levels=5)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestIdlePower:
    """Tests for power at zero utilization."""

    def test_idle_power(self, model: EnergyModel) -> None:
        """At 0% utilization, power should equal idle_power_w.

        P = 5 + (15 - 5) * 0.0 * 1.0 = 5.0 W
        """
        power = model.get_power_at_utilization(0.0)
        assert power == pytest.approx(5.0), (
            f"Expected idle power 5.0W, got {power}"
        )

    def test_idle_power_with_dvfs(self, model: EnergyModel) -> None:
        """At 0% utilization with any DVFS level, power is still idle.

        P = 5 + (15 - 5) * 0.0 * dvfs_factor = 5.0 W
        """
        for level in range(5):
            power = model.get_power_at_utilization(0.0, dvfs_level=level)
            assert power == pytest.approx(5.0)


class TestPeakPower:
    """Tests for power at full utilization."""

    def test_peak_power(self, model: EnergyModel) -> None:
        """At 100% utilization and max DVFS, power should equal peak_power_w.

        P = 5 + (15 - 5) * 1.0 * 1.0 = 15.0 W
        """
        power = model.get_power_at_utilization(1.0)
        assert power == pytest.approx(15.0), (
            f"Expected peak power 15.0W, got {power}"
        )

    def test_peak_power_explicit_max_dvfs(self, model: EnergyModel) -> None:
        """Explicit max DVFS level (4) at full util should equal peak power."""
        power = model.get_power_at_utilization(1.0, dvfs_level=4)
        assert power == pytest.approx(15.0)


class TestLinearInterpolation:
    """Tests for intermediate utilization values."""

    def test_linear_interpolation(self, model: EnergyModel) -> None:
        """At 50% utilization, power should be linearly interpolated.

        P = 5 + (15 - 5) * 0.5 * 1.0 = 10.0 W
        """
        power = model.get_power_at_utilization(0.5)
        assert power == pytest.approx(10.0)

    def test_linear_interpolation_quarter(self, model: EnergyModel) -> None:
        """At 25% utilization: P = 5 + 10 * 0.25 * 1.0 = 7.5 W."""
        power = model.get_power_at_utilization(0.25)
        assert power == pytest.approx(7.5)

    def test_linear_interpolation_with_dvfs(self, model: EnergyModel) -> None:
        """At 50% utilization with DVFS level 2 (factor=3/5=0.6):

        P = 5 + (15 - 5) * 0.5 * 0.6 = 5 + 3.0 = 8.0 W
        """
        power = model.get_power_at_utilization(0.5, dvfs_level=2)
        assert power == pytest.approx(8.0)

    def test_monotonically_increasing(self, model: EnergyModel) -> None:
        """Power should increase monotonically with utilization."""
        prev_power = 0.0
        for util_pct in range(0, 101, 10):
            power = model.get_power_at_utilization(util_pct / 100.0)
            assert power >= prev_power, (
                f"Power decreased from {prev_power} to {power} "
                f"at utilization {util_pct}%"
            )
            prev_power = power


class TestDVFSLevels:
    """Tests for DVFS factor computation."""

    def test_dvfs_levels(self, model: EnergyModel) -> None:
        """Verify DVFS factor for all valid levels.

        Level 0: factor = 1/5 = 0.2
        Level 1: factor = 2/5 = 0.4
        Level 2: factor = 3/5 = 0.6
        Level 3: factor = 4/5 = 0.8
        Level 4: factor = 5/5 = 1.0
        """
        expected_factors = [0.2, 0.4, 0.6, 0.8, 1.0]
        for level, expected in enumerate(expected_factors):
            factor = model.get_dvfs_factor(level)
            assert factor == pytest.approx(expected), (
                f"DVFS level {level}: expected {expected}, got {factor}"
            )

    def test_dvfs_invalid_level_raises(self, model: EnergyModel) -> None:
        """Out-of-range DVFS levels should raise ValueError."""
        with pytest.raises(ValueError, match="out of range"):
            model.get_dvfs_factor(-1)
        with pytest.raises(ValueError, match="out of range"):
            model.get_dvfs_factor(5)

    def test_dvfs_factor_monotonic(self, model: EnergyModel) -> None:
        """Higher DVFS levels should have higher factors."""
        prev = 0.0
        for level in range(5):
            factor = model.get_dvfs_factor(level)
            assert factor > prev
            prev = factor


class TestEnergyForTask:
    """Tests for per-task energy computation."""

    def test_energy_for_task(self, model: EnergyModel) -> None:
        """Verify energy = power * time.

        At 50% util, DVFS level 4 (factor=1.0):
        Power = 5 + 10 * 0.5 * 1.0 = 10.0 W
        Duration = 1000us = 0.001s
        Energy = 10.0 * 0.001 = 0.01 J
        """
        energy = model.get_energy_for_task(
            task_exec_us=1000,
            utilization=0.5,
            dvfs_level=4,
        )
        assert energy == pytest.approx(0.01)

    def test_energy_zero_duration(self, model: EnergyModel) -> None:
        """A task with zero execution time should consume zero energy."""
        energy = model.get_energy_for_task(
            task_exec_us=0,
            utilization=0.5,
            dvfs_level=4,
        )
        assert energy == pytest.approx(0.0)

    def test_energy_increases_with_duration(self, model: EnergyModel) -> None:
        """Longer tasks should consume more energy."""
        e_short = model.get_energy_for_task(
            task_exec_us=100, utilization=0.5, dvfs_level=4
        )
        e_long = model.get_energy_for_task(
            task_exec_us=1000, utilization=0.5, dvfs_level=4
        )
        assert e_long > e_short

    def test_energy_total_trace(self, model: EnergyModel) -> None:
        """get_total_energy should correctly integrate a power trace.

        Trace: [(500us, 10W), (500us, 15W)]
        Energy = 10 * 0.0005 + 15 * 0.0005 = 0.005 + 0.0075 = 0.0125 J
        """
        trace = [(500, 10.0), (500, 15.0)]
        total = model.get_total_energy(trace)
        assert total == pytest.approx(0.0125)


class TestOptimalDVFS:
    """Tests for optimal DVFS level selection."""

    def test_optimal_dvfs(self, model: EnergyModel) -> None:
        """With plenty of slack, the optimal DVFS level should be low (0).

        Large slack means the task can tolerate slowdown, so the lowest
        DVFS level saves the most energy.
        """
        level = model.get_optimal_dvfs_level(
            utilization=0.5,
            deadline_slack_us=1_000_000,  # 1 second of slack
        )
        # With huge slack, should pick the lowest level
        assert level == 0

    def test_optimal_dvfs_no_slack(self, model: EnergyModel) -> None:
        """With zero or negative slack, the optimal level should be maximum."""
        level = model.get_optimal_dvfs_level(
            utilization=0.5,
            deadline_slack_us=0,
        )
        assert level == 4  # max DVFS level

    def test_optimal_dvfs_negative_slack(self, model: EnergyModel) -> None:
        """Negative slack should also produce the maximum DVFS level."""
        level = model.get_optimal_dvfs_level(
            utilization=0.5,
            deadline_slack_us=-100,
        )
        assert level == 4

    def test_optimal_dvfs_valid_range(self, model: EnergyModel) -> None:
        """The returned DVFS level must be in [0, dvfs_levels - 1]."""
        for slack in [0, 100, 1000, 10000, 100000, 1000000]:
            level = model.get_optimal_dvfs_level(utilization=0.5, deadline_slack_us=slack)
            assert 0 <= level <= 4, f"DVFS level {level} out of range for slack={slack}"


class TestEnergyModelValidation:
    """Tests for constructor validation."""

    def test_negative_idle_power_raises(self) -> None:
        """Negative idle power must raise ValueError."""
        with pytest.raises(ValueError, match="idle_power_w"):
            EnergyModel(idle_power_w=-1.0, peak_power_w=15.0, dvfs_levels=5)

    def test_peak_less_than_idle_raises(self) -> None:
        """Peak power less than idle must raise ValueError."""
        with pytest.raises(ValueError, match="peak_power_w"):
            EnergyModel(idle_power_w=20.0, peak_power_w=10.0, dvfs_levels=5)

    def test_zero_dvfs_levels_raises(self) -> None:
        """Zero DVFS levels must raise ValueError."""
        with pytest.raises(ValueError, match="dvfs_levels"):
            EnergyModel(idle_power_w=5.0, peak_power_w=15.0, dvfs_levels=0)
