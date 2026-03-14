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

"""Tests for the fault injection engine.

Covers failure schedule generation, node crash events, link failure events,
network partition events, cascading failures, recovery time bounds, and
deterministic reproducibility.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pytest

from src.compute.failure_injector import (
    FailureEvent,
    FailureInjector,
    FailureType,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_config(
    node_crash_rate: float = 1.0,
    link_failure_rate: float = 0.5,
    byzantine_rate: float = 0.0,
    cascade_prob: float = 0.1,
    recovery_ms: List[int] | None = None,
    node_ids: List[str] | None = None,
    link_pairs: List[List[str]] | None = None,
) -> Dict[str, Any]:
    """Build a failure injector configuration dictionary.

    Args:
        node_crash_rate: Mean node crashes per hour.
        link_failure_rate: Mean link failures per hour.
        byzantine_rate: Mean Byzantine faults per hour.
        cascade_prob: Probability that a crash cascades.
        recovery_ms: [min_ms, max_ms] recovery time range.
        node_ids: Pool of target node identifiers.
        link_pairs: Pool of [src, dst] link pairs.

    Returns:
        Configuration dictionary.
    """
    if recovery_ms is None:
        recovery_ms = [50, 500]
    if node_ids is None:
        node_ids = [f"edge_{i}" for i in range(4)]
    if link_pairs is None:
        link_pairs = [
            ["edge_0", "edge_1"],
            ["edge_1", "edge_2"],
            ["edge_2", "edge_3"],
        ]

    return {
        "node_crash_rate_per_hour": node_crash_rate,
        "link_failure_rate_per_hour": link_failure_rate,
        "byzantine_rate_per_hour": byzantine_rate,
        "cascade_probability": cascade_prob,
        "recovery_time_ms": recovery_ms,
        "node_ids": node_ids,
        "link_pairs": link_pairs,
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestGenerateSchedule:
    """Tests for stochastic failure schedule generation."""

    def test_generate_schedule(self) -> None:
        """Generated failure schedule should contain events with correct rates.

        With a crash rate of 10/hour over 60 seconds, we expect roughly
        10 * (60/3600) = ~0.17 events on average. Over multiple runs the
        schedule should sometimes have events.
        """
        rng = np.random.default_rng(42)
        config = _make_config(node_crash_rate=36.0, link_failure_rate=18.0)
        injector = FailureInjector(config, rng)

        schedule = injector.generate_failure_schedule(duration_s=60.0)

        assert isinstance(schedule, list)
        # With high rates over 60s, we should get multiple events
        assert len(schedule) > 0, (
            "With 36 crashes/hr + 18 link failures/hr over 60s, "
            "expected some events"
        )

        # All events should be within the simulation window
        for event in schedule:
            assert isinstance(event, FailureEvent)
            assert 0 <= event.timestamp_us <= 60_000_000

        # Events should be sorted by timestamp
        timestamps = [e.timestamp_us for e in schedule]
        assert timestamps == sorted(timestamps), "Events must be time-sorted"

    def test_generate_schedule_empty_when_rates_zero(self) -> None:
        """With all rates set to zero, the schedule should be empty."""
        rng = np.random.default_rng(42)
        config = _make_config(
            node_crash_rate=0.0,
            link_failure_rate=0.0,
            byzantine_rate=0.0,
        )
        injector = FailureInjector(config, rng)
        schedule = injector.generate_failure_schedule(duration_s=60.0)
        assert len(schedule) == 0


class TestNodeCrash:
    """Tests for deterministic node crash injection."""

    def test_node_crash(self) -> None:
        """inject_node_crash should create a NODE_CRASH FailureEvent."""
        rng = np.random.default_rng(42)
        config = _make_config()
        injector = FailureInjector(config, rng)

        event = injector.inject_node_crash("edge_0", timestamp_us=1000)

        assert isinstance(event, FailureEvent)
        assert event.failure_type == FailureType.NODE_CRASH
        assert event.target_id == "edge_0"
        assert event.timestamp_us == 1000
        assert event.duration_us > 0, "Crash should have a recovery duration"
        assert "recovery_time_us" in event.metadata


class TestLinkFailure:
    """Tests for deterministic link failure injection."""

    def test_link_failure(self) -> None:
        """inject_link_failure should create a LINK_FAILURE FailureEvent."""
        rng = np.random.default_rng(42)
        config = _make_config()
        injector = FailureInjector(config, rng)

        event = injector.inject_link_failure(
            src="edge_0",
            dst="edge_1",
            timestamp_us=5000,
            duration_us=100_000,
        )

        assert isinstance(event, FailureEvent)
        assert event.failure_type == FailureType.LINK_FAILURE
        assert event.target_id == "edge_0->edge_1"
        assert event.timestamp_us == 5000
        assert event.duration_us == 100_000
        assert event.metadata["src"] == "edge_0"
        assert event.metadata["dst"] == "edge_1"


class TestNetworkPartition:
    """Tests for network partition injection."""

    def test_network_partition(self) -> None:
        """inject_network_partition should create a NETWORK_PARTITION event."""
        rng = np.random.default_rng(42)
        config = _make_config()
        injector = FailureInjector(config, rng)

        event = injector.inject_network_partition(
            group_a=["edge_0", "edge_1"],
            group_b=["edge_2", "edge_3"],
            timestamp_us=10000,
            duration_us=500_000,
        )

        assert isinstance(event, FailureEvent)
        assert event.failure_type == FailureType.NETWORK_PARTITION
        assert event.timestamp_us == 10000
        assert event.duration_us == 500_000
        assert event.metadata["group_a"] == ["edge_0", "edge_1"]
        assert event.metadata["group_b"] == ["edge_2", "edge_3"]


class TestCascade:
    """Tests for cascading failure generation."""

    def test_cascade(self) -> None:
        """inject_cascade should generate an initial crash plus cascading events.

        The cascade should always include at least the initial crash event.
        With cascade_prob=1.0, all other nodes should also fail.
        """
        rng = np.random.default_rng(42)
        config = _make_config(
            cascade_prob=1.0,
            node_ids=["edge_0", "edge_1", "edge_2", "edge_3"],
        )
        injector = FailureInjector(config, rng)

        events = injector.inject_cascade(
            initial_node="edge_0",
            cascade_prob=1.0,
            timestamp_us=0,
        )

        assert len(events) >= 1, "Must include at least the initial crash"

        # First event should be the initial node crash
        assert events[0].failure_type == FailureType.NODE_CRASH
        assert events[0].target_id == "edge_0"

        # With prob=1.0, all other nodes should cascade
        cascade_events = [
            e for e in events if e.failure_type == FailureType.CASCADE
        ]
        expected_cascade_count = 3  # edge_1, edge_2, edge_3
        assert len(cascade_events) == expected_cascade_count, (
            f"Expected {expected_cascade_count} cascade events, "
            f"got {len(cascade_events)}"
        )

        # Cascade events should be after the initial crash
        for ce in cascade_events:
            assert ce.timestamp_us > events[0].timestamp_us
            assert ce.metadata["triggered_by"] == "edge_0"

    def test_cascade_no_propagation(self) -> None:
        """With cascade_prob=0.0, only the initial crash should occur."""
        rng = np.random.default_rng(42)
        config = _make_config(
            node_ids=["edge_0", "edge_1", "edge_2"],
        )
        injector = FailureInjector(config, rng)

        events = injector.inject_cascade(
            initial_node="edge_0",
            cascade_prob=0.0,
            timestamp_us=0,
        )

        assert len(events) == 1
        assert events[0].failure_type == FailureType.NODE_CRASH


class TestRecoveryTimeRange:
    """Tests for recovery time bounds."""

    def test_recovery_time_range(self) -> None:
        """Recovery times should be within the configured [min, max] bounds.

        Config: recovery_time_ms = [50, 500] -> [50_000, 500_000] us.
        """
        rng = np.random.default_rng(42)
        config = _make_config(recovery_ms=[50, 500])
        injector = FailureInjector(config, rng)

        min_us = 50 * 1000
        max_us = 500 * 1000

        # Sample many recovery times
        for _ in range(100):
            recovery = injector.get_recovery_time_us()
            assert min_us <= recovery <= max_us, (
                f"Recovery time {recovery}us outside [{min_us}, {max_us}]"
            )

    def test_recovery_time_tight_range(self) -> None:
        """When min == max, recovery time should be exactly that value."""
        rng = np.random.default_rng(42)
        config = _make_config(recovery_ms=[100, 100])
        injector = FailureInjector(config, rng)

        recovery = injector.get_recovery_time_us()
        assert recovery == 100_000  # 100ms in us


class TestDeterministic:
    """Tests for deterministic reproducibility."""

    def test_deterministic(self) -> None:
        """Two FailureInjectors with the same seed must generate identical schedules."""
        config = _make_config(
            node_crash_rate=10.0,
            link_failure_rate=5.0,
        )

        rng1 = np.random.default_rng(42)
        injector1 = FailureInjector(config, rng1)
        schedule1 = injector1.generate_failure_schedule(duration_s=60.0)

        rng2 = np.random.default_rng(42)
        injector2 = FailureInjector(config, rng2)
        schedule2 = injector2.generate_failure_schedule(duration_s=60.0)

        assert len(schedule1) == len(schedule2), (
            "Same seed should produce same number of events"
        )
        for e1, e2 in zip(schedule1, schedule2):
            assert e1.failure_type == e2.failure_type
            assert e1.target_id == e2.target_id
            assert e1.timestamp_us == e2.timestamp_us
            assert e1.duration_us == e2.duration_us
