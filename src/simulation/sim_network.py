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

"""SimPy-based network delay and queuing simulation for SD-SCADA.

Models per-hop packet forwarding through an SDN-managed topology with
flow-table lookups, per-switch priority queuing, transmission delay,
propagation delay with jitter, packet-loss Bernoulli trials, and optional
IEEE 802.1Qbv time-aware shaping.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple, TYPE_CHECKING

import numpy as np
import simpy

if TYPE_CHECKING:
    from src.network.topology import Topology

logger = logging.getLogger("sd_scada.simulation.network")


class _LinkState:
    """Internal per-link simulation state.

    Tracks the SimPy resource for bandwidth contention, a packet queue,
    configuration parameters, and utilization counters.

    Args:
        env: The SimPy environment.
        bandwidth_mbps: Link bandwidth in megabits per second.
        base_latency_us: Baseline propagation latency in microseconds.
        jitter_std_us: Standard deviation of Gaussian jitter.
        loss_rate: Packet loss probability.
        queue_capacity: Maximum number of packets that can be queued
            at this link.
    """

    def __init__(
        self,
        env: simpy.Environment,
        bandwidth_mbps: float,
        base_latency_us: float,
        jitter_std_us: float,
        loss_rate: float,
        queue_capacity: int = 1024,
    ) -> None:
        self.env: simpy.Environment = env
        self.bandwidth_mbps: float = bandwidth_mbps
        self.base_latency_us: float = base_latency_us
        self.jitter_std_us: float = jitter_std_us
        self.loss_rate: float = loss_rate

        # SimPy Resource: models bandwidth as a single-slot resource.
        # Only one packet can be transmitted at a time on a link.
        self.tx_resource: simpy.Resource = simpy.Resource(env, capacity=1)

        # Queue for packets waiting to transmit.
        self.queue: simpy.Store = simpy.Store(env, capacity=queue_capacity)

        # Counters.
        self.packets_sent: int = 0
        self.packets_dropped: int = 0
        self.bytes_transferred: int = 0

        # Utilization tracking.
        self.busy_time_us: float = 0.0
        self.last_sample_time_us: float = 0.0

        # Link health.
        self.is_failed: bool = False

    def get_utilization(self, current_time_us: float) -> float:
        """Compute link utilization since the last sample.

        Args:
            current_time_us: Current simulation time in microseconds.

        Returns:
            Utilization ratio in ``[0.0, 1.0]``.
        """
        elapsed = current_time_us - self.last_sample_time_us
        if elapsed <= 0:
            return 0.0
        util = self.busy_time_us / elapsed
        return min(1.0, max(0.0, util))


class SimNetwork:
    """SimPy-based network simulation for the SD-SCADA topology.

    Creates per-link state objects with SimPy resources for bandwidth
    contention, queuing, and packet-loss modeling. Supports TSN
    time-aware shaping when enabled in the configuration.

    Args:
        env: The SimPy environment.
        topology: Network topology graph with pre-computed shortest paths.
        link_config: Default link parameters (``bandwidth_mbps``,
            ``base_latency_us``, ``jitter_std_us``, ``loss_rate``).
        tsn_config: TSN configuration (``enabled``, ``cycle_time_us``,
            ``guard_band_us``, ``num_priority_queues``).
        rng: NumPy random number generator for reproducibility.

    Example:
        >>> import simpy
        >>> env = simpy.Environment()
        >>> net = SimNetwork(env, topology, link_config, tsn_config, rng)
        >>> event = net.send_packet("edge_0", "edge_3", size_bytes=1500, priority=3)
    """

    def __init__(
        self,
        env: simpy.Environment,
        topology: "Topology",
        link_config: Dict[str, Any],
        tsn_config: Dict[str, Any],
        rng: np.random.Generator,
    ) -> None:
        self._env: simpy.Environment = env
        self._topology: "Topology" = topology
        self._rng: np.random.Generator = rng

        # Default link parameters.
        self._default_bandwidth_mbps: float = float(
            link_config.get("bandwidth_mbps", 1000)
        )
        self._default_base_latency_us: float = float(
            link_config.get("base_latency_us", 50)
        )
        self._default_jitter_std_us: float = float(
            link_config.get("jitter_std_us", 5)
        )
        self._default_loss_rate: float = float(
            link_config.get("loss_rate", 0.0001)
        )
        self._queue_capacity: int = int(
            link_config.get("queue_capacity", 1024)
        )

        # TSN configuration.
        self._tsn_enabled: bool = bool(tsn_config.get("enabled", False))
        self._tsn_cycle_time_us: int = int(
            tsn_config.get("cycle_time_us", 500)
        )
        self._tsn_guard_band_us: int = int(
            tsn_config.get("guard_band_us", 10)
        )
        self._tsn_num_queues: int = int(
            tsn_config.get("num_priority_queues", 8)
        )

        # Per-link state: key is canonical (min, max) link tuple.
        self._links: Dict[Tuple[str, str], _LinkState] = {}

        # Failed links set.
        self._failed_links: Set[Tuple[str, str]] = set()

        # Flow rules cache: switch_id -> list of rules.
        self._flow_rules: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        # TSN shapers: one per switch if enabled.
        self._tsn_shapers: Dict[str, Any] = {}

        # Initialize link states from topology.
        self._initialize_links()

        # Initialize TSN shapers if enabled.
        if self._tsn_enabled:
            self._initialize_tsn_shapers()

        logger.info(
            "SimNetwork initialized: %d links, TSN=%s",
            len(self._links),
            self._tsn_enabled,
        )

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def _initialize_links(self) -> None:
        """Create _LinkState objects for every edge in the topology."""
        for u, v, data in self._topology.graph.edges(data=True):
            link_key = self._canonical_link(u, v)
            if link_key in self._links:
                continue

            bandwidth = float(
                data.get("bandwidth_mbps", self._default_bandwidth_mbps)
            )
            base_latency = float(
                data.get("base_latency_us", self._default_base_latency_us)
            )
            jitter = float(
                data.get("jitter_std_us", self._default_jitter_std_us)
            )
            loss = float(
                data.get("loss_rate", self._default_loss_rate)
            )

            self._links[link_key] = _LinkState(
                env=self._env,
                bandwidth_mbps=bandwidth,
                base_latency_us=base_latency,
                jitter_std_us=jitter,
                loss_rate=loss,
                queue_capacity=self._queue_capacity,
            )

    def _initialize_tsn_shapers(self) -> None:
        """Create TSN shapers for every switch in the topology."""
        from src.network.tsn_shaper import TSNShaper

        for switch_id in self._topology.get_switches():
            shaper = TSNShaper(
                cycle_time_us=self._tsn_cycle_time_us,
                guard_band_us=self._tsn_guard_band_us,
                num_queues=self._tsn_num_queues,
                rng=self._rng,
            )
            # Configure a default gate schedule: high-priority first.
            num_q = self._tsn_num_queues
            slot_duration = self._tsn_cycle_time_us // max(num_q, 1)
            schedule = []
            for q in range(num_q):
                queue_idx = num_q - 1 - q  # highest priority first
                schedule.append({
                    "start_offset_us": q * slot_duration,
                    "duration_us": slot_duration,
                    "open_queues": [queue_idx],
                })
            # Ensure schedule does not exceed cycle time.
            if schedule:
                last = schedule[-1]
                excess = (last["start_offset_us"] + last["duration_us"]) - self._tsn_cycle_time_us
                if excess > 0:
                    last["duration_us"] -= excess
                if last["duration_us"] > 0:
                    shaper.configure_gate_schedule(schedule)

            self._tsn_shapers[switch_id] = shaper

    # ------------------------------------------------------------------
    # Packet sending
    # ------------------------------------------------------------------

    def send_packet(
        self,
        src: str,
        dst: str,
        size_bytes: int,
        priority: int = 0,
    ) -> simpy.events.Event:
        """Send a packet from src to dst through the network.

        This is a SimPy process. For each hop in the shortest path:
        1. Flow table lookup (O(1)).
        2. Queue at the switch (simpy.Store with capacity).
        3. Transmission delay = size / bandwidth.
        4. Propagation delay = base + jitter.
        5. Check for packet loss (Bernoulli trial).

        Args:
            src: Source node identifier.
            dst: Destination node identifier.
            size_bytes: Packet payload size in bytes.
            priority: Packet priority (0 = lowest, higher = more urgent).

        Returns:
            A SimPy event that triggers when the packet arrives at the
            destination, or fails if the packet is lost.

        Raises:
            ValueError: If source or destination is not in the topology.
        """
        process = self._env.process(
            self._send_packet_process(src, dst, size_bytes, priority)
        )
        return process

    def _send_packet_process(
        self,
        src: str,
        dst: str,
        size_bytes: int,
        priority: int,
    ) -> Any:
        """Internal SimPy generator for packet transmission.

        Args:
            src: Source node identifier.
            dst: Destination node identifier.
            size_bytes: Packet payload size in bytes.
            priority: Packet priority level.

        Yields:
            SimPy events for queuing, transmission, and propagation at
            each hop.

        Raises:
            RuntimeError: If the packet is dropped due to loss or link
                failure.
        """
        # Compute the path.
        try:
            path = self._topology.get_path(src, dst)
        except Exception as exc:
            raise RuntimeError(
                f"No path from {src} to {dst}: {exc}"
            ) from exc

        if len(path) < 2:
            # src == dst, no network traversal needed.
            return

        total_delay_us = 0

        for i in range(len(path) - 1):
            hop_src = path[i]
            hop_dst = path[i + 1]
            link_key = self._canonical_link(hop_src, hop_dst)

            # Check link health.
            if link_key in self._failed_links:
                raise RuntimeError(
                    f"Link {hop_src}->{hop_dst} is failed; packet dropped"
                )

            link_state = self._links.get(link_key)
            if link_state is None:
                raise RuntimeError(
                    f"No link state for {hop_src}->{hop_dst}"
                )

            if link_state.is_failed:
                link_state.packets_dropped += 1
                raise RuntimeError(
                    f"Link {hop_src}->{hop_dst} is failed; packet dropped"
                )

            # Step 1: Flow table lookup (O(1) simulated as instant).
            # In a real system this is done in the data plane; here we
            # just verify connectivity.

            # Step 2: TSN shaping delay (if enabled).
            tsn_wait_us = 0
            if self._tsn_enabled and hop_src in self._tsn_shapers:
                shaper = self._tsn_shapers[hop_src]
                # Map priority to queue index (clamped).
                queue_id = min(priority, shaper.num_queues - 1)
                queue_id = max(0, queue_id)
                current_time = int(self._env.now)
                next_window = shaper.get_next_window(queue_id, current_time)
                tsn_wait_us = max(0, next_window - current_time)
                if tsn_wait_us > 0:
                    yield self._env.timeout(tsn_wait_us)
                    total_delay_us += tsn_wait_us

            # Step 3: Queue at switch - request bandwidth resource.
            with link_state.tx_resource.request() as req:
                yield req

                # Step 4: Transmission delay = (size_bytes * 8) / (bandwidth_bps).
                bandwidth_bps = link_state.bandwidth_mbps * 1e6
                tx_delay_us = (size_bytes * 8.0 / bandwidth_bps) * 1e6
                tx_delay_us = max(1.0, tx_delay_us)

                # Track busy time for utilization.
                link_state.busy_time_us += tx_delay_us

                yield self._env.timeout(tx_delay_us)
                total_delay_us += tx_delay_us

            # Step 5: Propagation delay = base + jitter.
            jitter = self._rng.normal(0.0, link_state.jitter_std_us)
            prop_delay_us = max(0.0, link_state.base_latency_us + jitter)
            if prop_delay_us > 0:
                yield self._env.timeout(prop_delay_us)
                total_delay_us += prop_delay_us

            # Step 6: Check for packet loss (Bernoulli trial).
            if link_state.loss_rate > 0:
                if self._rng.random() < link_state.loss_rate:
                    link_state.packets_dropped += 1
                    raise RuntimeError(
                        f"Packet lost on link {hop_src}->{hop_dst} "
                        f"(loss_rate={link_state.loss_rate})"
                    )

            # Update counters.
            link_state.packets_sent += 1
            link_state.bytes_transferred += size_bytes

        logger.debug(
            "Packet delivered: %s -> %s (%d bytes, %d hops, %.0f us)",
            src,
            dst,
            size_bytes,
            len(path) - 1,
            total_delay_us,
        )

    # ------------------------------------------------------------------
    # Delay estimation (non-simulation)
    # ------------------------------------------------------------------

    def get_transfer_delay_us(
        self,
        src: str,
        dst: str,
        size_bytes: int,
    ) -> int:
        """Estimate the total transfer delay without running a simulation.

        Computes the sum of per-hop transmission and propagation delays
        along the shortest path. Does not account for queuing contention.

        Args:
            src: Source node identifier.
            dst: Destination node identifier.
            size_bytes: Packet size in bytes.

        Returns:
            Estimated total delay in microseconds.
        """
        try:
            path = self._topology.get_path(src, dst)
        except Exception:
            return 0

        total_us = 0
        for i in range(len(path) - 1):
            link_key = self._canonical_link(path[i], path[i + 1])
            link_state = self._links.get(link_key)
            if link_state is None:
                continue

            # Transmission delay.
            bandwidth_bps = link_state.bandwidth_mbps * 1e6
            tx_us = (size_bytes * 8.0 / bandwidth_bps) * 1e6

            # Propagation delay (use base, no jitter for estimation).
            prop_us = link_state.base_latency_us

            total_us += tx_us + prop_us

        return int(total_us)

    # ------------------------------------------------------------------
    # Utilization queries
    # ------------------------------------------------------------------

    def get_link_utilization(self, src: str, dst: str) -> float:
        """Return the current utilization of a specific link.

        Args:
            src: One endpoint of the link.
            dst: The other endpoint.

        Returns:
            Utilization ratio in ``[0.0, 1.0]``, or ``0.0`` if the
            link does not exist.
        """
        link_key = self._canonical_link(src, dst)
        link_state = self._links.get(link_key)
        if link_state is None:
            return 0.0
        return link_state.get_utilization(self._env.now)

    def get_all_link_utilizations(self) -> Dict[str, float]:
        """Return utilization for every link in the topology.

        Returns:
            Dictionary mapping ``"src->dst"`` strings to utilization
            ratios in ``[0.0, 1.0]``.
        """
        current_time = self._env.now
        utilizations: Dict[str, float] = {}
        for (src, dst), link_state in self._links.items():
            link_id = f"{src}->{dst}"
            utilizations[link_id] = link_state.get_utilization(current_time)
        return utilizations

    # ------------------------------------------------------------------
    # Link failure / recovery
    # ------------------------------------------------------------------

    def fail_link(self, src: str, dst: str) -> None:
        """Simulate a link failure.

        Marks the link as failed. Any subsequent packet transmissions
        over this link will be dropped.

        Args:
            src: One endpoint of the link.
            dst: The other endpoint.
        """
        link_key = self._canonical_link(src, dst)
        self._failed_links.add(link_key)
        link_state = self._links.get(link_key)
        if link_state is not None:
            link_state.is_failed = True
        logger.warning("Link failed: %s <-> %s", src, dst)

    def recover_link(self, src: str, dst: str) -> None:
        """Recover a previously failed link.

        Re-enables the link for packet transmission.

        Args:
            src: One endpoint of the link.
            dst: The other endpoint.
        """
        link_key = self._canonical_link(src, dst)
        self._failed_links.discard(link_key)
        link_state = self._links.get(link_key)
        if link_state is not None:
            link_state.is_failed = False
        logger.info("Link recovered: %s <-> %s", src, dst)

    # ------------------------------------------------------------------
    # Flow rule management
    # ------------------------------------------------------------------

    def install_flow_rule(
        self, switch_id: str, rule: Dict[str, Any],
    ) -> None:
        """Install a flow rule on a switch.

        Stores the rule in the local flow-rules cache for use during
        packet forwarding lookups.

        Args:
            switch_id: Target switch identifier.
            rule: Flow rule dictionary with keys such as ``"match_fields"``,
                ``"actions"``, and ``"priority"``.
        """
        self._flow_rules[switch_id].append(rule)
        logger.debug("Flow rule installed on %s: %s", switch_id, rule)

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def get_stats(self) -> Dict[str, Any]:
        """Return aggregate network statistics.

        Returns:
            Dictionary with total packets sent, dropped, bytes
            transferred, and per-link counters.
        """
        total_sent = 0
        total_dropped = 0
        total_bytes = 0
        per_link: Dict[str, Dict[str, Any]] = {}

        for (src, dst), ls in self._links.items():
            total_sent += ls.packets_sent
            total_dropped += ls.packets_dropped
            total_bytes += ls.bytes_transferred
            link_id = f"{src}->{dst}"
            per_link[link_id] = {
                "packets_sent": ls.packets_sent,
                "packets_dropped": ls.packets_dropped,
                "bytes_transferred": ls.bytes_transferred,
                "utilization": ls.get_utilization(self._env.now),
                "is_failed": ls.is_failed,
            }

        return {
            "total_packets_sent": total_sent,
            "total_packets_dropped": total_dropped,
            "total_bytes_transferred": total_bytes,
            "num_failed_links": len(self._failed_links),
            "per_link": per_link,
        }

    def reset_utilization_counters(self) -> None:
        """Reset all per-link utilization tracking counters.

        Call this at the start of each measurement interval to compute
        fresh utilization values.
        """
        current_time = self._env.now
        for link_state in self._links.values():
            link_state.busy_time_us = 0.0
            link_state.last_sample_time_us = current_time

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _canonical_link(a: str, b: str) -> Tuple[str, str]:
        """Return a canonical (sorted) link key.

        Args:
            a: First node identifier.
            b: Second node identifier.

        Returns:
            Tuple with the two identifiers in sorted order.
        """
        return (min(a, b), max(a, b))

    def __repr__(self) -> str:
        return (
            f"SimNetwork(links={len(self._links)}, "
            f"failed={len(self._failed_links)}, "
            f"tsn={self._tsn_enabled})"
        )
