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

"""Stochastic link performance model for latency, bandwidth, jitter, and loss.

Uses a :class:`numpy.random.Generator` for fully reproducible randomness so
that simulation runs can be deterministically replayed.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


class LinkModel:
    """Simulates the delay and loss characteristics of a single network link.

    The model decomposes total packet delay into:

    * **Transmission delay** -- time to serialise the packet onto the wire,
      determined by packet size and link bandwidth.
    * **Propagation delay** -- base latency plus a Gaussian jitter sample
      (clamped to non-negative values).

    Packet loss is modelled as an independent Bernoulli trial with a
    configurable loss probability.

    Example::

        rng = numpy.random.default_rng(seed=42)
        lm = LinkModel(
            bandwidth_mbps=1000.0,
            base_latency_us=50.0,
            jitter_std_us=5.0,
            loss_rate=0.001,
            rng=rng,
        )
        delay = lm.get_total_delay_us(packet_size_bytes=1500)
    """

    def __init__(
        self,
        bandwidth_mbps: float,
        base_latency_us: float,
        jitter_std_us: float,
        loss_rate: float,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        """Create a new link model.

        Args:
            bandwidth_mbps: Maximum link bandwidth in megabits per second.
            base_latency_us: Baseline one-way propagation latency in
                microseconds.
            jitter_std_us: Standard deviation of Gaussian jitter added to
                the base latency, in microseconds.
            loss_rate: Packet loss probability in ``[0.0, 1.0]``.
            rng: A :class:`numpy.random.Generator` instance for
                reproducibility.  If ``None`` a new default generator is
                created.

        Raises:
            ValueError: If any parameter is out of its valid range.
        """
        if bandwidth_mbps <= 0:
            raise ValueError(f"bandwidth_mbps must be positive, got {bandwidth_mbps}")
        if base_latency_us < 0:
            raise ValueError(f"base_latency_us must be non-negative, got {base_latency_us}")
        if jitter_std_us < 0:
            raise ValueError(f"jitter_std_us must be non-negative, got {jitter_std_us}")
        if not 0.0 <= loss_rate <= 1.0:
            raise ValueError(f"loss_rate must be in [0, 1], got {loss_rate}")

        self._bandwidth_mbps: float = bandwidth_mbps
        self._base_latency_us: float = base_latency_us
        self._jitter_std_us: float = jitter_std_us
        self._loss_rate: float = loss_rate
        self._rng: np.random.Generator = rng if rng is not None else np.random.default_rng()

        # Utilisation tracking.
        self._bytes_in_transit: int = 0
        self._capacity_bytes_per_us: float = (bandwidth_mbps * 1e6) / (8.0 * 1e6)
        # capacity_bytes_per_us = bandwidth in bytes per microsecond

    # ------------------------------------------------------------------
    # Delay computation
    # ------------------------------------------------------------------

    def get_transmission_delay_us(self, packet_size_bytes: int) -> int:
        """Compute the serialisation (transmission) delay for a packet.

        The delay is ``ceil(packet_size_bytes * 8 / bandwidth_bps * 1e6)``
        microseconds.

        Args:
            packet_size_bytes: Size of the packet in bytes.

        Returns:
            Transmission delay in whole microseconds (rounded up).
        """
        bandwidth_bps: float = self._bandwidth_mbps * 1e6
        delay_us: float = (packet_size_bytes * 8.0 / bandwidth_bps) * 1e6
        return int(np.ceil(delay_us))

    def get_propagation_delay_us(self) -> int:
        """Sample the propagation delay (base latency + jitter).

        Jitter is drawn from a Gaussian distribution with mean zero and
        standard deviation ``jitter_std_us``.  The total propagation delay is
        clamped to a minimum of zero.

        Returns:
            Propagation delay in whole microseconds (rounded, >= 0).
        """
        jitter: float = self._rng.normal(loc=0.0, scale=self._jitter_std_us)
        delay: float = max(0.0, self._base_latency_us + jitter)
        return int(round(delay))

    def get_total_delay_us(self, packet_size_bytes: int) -> int:
        """Compute the total one-way delay for a packet.

        Combines transmission delay and propagation delay (with sampled
        jitter).

        Args:
            packet_size_bytes: Size of the packet in bytes.

        Returns:
            Total delay in whole microseconds.
        """
        return (
            self.get_transmission_delay_us(packet_size_bytes)
            + self.get_propagation_delay_us()
        )

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def is_packet_lost(self) -> bool:
        """Determine whether a packet is lost via a Bernoulli trial.

        Returns:
            ``True`` if the packet should be considered lost.
        """
        if self._loss_rate <= 0.0:
            return False
        return bool(self._rng.random() < self._loss_rate)

    # ------------------------------------------------------------------
    # Utilisation
    # ------------------------------------------------------------------

    def get_utilization(self) -> float:
        """Return the current link utilisation ratio.

        The utilisation is computed as the ratio of in-transit bytes to the
        maximum capacity per microsecond.  The value is clamped to
        ``[0.0, 1.0]``.

        Returns:
            Link utilisation in ``[0.0, 1.0]``.
        """
        if self._capacity_bytes_per_us <= 0:
            return 0.0
        utilization = self._bytes_in_transit / max(self._capacity_bytes_per_us, 1e-12)
        return float(min(1.0, max(0.0, utilization)))

    def update_utilization(self, bytes_in_transit: int) -> None:
        """Set the current number of bytes in transit on the link.

        Args:
            bytes_in_transit: Non-negative count of bytes currently queued or
                being transmitted on this link.
        """
        self._bytes_in_transit = max(0, bytes_in_transit)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def bandwidth_mbps(self) -> float:
        """Link bandwidth in megabits per second."""
        return self._bandwidth_mbps

    @property
    def base_latency_us(self) -> float:
        """Baseline propagation latency in microseconds."""
        return self._base_latency_us

    @property
    def jitter_std_us(self) -> float:
        """Standard deviation of jitter in microseconds."""
        return self._jitter_std_us

    @property
    def loss_rate(self) -> float:
        """Packet loss probability."""
        return self._loss_rate
