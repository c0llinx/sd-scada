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

"""IEEE 802.1Qbv time-aware shaper emulation.

Implements a Time-Aware Shaper (TAS) with configurable gate-control lists,
per-queue packet buffers, and guard-band enforcement for deterministic
Ethernet transmission scheduling.
"""

from __future__ import annotations

import collections
from typing import Any, Deque, Dict, List, Optional

import numpy as np


class TSNShaper:
    """Emulates an IEEE 802.1Qbv time-aware shaper for a single egress port.

    The shaper divides time into repeating *cycles* of ``cycle_time_us``
    microseconds.  Within each cycle a *gate control list* (GCL) defines
    time-slots during which specific priority queues are open or closed.
    A configurable *guard band* at the end of each slot prevents frame
    preemption by ensuring no new frame can start transmitting if it
    would overlap with the next slot boundary.

    Example::

        rng = numpy.random.default_rng(42)
        shaper = TSNShaper(
            cycle_time_us=1000,
            guard_band_us=50,
            num_queues=8,
            rng=rng,
        )
        shaper.configure_gate_schedule([
            {"start_offset_us": 0,   "duration_us": 400, "open_queues": [7, 6]},
            {"start_offset_us": 400, "duration_us": 300, "open_queues": [5, 4, 3]},
            {"start_offset_us": 700, "duration_us": 300, "open_queues": [2, 1, 0]},
        ])
        tx_time = shaper.enqueue({"id": "pkt_0", "size_bytes": 64}, queue_id=7, current_time_us=10)
    """

    def __init__(
        self,
        cycle_time_us: int,
        guard_band_us: int,
        num_queues: int,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        """Initialise the time-aware shaper.

        Args:
            cycle_time_us: Length of a single GCL cycle in microseconds.
            guard_band_us: Guard-band duration in microseconds appended
                to the end of each time-slot to prevent frame overlap.
            num_queues: Number of priority queues managed by this shaper.
            rng: A :class:`numpy.random.Generator` instance for any
                stochastic behaviour.  If ``None`` a fresh default
                generator is created.

        Raises:
            ValueError: If any parameter is out of its valid range.
        """
        if cycle_time_us <= 0:
            raise ValueError(f"cycle_time_us must be positive, got {cycle_time_us}")
        if guard_band_us < 0:
            raise ValueError(f"guard_band_us must be non-negative, got {guard_band_us}")
        if num_queues <= 0:
            raise ValueError(f"num_queues must be positive, got {num_queues}")

        self._cycle_time_us: int = cycle_time_us
        self._guard_band_us: int = guard_band_us
        self._num_queues: int = num_queues
        self._rng: np.random.Generator = rng if rng is not None else np.random.default_rng()

        # Gate Control List entries.  Each entry is a dict with keys:
        #   "start_offset_us": int  -- offset from cycle start
        #   "duration_us":     int  -- how long this slot lasts
        #   "open_queues":     List[int]  -- queue indices that are open
        self._gcl: List[Dict[str, Any]] = []

        # Per-queue packet buffers (FIFO).
        self._queues: List[Deque[Dict[str, Any]]] = [
            collections.deque() for _ in range(num_queues)
        ]

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    def configure_gate_schedule(self, schedule: List[Dict[str, Any]]) -> None:
        """Load a gate control list into the shaper.

        Each entry in *schedule* must contain:

        * ``"start_offset_us"`` (int) -- offset from cycle start.
        * ``"duration_us"`` (int) -- duration of the time-slot.
        * ``"open_queues"`` (List[int]) -- queue indices that are open
          during this slot.

        Entries are sorted by ``start_offset_us`` internally.

        Args:
            schedule: List of GCL entries.

        Raises:
            ValueError: If any entry references a queue index outside
                ``[0, num_queues)``, or if a slot exceeds the cycle time.
        """
        for entry in schedule:
            for qid in entry["open_queues"]:
                if qid < 0 or qid >= self._num_queues:
                    raise ValueError(
                        f"Queue index {qid} is outside the valid range "
                        f"[0, {self._num_queues})."
                    )
            end = entry["start_offset_us"] + entry["duration_us"]
            if end > self._cycle_time_us:
                raise ValueError(
                    f"Slot ending at offset {end} us exceeds cycle time "
                    f"{self._cycle_time_us} us."
                )

        self._gcl = sorted(schedule, key=lambda e: e["start_offset_us"])

    # ------------------------------------------------------------------
    # Gate state queries
    # ------------------------------------------------------------------

    def get_gate_state(self, current_time_us: int) -> List[bool]:
        """Return the open/closed state of every queue at a given time.

        Args:
            current_time_us: Current simulation time in microseconds.

        Returns:
            List of length ``num_queues`` where ``True`` means the queue's
            gate is open and ``False`` means closed.
        """
        states: List[bool] = [False] * self._num_queues

        if not self._gcl:
            # No schedule configured -- all gates open by default.
            return [True] * self._num_queues

        offset = current_time_us % self._cycle_time_us

        for entry in self._gcl:
            slot_start: int = entry["start_offset_us"]
            slot_end: int = slot_start + entry["duration_us"]
            # Effective end accounting for guard band.
            effective_end: int = slot_end - self._guard_band_us

            if slot_start <= offset < max(slot_start, effective_end):
                for qid in entry["open_queues"]:
                    states[qid] = True

        return states

    # ------------------------------------------------------------------
    # Enqueue / Dequeue
    # ------------------------------------------------------------------

    def enqueue(
        self,
        packet: Dict[str, Any],
        queue_id: int,
        current_time_us: int,
    ) -> int:
        """Buffer a packet and compute its scheduled transmission time.

        The packet is placed at the tail of the specified queue.  The
        shaper then determines the earliest time at which the queue's gate
        will be open, accounting for:

        * The current position within the GCL cycle.
        * Guard-band exclusion at the end of each slot.
        * Packets already buffered ahead of this one.

        Args:
            packet: Dictionary describing the packet.  Should contain at
                least ``"id"`` (str) and ``"size_bytes"`` (int).
            queue_id: Priority queue into which the packet is placed.
            current_time_us: Current simulation time in microseconds.

        Returns:
            Scheduled transmission time in microseconds.

        Raises:
            ValueError: If *queue_id* is outside ``[0, num_queues)``.
        """
        if queue_id < 0 or queue_id >= self._num_queues:
            raise ValueError(
                f"queue_id {queue_id} is outside [0, {self._num_queues})."
            )

        # Determine earliest open window.
        tx_time = self.get_next_window(queue_id, current_time_us)

        # Attach scheduling metadata and enqueue.
        enriched_packet: Dict[str, Any] = dict(packet)
        enriched_packet["_scheduled_tx_us"] = tx_time
        enriched_packet["_queue_id"] = queue_id
        self._queues[queue_id].append(enriched_packet)

        return tx_time

    def dequeue(self, current_time_us: int) -> Optional[Dict[str, Any]]:
        """Remove and return the highest-priority packet eligible for TX.

        Queues are scanned from highest index (highest priority) to lowest.
        The first queue that is currently open and has a packet whose
        scheduled TX time has arrived is dequeued.

        Args:
            current_time_us: Current simulation time in microseconds.

        Returns:
            The packet dictionary, or ``None`` if no packet is eligible.
        """
        gate_states = self.get_gate_state(current_time_us)

        # Scan from highest priority queue to lowest.
        for qid in range(self._num_queues - 1, -1, -1):
            if not gate_states[qid]:
                continue
            if not self._queues[qid]:
                continue
            head = self._queues[qid][0]
            if head.get("_scheduled_tx_us", 0) <= current_time_us:
                return self._queues[qid].popleft()

        return None

    # ------------------------------------------------------------------
    # Window computation
    # ------------------------------------------------------------------

    def get_next_window(self, queue_id: int, current_time_us: int) -> int:
        """Compute the next time at which *queue_id*'s gate is open.

        If the gate is already open the method returns *current_time_us*.
        Otherwise it scans forward through the GCL (wrapping around cycles)
        until a slot that includes *queue_id* is found.

        Args:
            queue_id: Priority queue index.
            current_time_us: Current simulation time in microseconds.

        Returns:
            Absolute simulation time in microseconds at which the next
            open window begins for the given queue.
        """
        if not self._gcl:
            # No schedule -- always open.
            return current_time_us

        cycle_start = (current_time_us // self._cycle_time_us) * self._cycle_time_us
        offset = current_time_us % self._cycle_time_us

        # Check current cycle first, then the next cycle.
        for cycle_delta in range(2):
            base = cycle_start + cycle_delta * self._cycle_time_us
            for entry in self._gcl:
                slot_start: int = entry["start_offset_us"]
                slot_end: int = slot_start + entry["duration_us"]
                effective_end: int = slot_end - self._guard_band_us

                if queue_id not in entry["open_queues"]:
                    continue

                if effective_end <= slot_start:
                    # Guard band consumes the entire slot -- skip.
                    continue

                absolute_start = base + slot_start
                absolute_effective_end = base + effective_end

                if current_time_us < absolute_start:
                    # Slot hasn't started yet -- return its start.
                    return absolute_start

                if current_time_us < absolute_effective_end:
                    # We are inside the open window right now.
                    return current_time_us

        # Fallback: return the start of the first matching slot in the
        # cycle after next (should not normally be reached with a valid GCL).
        fallback_base = cycle_start + 2 * self._cycle_time_us
        for entry in self._gcl:
            if queue_id in entry["open_queues"]:
                return fallback_base + entry["start_offset_us"]

        # No matching slot exists at all.
        return current_time_us

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def cycle_time_us(self) -> int:
        """GCL cycle duration in microseconds."""
        return self._cycle_time_us

    @property
    def guard_band_us(self) -> int:
        """Guard-band duration in microseconds."""
        return self._guard_band_us

    @property
    def num_queues(self) -> int:
        """Number of priority queues."""
        return self._num_queues
