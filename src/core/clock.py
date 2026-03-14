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

"""Global logical and simulated wall-clock for the SD-SCADA simulator."""

from __future__ import annotations

import threading


class SimClock:
    """Thread-safe simulated clock providing both wall-clock time (in
    microseconds) and a monotonic logical tick counter.

    All time values are stored as 64-bit integers representing microseconds
    to avoid floating-point drift during long simulations.

    Usage::

        clock = SimClock()
        clock.advance(500)   # advance 500 us
        clock.tick()          # bump logical counter
        print(clock.now())    # 500
        print(clock.now_ms()) # 0.5
    """

    def __init__(self, start_time_us: int = 0) -> None:
        """Initialise the simulated clock.

        Parameters
        ----------
        start_time_us:
            Initial simulated time in microseconds (default ``0``).
        """
        self._lock = threading.Lock()
        self._current_time_us: int = start_time_us
        self._logical_tick: int = 0

    # -- properties ----------------------------------------------------------

    @property
    def current_time_us(self) -> int:
        """Return the current simulated time in microseconds."""
        with self._lock:
            return self._current_time_us

    @property
    def logical_tick(self) -> int:
        """Return the current monotonic logical tick counter."""
        with self._lock:
            return self._logical_tick

    # -- mutators ------------------------------------------------------------

    def advance(self, delta_us: int) -> None:
        """Advance the simulated wall-clock by *delta_us* microseconds.

        Parameters
        ----------
        delta_us:
            Non-negative number of microseconds to advance.

        Raises
        ------
        ValueError:
            If *delta_us* is negative.
        """
        if delta_us < 0:
            raise ValueError(
                f"Cannot advance clock by a negative delta ({delta_us} us)"
            )
        with self._lock:
            self._current_time_us += delta_us

    def tick(self) -> int:
        """Increment the logical tick counter and return the new value.

        Returns
        -------
        int:
            The logical tick value **after** incrementing.
        """
        with self._lock:
            self._logical_tick += 1
            return self._logical_tick

    # -- readers -------------------------------------------------------------

    def now(self) -> int:
        """Return the current simulated time in microseconds.

        This is a convenience alias for :pyattr:`current_time_us`.
        """
        with self._lock:
            return self._current_time_us

    def now_ms(self) -> float:
        """Return the current simulated time in **milliseconds** (float)."""
        with self._lock:
            return self._current_time_us / 1000.0

    # -- dunder --------------------------------------------------------------

    def __repr__(self) -> str:
        with self._lock:
            return (
                f"SimClock(current_time_us={self._current_time_us}, "
                f"logical_tick={self._logical_tick})"
            )
