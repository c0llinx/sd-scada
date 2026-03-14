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

"""CPU, memory, and accelerator utilization tracker for compute nodes.

Uses a fixed-size numpy circular buffer for efficient storage of time-series
utilization samples.  Each sample records CPU, GPU, and memory utilization
along with the timestamp at which the sample was taken.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from src.compute.node import ComputeNode


# Column indices in the sample buffer.
_COL_TIMESTAMP = 0
_COL_CPU = 1
_COL_GPU = 2
_COL_MEMORY = 3
_NUM_COLS = 4


class ResourceMonitor:
    """Real-time resource utilization tracker for a single compute node.

    Samples are stored in a fixed-capacity numpy circular buffer so that
    memory usage is bounded regardless of simulation length.  The monitor
    exposes methods for querying the latest sample, recent history, rolling
    averages, and peak utilization over configurable time windows.

    Args:
        node: The :class:`ComputeNode` to monitor.
        sampling_interval_us: Minimum interval in microseconds between
            successive samples.  Callers should invoke :meth:`sample` at
            this cadence.
        buffer_capacity: Maximum number of samples retained in the circular
            buffer.  Older samples are silently overwritten.

    Example:
        >>> from src.compute.node import ComputeNode, NodeType, AcceleratorType
        >>> node = ComputeNode(
        ...     node_id="edge_0",
        ...     node_type=NodeType.EDGE,
        ...     cpu_cores=4,
        ...     cpu_freq_ghz=2.0,
        ...     memory_gb=8.0,
        ...     accelerator=AcceleratorType.NONE,
        ... )
        >>> mon = ResourceMonitor(node, sampling_interval_us=1000)
        >>> _ = mon.sample(timestamp_us=0)
        >>> mon.get_current()["cpu"]
        0.0
    """

    def __init__(
        self,
        node: ComputeNode,
        sampling_interval_us: int = 1000,
        buffer_capacity: int = 10000,
    ) -> None:
        self._node: ComputeNode = node
        self._sampling_interval_us: int = sampling_interval_us
        self._capacity: int = buffer_capacity

        # Circular buffer: each row is [timestamp_us, cpu, gpu, memory].
        self._buffer: np.ndarray = np.zeros(
            (buffer_capacity, _NUM_COLS), dtype=np.float64,
        )
        self._count: int = 0  # total samples ever written
        self._head: int = 0   # next write position

    # -- sampling ----------------------------------------------------------

    def sample(self, timestamp_us: int = 0) -> Dict[str, float]:
        """Take a utilization snapshot and store it in the circular buffer.

        Args:
            timestamp_us: Current simulation time in microseconds.  If ``0``
                and previous samples exist the timestamp is auto-incremented
                by the sampling interval.

        Returns:
            Dictionary with keys ``"cpu"``, ``"gpu"``, ``"memory"`` holding
            utilization ratios in ``[0.0, 1.0]``.
        """
        if timestamp_us == 0 and self._count > 0:
            last_idx = (self._head - 1) % self._capacity
            timestamp_us = int(
                self._buffer[last_idx, _COL_TIMESTAMP]
            ) + self._sampling_interval_us

        cpu = self._node.cpu_utilization
        gpu = self._node.gpu_utilization
        memory = self._node.memory_utilization

        self._buffer[self._head, _COL_TIMESTAMP] = timestamp_us
        self._buffer[self._head, _COL_CPU] = cpu
        self._buffer[self._head, _COL_GPU] = gpu
        self._buffer[self._head, _COL_MEMORY] = memory

        self._head = (self._head + 1) % self._capacity
        self._count += 1

        return {"cpu": cpu, "gpu": gpu, "memory": memory}

    # -- queries -----------------------------------------------------------

    def get_current(self) -> Dict[str, float]:
        """Return the most recent utilization sample.

        Returns:
            Dictionary with keys ``"cpu"``, ``"gpu"``, ``"memory"``.
            If no samples have been taken, all values are ``0.0``.
        """
        if self._count == 0:
            return {"cpu": 0.0, "gpu": 0.0, "memory": 0.0}
        idx = (self._head - 1) % self._capacity
        return {
            "cpu": float(self._buffer[idx, _COL_CPU]),
            "gpu": float(self._buffer[idx, _COL_GPU]),
            "memory": float(self._buffer[idx, _COL_MEMORY]),
        }

    def get_history(self, window_size: int = 100) -> np.ndarray:
        """Return the most recent utilization samples as a numpy array.

        Args:
            window_size: Maximum number of samples to return.

        Returns:
            2-D numpy array of shape ``(n, 4)`` where *n* is
            ``min(window_size, total_samples)`` and columns are
            ``[timestamp_us, cpu, gpu, memory]``.  Rows are ordered
            oldest-first.
        """
        n = min(window_size, self._count, self._capacity)
        if n == 0:
            return np.empty((0, _NUM_COLS), dtype=np.float64)

        indices = [
            (self._head - n + i) % self._capacity for i in range(n)
        ]
        return self._buffer[indices].copy()

    def get_average(self, window_us: int) -> Dict[str, float]:
        """Return average utilization over a time window.

        Args:
            window_us: Duration of the look-back window in microseconds.

        Returns:
            Dictionary with mean ``"cpu"``, ``"gpu"``, and ``"memory"``
            utilization over the window.  Returns ``0.0`` for all metrics
            if no samples fall within the window.
        """
        subset = self._get_window(window_us)
        if subset.shape[0] == 0:
            return {"cpu": 0.0, "gpu": 0.0, "memory": 0.0}
        return {
            "cpu": float(np.mean(subset[:, _COL_CPU])),
            "gpu": float(np.mean(subset[:, _COL_GPU])),
            "memory": float(np.mean(subset[:, _COL_MEMORY])),
        }

    def get_peak(self, window_us: int) -> Dict[str, float]:
        """Return peak utilization over a time window.

        Args:
            window_us: Duration of the look-back window in microseconds.

        Returns:
            Dictionary with peak ``"cpu"``, ``"gpu"``, and ``"memory"``
            utilization over the window.  Returns ``0.0`` for all metrics
            if no samples fall within the window.
        """
        subset = self._get_window(window_us)
        if subset.shape[0] == 0:
            return {"cpu": 0.0, "gpu": 0.0, "memory": 0.0}
        return {
            "cpu": float(np.max(subset[:, _COL_CPU])),
            "gpu": float(np.max(subset[:, _COL_GPU])),
            "memory": float(np.max(subset[:, _COL_MEMORY])),
        }

    # -- internals ---------------------------------------------------------

    def _get_window(self, window_us: int) -> np.ndarray:
        """Return buffer rows whose timestamps fall within the last
        *window_us* microseconds relative to the most recent sample.

        Args:
            window_us: Duration of the look-back window in microseconds.

        Returns:
            2-D numpy array of shape ``(n, 4)``.
        """
        if self._count == 0:
            return np.empty((0, _NUM_COLS), dtype=np.float64)

        last_idx = (self._head - 1) % self._capacity
        latest_ts = self._buffer[last_idx, _COL_TIMESTAMP]
        cutoff = latest_ts - window_us

        n = min(self._count, self._capacity)
        indices = [(self._head - n + i) % self._capacity for i in range(n)]
        rows = self._buffer[indices]

        mask = rows[:, _COL_TIMESTAMP] >= cutoff
        return rows[mask]

    def __repr__(self) -> str:
        total = min(self._count, self._capacity)
        return (
            f"ResourceMonitor(node={self._node.node_id!r}, "
            f"samples={total}/{self._capacity})"
        )
