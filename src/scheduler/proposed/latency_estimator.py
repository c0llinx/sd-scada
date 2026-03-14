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

"""Compositional end-to-end latency estimator for the SD-SCADA scheduler.

Decomposes task latency into six additive components:

    E2E = T_sense + T_network_up + T_queue + T_exec + T_network_down + T_actuate

Each component is modelled independently and can be queried via
:meth:`get_breakdown` for debugging or Pareto analysis.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from src.compute.node import ComputeNode
    from src.network.topology import Topology
    from src.scada.state_store import StateStore
    from src.workload.task import Task


# Default sensing / actuation overhead in microseconds.
_DEFAULT_SENSE_US: int = 20
_DEFAULT_ACTUATE_US: int = 10


class LatencyEstimator:
    """End-to-end latency estimator with per-component breakdown.

    The estimator uses the :class:`Topology` object to look up path
    lengths and link attributes for the network components, and an
    M/G/1-based queuing model for queue-delay estimation.

    Args:
        topology: Pre-built network topology with shortest paths.
        config: Dictionary with estimator parameters.  Expected keys
            (all optional):

            * ``sense_overhead_us`` (int): Fixed sensing overhead.
              Default ``20``.
            * ``actuate_overhead_us`` (int): Fixed actuation overhead.
              Default ``10``.

    Example:
        >>> est = LatencyEstimator(topology, config={})
        >>> latency_us = est.estimate(task, node, state)
        >>> breakdown = est.get_breakdown(task, node, state)
    """

    def __init__(
        self,
        topology: "Topology",
        config: Dict[str, Any],
    ) -> None:
        self._topology: "Topology" = topology
        self._sense_us: int = int(config.get("sense_overhead_us", _DEFAULT_SENSE_US))
        self._actuate_us: int = int(config.get("actuate_overhead_us", _DEFAULT_ACTUATE_US))

    # ------------------------------------------------------------------
    # Main estimation
    # ------------------------------------------------------------------

    def estimate(
        self,
        task: "Task",
        node: "ComputeNode",
        state: "StateStore",
    ) -> int:
        """Estimate the total end-to-end latency in microseconds.

        Components:
            1. T_sense -- fixed sensor overhead.
            2. T_network_up -- uplink from source to compute node.
            3. T_queue -- queuing delay at the compute node.
            4. T_exec -- execution time on the compute node.
            5. T_network_down -- downlink from compute node back to source.
            6. T_actuate -- fixed actuation overhead.

        Args:
            task: The task to estimate latency for.
            node: The candidate compute node.
            state: Current system state.

        Returns:
            Total estimated E2E latency in microseconds.
        """
        breakdown = self.get_breakdown(task, node, state)
        return sum(breakdown.values())

    # ------------------------------------------------------------------
    # Component models
    # ------------------------------------------------------------------

    def estimate_network_latency(
        self,
        src: str,
        dst: str,
        data_size_kb: int,
    ) -> int:
        """Estimate one-way network latency between two nodes.

        Accounts for per-hop propagation delay and serialisation delay
        based on data size and link bandwidth.

        Args:
            src: Source node identifier.
            dst: Destination node identifier.
            data_size_kb: Data payload size in kilobytes.

        Returns:
            Estimated network latency in microseconds.
        """
        if src == dst:
            return 0

        try:
            path = self._topology.get_path(src, dst)
        except Exception:
            # No path -- return a large penalty.
            return 50_000

        num_hops = max(0, len(path) - 1)
        if num_hops == 0:
            return 0

        total_propagation_us: float = 0.0
        min_bandwidth_mbps: float = float("inf")

        for i in range(num_hops):
            link_data = self._topology.get_link(path[i], path[i + 1])
            if link_data is not None:
                total_propagation_us += link_data.get("base_latency_us", 100.0)
                bw = link_data.get("bandwidth_mbps", 1000.0)
                min_bandwidth_mbps = min(min_bandwidth_mbps, bw)
            else:
                total_propagation_us += 100.0
                min_bandwidth_mbps = min(min_bandwidth_mbps, 1000.0)

        # Serialisation (transmission) delay at the bottleneck link.
        data_bytes = data_size_kb * 1024
        if min_bandwidth_mbps > 0:
            tx_delay_us = (data_bytes * 8.0 / (min_bandwidth_mbps * 1e6)) * 1e6
        else:
            tx_delay_us = 10_000.0

        return int(math.ceil(total_propagation_us + tx_delay_us))

    def estimate_queue_delay(
        self,
        node: "ComputeNode",
        state: "StateStore",
    ) -> int:
        """Estimate queuing delay at a compute node using an M/G/1 model.

        The M/G/1 mean waiting time approximation is:

            W = (rho * S) / (2 * (1 - rho)) * (1 + C_s^2)

        where rho is the server utilization, S is the mean service time,
        and C_s is the coefficient of variation of the service time (set
        to 0.5 for SCADA workloads).

        Args:
            node: The compute node.
            state: Current system state.

        Returns:
            Estimated queue delay in microseconds.
        """
        rho = min(node.cpu_utilization, 0.99)
        if rho <= 0.0:
            return 0

        # Approximate mean service time from WCET of an "average" task.
        avg_service_us: float = 500.0  # default
        node_state = state.get_node_state(node.node_id)
        if node_state is not None:
            # If state has an "avg_service_us" field, use it.
            avg_service_us = float(node_state.get("avg_service_us", 500.0))

        # Coefficient of variation for SCADA workloads.
        c_s_squared: float = 0.25  # C_s = 0.5

        # M/G/1 waiting time.
        w = (rho * avg_service_us) / (2.0 * (1.0 - rho)) * (1.0 + c_s_squared)
        return int(math.ceil(max(0.0, w)))

    def estimate_execution_time(
        self,
        task: "Task",
        node: "ComputeNode",
    ) -> int:
        """Estimate task execution time on a compute node.

        The execution time is the task's WCET scaled by the node's
        processing speed factor for the task type, with an additional
        contention factor based on queue depth.

        Args:
            task: The task to execute.
            node: The candidate compute node.

        Returns:
            Estimated execution time in microseconds.
        """
        speed_factor = max(node.get_processing_speed(task.task_type), 0.1)
        base_exec_us = task.wcet_us / speed_factor

        # Contention factor: each additional task adds a small penalty.
        contention = 1.0 + 0.02 * max(0, node.queue_depth - 1)
        exec_us = base_exec_us * contention

        return int(math.ceil(exec_us))

    def estimate_with_jitter(
        self,
        task: "Task",
        node: "ComputeNode",
        state: "StateStore",
        rng: np.random.Generator,
    ) -> int:
        """Estimate E2E latency with Gaussian jitter on network components.

        The jitter is added to both uplink and downlink network latency
        components.  All other components remain deterministic.

        Args:
            task: The task to estimate latency for.
            node: The candidate compute node.
            state: Current system state.
            rng: NumPy random generator for reproducibility.

        Returns:
            Estimated E2E latency in microseconds (with jitter).
        """
        breakdown = self.get_breakdown(task, node, state)

        # Add Gaussian jitter to network components.
        for key in ("t_network_up", "t_network_down"):
            base = breakdown.get(key, 0)
            if base > 0:
                # Jitter standard deviation is 10% of the base latency.
                jitter_std = max(1.0, base * 0.1)
                jitter = rng.normal(loc=0.0, scale=jitter_std)
                breakdown[key] = max(0, int(base + jitter))

        return sum(breakdown.values())

    # ------------------------------------------------------------------
    # Breakdown
    # ------------------------------------------------------------------

    def get_breakdown(
        self,
        task: "Task",
        node: "ComputeNode",
        state: "StateStore",
    ) -> Dict[str, int]:
        """Return a per-component latency breakdown.

        Args:
            task: The task.
            node: The candidate compute node.
            state: Current system state.

        Returns:
            Dictionary with keys:
            - ``"t_sense"`` -- sensing overhead.
            - ``"t_network_up"`` -- uplink network latency.
            - ``"t_queue"`` -- queuing delay.
            - ``"t_exec"`` -- execution time.
            - ``"t_network_down"`` -- downlink network latency.
            - ``"t_actuate"`` -- actuation overhead.
        """
        src = task.source_node_id if task.source_node_id else node.node_id

        t_sense = self._sense_us
        t_network_up = self.estimate_network_latency(
            src, node.node_id, task.data_size_kb
        )
        t_queue = self.estimate_queue_delay(node, state)
        t_exec = self.estimate_execution_time(task, node)
        # Response data is typically much smaller than request data.
        response_size_kb = max(1, task.data_size_kb // 10)
        t_network_down = self.estimate_network_latency(
            node.node_id, src, response_size_kb
        )
        t_actuate = self._actuate_us

        return {
            "t_sense": t_sense,
            "t_network_up": t_network_up,
            "t_queue": t_queue,
            "t_exec": t_exec,
            "t_network_down": t_network_down,
            "t_actuate": t_actuate,
        }

    def __repr__(self) -> str:
        return (
            f"LatencyEstimator(sense={self._sense_us}us, "
            f"actuate={self._actuate_us}us)"
        )
