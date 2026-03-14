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

"""Utility scoring functions for multi-objective task placement.

All scores are normalised to the ``[0.0, 1.0]`` range and are designed to be
combined via :func:`compute_composite_score` using configurable weights.

Convention
----------
* **Latency** and **energy** scores are *lower-is-better* (0.0 = best).
* **Reliability** score is *higher-is-better* (1.0 = best).
* :func:`compute_composite_score` returns a *lower-is-better* value so that
  the scheduler can simply select ``argmin``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from src.compute.node import ComputeNode
    from src.network.topology import Topology
    from src.scada.state_store import StateStore
    from src.workload.task import Task


# ---------------------------------------------------------------------------
# Constants for normalisation bounds
# ---------------------------------------------------------------------------

_MAX_LATENCY_US: int = 100_000  # 100 ms upper bound for normalisation
_MAX_ENERGY_J: float = 1.0  # 1 Joule upper bound for normalisation
_MIN_RELIABILITY: float = 0.5  # floor below which reliability is 0.0


def compute_latency_score(
    task: "Task",
    node: "ComputeNode",
    topology: "Topology",
    state: "StateStore",
) -> float:
    """Compute a normalised latency score for placing *task* on *node*.

    The estimate accounts for:

    * **Network latency** -- hop-count-based approximation using the
      shortest path between the task's source node and the candidate node.
    * **Queuing delay** -- proportional to the node's current queue depth
      and CPU utilization.
    * **Execution time** -- WCET scaled by the node's processing speed
      factor for the task's type.

    Lower scores indicate lower estimated latency (better).

    Args:
        task: The task to be placed.
        node: The candidate compute node.
        topology: Network topology with pre-computed paths.
        state: Current system state store.

    Returns:
        Normalised score in ``[0.0, 1.0]`` where ``0.0`` is the best
        (lowest latency).
    """
    # -- network component ---------------------------------------------------
    network_latency_us: float = 0.0
    src_node = task.source_node_id
    dst_node = node.node_id
    if src_node and src_node != dst_node:
        try:
            path = topology.get_path(src_node, dst_node)
            num_hops = max(0, len(path) - 1)
            # Accumulate per-hop base latency from link attributes.
            hop_latency: float = 0.0
            for i in range(num_hops):
                link_data = topology.get_link(path[i], path[i + 1])
                if link_data is not None:
                    hop_latency += link_data.get("base_latency_us", 100.0)
                else:
                    hop_latency += 100.0  # fallback default
            # Transmission delay based on data size.
            total_data_bytes = task.data_size_kb * 1024
            link_data_first = topology.get_link(path[0], path[1]) if num_hops > 0 else None
            bandwidth_mbps = (
                link_data_first.get("bandwidth_mbps", 1000.0)
                if link_data_first is not None
                else 1000.0
            )
            tx_delay_us = (total_data_bytes * 8.0 / (bandwidth_mbps * 1e6)) * 1e6
            network_latency_us = hop_latency + tx_delay_us
        except Exception:
            # If path computation fails, assign a penalty.
            network_latency_us = _MAX_LATENCY_US * 0.5

    # -- queuing component ---------------------------------------------------
    node_state = state.get_node_state(node.node_id)
    queue_depth = node.queue_depth
    cpu_util = node.cpu_utilization
    # Simple M/G/1-inspired estimate: delay grows with utilization.
    rho = min(cpu_util, 0.99)
    queue_delay_us = queue_depth * (task.wcet_us / max(node.get_processing_speed(task.task_type), 0.1))
    if rho > 0.0:
        queue_delay_us *= 1.0 / (1.0 - rho)

    # -- execution component -------------------------------------------------
    speed_factor = max(node.get_processing_speed(task.task_type), 0.1)
    exec_time_us = task.wcet_us / speed_factor

    # -- total ---------------------------------------------------------------
    total_latency_us = network_latency_us + queue_delay_us + exec_time_us

    # Normalise to [0, 1].
    score = min(total_latency_us / _MAX_LATENCY_US, 1.0)
    return max(0.0, score)


def compute_energy_score(
    task: "Task",
    node: "ComputeNode",
    energy_model: Optional[Any] = None,
) -> float:
    """Compute a normalised energy-consumption score for a task-node pair.

    If an ``energy_model`` is provided and exposes an ``estimate_energy``
    method, that is used.  Otherwise a simplified analytical model estimates
    energy as:

        E = P_dynamic * T_exec + P_idle * T_exec

    where dynamic power scales linearly with CPU utilization.

    Lower scores indicate lower energy consumption (better).

    Args:
        task: The task to be placed.
        node: The candidate compute node.
        energy_model: Optional energy model object with an
            ``estimate_energy(task, node) -> float`` method.

    Returns:
        Normalised score in ``[0.0, 1.0]``.
    """
    if energy_model is not None and hasattr(energy_model, "estimate_energy"):
        energy_j: float = energy_model.estimate_energy(task, node)
        return min(max(energy_j / _MAX_ENERGY_J, 0.0), 1.0)

    # Simplified power model based on node tier.
    _IDLE_POWER: Dict[str, float] = {
        "edge": 5.0,
        "fog": 30.0,
        "cloud": 200.0,
    }
    _PEAK_POWER: Dict[str, float] = {
        "edge": 15.0,
        "fog": 150.0,
        "cloud": 800.0,
    }

    tier = node.node_type.value
    idle_w = _IDLE_POWER.get(tier, 30.0)
    peak_w = _PEAK_POWER.get(tier, 150.0)

    # Dynamic power proportional to current utilization.
    current_util = node.cpu_utilization
    dynamic_w = idle_w + (peak_w - idle_w) * min(current_util + 0.1, 1.0)

    # Execution time in seconds.
    speed_factor = max(node.get_processing_speed(task.task_type), 0.1)
    exec_time_s = (task.wcet_us / speed_factor) / 1e6

    energy_j = dynamic_w * exec_time_s
    return min(max(energy_j / _MAX_ENERGY_J, 0.0), 1.0)


def compute_reliability_score(
    node: "ComputeNode",
    failure_history: Optional[Dict[str, List[float]]] = None,
) -> float:
    """Compute a normalised reliability score for a node.

    Reliability is estimated from the node's failure history.  A node with
    fewer recent failures receives a higher score.

    Higher scores indicate higher reliability (better).

    Args:
        node: The candidate compute node.
        failure_history: Optional dictionary mapping node IDs to lists of
            failure timestamps (in seconds).  If ``None`` or the node has
            no recorded failures, maximum reliability (``1.0``) is returned.

    Returns:
        Normalised score in ``[0.0, 1.0]`` where ``1.0`` is most reliable.
    """
    from src.compute.node import NodeState

    # A failed or recovering node has zero reliability.
    if node.state in (NodeState.FAILED, NodeState.RECOVERING):
        return 0.0

    if failure_history is None or node.node_id not in failure_history:
        return 1.0

    failures = failure_history[node.node_id]
    num_failures = len(failures)
    if num_failures == 0:
        return 1.0

    # Exponential decay: each failure reduces reliability.
    # R = exp(-lambda * num_failures) where lambda = 0.3.
    decay_rate = 0.3
    raw_reliability = math.exp(-decay_rate * num_failures)
    # Clamp to [0, 1] with a floor.
    if raw_reliability < _MIN_RELIABILITY:
        return 0.0
    return min(max(raw_reliability, 0.0), 1.0)


def compute_composite_score(
    latency_s: float,
    energy_s: float,
    reliability_s: float,
    weights: Optional[Dict[str, float]] = None,
) -> float:
    """Compute a weighted composite score from individual objectives.

    The composite score is *lower-is-better*:

        score = w_l * latency_s + w_e * energy_s + w_r * (1 - reliability_s)

    where ``w_l``, ``w_e``, ``w_r`` are the objective weights.

    Args:
        latency_s: Normalised latency score in ``[0, 1]`` (lower is better).
        energy_s: Normalised energy score in ``[0, 1]`` (lower is better).
        reliability_s: Normalised reliability score in ``[0, 1]`` (higher is
            better).  Internally converted to ``1 - reliability_s`` so that
            the composite remains lower-is-better.
        weights: Optional dictionary with keys ``"latency"``, ``"energy"``,
            ``"reliability"`` mapping to float weights.  Defaults to
            ``{latency: 0.6, energy: 0.2, reliability: 0.2}``.

    Returns:
        Composite score in ``[0.0, 1.0]`` (lower is better).
    """
    if weights is None:
        weights = {"latency": 0.6, "energy": 0.2, "reliability": 0.2}

    w_l = weights.get("latency", 0.6)
    w_e = weights.get("energy", 0.2)
    w_r = weights.get("reliability", 0.2)

    # Normalise weights so they sum to 1.
    total_w = w_l + w_e + w_r
    if total_w > 0:
        w_l /= total_w
        w_e /= total_w
        w_r /= total_w

    # Invert reliability so lower is better.
    reliability_cost = 1.0 - reliability_s

    score = w_l * latency_s + w_e * energy_s + w_r * reliability_cost
    return min(max(score, 0.0), 1.0)


def compute_load_balance_index(node_utilizations: List[float]) -> float:
    """Compute a load-balance index as the max-to-average utilization ratio.

    A perfectly balanced system has an index of ``1.0``.  Higher values
    indicate worse imbalance.

    Args:
        node_utilizations: List of CPU utilization ratios (each in
            ``[0.0, 1.0]``) for every node in the system.

    Returns:
        Load-balance index ``>= 1.0``.  Returns ``1.0`` if the input list
        is empty or all utilizations are zero.
    """
    if not node_utilizations:
        return 1.0

    avg = sum(node_utilizations) / len(node_utilizations)
    if avg <= 0.0:
        return 1.0

    max_util = max(node_utilizations)
    return max_util / avg


def compute_deadline_feasibility(
    task: "Task",
    node: "ComputeNode",
    state: "StateStore",
) -> bool:
    """Determine whether a task can meet its deadline on a given node.

    The check estimates the total response time as queuing delay plus
    execution time and compares it against the task's remaining slack.

    Args:
        task: The task to evaluate.
        node: The candidate compute node.
        state: Current system state.

    Returns:
        ``True`` if the estimated completion time is within the task's
        absolute deadline, ``False`` otherwise.
    """
    # Estimate execution time.
    speed_factor = max(node.get_processing_speed(task.task_type), 0.1)
    exec_time_us = task.wcet_us / speed_factor

    # Estimate queue delay.
    rho = min(node.cpu_utilization, 0.99)
    queue_depth = node.queue_depth
    queue_delay_us = queue_depth * (task.wcet_us / max(speed_factor, 0.1))
    if rho > 0.0:
        queue_delay_us *= 1.0 / (1.0 - rho)

    total_estimated_us = exec_time_us + queue_delay_us

    # Remaining slack.
    node_state = state.get_node_state(node.node_id)
    current_time_us = 0
    if node_state is not None:
        current_time_us = node_state.get("timestamp_us", 0)

    absolute_deadline = task.arrival_time_us + task.deadline_us
    remaining_us = absolute_deadline - current_time_us

    return total_estimated_us <= remaining_us
