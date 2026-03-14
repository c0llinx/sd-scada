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

"""Adaptive graph partitioning inspired by METIS multi-level algorithms.

Partitions the compute-node topology into balanced groups so that the
SD-SCADA scheduler can operate on smaller sub-problems and reduce
cross-partition communication.  The partitioning uses a three-phase
multilevel approach:

1. **Coarsening** -- Heavy-edge matching to reduce the graph size.
2. **Initial partitioning** -- Recursive bisection on the coarsened graph.
3. **Refinement** -- KL/FM-style boundary-node swaps to reduce edge cut
   while maintaining balance.

Re-partitioning is triggered adaptively when the load imbalance across
existing partitions exceeds a configurable threshold.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple, TYPE_CHECKING

import networkx as nx

if TYPE_CHECKING:
    from src.compute.node import ComputeNode
    from src.network.topology import Topology


class PartitionManager:
    """Adaptive multilevel graph partitioner for the SD-SCADA scheduler.

    Args:
        config: Dictionary with partitioner parameters.  Expected keys
            (all optional):

            * ``rebalance_threshold`` (float): Max load-imbalance ratio
              before re-partitioning.  Default ``0.2``.
            * ``max_partition_size`` (int): Maximum nodes per partition.
              Default ``50``.
            * ``edge_weight`` (str): Edge-weight strategy
              (``"communication_cost"`` or ``"uniform"``).
              Default ``"communication_cost"``.

    Example:
        >>> pm = PartitionManager({"rebalance_threshold": 0.2})
        >>> mapping = pm.partition(nodes, topology, node_loads)
        >>> pm.get_partition_for_node("edge_0")
        0
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        partitioner_cfg = config.get("partitioner", config)

        self._rebalance_threshold: float = float(
            partitioner_cfg.get("rebalance_threshold", 0.2)
        )
        self._max_partition_size: int = int(
            partitioner_cfg.get("max_partition_size", 50)
        )
        self._edge_weight_strategy: str = str(
            partitioner_cfg.get("edge_weight", "communication_cost")
        )

        # Current partition mapping: node_id -> partition_id.
        self._partition_map: Dict[str, int] = {}
        # Reverse map: partition_id -> set of node_ids.
        self._reverse_map: Dict[int, Set[str]] = defaultdict(set)
        # Number of partitions.
        self._num_partitions: int = 0
        # Last computed imbalance.
        self._last_imbalance: float = 0.0
        # Node list reference for accelerator constraints.
        self._nodes: List["ComputeNode"] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def partition(
        self,
        nodes: List["ComputeNode"],
        topology: "Topology",
        node_loads: Dict[str, float],
    ) -> Dict[str, int]:
        """Partition the node topology into balanced groups.

        Uses the three-phase multilevel algorithm (coarsen, initial
        partition, refine).

        Args:
            nodes: All compute nodes in the system.
            topology: Network topology with link attributes.
            node_loads: Dictionary of node_id -> current CPU utilization.

        Returns:
            Dictionary mapping each node_id to its assigned partition_id
            (zero-indexed integer).
        """
        self._nodes = nodes

        # Build a weighted graph from the topology.
        graph = self._build_weighted_graph(nodes, topology, node_loads)

        # Determine number of partitions.
        k = max(2, math.ceil(len(nodes) / self._max_partition_size))

        # Phase 1: Coarsening.
        coarsening_levels = self._coarsen(graph)

        # Phase 2: Initial partitioning on the coarsest graph.
        coarsest = coarsening_levels[-1] if coarsening_levels else graph
        initial_partition = self._initial_partition(coarsest, k)

        # Phase 3: Uncoarsen and refine.
        partition = self._uncoarsen_and_refine(
            coarsening_levels, initial_partition, k
        )

        # Map back to node IDs.
        self._partition_map.clear()
        self._reverse_map.clear()
        for node_idx, pid in partition.items():
            if node_idx < len(nodes):
                nid = nodes[node_idx].node_id
                self._partition_map[nid] = pid
                self._reverse_map[pid].add(nid)

        self._num_partitions = k

        # Enforce accelerator constraint: each partition must have at least
        # one node with a GPU/NPU/FPGA if any task might require it.
        self._enforce_accelerator_constraint(nodes)

        # Update imbalance.
        self._last_imbalance = self._compute_imbalance(node_loads)

        return dict(self._partition_map)

    def should_repartition(
        self, current_loads: Dict[str, float]
    ) -> bool:
        """Determine whether re-partitioning is needed.

        Compares the load imbalance across partitions against the
        threshold.

        Args:
            current_loads: node_id -> CPU utilization.

        Returns:
            ``True`` if the imbalance exceeds the threshold.
        """
        if not self._partition_map:
            return True
        imbalance = self._compute_imbalance(current_loads)
        self._last_imbalance = imbalance
        return imbalance > self._rebalance_threshold

    def get_partition_for_node(self, node_id: str) -> int:
        """Return the partition ID for a given node.

        Args:
            node_id: Identifier of the compute node.

        Returns:
            Integer partition ID.

        Raises:
            KeyError: If the node has not been partitioned.
        """
        if node_id not in self._partition_map:
            raise KeyError(
                f"Node '{node_id}' is not in any partition."
            )
        return self._partition_map[node_id]

    def get_nodes_in_partition(self, partition_id: int) -> List[str]:
        """Return all node IDs assigned to a partition.

        Args:
            partition_id: Integer partition identifier.

        Returns:
            List of node IDs in the partition.  Empty if the partition ID
            is unknown.
        """
        return list(self._reverse_map.get(partition_id, set()))

    def get_imbalance(self) -> float:
        """Return the last computed load imbalance ratio.

        Returns:
            Imbalance value ``>= 0.0``.  A value of ``0.0`` indicates
            perfect balance.
        """
        return self._last_imbalance

    def get_num_partitions(self) -> int:
        """Return the number of partitions.

        Returns:
            Number of partitions (``>= 0``).
        """
        return self._num_partitions

    # ------------------------------------------------------------------
    # Phase 1: Coarsening (heavy-edge matching)
    # ------------------------------------------------------------------

    def _coarsen(
        self, graph: nx.Graph
    ) -> List[Tuple[nx.Graph, Dict[int, List[int]]]]:
        """Coarsen the graph through repeated heavy-edge matching.

        At each level, pairs of adjacent nodes connected by the heaviest
        edge are merged into super-nodes.

        Args:
            graph: The input weighted graph.

        Returns:
            List of ``(coarsened_graph, merge_map)`` tuples from finest to
            coarsest.  ``merge_map`` maps super-node indices in the
            coarsened graph to the set of original-graph node indices they
            contain.
        """
        levels: List[Tuple[nx.Graph, Dict[int, List[int]]]] = []
        current = graph.copy()
        # Track which original nodes each super-node represents.
        current_membership: Dict[int, List[int]] = {
            n: [n] for n in current.nodes()
        }

        min_graph_size = max(10, len(graph) // 8)

        while len(current) > min_graph_size:
            coarsened, merge_map = self._heavy_edge_matching(
                current, current_membership
            )
            if len(coarsened) >= len(current):
                break  # No further coarsening possible.
            levels.append((coarsened, merge_map))
            current = coarsened
            current_membership = merge_map

        return levels

    def _heavy_edge_matching(
        self,
        graph: nx.Graph,
        membership: Dict[int, List[int]],
    ) -> Tuple[nx.Graph, Dict[int, List[int]]]:
        """Perform one round of heavy-edge matching coarsening.

        Args:
            graph: Current-level graph.
            membership: Maps each node to the set of original nodes it
                represents.

        Returns:
            Tuple of (coarsened graph, new membership map).
        """
        matched: Set[int] = set()
        merge_pairs: List[Tuple[int, int]] = []
        node_list = sorted(graph.nodes())

        # Sort edges by weight descending for heavy-edge preference.
        edges_sorted = sorted(
            graph.edges(data=True),
            key=lambda e: e[2].get("weight", 1.0),
            reverse=True,
        )

        for u, v, _ in edges_sorted:
            if u not in matched and v not in matched:
                merge_pairs.append((u, v))
                matched.add(u)
                matched.add(v)

        # Build coarsened graph.
        new_graph = nx.Graph()
        new_membership: Dict[int, List[int]] = {}
        old_to_new: Dict[int, int] = {}
        new_idx = 0

        # Merged pairs.
        for u, v in merge_pairs:
            old_to_new[u] = new_idx
            old_to_new[v] = new_idx
            new_membership[new_idx] = membership[u] + membership[v]
            combined_weight = (
                graph.nodes[u].get("weight", 1.0)
                + graph.nodes[v].get("weight", 1.0)
            )
            new_graph.add_node(new_idx, weight=combined_weight)
            new_idx += 1

        # Unmatched singletons.
        for n in node_list:
            if n not in matched:
                old_to_new[n] = new_idx
                new_membership[new_idx] = membership[n]
                new_graph.add_node(
                    new_idx, weight=graph.nodes[n].get("weight", 1.0)
                )
                new_idx += 1

        # Re-wire edges.
        for u, v, data in graph.edges(data=True):
            nu = old_to_new[u]
            nv = old_to_new[v]
            if nu == nv:
                continue  # Internal edge of a merged node.
            w = data.get("weight", 1.0)
            if new_graph.has_edge(nu, nv):
                new_graph[nu][nv]["weight"] += w
            else:
                new_graph.add_edge(nu, nv, weight=w)

        return new_graph, new_membership

    # ------------------------------------------------------------------
    # Phase 2: Initial partitioning (recursive bisection)
    # ------------------------------------------------------------------

    def _initial_partition(
        self, graph: nx.Graph, k: int
    ) -> Dict[int, int]:
        """Partition a (coarsened) graph into *k* parts via recursive bisection.

        Uses a greedy BFS-based bisection at each level.

        Args:
            graph: The coarsened graph to partition.
            k: Target number of partitions.

        Returns:
            Dictionary mapping node indices to partition IDs.
        """
        nodes = list(graph.nodes())
        if k <= 1 or len(nodes) <= 1:
            return {n: 0 for n in nodes}

        # Bisect.
        left, right = self._bisect(graph, nodes)

        # Recursively partition each half.
        k_left = k // 2
        k_right = k - k_left

        left_graph = graph.subgraph(left).copy()
        right_graph = graph.subgraph(right).copy()

        left_partition = self._initial_partition(left_graph, k_left)
        right_partition = self._initial_partition(right_graph, k_right)

        # Merge with offset.
        result: Dict[int, int] = {}
        for n, pid in left_partition.items():
            result[n] = pid
        for n, pid in right_partition.items():
            result[n] = pid + k_left

        return result

    def _bisect(
        self, graph: nx.Graph, nodes: List[int]
    ) -> Tuple[List[int], List[int]]:
        """Split *nodes* into two roughly equal halves by BFS from the
        node with minimum degree.

        Args:
            graph: The graph.
            nodes: Node indices to bisect.

        Returns:
            Tuple of two node lists ``(left, right)``.
        """
        if len(nodes) <= 1:
            return nodes, []

        # Start BFS from the node with the smallest degree.
        start = min(nodes, key=lambda n: graph.degree(n))
        visited: List[int] = []
        queue = [start]
        seen: Set[int] = {start}
        node_set = set(nodes)

        while queue and len(visited) < len(nodes) // 2:
            current = queue.pop(0)
            visited.append(current)
            for neighbor in graph.neighbors(current):
                if neighbor in node_set and neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)

        left = visited
        right = [n for n in nodes if n not in set(left)]
        return left, right

    # ------------------------------------------------------------------
    # Phase 3: Uncoarsening and refinement
    # ------------------------------------------------------------------

    def _uncoarsen_and_refine(
        self,
        levels: List[Tuple[nx.Graph, Dict[int, List[int]]]],
        partition: Dict[int, int],
        k: int,
    ) -> Dict[int, int]:
        """Project the partition back through coarsening levels with refinement.

        At each level, the partition is projected to the finer graph and
        then improved via KL/FM-style boundary swaps.

        Args:
            levels: Coarsening levels from :meth:`_coarsen`.
            partition: Partition of the coarsest graph.
            k: Number of partitions.

        Returns:
            Refined partition mapping original node indices to partition IDs.
        """
        if not levels:
            return partition

        current_partition = partition

        # Walk backwards through levels (coarsest to finest).
        for i in range(len(levels) - 1, -1, -1):
            coarsened_graph, merge_map = levels[i]

            # Project partition to finer level.
            projected: Dict[int, int] = {}
            for super_node, members in merge_map.items():
                pid = current_partition.get(super_node, 0)
                for orig_node in members:
                    projected[orig_node] = pid

            # Refine.
            if i > 0:
                finer_graph = levels[i - 1][0]
            else:
                # The finest level; refine in-place.
                finer_graph = coarsened_graph

            current_partition = self._refine(projected, finer_graph, k)

        return current_partition

    def _refine(
        self,
        partition: Dict[int, int],
        graph: nx.Graph,
        k: int,
    ) -> Dict[int, int]:
        """KL/FM-style refinement: swap boundary nodes to reduce edge cut.

        Performs up to ``max_passes`` passes over boundary nodes, accepting
        swaps that reduce the edge cut while maintaining balance (no
        partition exceeds ``1.5 * avg_size``).

        Args:
            partition: Current partition mapping.
            graph: The graph at this refinement level.
            k: Number of partitions.

        Returns:
            Improved partition mapping.
        """
        result = dict(partition)
        max_passes = 10
        node_list = list(graph.nodes())

        if not node_list or k < 2:
            return result

        avg_size = max(len(node_list) / k, 1.0)
        max_part_size = int(avg_size * 1.5) + 1

        for _ in range(max_passes):
            improved = False
            for node in node_list:
                if node not in result:
                    continue
                current_pid = result[node]

                # Count edges to each partition.
                neighbor_pids: Dict[int, float] = defaultdict(float)
                for neighbor in graph.neighbors(node):
                    if neighbor in result:
                        w = graph[node][neighbor].get("weight", 1.0)
                        neighbor_pids[result[neighbor]] += w

                # Find the best alternative partition.
                best_pid = current_pid
                best_gain = 0.0
                internal_edges = neighbor_pids.get(current_pid, 0.0)

                for pid, external_edges in neighbor_pids.items():
                    if pid == current_pid:
                        continue
                    gain = external_edges - internal_edges
                    # Check balance constraint.
                    target_size = sum(
                        1 for v in result.values() if v == pid
                    )
                    if target_size >= max_part_size:
                        continue
                    if gain > best_gain:
                        best_gain = gain
                        best_pid = pid

                if best_pid != current_pid and best_gain > 0:
                    result[node] = best_pid
                    improved = True

            if not improved:
                break

        return result

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _build_weighted_graph(
        self,
        nodes: List["ComputeNode"],
        topology: "Topology",
        node_loads: Dict[str, float],
    ) -> nx.Graph:
        """Build a node-indexed weighted graph from the topology.

        Node weights represent current load.  Edge weights represent
        communication cost (inverse of link bandwidth).

        Args:
            nodes: Compute nodes.
            topology: Network topology.
            node_loads: node_id -> utilization.

        Returns:
            A NetworkX graph with integer node indices.
        """
        graph = nx.Graph()
        node_id_to_idx: Dict[str, int] = {}

        for idx, node in enumerate(nodes):
            node_id_to_idx[node.node_id] = idx
            weight = node_loads.get(node.node_id, 0.0) + 0.01
            graph.add_node(idx, weight=weight, node_id=node.node_id)

        # Add edges based on topology connectivity (nodes sharing switches).
        topo_graph = topology.graph
        for i, ni in enumerate(nodes):
            for j, nj in enumerate(nodes):
                if j <= i:
                    continue
                # Check if nodes share a common switch or are neighbours in
                # the topology.
                try:
                    path = topology.get_path(ni.node_id, nj.node_id)
                    num_hops = len(path) - 1
                    if num_hops <= 0:
                        continue
                    if self._edge_weight_strategy == "communication_cost":
                        # Higher weight = more communication = should stay
                        # in the same partition.
                        weight = 1.0 / num_hops
                    else:
                        weight = 1.0
                    graph.add_edge(i, j, weight=weight)
                except Exception:
                    # Nodes may not be directly in the topology graph
                    # (e.g. hosts vs switches). Connect all nodes with
                    # uniform weight as fallback.
                    pass

        # If the graph is disconnected, add weak edges to connect components.
        if not nx.is_connected(graph) and len(graph) > 1:
            components = list(nx.connected_components(graph))
            for ci in range(len(components) - 1):
                n1 = min(components[ci])
                n2 = min(components[ci + 1])
                graph.add_edge(n1, n2, weight=0.01)

        return graph

    def _compute_imbalance(
        self, node_loads: Dict[str, float]
    ) -> float:
        """Compute load imbalance across partitions.

        Imbalance is defined as ``(max_load - avg_load) / avg_load`` where
        partition load is the sum of node loads in the partition.

        Args:
            node_loads: node_id -> utilization.

        Returns:
            Imbalance ratio ``>= 0.0``.
        """
        if not self._reverse_map:
            return 0.0

        partition_loads: List[float] = []
        for pid, node_ids in self._reverse_map.items():
            total = sum(node_loads.get(nid, 0.0) for nid in node_ids)
            partition_loads.append(total)

        if not partition_loads:
            return 0.0

        avg_load = sum(partition_loads) / len(partition_loads)
        if avg_load <= 0.0:
            return 0.0

        max_load = max(partition_loads)
        return (max_load - avg_load) / avg_load

    def _enforce_accelerator_constraint(
        self, nodes: List["ComputeNode"]
    ) -> None:
        """Ensure each partition has at least one node with an accelerator.

        If a partition lacks any accelerator-equipped node, the method
        swaps one in from the partition that has the most accelerator nodes.

        Args:
            nodes: All compute nodes.
        """
        from src.compute.node import AcceleratorType

        node_map: Dict[str, "ComputeNode"] = {n.node_id: n for n in nodes}

        # Find partitions without accelerators.
        for pid in list(self._reverse_map.keys()):
            members = self._reverse_map[pid]
            has_accel = any(
                node_map[nid].accelerator != AcceleratorType.NONE
                for nid in members
                if nid in node_map
            )
            if has_accel or not members:
                continue

            # Find a partition with excess accelerator nodes.
            for donor_pid in self._reverse_map:
                if donor_pid == pid:
                    continue
                donor_members = self._reverse_map[donor_pid]
                accel_nodes = [
                    nid
                    for nid in donor_members
                    if nid in node_map
                    and node_map[nid].accelerator != AcceleratorType.NONE
                ]
                if len(accel_nodes) > 1:
                    # Swap the first excess accelerator node.
                    swap_node = accel_nodes[0]
                    self._reverse_map[donor_pid].discard(swap_node)
                    self._reverse_map[pid].add(swap_node)
                    self._partition_map[swap_node] = pid
                    break

    def __repr__(self) -> str:
        return (
            f"PartitionManager(k={self._num_partitions}, "
            f"threshold={self._rebalance_threshold}, "
            f"imbalance={self._last_imbalance:.3f})"
        )
