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

"""Graph-based network topology model built on top of NetworkX.

Provides factory methods for common data-centre and industrial topologies
(fat-tree, mesh, ring, star, custom) and efficient all-pairs shortest-path
look-ups via Floyd-Warshall precomputation.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx


@dataclass
class Switch:
    """Represents a network switch in the topology.

    Attributes:
        id: Unique switch identifier (e.g. ``"edge_0"``).
        type: Role of the switch -- ``"edge"``, ``"agg"``, or ``"core"``.
        ports: Number of physical ports available on this switch.
        flow_table_ref: Optional reference key used to look up the
            :class:`FlowTable` managed by the SDN controller for this switch.
    """

    id: str
    type: str  # "edge" | "agg" | "core"
    ports: int = 48
    flow_table_ref: Optional[str] = None


@dataclass
class Link:
    """Represents a directional network link between two nodes.

    Attributes:
        src: Source node identifier.
        dst: Destination node identifier.
        bandwidth_mbps: Maximum link bandwidth in megabits per second.
        base_latency_us: Baseline one-way propagation latency in microseconds.
        jitter_std_us: Standard deviation of the latency jitter in
            microseconds (Gaussian model).
        loss_rate: Packet loss probability in the range ``[0.0, 1.0]``.
        utilization: Current link utilization ratio in ``[0.0, 1.0]``.
    """

    src: str
    dst: str
    bandwidth_mbps: float = 1000.0
    base_latency_us: float = 100.0
    jitter_std_us: float = 10.0
    loss_rate: float = 0.0
    utilization: float = 0.0


# Default link attributes applied when none are explicitly provided.
_DEFAULT_LINK_ATTRS: Dict[str, Any] = {
    "bandwidth_mbps": 1000.0,
    "base_latency_us": 100.0,
    "jitter_std_us": 10.0,
    "loss_rate": 0.0,
    "utilization": 0.0,
}


class Topology:
    """Graph-based network topology with multiple factory builders.

    The underlying representation is an undirected ``networkx.Graph``.  Each
    node carries a ``"role"`` attribute (``"switch"`` or ``"host"``) and,
    for switches, a :class:`Switch` dataclass accessible via the ``"switch"``
    attribute.  Each edge stores a :class:`Link` dataclass and exposes its
    scalar fields as edge attributes.

    Example::

        topo = Topology()
        topo.build_fat_tree(num_edge=4, num_agg=2, num_core=1)
        topo.precompute_paths()
        print(topo.get_path("edge_0", "edge_3"))
    """

    def __init__(self) -> None:
        """Initialise an empty topology."""
        self._graph: nx.Graph = nx.Graph()
        self._switches: Dict[str, Switch] = {}
        self._hosts: List[str] = []
        # All-pairs shortest-path cache produced by Floyd-Warshall.
        self._fw_predecessors: Optional[Dict[str, Dict[str, str]]] = None
        self._fw_distances: Optional[Dict[str, Dict[str, float]]] = None

    # ------------------------------------------------------------------
    # Builder helpers
    # ------------------------------------------------------------------

    def _add_switch(self, switch: Switch) -> None:
        """Add a switch node to the graph.

        Args:
            switch: The :class:`Switch` to register.
        """
        self._graph.add_node(switch.id, role="switch", switch=switch)
        self._switches[switch.id] = switch

    def _add_link(self, src: str, dst: str, attrs: Optional[Dict[str, Any]] = None) -> None:
        """Add an undirected link between *src* and *dst*.

        Args:
            src: Source node identifier.
            dst: Destination node identifier.
            attrs: Optional dictionary of link attributes.  Missing keys are
                filled from ``_DEFAULT_LINK_ATTRS``.
        """
        merged: Dict[str, Any] = dict(_DEFAULT_LINK_ATTRS)
        if attrs:
            merged.update(attrs)
        link = Link(src=src, dst=dst, **merged)
        self._graph.add_edge(src, dst, link=link, **merged)
        # Invalidate any cached Floyd-Warshall results.
        self._fw_predecessors = None
        self._fw_distances = None

    # ------------------------------------------------------------------
    # Topology builders
    # ------------------------------------------------------------------

    def build_fat_tree(self, num_edge: int, num_agg: int, num_core: int) -> None:
        """Build a three-tier fat-tree (Clos) topology.

        The generated topology contains three layers of switches:

        * **Core** switches -- fully connected to every aggregation switch.
        * **Aggregation** switches -- connected to every core switch and to a
          subset of edge switches (round-robin assignment).
        * **Edge** (leaf) switches.

        Args:
            num_edge: Number of edge (ToR) switches.
            num_agg: Number of aggregation switches.
            num_core: Number of core switches.
        """
        self._graph.clear()
        self._switches.clear()
        self._hosts.clear()

        # Create switches.
        for i in range(num_core):
            self._add_switch(Switch(id=f"core_{i}", type="core"))
        for i in range(num_agg):
            self._add_switch(Switch(id=f"agg_{i}", type="agg"))
        for i in range(num_edge):
            self._add_switch(Switch(id=f"edge_{i}", type="edge"))

        # Core <-> Aggregation (full mesh between layers).
        for c in range(num_core):
            for a in range(num_agg):
                self._add_link(f"core_{c}", f"agg_{a}")

        # Aggregation <-> Edge (round-robin striping).
        for e in range(num_edge):
            assigned_agg = e % num_agg
            self._add_link(f"agg_{assigned_agg}", f"edge_{e}")
            # Also connect to a second agg for redundancy when possible.
            second_agg = (e + 1) % num_agg
            if second_agg != assigned_agg:
                self._add_link(f"agg_{second_agg}", f"edge_{e}")

    def build_mesh(self, num_nodes: int) -> None:
        """Build a full-mesh topology of edge switches.

        Every switch is connected to every other switch.

        Args:
            num_nodes: Number of switches in the mesh.
        """
        self._graph.clear()
        self._switches.clear()
        self._hosts.clear()

        for i in range(num_nodes):
            self._add_switch(Switch(id=f"mesh_{i}", type="edge"))

        for i, j in itertools.combinations(range(num_nodes), 2):
            self._add_link(f"mesh_{i}", f"mesh_{j}")

    def build_ring(self, num_nodes: int) -> None:
        """Build a ring topology of edge switches.

        Switches are connected in a circular fashion so that each switch has
        exactly two neighbours.

        Args:
            num_nodes: Number of switches in the ring.  Must be at least 3.

        Raises:
            ValueError: If *num_nodes* is less than 3.
        """
        if num_nodes < 3:
            raise ValueError("A ring topology requires at least 3 nodes.")

        self._graph.clear()
        self._switches.clear()
        self._hosts.clear()

        for i in range(num_nodes):
            self._add_switch(Switch(id=f"ring_{i}", type="edge"))

        for i in range(num_nodes):
            self._add_link(f"ring_{i}", f"ring_{(i + 1) % num_nodes}")

    def build_star(self, num_nodes: int) -> None:
        """Build a star topology with one core and *num_nodes* edge switches.

        The central switch is labelled ``"star_core"``; the spokes are labelled
        ``"star_0"`` through ``"star_{num_nodes-1}"``.

        Args:
            num_nodes: Number of edge (spoke) switches.
        """
        self._graph.clear()
        self._switches.clear()
        self._hosts.clear()

        core = Switch(id="star_core", type="core")
        self._add_switch(core)

        for i in range(num_nodes):
            self._add_switch(Switch(id=f"star_{i}", type="edge"))
            self._add_link("star_core", f"star_{i}")

    def build_custom(self, edges: List[Tuple[str, str, Dict[str, Any]]]) -> None:
        """Build a topology from an explicit edge list.

        Each tuple ``(src, dst, attrs)`` creates a link.  Nodes referenced in
        the edge list that do not yet exist are automatically created as edge
        switches.

        Args:
            edges: List of ``(src, dst, attrs)`` tuples.
        """
        self._graph.clear()
        self._switches.clear()
        self._hosts.clear()

        for src, dst, attrs in edges:
            if src not in self._switches:
                self._add_switch(Switch(id=src, type="edge"))
            if dst not in self._switches:
                self._add_switch(Switch(id=dst, type="edge"))
            self._add_link(src, dst, attrs)

    # ------------------------------------------------------------------
    # Path computation
    # ------------------------------------------------------------------

    def precompute_paths(self) -> None:
        """Run Floyd-Warshall to cache all-pairs shortest paths.

        The results are stored internally and used by :meth:`get_path` and
        :meth:`get_all_paths` for fast look-ups.  The cache is automatically
        invalidated whenever a link is added or removed.
        """
        self._fw_predecessors, self._fw_distances = (
            nx.floyd_warshall_predecessor_and_distance(self._graph)
        )

    def get_path(self, src: str, dst: str) -> List[str]:
        """Return the shortest path between two nodes.

        If Floyd-Warshall results are cached they are used; otherwise the
        path is computed on the fly via Dijkstra.

        Args:
            src: Source node identifier.
            dst: Destination node identifier.

        Returns:
            Ordered list of node identifiers from *src* to *dst* inclusive.

        Raises:
            nx.NetworkXNoPath: If no path exists.
            nx.NodeNotFound: If *src* or *dst* is not in the graph.
        """
        if self._fw_predecessors is not None:
            return nx.reconstruct_path(src, dst, self._fw_predecessors)
        return nx.shortest_path(self._graph, src, dst)

    def get_all_paths(self, src: str, dst: str, k: int = 3) -> List[List[str]]:
        """Return up to *k* shortest simple paths between two nodes.

        Uses Yen's *k*-shortest simple paths algorithm provided by NetworkX.

        Args:
            src: Source node identifier.
            dst: Destination node identifier.
            k: Maximum number of paths to return.

        Returns:
            List of paths, each path being an ordered list of node identifiers.
        """
        paths: List[List[str]] = []
        for path in nx.shortest_simple_paths(self._graph, src, dst):
            paths.append(list(path))
            if len(paths) >= k:
                break
        return paths

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_neighbors(self, node_id: str) -> List[str]:
        """Return the list of neighbours for a given node.

        Args:
            node_id: Node whose neighbours are requested.

        Returns:
            List of neighbouring node identifiers.
        """
        return list(self._graph.neighbors(node_id))

    def get_link(self, src: str, dst: str) -> Optional[Dict[str, Any]]:
        """Return link attributes between *src* and *dst*.

        Args:
            src: One endpoint of the link.
            dst: Other endpoint of the link.

        Returns:
            Dictionary of link attributes, or ``None`` if the link does not
            exist.
        """
        if self._graph.has_edge(src, dst):
            return dict(self._graph.edges[src, dst])
        return None

    def get_switches(self) -> List[str]:
        """Return all switch identifiers in the topology.

        Returns:
            List of switch node identifiers.
        """
        return [
            n
            for n, d in self._graph.nodes(data=True)
            if d.get("role") == "switch"
        ]

    def get_hosts(self) -> List[str]:
        """Return all host identifiers in the topology.

        Returns:
            List of host node identifiers.
        """
        return list(self._hosts)

    def add_host(self, host_id: str, switch_id: str, link_attrs: Dict[str, Any]) -> None:
        """Attach a host to an existing switch.

        Args:
            host_id: Unique host identifier.
            switch_id: Switch to which the host is connected.
            link_attrs: Link attributes for the host-to-switch connection.

        Raises:
            KeyError: If *switch_id* is not present in the topology.
        """
        if switch_id not in self._switches:
            raise KeyError(f"Switch '{switch_id}' does not exist in the topology.")
        self._graph.add_node(host_id, role="host")
        self._hosts.append(host_id)
        self._add_link(host_id, switch_id, link_attrs)

    # ------------------------------------------------------------------
    # Internals exposed for the SDN controller
    # ------------------------------------------------------------------

    @property
    def graph(self) -> nx.Graph:
        """Direct access to the underlying NetworkX graph."""
        return self._graph

    @property
    def switches(self) -> Dict[str, Switch]:
        """Direct access to the switch registry."""
        return self._switches
