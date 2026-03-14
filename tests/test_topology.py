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

"""Tests for the network topology module.

Covers fat-tree, mesh, ring, and star topology builders as well as path
computation (shortest path, k-shortest paths, Floyd-Warshall precomputation)
and host attachment.
"""

from __future__ import annotations

import itertools

import pytest

from src.network.topology import Topology, Switch, Link


# ---------------------------------------------------------------------------
# Fat-tree topology
# ---------------------------------------------------------------------------


class TestBuildFatTree:
    """Tests for ``Topology.build_fat_tree``."""

    def test_build_fat_tree(self, sample_topology: Topology) -> None:
        """Verify correct number of switches and links in a 4/2/1 fat-tree.

        The fat-tree with 4 edge, 2 agg, 1 core should produce:
        - 7 total switches (4 edge + 2 agg + 1 core)
        - Core<->Agg: 1*2 = 2 links
        - Agg<->Edge: each edge connects to 2 agg switches = 8 links,
          but since edge % num_agg and (edge+1) % num_agg may overlap,
          the actual count depends on round-robin striping.
        """
        switches = sample_topology.get_switches()
        assert len(switches) == 7, f"Expected 7 switches, got {len(switches)}"

        # Verify switch types present
        graph = sample_topology.graph
        core_switches = [
            n for n, d in graph.nodes(data=True)
            if d.get("role") == "switch" and d["switch"].type == "core"
        ]
        agg_switches = [
            n for n, d in graph.nodes(data=True)
            if d.get("role") == "switch" and d["switch"].type == "agg"
        ]
        edge_switches = [
            n for n, d in graph.nodes(data=True)
            if d.get("role") == "switch" and d["switch"].type == "edge"
        ]
        assert len(core_switches) == 1
        assert len(agg_switches) == 2
        assert len(edge_switches) == 4

        # There must be at least 2 (core<->agg) + 4 (agg<->edge) links
        num_edges = graph.number_of_edges()
        assert num_edges >= 6, f"Expected at least 6 links, got {num_edges}"

    def test_fat_tree_connectivity(self) -> None:
        """Every edge switch must be reachable from every other edge switch."""
        topo = Topology()
        topo.build_fat_tree(num_edge=4, num_agg=2, num_core=1)
        edge_ids = [f"edge_{i}" for i in range(4)]
        for src, dst in itertools.combinations(edge_ids, 2):
            path = topo.get_path(src, dst)
            assert len(path) >= 2, f"No path between {src} and {dst}"


# ---------------------------------------------------------------------------
# Mesh topology
# ---------------------------------------------------------------------------


class TestBuildMesh:
    """Tests for ``Topology.build_mesh``."""

    def test_build_mesh(self) -> None:
        """Verify full connectivity in a 5-node mesh.

        A full mesh of 5 nodes should have C(5,2) = 10 edges and every
        pair of nodes must be directly connected.
        """
        topo = Topology()
        topo.build_mesh(num_nodes=5)

        switches = topo.get_switches()
        assert len(switches) == 5

        expected_edges = 5 * 4 // 2  # C(5,2) = 10
        assert topo.graph.number_of_edges() == expected_edges

        # Every pair is directly connected
        for i, j in itertools.combinations(range(5), 2):
            neighbors = topo.get_neighbors(f"mesh_{i}")
            assert f"mesh_{j}" in neighbors, (
                f"mesh_{i} should be directly connected to mesh_{j}"
            )

    def test_mesh_path_length_one(self) -> None:
        """In a full mesh, the shortest path between any two nodes is direct."""
        topo = Topology()
        topo.build_mesh(num_nodes=4)
        path = topo.get_path("mesh_0", "mesh_3")
        assert len(path) == 2, "Direct connection expected in full mesh"


# ---------------------------------------------------------------------------
# Ring topology
# ---------------------------------------------------------------------------


class TestBuildRing:
    """Tests for ``Topology.build_ring``."""

    def test_build_ring(self) -> None:
        """Verify ring structure: each node has exactly 2 neighbors.

        A ring of 6 nodes should have exactly 6 edges and every node
        should have degree 2.
        """
        topo = Topology()
        topo.build_ring(num_nodes=6)

        switches = topo.get_switches()
        assert len(switches) == 6
        assert topo.graph.number_of_edges() == 6

        for i in range(6):
            neighbors = topo.get_neighbors(f"ring_{i}")
            assert len(neighbors) == 2, (
                f"ring_{i} should have exactly 2 neighbors, got {len(neighbors)}"
            )

    def test_ring_wrap_around(self) -> None:
        """The last and first nodes in a ring must be connected."""
        topo = Topology()
        topo.build_ring(num_nodes=5)
        link = topo.get_link("ring_4", "ring_0")
        assert link is not None, "Ring must wrap around from last to first node"

    def test_ring_minimum_size(self) -> None:
        """Building a ring with fewer than 3 nodes must raise ValueError."""
        topo = Topology()
        with pytest.raises(ValueError, match="at least 3"):
            topo.build_ring(num_nodes=2)


# ---------------------------------------------------------------------------
# Star topology
# ---------------------------------------------------------------------------


class TestBuildStar:
    """Tests for ``Topology.build_star``."""

    def test_build_star(self) -> None:
        """Verify star structure: one core and N spokes.

        A star with 5 spokes should have 6 total nodes (1 core + 5 edge)
        and exactly 5 edges.
        """
        topo = Topology()
        topo.build_star(num_nodes=5)

        switches = topo.get_switches()
        assert len(switches) == 6  # 1 core + 5 edge

        assert topo.graph.number_of_edges() == 5

        # Core has degree 5
        core_neighbors = topo.get_neighbors("star_core")
        assert len(core_neighbors) == 5

        # Each spoke has degree 1 (connected only to core)
        for i in range(5):
            neighbors = topo.get_neighbors(f"star_{i}")
            assert neighbors == ["star_core"], (
                f"star_{i} should only connect to star_core"
            )

    def test_star_path_through_core(self) -> None:
        """Any path between two spokes must go through the core."""
        topo = Topology()
        topo.build_star(num_nodes=4)
        path = topo.get_path("star_0", "star_3")
        assert path == ["star_0", "star_core", "star_3"]


# ---------------------------------------------------------------------------
# Path computation
# ---------------------------------------------------------------------------


class TestPathComputation:
    """Tests for shortest-path and k-shortest-path queries."""

    def test_get_path(self, sample_topology: Topology) -> None:
        """Verify shortest path between two edge switches in a fat-tree."""
        path = sample_topology.get_path("edge_0", "edge_3")
        assert path[0] == "edge_0"
        assert path[-1] == "edge_3"
        assert len(path) >= 3, "Path must traverse at least one agg switch"

    def test_get_all_paths(self, sample_topology: Topology) -> None:
        """Verify that get_all_paths returns up to k simple paths."""
        paths = sample_topology.get_all_paths("edge_0", "edge_3", k=3)
        assert len(paths) >= 1, "Must find at least one path"
        assert len(paths) <= 3, "Must not return more than k=3 paths"
        # All paths must start and end correctly
        for p in paths:
            assert p[0] == "edge_0"
            assert p[-1] == "edge_3"

    def test_precompute_paths(self) -> None:
        """Verify Floyd-Warshall cache is populated after precompute_paths.

        After precomputation, get_path should use the cache rather than
        on-the-fly Dijkstra.
        """
        topo = Topology()
        topo.build_fat_tree(num_edge=4, num_agg=2, num_core=1)

        # Before precomputation, the FW cache should be None
        assert topo._fw_predecessors is None
        assert topo._fw_distances is None

        topo.precompute_paths()

        # After precomputation, the FW cache must be populated
        assert topo._fw_predecessors is not None
        assert topo._fw_distances is not None

        # Path lookup should still work correctly
        path = topo.get_path("edge_0", "edge_1")
        assert path[0] == "edge_0"
        assert path[-1] == "edge_1"

    def test_precompute_invalidated_on_new_link(self) -> None:
        """Adding a new link must invalidate the Floyd-Warshall cache."""
        topo = Topology()
        topo.build_mesh(num_nodes=3)
        topo.precompute_paths()
        assert topo._fw_predecessors is not None

        # Add a host; this calls _add_link internally
        topo.add_host("host_0", "mesh_0", {"bandwidth_mbps": 1000})
        assert topo._fw_predecessors is None


# ---------------------------------------------------------------------------
# Host attachment
# ---------------------------------------------------------------------------


class TestAddHost:
    """Tests for ``Topology.add_host``."""

    def test_add_host(self) -> None:
        """Verify that a host is correctly attached to a switch."""
        topo = Topology()
        topo.build_star(num_nodes=3)

        topo.add_host("host_0", "star_0", {"bandwidth_mbps": 1000})

        hosts = topo.get_hosts()
        assert "host_0" in hosts

        # The host should be reachable from the core
        path = topo.get_path("host_0", "star_core")
        assert path[0] == "host_0"
        assert path[-1] == "star_core"

    def test_add_host_invalid_switch(self) -> None:
        """Adding a host to a non-existent switch must raise KeyError."""
        topo = Topology()
        topo.build_star(num_nodes=2)

        with pytest.raises(KeyError, match="does not exist"):
            topo.add_host("host_0", "nonexistent_switch", {})

    def test_add_multiple_hosts(self) -> None:
        """Multiple hosts can be attached to the same switch."""
        topo = Topology()
        topo.build_star(num_nodes=2)

        topo.add_host("host_a", "star_0", {"bandwidth_mbps": 100})
        topo.add_host("host_b", "star_0", {"bandwidth_mbps": 100})

        hosts = topo.get_hosts()
        assert len(hosts) == 2
        assert "host_a" in hosts
        assert "host_b" in hosts


# ---------------------------------------------------------------------------
# Link attributes
# ---------------------------------------------------------------------------


class TestLinkAttributes:
    """Tests for link attribute retrieval."""

    def test_get_link_returns_attributes(self) -> None:
        """get_link should return a dict with standard link fields."""
        topo = Topology()
        topo.build_mesh(num_nodes=2)
        link = topo.get_link("mesh_0", "mesh_1")
        assert link is not None
        assert "bandwidth_mbps" in link
        assert "base_latency_us" in link
        assert "link" in link  # Link dataclass stored under "link" key

    def test_get_link_nonexistent(self) -> None:
        """get_link returns None for a non-existent edge."""
        topo = Topology()
        topo.build_ring(num_nodes=4)
        # ring_0 and ring_2 are not directly connected in a 4-node ring
        link = topo.get_link("ring_0", "ring_2")
        assert link is None
