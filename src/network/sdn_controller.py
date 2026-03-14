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

"""OpenFlow-inspired SDN controller for the SD-SCADA network simulation.

Manages per-switch flow tables, computes QoS-aware paths, installs forwarding
rules along computed paths, and handles link failure / recovery events by
re-routing affected flows.
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx

from sd_scada_workload.network.flow_table import FlowRule, FlowTable
from sd_scada_workload.network.topology import Topology


# QoS-to-weight mapping used by the weighted shortest-path computation.
# Lower weight = preferred path for that traffic class.
_QOS_WEIGHT_MAP: Dict[str, str] = {
    "critical": "base_latency_us",
    "high": "base_latency_us",
    "medium": "utilization",
    "low": "utilization",
    "best_effort": "utilization",
}


class SDNController:
    """Centralised SDN controller sitting atop a :class:`Topology`.

    The controller creates and owns one :class:`FlowTable` per switch
    discovered in the topology.  It exposes an API to install / remove
    individual flow rules, compute QoS-aware paths, install end-to-end
    forwarding along those paths, and react to link failures and recoveries.

    Example::

        from sd_scada_workload.network.topology import Topology

        topo = Topology()
        topo.build_fat_tree(num_edge=4, num_agg=2, num_core=1)
        ctrl = SDNController(topo)
        path = ctrl.compute_path("edge_0", "edge_3", qos_class="critical")
        ctrl.install_path(
            path,
            flow_match={"src_ip": "10.0.0.1", "dst_ip": "10.0.0.4"},
            priority=100,
            qos_class="critical",
        )
    """

    def __init__(self, topology: Topology) -> None:
        """Initialise the controller and create flow tables for all switches.

        Args:
            topology: The network :class:`Topology` to manage.
        """
        self._topology: Topology = topology

        # Per-switch flow tables.
        self._flow_tables: Dict[str, FlowTable] = {}
        for switch_id in topology.get_switches():
            self._flow_tables[switch_id] = FlowTable(switch_id=switch_id)

        # Track which flows traverse each link so that failures can trigger
        # re-routing.  Key: ``(src, dst)`` link tuple (canonical order);
        # Value: set of ``(switch_id, rule_id)`` tuples.
        self._link_flow_map: Dict[Tuple[str, str], Set[Tuple[str, str]]] = {}

        # Record installed paths keyed by a unique path-install id so they
        # can be torn down and rebuilt on failure.
        self._installed_paths: Dict[str, Dict[str, Any]] = {}

        # Track disabled (failed) links.
        self._disabled_links: Set[Tuple[str, str]] = set()

    # ------------------------------------------------------------------
    # Flow-rule management
    # ------------------------------------------------------------------

    def install_flow(self, switch_id: str, flow_rule: FlowRule) -> None:
        """Install a single flow rule on a switch.

        Args:
            switch_id: Target switch identifier.
            flow_rule: The :class:`FlowRule` to install.

        Raises:
            KeyError: If *switch_id* has no associated flow table.
        """
        self._get_table(switch_id).add_rule(flow_rule)

    def remove_flow(self, switch_id: str, rule_id: str) -> None:
        """Remove a flow rule from a switch.

        Args:
            switch_id: Target switch identifier.
            rule_id: Identifier of the rule to remove.

        Raises:
            KeyError: If *switch_id* or *rule_id* is not found.
        """
        self._get_table(switch_id).remove_rule(rule_id)

    def get_flow_table(self, switch_id: str) -> FlowTable:
        """Retrieve the flow table for a switch.

        Args:
            switch_id: Switch identifier.

        Returns:
            The :class:`FlowTable` instance.

        Raises:
            KeyError: If *switch_id* is unknown.
        """
        return self._get_table(switch_id)

    # ------------------------------------------------------------------
    # Path computation
    # ------------------------------------------------------------------

    def compute_path(
        self,
        src: str,
        dst: str,
        qos_class: str = "best_effort",
    ) -> List[str]:
        """Compute a QoS-aware shortest path between two nodes.

        For ``"critical"`` and ``"high"`` traffic the path is computed using
        ``base_latency_us`` as the edge weight (minimise latency).  For all
        other classes ``utilization`` is used (load balancing).

        Disabled (failed) links are excluded from the computation.

        Args:
            src: Source node identifier.
            dst: Destination node identifier.
            qos_class: QoS class label (e.g. ``"critical"``, ``"best_effort"``).

        Returns:
            Ordered list of node identifiers from *src* to *dst*.

        Raises:
            nx.NetworkXNoPath: If no path exists.
        """
        weight_attr = _QOS_WEIGHT_MAP.get(qos_class.lower(), "utilization")

        # Build a view that excludes disabled links.
        view = nx.subgraph_view(
            self._topology.graph,
            filter_edge=self._edge_filter,
        )
        return nx.shortest_path(view, src, dst, weight=weight_attr)

    def install_path(
        self,
        path: List[str],
        flow_match: Dict[str, Any],
        priority: int,
        qos_class: str,
    ) -> None:
        """Install forwarding rules along an entire path.

        For each consecutive pair of nodes in *path* that corresponds to a
        switch, a flow rule is installed directing matching traffic to the
        output port leading to the next hop.

        Args:
            path: Ordered list of node identifiers.
            flow_match: Header-field match dictionary applied to every rule.
            priority: Rule priority.
            qos_class: QoS class label attached to the rule actions.
        """
        install_id = str(uuid.uuid4())
        rules_installed: List[Tuple[str, str]] = []

        for idx in range(len(path) - 1):
            current_node = path[idx]
            next_node = path[idx + 1]

            if current_node not in self._flow_tables:
                # Not a switch -- skip (e.g. host node).
                continue

            rule_id = f"{install_id}_{current_node}"
            rule = FlowRule(
                rule_id=rule_id,
                priority=priority,
                match_fields=dict(flow_match),
                actions=[f"output:{next_node}", f"qos:{qos_class}"],
            )
            self._flow_tables[current_node].add_rule(rule)
            rules_installed.append((current_node, rule_id))

            # Track which link this rule uses.
            link_key = self._canonical_link(current_node, next_node)
            self._link_flow_map.setdefault(link_key, set()).add(
                (current_node, rule_id)
            )

        self._installed_paths[install_id] = {
            "path": list(path),
            "flow_match": dict(flow_match),
            "priority": priority,
            "qos_class": qos_class,
            "rules": rules_installed,
        }

    # ------------------------------------------------------------------
    # Link utilisation / network state
    # ------------------------------------------------------------------

    def get_link_utilization(self, src: str, dst: str) -> float:
        """Return the current utilisation of a link.

        The value is read directly from the topology's edge attributes.

        Args:
            src: One endpoint of the link.
            dst: The other endpoint.

        Returns:
            Utilisation ratio in ``[0.0, 1.0]``, or ``0.0`` if the link
            does not exist.
        """
        link_data = self._topology.get_link(src, dst)
        if link_data is None:
            return 0.0
        return float(link_data.get("utilization", 0.0))

    def get_network_state(self) -> Dict[str, Any]:
        """Aggregate link and switch statistics across the entire network.

        Returns:
            Dictionary with keys:

            * ``"switches"`` -- per-switch flow-table stats.
            * ``"links"`` -- per-link attribute dictionaries.
            * ``"disabled_links"`` -- list of currently failed links.
        """
        switch_stats: Dict[str, Dict[str, Any]] = {}
        for sw_id, table in self._flow_tables.items():
            switch_stats[sw_id] = table.get_stats()

        link_stats: List[Dict[str, Any]] = []
        for u, v, data in self._topology.graph.edges(data=True):
            entry: Dict[str, Any] = {"src": u, "dst": v}
            entry.update({k: v_ for k, v_ in data.items() if k != "link"})
            link_stats.append(entry)

        return {
            "switches": switch_stats,
            "links": link_stats,
            "disabled_links": [
                {"src": s, "dst": d} for s, d in self._disabled_links
            ],
        }

    # ------------------------------------------------------------------
    # Failure handling
    # ------------------------------------------------------------------

    def handle_link_failure(self, src: str, dst: str) -> None:
        """React to a link failure by disabling it and re-routing flows.

        All flow rules that traverse the failed link are removed and new
        paths are computed and installed where possible.

        Args:
            src: One endpoint of the failed link.
            dst: The other endpoint.
        """
        link_key = self._canonical_link(src, dst)
        self._disabled_links.add(link_key)

        # Identify installed paths that traverse this link and re-route.
        affected_install_ids: List[str] = []
        for install_id, info in self._installed_paths.items():
            path: List[str] = info["path"]
            for i in range(len(path) - 1):
                if self._canonical_link(path[i], path[i + 1]) == link_key:
                    affected_install_ids.append(install_id)
                    break

        for install_id in affected_install_ids:
            info = self._installed_paths[install_id]

            # Tear down old rules.
            for sw_id, rule_id in info["rules"]:
                try:
                    self._flow_tables[sw_id].remove_rule(rule_id)
                except KeyError:
                    pass  # Already removed.

            # Remove from link-flow map.
            for sw_id, rule_id in info["rules"]:
                for lk, rule_set in self._link_flow_map.items():
                    rule_set.discard((sw_id, rule_id))

            # Attempt to compute a new path.
            old_path = info["path"]
            try:
                new_path = self.compute_path(
                    old_path[0], old_path[-1], qos_class=info["qos_class"]
                )
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                # No alternative path -- remove the installed-path record.
                del self._installed_paths[install_id]
                continue

            # Remove old record before installing new one (install_path
            # creates a new install_id).
            del self._installed_paths[install_id]

            self.install_path(
                new_path,
                flow_match=info["flow_match"],
                priority=info["priority"],
                qos_class=info["qos_class"],
            )

    def handle_link_recovery(self, src: str, dst: str) -> None:
        """React to a recovered link by re-enabling it.

        The link is simply marked as available again.  Existing flows are
        **not** proactively moved back; they will naturally use the recovered
        link for future path computations.

        Args:
            src: One endpoint of the recovered link.
            dst: The other endpoint.
        """
        link_key = self._canonical_link(src, dst)
        self._disabled_links.discard(link_key)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_table(self, switch_id: str) -> FlowTable:
        """Return the flow table for *switch_id* or raise ``KeyError``.

        Args:
            switch_id: Switch identifier.

        Returns:
            The :class:`FlowTable` for the switch.

        Raises:
            KeyError: If the switch is not managed by this controller.
        """
        if switch_id not in self._flow_tables:
            raise KeyError(
                f"Switch '{switch_id}' is not managed by this controller."
            )
        return self._flow_tables[switch_id]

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

    def _edge_filter(self, u: str, v: str) -> bool:
        """Edge filter for ``nx.subgraph_view`` excluding disabled links.

        Args:
            u: First endpoint.
            v: Second endpoint.

        Returns:
            ``True`` if the link is enabled (not failed).
        """
        return self._canonical_link(u, v) not in self._disabled_links
