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

"""Per-switch flow table with priority-based rule matching.

Provides an OpenFlow-inspired flow table that supports O(1) hash-based
exact-match look-ups and a linear-scan fallback for wildcard rules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class FlowRule:
    """A single flow rule installed in a switch's flow table.

    Attributes:
        rule_id: Unique identifier for this rule.
        priority: Integer priority (higher value = higher priority).
        match_fields: Dictionary of header fields to match.  A value of
            ``"*"`` denotes a wildcard for that field.
        actions: Ordered list of action strings (e.g. ``"output:3"``).
        counters: Tuple of ``(matched_packets, matched_bytes)``.
        timeout_s: Hard timeout in seconds.  ``0`` means no timeout.
        installed_at_us: Simulation timestamp (microseconds) at which the
            rule was installed.
    """

    rule_id: str
    priority: int
    match_fields: Dict[str, Any]
    actions: List[str]
    counters: Tuple[int, int] = (0, 0)
    timeout_s: int = 0
    installed_at_us: int = 0


def _freeze_match(match_fields: Dict[str, Any]) -> Tuple[Tuple[str, Any], ...]:
    """Return a hashable representation of *match_fields*.

    Only non-wildcard fields are included so that exact-match look-ups can
    use the hash index.

    Args:
        match_fields: The match fields dictionary from a :class:`FlowRule`.

    Returns:
        A sorted tuple of ``(field_name, value)`` pairs with wildcards
        removed.
    """
    return tuple(sorted(
        (k, v) for k, v in match_fields.items() if v != "*"
    ))


class FlowTable:
    """Per-switch flow table supporting both exact and wildcard matching.

    **Exact-match fast path** -- When a rule's ``match_fields`` contain no
    wildcards the table builds a hash key from the frozen fields and stores
    the rule in an ``O(1)`` dictionary.

    **Wildcard slow path** -- Rules that contain at least one ``"*"`` value
    are stored separately and evaluated in descending priority order via
    linear scan.

    Example::

        ft = FlowTable(switch_id="edge_0")
        ft.add_rule(FlowRule(
            rule_id="r1",
            priority=100,
            match_fields={"src_ip": "10.0.0.1", "dst_ip": "10.0.0.2"},
            actions=["output:2"],
        ))
        matched = ft.lookup({"src_ip": "10.0.0.1", "dst_ip": "10.0.0.2"})
    """

    def __init__(self, switch_id: str) -> None:
        """Create a new empty flow table.

        Args:
            switch_id: Identifier of the switch that owns this table.
        """
        self._switch_id: str = switch_id

        # All rules keyed by rule_id for O(1) removal.
        self._rules: Dict[str, FlowRule] = {}

        # Exact-match index: frozen match -> rule_id.
        self._exact_index: Dict[Tuple[Tuple[str, Any], ...], str] = {}

        # Wildcard rules sorted by descending priority.
        self._wildcard_rules: List[FlowRule] = []

    # ------------------------------------------------------------------
    # Mutators
    # ------------------------------------------------------------------

    def add_rule(self, rule: FlowRule) -> None:
        """Insert a flow rule into the table.

        If a rule with the same ``rule_id`` already exists it is replaced.

        Args:
            rule: The :class:`FlowRule` to install.
        """
        # Remove old rule if it exists under the same id.
        if rule.rule_id in self._rules:
            self.remove_rule(rule.rule_id)

        self._rules[rule.rule_id] = rule

        has_wildcard = any(v == "*" for v in rule.match_fields.values())
        if has_wildcard:
            self._wildcard_rules.append(rule)
            # Keep sorted in descending priority for linear-scan matching.
            self._wildcard_rules.sort(key=lambda r: r.priority, reverse=True)
        else:
            key = _freeze_match(rule.match_fields)
            self._exact_index[key] = rule.rule_id

    def remove_rule(self, rule_id: str) -> None:
        """Remove a flow rule by its identifier.

        Args:
            rule_id: Identifier of the rule to remove.

        Raises:
            KeyError: If *rule_id* is not found in the table.
        """
        if rule_id not in self._rules:
            raise KeyError(f"Rule '{rule_id}' not found in flow table of switch '{self._switch_id}'.")

        rule = self._rules.pop(rule_id)

        has_wildcard = any(v == "*" for v in rule.match_fields.values())
        if has_wildcard:
            self._wildcard_rules = [r for r in self._wildcard_rules if r.rule_id != rule_id]
        else:
            key = _freeze_match(rule.match_fields)
            self._exact_index.pop(key, None)

    # ------------------------------------------------------------------
    # Look-up
    # ------------------------------------------------------------------

    def lookup(self, packet: Dict[str, Any]) -> Optional[FlowRule]:
        """Match a packet against installed flow rules.

        The look-up proceeds in two stages:

        1. **Exact match** -- A hash key is built from *packet* and checked
           against the exact-match index.  If a hit is found and its priority
           is at least as high as the best wildcard candidate the rule is
           returned immediately.
        2. **Wildcard scan** -- Wildcard rules are scanned in descending
           priority order.  The first rule whose non-wildcard fields all
           match the packet wins.

        The matched rule's counters are incremented as a side-effect.

        Args:
            packet: Dictionary of header fields describing the packet.

        Returns:
            The highest-priority matching :class:`FlowRule`, or ``None`` if
            no rule matches.
        """
        # -- exact-match fast path --
        key = _freeze_match(packet)
        exact_rule: Optional[FlowRule] = None
        if key in self._exact_index:
            exact_rule = self._rules.get(self._exact_index[key])

        # -- wildcard scan --
        wildcard_rule: Optional[FlowRule] = None
        for rule in self._wildcard_rules:
            if self._matches(rule, packet):
                wildcard_rule = rule
                break  # list is priority-sorted, first hit wins

        # Choose the highest-priority between exact and wildcard.
        best: Optional[FlowRule] = None
        if exact_rule and wildcard_rule:
            best = exact_rule if exact_rule.priority >= wildcard_rule.priority else wildcard_rule
        elif exact_rule:
            best = exact_rule
        else:
            best = wildcard_rule

        if best is not None:
            # Increment counters.
            pkt_count, byte_count = best.counters
            best.counters = (pkt_count + 1, byte_count)

        return best

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_rules(self) -> List[FlowRule]:
        """Return all installed rules ordered by descending priority.

        Returns:
            List of :class:`FlowRule` instances.
        """
        return sorted(self._rules.values(), key=lambda r: r.priority, reverse=True)

    def get_stats(self) -> Dict[str, Any]:
        """Return aggregate statistics about the flow table.

        Returns:
            Dictionary with keys ``"switch_id"``, ``"num_rules"``,
            ``"num_exact"``, ``"num_wildcard"``, and ``"total_matched_packets"``.
        """
        total_packets = sum(r.counters[0] for r in self._rules.values())
        return {
            "switch_id": self._switch_id,
            "num_rules": len(self._rules),
            "num_exact": len(self._exact_index),
            "num_wildcard": len(self._wildcard_rules),
            "total_matched_packets": total_packets,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _matches(rule: FlowRule, packet: Dict[str, Any]) -> bool:
        """Check whether *packet* satisfies *rule*'s match fields.

        Wildcard (``"*"``) fields match any value.  Non-wildcard fields must
        be present in *packet* and equal to the rule's value.

        Args:
            rule: The flow rule to test.
            packet: The packet header dictionary.

        Returns:
            ``True`` if all match fields are satisfied.
        """
        for field_name, expected in rule.match_fields.items():
            if expected == "*":
                continue
            if field_name not in packet:
                return False
            if packet[field_name] != expected:
                return False
        return True
