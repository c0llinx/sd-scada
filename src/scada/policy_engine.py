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

"""User-defined control policies for the SD-SCADA controller.

Provides a :class:`PolicyEngine` that manages a prioritised set of
:class:`Policy` objects.  Each policy encodes high-level operational intent
(e.g. latency-optimised, energy-optimised, balanced, fault-tolerant) and
produces concrete scheduling weights, migration thresholds, and admission
criteria that the controller and scheduler consume every control cycle.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


class PolicyType(enum.Enum):
    """High-level policy archetypes.

    Attributes:
        LATENCY_OPTIMIZED: Minimise end-to-end latency; favour local
            execution and low-latency paths.
        ENERGY_OPTIMIZED: Minimise total energy consumption; consolidate
            workloads and allow higher latency.
        BALANCED: Trade off latency, energy, and reliability equally.
        FAULT_TOLERANT: Maximise reliability; replicate tasks, avoid
            overloaded nodes, and keep head-room for failover.
    """

    LATENCY_OPTIMIZED = "latency_optimized"
    ENERGY_OPTIMIZED = "energy_optimized"
    BALANCED = "balanced"
    FAULT_TOLERANT = "fault_tolerant"


# Default scheduling objective weights per policy type:
#   (latency_weight, energy_weight, reliability_weight)
_DEFAULT_WEIGHTS: Dict[PolicyType, Tuple[float, float, float]] = {
    PolicyType.LATENCY_OPTIMIZED: (0.8, 0.1, 0.1),
    PolicyType.ENERGY_OPTIMIZED: (0.1, 0.8, 0.1),
    PolicyType.BALANCED: (0.34, 0.33, 0.33),
    PolicyType.FAULT_TOLERANT: (0.1, 0.1, 0.8),
}

# Default migration cost threshold per policy type.  Migration is only
# triggered when the estimated benefit exceeds this fraction of the task's
# remaining execution time.
_DEFAULT_MIGRATION_THRESHOLD: Dict[PolicyType, float] = {
    PolicyType.LATENCY_OPTIMIZED: 0.3,
    PolicyType.ENERGY_OPTIMIZED: 0.5,
    PolicyType.BALANCED: 0.4,
    PolicyType.FAULT_TOLERANT: 0.2,
}

# Default admission threshold per policy type.  A task is admitted only when
# the target node's CPU utilisation is below this value.
_DEFAULT_ADMISSION_THRESHOLD: Dict[PolicyType, float] = {
    PolicyType.LATENCY_OPTIMIZED: 0.90,
    PolicyType.ENERGY_OPTIMIZED: 0.95,
    PolicyType.BALANCED: 0.85,
    PolicyType.FAULT_TOLERANT: 0.70,
}

# Default load-shedding utilisation trigger per policy type.
_DEFAULT_LOAD_SHED_THRESHOLD: Dict[PolicyType, float] = {
    PolicyType.LATENCY_OPTIMIZED: 0.95,
    PolicyType.ENERGY_OPTIMIZED: 0.98,
    PolicyType.BALANCED: 0.90,
    PolicyType.FAULT_TOLERANT: 0.80,
}


@dataclass
class Policy:
    """A named control policy with a type, parameters, and priority.

    Attributes:
        name: Human-readable policy name.
        type: The :class:`PolicyType` archetype.
        parameters: Free-form parameters that can override default
            thresholds.  Recognised keys include ``"latency_weight"``,
            ``"energy_weight"``, ``"reliability_weight"``,
            ``"migration_threshold"``, ``"admission_threshold"``, and
            ``"load_shed_threshold"``.
        priority: Numeric priority.  Higher values take precedence when
            multiple policies are active simultaneously.
    """

    name: str
    type: PolicyType
    parameters: Dict[str, Any] = field(default_factory=dict)
    priority: int = 0


class PolicyEngine:
    """Evaluates active policies and produces actionable control directives.

    The engine maintains an ordered set of policies.  During evaluation the
    highest-priority policy drives the scheduling weights and thresholds.
    Multiple policies of the same priority are blended by averaging their
    respective weight vectors.

    Example::

        engine = PolicyEngine()
        engine.add_policy(Policy(
            name="latency_first",
            type=PolicyType.LATENCY_OPTIMIZED,
            priority=10,
        ))
        w = engine.get_scheduling_weights()
        print(w)  # (0.8, 0.1, 0.1)
    """

    def __init__(self) -> None:
        """Initialise the policy engine with no active policies."""
        self._policies: Dict[str, Policy] = {}

    # ------------------------------------------------------------------
    # Policy management
    # ------------------------------------------------------------------

    def add_policy(self, policy: Policy) -> None:
        """Register a new policy (or replace one with the same name).

        Args:
            policy: The :class:`Policy` to add.
        """
        self._policies[policy.name] = policy

    def remove_policy(self, name: str) -> None:
        """Remove a policy by name.

        Args:
            name: Name of the policy to remove.

        Raises:
            KeyError: If no policy with *name* exists.
        """
        if name not in self._policies:
            raise KeyError(f"Policy '{name}' not found in the engine.")
        del self._policies[name]

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _get_dominant_policies(self) -> List[Policy]:
        """Return the list of policies with the highest priority.

        If no policies exist, returns an empty list.

        Returns:
            All policies sharing the maximum priority value.
        """
        if not self._policies:
            return []
        max_priority: int = max(p.priority for p in self._policies.values())
        return [
            p for p in self._policies.values() if p.priority == max_priority
        ]

    def evaluate(self, system_state: Any) -> Dict[str, Any]:
        """Evaluate all active policies against the current system state.

        The evaluation produces a dictionary of actionable directives that
        the controller and scheduler should consume.  The directives include
        scheduling objective weights, migration and admission thresholds,
        and a load-shedding flag.

        Args:
            system_state: A :class:`~src.scada.scada_controller.SystemState`
                (or equivalent) describing the current global state.

        Returns:
            Dictionary with the following keys:

            - ``"scheduling_weights"`` -- ``(latency_w, energy_w,
              reliability_w)`` tuple.
            - ``"migration_threshold"`` -- float.
            - ``"admission_threshold"`` -- float.
            - ``"should_shed_load"`` -- bool, based on the maximum
              per-node utilisation found in *system_state*.
            - ``"active_policies"`` -- list of dominant policy names.
        """
        dominant: List[Policy] = self._get_dominant_policies()

        weights: Tuple[float, float, float] = self._blend_weights(dominant)
        migration_threshold: float = self._blend_migration_threshold(dominant)
        admission_threshold: float = self._blend_admission_threshold(dominant)

        # Determine the maximum per-node utilisation.
        max_util: float = 0.0
        if hasattr(system_state, "node_states"):
            for node_state in system_state.node_states.values():
                cpu_util = node_state.get("cpu_util", 0.0) if isinstance(
                    node_state, dict
                ) else 0.0
                max_util = max(max_util, cpu_util)

        shed: bool = self.should_shed_load(max_util)

        return {
            "scheduling_weights": weights,
            "migration_threshold": migration_threshold,
            "admission_threshold": admission_threshold,
            "should_shed_load": shed,
            "active_policies": [p.name for p in dominant],
        }

    # ------------------------------------------------------------------
    # Threshold accessors
    # ------------------------------------------------------------------

    def get_scheduling_weights(self) -> Tuple[float, float, float]:
        """Return the blended scheduling objective weights.

        Returns:
            A ``(latency_weight, energy_weight, reliability_weight)`` tuple
            whose elements sum to approximately 1.0.  Falls back to the
            ``BALANCED`` defaults when no policies are active.
        """
        dominant: List[Policy] = self._get_dominant_policies()
        return self._blend_weights(dominant)

    def get_migration_threshold(self) -> float:
        """Return the blended migration cost threshold.

        Returns:
            A float in ``[0.0, 1.0]``.  Migration should only proceed when
            the estimated benefit exceeds this fraction of the remaining
            execution time.
        """
        dominant: List[Policy] = self._get_dominant_policies()
        return self._blend_migration_threshold(dominant)

    def get_admission_threshold(self) -> float:
        """Return the blended admission utilisation threshold.

        Returns:
            A float in ``[0.0, 1.0]``.  A task should only be admitted to
            a node whose CPU utilisation is below this value.
        """
        dominant: List[Policy] = self._get_dominant_policies()
        return self._blend_admission_threshold(dominant)

    def should_shed_load(self, utilization: float) -> bool:
        """Determine whether load shedding should be activated.

        Args:
            utilization: The current (or peak) CPU utilisation as a float
                in ``[0.0, 1.0]``.

        Returns:
            ``True`` if *utilization* exceeds the dominant policies'
            load-shedding threshold; ``False`` otherwise.
        """
        dominant: List[Policy] = self._get_dominant_policies()
        threshold: float = self._blend_load_shed_threshold(dominant)
        return utilization >= threshold

    # ------------------------------------------------------------------
    # Blending helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _blend_weights(
        policies: List[Policy],
    ) -> Tuple[float, float, float]:
        """Average the scheduling weight vectors of the given policies.

        Args:
            policies: Policies to blend.

        Returns:
            Blended ``(latency_w, energy_w, reliability_w)`` tuple.
        """
        if not policies:
            return _DEFAULT_WEIGHTS[PolicyType.BALANCED]

        total_lat: float = 0.0
        total_ene: float = 0.0
        total_rel: float = 0.0

        for p in policies:
            params = p.parameters
            defaults = _DEFAULT_WEIGHTS[p.type]
            total_lat += params.get("latency_weight", defaults[0])
            total_ene += params.get("energy_weight", defaults[1])
            total_rel += params.get("reliability_weight", defaults[2])

        n: int = len(policies)
        return (total_lat / n, total_ene / n, total_rel / n)

    @staticmethod
    def _blend_migration_threshold(policies: List[Policy]) -> float:
        """Average the migration thresholds of the given policies.

        Args:
            policies: Policies to blend.

        Returns:
            Blended migration threshold.
        """
        if not policies:
            return _DEFAULT_MIGRATION_THRESHOLD[PolicyType.BALANCED]

        total: float = 0.0
        for p in policies:
            default = _DEFAULT_MIGRATION_THRESHOLD[p.type]
            total += p.parameters.get("migration_threshold", default)
        return total / len(policies)

    @staticmethod
    def _blend_admission_threshold(policies: List[Policy]) -> float:
        """Average the admission thresholds of the given policies.

        Args:
            policies: Policies to blend.

        Returns:
            Blended admission threshold.
        """
        if not policies:
            return _DEFAULT_ADMISSION_THRESHOLD[PolicyType.BALANCED]

        total: float = 0.0
        for p in policies:
            default = _DEFAULT_ADMISSION_THRESHOLD[p.type]
            total += p.parameters.get("admission_threshold", default)
        return total / len(policies)

    @staticmethod
    def _blend_load_shed_threshold(policies: List[Policy]) -> float:
        """Average the load-shedding thresholds of the given policies.

        Args:
            policies: Policies to blend.

        Returns:
            Blended load-shedding utilisation threshold.
        """
        if not policies:
            return _DEFAULT_LOAD_SHED_THRESHOLD[PolicyType.BALANCED]

        total: float = 0.0
        for p in policies:
            default = _DEFAULT_LOAD_SHED_THRESHOLD[p.type]
            total += p.parameters.get("load_shed_threshold", default)
        return total / len(policies)

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        names = list(self._policies.keys())
        return f"PolicyEngine(policies={names})"
