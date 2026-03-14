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

"""Multi-objective optimiser for task placement (latency, energy, reliability).

Supports two modes:

* **Single-task** -- fast weighted-sum scoring over candidate nodes.
* **Batch (>1 tasks)** -- NSGA-II evolutionary optimisation via the DEAP
  library, producing a Pareto front from which the knee-point solution is
  selected.

The optimiser integrates with :class:`LatencyEstimator` and scoring
functions from ``common.scoring_functions`` to evaluate objectives.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from src.compute.node import ComputeNode
    from src.scada.state_store import StateStore
    from src.scheduler.common.placement_result import PlacementResult
    from src.scheduler.proposed.latency_estimator import LatencyEstimator
    from src.workload.task import Task


class MultiObjectiveOptimizer:
    """Pareto-optimal task placement via weighted sum or NSGA-II.

    Args:
        config: Dictionary with optimiser parameters.  Expected keys
            (all optional):

            * ``method`` (str): ``"nsga2"`` or ``"weighted_sum"``.
              Default ``"nsga2"``.
            * ``objectives`` (list): List of objective names.
              Default ``["latency", "energy", "reliability"]``.
            * ``weights`` (list): Objective weights for weighted-sum mode.
              Default ``[0.6, 0.2, 0.2]``.
            * ``population_size`` (int): NSGA-II population.  Default ``50``.
            * ``generations`` (int): NSGA-II generations.  Default ``20``.

    Example:
        >>> opt = MultiObjectiveOptimizer({"method": "nsga2"})
        >>> placements = opt.optimize(tasks, nodes, state, lat_est, e_model)
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        optimizer_cfg = config.get("optimizer", config)

        self._method: str = str(optimizer_cfg.get("method", "nsga2"))
        self._objectives: List[str] = list(
            optimizer_cfg.get("objectives", ["latency", "energy", "reliability"])
        )
        weights_raw = optimizer_cfg.get("weights", [0.6, 0.2, 0.2])
        self._weights: Dict[str, float] = {}
        for i, obj in enumerate(self._objectives):
            self._weights[obj] = float(weights_raw[i]) if i < len(weights_raw) else 0.2

        self._pop_size: int = int(optimizer_cfg.get("population_size", 50))
        self._generations: int = int(optimizer_cfg.get("generations", 20))

        # Last computed Pareto front (list of objective tuples).
        self._last_pareto_front: List[Tuple[float, ...]] = []
        # Last computed hypervolume.
        self._last_hypervolume: float = 0.0

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def optimize(
        self,
        tasks: List["Task"],
        candidate_nodes: List["ComputeNode"],
        state: "StateStore",
        latency_estimator: "LatencyEstimator",
        energy_model: Optional[Any] = None,
    ) -> List["PlacementResult"]:
        """Compute optimal task-to-node assignments.

        Dispatches to :meth:`_weighted_sum_placement` for single tasks
        or :meth:`_nsga2_batch_placement` for batches.

        Args:
            tasks: List of tasks to place.
            candidate_nodes: Available compute nodes.
            state: Current system state.
            latency_estimator: Latency estimation component.
            energy_model: Optional energy model.

        Returns:
            List of :class:`PlacementResult` -- one per placed task.
        """
        if not tasks or not candidate_nodes:
            return []

        if len(tasks) == 1 or self._method == "weighted_sum":
            results: List["PlacementResult"] = []
            for task in tasks:
                pr = self._weighted_sum_placement(
                    task, candidate_nodes, state, latency_estimator, energy_model
                )
                if pr is not None:
                    results.append(pr)
            return results

        return self._nsga2_batch_placement(
            tasks, candidate_nodes, state, latency_estimator, energy_model
        )

    # ------------------------------------------------------------------
    # Weighted-sum placement (single task)
    # ------------------------------------------------------------------

    def _weighted_sum_placement(
        self,
        task: "Task",
        candidates: List["ComputeNode"],
        state: "StateStore",
        latency_estimator: "LatencyEstimator",
        energy_model: Optional[Any] = None,
    ) -> Optional["PlacementResult"]:
        """Place a single task using weighted-sum scoring.

        For each candidate node, computes normalised latency, energy, and
        reliability scores, combines them via the configured weights, and
        selects the node with the minimum composite score.

        Args:
            task: The task to place.
            candidates: Candidate nodes.
            state: Current system state.
            latency_estimator: Latency model.
            energy_model: Optional energy model.

        Returns:
            :class:`PlacementResult` for the best node, or ``None`` if no
            feasible node exists.
        """
        from src.scheduler.common.constraint_checker import ConstraintChecker
        from src.scheduler.common.placement_result import PlacementResult
        from src.scheduler.common.scoring_functions import (
            compute_composite_score,
            compute_energy_score,
            compute_reliability_score,
        )

        checker = ConstraintChecker()
        best_node: Optional["ComputeNode"] = None
        best_score: float = float("inf")
        best_latency_us: int = 0
        best_energy_j: float = 0.0

        for node in candidates:
            # Resource feasibility.
            if not checker.check_resource_feasibility(task, node):
                continue

            # Latency estimate.
            latency_us = latency_estimator.estimate(task, node, state)

            # Deadline feasibility.
            if latency_us > task.deadline_us:
                continue

            # Scores.
            latency_score = min(latency_us / 100_000.0, 1.0)
            energy_score = compute_energy_score(task, node, energy_model)
            reliability_score = compute_reliability_score(node)

            composite = compute_composite_score(
                latency_score, energy_score, reliability_score, self._weights
            )

            if composite < best_score:
                best_score = composite
                best_node = node
                best_latency_us = latency_us
                # Estimate energy in joules.
                speed = max(node.get_processing_speed(task.task_type), 0.1)
                exec_s = (task.wcet_us / speed) / 1e6
                _tier_peak = {"edge": 15.0, "fog": 150.0, "cloud": 800.0}
                power_w = _tier_peak.get(node.node_type.value, 100.0)
                best_energy_j = power_w * exec_s * (0.5 + 0.5 * node.cpu_utilization)

        if best_node is None:
            return None

        # Estimate start time.
        node_state = state.get_node_state(best_node.node_id)
        current_time_us = 0
        if node_state is not None:
            current_time_us = node_state.get("timestamp_us", 0)
        est_start = current_time_us + (best_latency_us - latency_estimator.estimate_execution_time(task, best_node))

        return PlacementResult(
            task_id=task.task_id,
            assigned_node_id=best_node.node_id,
            estimated_latency_us=best_latency_us,
            estimated_energy_j=best_energy_j,
            estimated_start_time_us=max(0, est_start),
            metadata={"composite_score": best_score, "method": "weighted_sum"},
        )

    # ------------------------------------------------------------------
    # NSGA-II batch placement
    # ------------------------------------------------------------------

    def _nsga2_batch_placement(
        self,
        tasks: List["Task"],
        candidates: List["ComputeNode"],
        state: "StateStore",
        latency_estimator: "LatencyEstimator",
        energy_model: Optional[Any] = None,
    ) -> List["PlacementResult"]:
        """Place a batch of tasks using NSGA-II.

        Chromosome representation: a vector of length ``len(tasks)`` where
        each gene is the index of the assigned node in *candidates*.

        Objectives (all to minimise):
            1. Total latency across all tasks.
            2. Total energy across all tasks.
            3. Negative of minimum reliability (minimising -reliability
               maximises reliability).

        Args:
            tasks: Batch of tasks.
            candidates: Candidate compute nodes.
            state: Current system state.
            latency_estimator: Latency model.
            energy_model: Optional energy model.

        Returns:
            List of :class:`PlacementResult` from the knee-point solution.
        """
        from src.scheduler.common.placement_result import PlacementResult
        from src.scheduler.common.scoring_functions import (
            compute_energy_score,
            compute_reliability_score,
        )

        n_tasks = len(tasks)
        n_nodes = len(candidates)

        if n_nodes == 0:
            return []

        # -- DEAP setup (inline to avoid import-time dependency) ----------
        try:
            from deap import base as deap_base
            from deap import creator as deap_creator
            from deap import tools as deap_tools
            from deap import algorithms as deap_algorithms

            _has_deap = True
        except ImportError:
            _has_deap = False

        if not _has_deap:
            # Fallback: use weighted-sum for each task individually.
            results: List[PlacementResult] = []
            for task in tasks:
                pr = self._weighted_sum_placement(
                    task, candidates, state, latency_estimator, energy_model
                )
                if pr is not None:
                    results.append(pr)
            return results

        # -- Fitness and individual creation --------------------------------

        # Avoid duplicate creator registration across multiple calls.
        if not hasattr(deap_creator, "FitnessMulti_SDSCADA"):
            deap_creator.create(
                "FitnessMulti_SDSCADA", deap_base.Fitness, weights=(-1.0, -1.0, -1.0)
            )
        if not hasattr(deap_creator, "Individual_SDSCADA"):
            deap_creator.create(
                "Individual_SDSCADA", list, fitness=deap_creator.FitnessMulti_SDSCADA
            )

        toolbox = deap_base.Toolbox()
        toolbox.register("attr_node", random.randint, 0, n_nodes - 1)
        toolbox.register(
            "individual",
            deap_tools.initRepeat,
            deap_creator.Individual_SDSCADA,
            toolbox.attr_node,
            n=n_tasks,
        )
        toolbox.register(
            "population", deap_tools.initRepeat, list, toolbox.individual
        )

        # -- Objective evaluation -------------------------------------------

        def evaluate(individual: List[int]) -> Tuple[float, float, float]:
            """Evaluate the three objectives for a chromosome.

            Args:
                individual: List of node indices (one per task).

            Returns:
                Tuple of (total_latency, total_energy, neg_min_reliability).
            """
            total_latency: float = 0.0
            total_energy: float = 0.0
            min_reliability: float = 1.0
            penalty = 1e6

            for ti, node_idx in enumerate(individual):
                node_idx_clamped = node_idx % n_nodes
                task = tasks[ti]
                node = candidates[node_idx_clamped]

                # Resource check.
                if not node.can_accept_task(task):
                    total_latency += penalty
                    total_energy += penalty
                    min_reliability = 0.0
                    continue

                # Latency.
                lat_us = latency_estimator.estimate(task, node, state)
                if lat_us > task.deadline_us:
                    total_latency += penalty
                else:
                    total_latency += lat_us

                # Energy.
                e_score = compute_energy_score(task, node, energy_model)
                total_energy += e_score

                # Reliability.
                r_score = compute_reliability_score(node)
                min_reliability = min(min_reliability, r_score)

            return (total_latency, total_energy, -min_reliability)

        toolbox.register("evaluate", evaluate)
        toolbox.register(
            "mate", deap_tools.cxUniform, indpb=0.5
        )
        toolbox.register(
            "mutate", deap_tools.mutUniformInt, low=0, up=n_nodes - 1, indpb=0.2
        )
        toolbox.register("select", deap_tools.selNSGA2)

        # -- Run NSGA-II ---------------------------------------------------

        pop_size = min(self._pop_size, max(20, n_tasks * 4))
        n_gen = min(self._generations, 30)

        pop = toolbox.population(n=pop_size)
        # Evaluate initial population.
        fitnesses = list(map(toolbox.evaluate, pop))
        for ind, fit in zip(pop, fitnesses):
            ind.fitness.values = fit

        for _ in range(n_gen):
            # Select and clone.
            offspring = toolbox.select(pop, len(pop))
            offspring = list(map(deap_tools.clone, offspring))

            # Crossover.
            for child1, child2 in zip(offspring[::2], offspring[1::2]):
                if random.random() < 0.8:
                    toolbox.mate(child1, child2)
                    del child1.fitness.values
                    del child2.fitness.values

            # Mutation.
            for mutant in offspring:
                if random.random() < 0.3:
                    toolbox.mutate(mutant)
                    del mutant.fitness.values

            # Evaluate invalid individuals.
            invalids = [ind for ind in offspring if not ind.fitness.valid]
            fitnesses = list(map(toolbox.evaluate, invalids))
            for ind, fit in zip(invalids, fitnesses):
                ind.fitness.values = fit

            # Survivor selection.
            pop = toolbox.select(pop + offspring, pop_size)

        # Extract Pareto front.
        pareto_front = deap_tools.sortNondominated(pop, len(pop), first_front_only=True)[0]
        self._last_pareto_front = [ind.fitness.values for ind in pareto_front]

        # Compute hypervolume.
        self._last_hypervolume = self._compute_hypervolume(self._last_pareto_front)

        # Select knee point.
        knee_idx = self._select_knee_point(pareto_front)
        best_individual = pareto_front[knee_idx]

        # Build placement results.
        results = []
        for ti, node_idx in enumerate(best_individual):
            node_idx_clamped = node_idx % n_nodes
            task = tasks[ti]
            node = candidates[node_idx_clamped]

            lat_us = latency_estimator.estimate(task, node, state)

            speed = max(node.get_processing_speed(task.task_type), 0.1)
            exec_s = (task.wcet_us / speed) / 1e6
            _tier_peak = {"edge": 15.0, "fog": 150.0, "cloud": 800.0}
            power_w = _tier_peak.get(node.node_type.value, 100.0)
            energy_j = power_w * exec_s * (0.5 + 0.5 * node.cpu_utilization)

            node_state = state.get_node_state(node.node_id)
            current_time_us = 0
            if node_state is not None:
                current_time_us = node_state.get("timestamp_us", 0)
            est_start = current_time_us

            results.append(PlacementResult(
                task_id=task.task_id,
                assigned_node_id=node.node_id,
                estimated_latency_us=lat_us,
                estimated_energy_j=energy_j,
                estimated_start_time_us=est_start,
                metadata={
                    "method": "nsga2",
                    "pareto_front_size": len(pareto_front),
                    "hypervolume": self._last_hypervolume,
                },
            ))

        return results

    # ------------------------------------------------------------------
    # Knee-point selection
    # ------------------------------------------------------------------

    def _select_knee_point(
        self, pareto_front: List[Any]
    ) -> int:
        """Select the knee point from a Pareto front.

        The knee point is the solution with the maximum distance to the
        line connecting the two extreme points of the front when projected
        into normalised objective space.

        Args:
            pareto_front: List of individuals with ``.fitness.values``.

        Returns:
            Index of the knee-point individual in *pareto_front*.
        """
        if len(pareto_front) <= 1:
            return 0
        if len(pareto_front) == 2:
            return 0

        # Extract objective values.
        obj_matrix = np.array(
            [ind.fitness.values for ind in pareto_front], dtype=np.float64
        )

        # Normalise each objective to [0, 1].
        mins = obj_matrix.min(axis=0)
        maxs = obj_matrix.max(axis=0)
        ranges = maxs - mins
        ranges[ranges == 0] = 1.0  # avoid division by zero
        normalised = (obj_matrix - mins) / ranges

        # Line from first to last point (sorted by first objective).
        sort_idx = np.argsort(normalised[:, 0])
        p1 = normalised[sort_idx[0]]
        p2 = normalised[sort_idx[-1]]

        line_vec = p2 - p1
        line_len = np.linalg.norm(line_vec)
        if line_len < 1e-12:
            return 0

        line_unit = line_vec / line_len

        # Compute perpendicular distance of each point to the line.
        max_dist = -1.0
        knee_idx = 0
        for i in range(len(normalised)):
            point_vec = normalised[i] - p1
            proj_length = np.dot(point_vec, line_unit)
            proj_vec = proj_length * line_unit
            perp_vec = point_vec - proj_vec
            dist = np.linalg.norm(perp_vec)
            if dist > max_dist:
                max_dist = dist
                knee_idx = i

        return knee_idx

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_pareto_front(self) -> List[Tuple[float, ...]]:
        """Return the last computed Pareto front.

        Returns:
            List of objective-value tuples from the most recent NSGA-II
            run.  Empty if no NSGA-II run has been performed.
        """
        return list(self._last_pareto_front)

    def get_hypervolume(self) -> float:
        """Return the hypervolume indicator of the last Pareto front.

        Returns:
            Hypervolume value.  ``0.0`` if no front has been computed.
        """
        return self._last_hypervolume

    def _compute_hypervolume(
        self, front: List[Tuple[float, ...]]
    ) -> float:
        """Approximate hypervolume of a Pareto front relative to a reference point.

        Uses a simple 2-D sweep algorithm when there are two objectives,
        or a Monte-Carlo approximation for higher dimensions.

        Args:
            front: List of objective-value tuples.

        Returns:
            Hypervolume value.
        """
        if not front:
            return 0.0

        n_obj = len(front[0])
        # Reference point: worst value in each objective * 1.1.
        ref = tuple(max(f[i] for f in front) * 1.1 + 1.0 for i in range(n_obj))

        if n_obj == 2:
            return self._hypervolume_2d(front, ref)

        # Monte-Carlo approximation for > 2 objectives.
        return self._hypervolume_mc(front, ref, n_samples=10_000)

    def _hypervolume_2d(
        self,
        front: List[Tuple[float, ...]],
        ref: Tuple[float, ...],
    ) -> float:
        """Exact 2-D hypervolume via sweep line.

        Args:
            front: Pareto front points (minimisation).
            ref: Reference point.

        Returns:
            Hypervolume value.
        """
        # Filter dominated by reference.
        filtered = [p for p in front if p[0] < ref[0] and p[1] < ref[1]]
        if not filtered:
            return 0.0
        # Sort by first objective ascending.
        sorted_pts = sorted(filtered, key=lambda p: p[0])

        hv = 0.0
        prev_y = ref[1]
        for i, pt in enumerate(sorted_pts):
            x_width = (
                (sorted_pts[i + 1][0] if i + 1 < len(sorted_pts) else ref[0])
                - pt[0]
            )
            hv += x_width * (prev_y - pt[1])
            prev_y = min(prev_y, pt[1])

        return max(0.0, hv)

    def _hypervolume_mc(
        self,
        front: List[Tuple[float, ...]],
        ref: Tuple[float, ...],
        n_samples: int = 10_000,
    ) -> float:
        """Monte-Carlo hypervolume approximation.

        Args:
            front: Pareto front points.
            ref: Reference point.
            n_samples: Number of random samples.

        Returns:
            Approximate hypervolume.
        """
        n_obj = len(ref)
        # Compute bounding box.
        ideal = tuple(min(f[i] for f in front) for i in range(n_obj))
        vol_bbox = 1.0
        for i in range(n_obj):
            vol_bbox *= ref[i] - ideal[i]

        if vol_bbox <= 0:
            return 0.0

        rng = np.random.default_rng(seed=42)
        hits = 0
        for _ in range(n_samples):
            sample = tuple(
                rng.uniform(ideal[i], ref[i]) for i in range(n_obj)
            )
            # Check if any front point dominates the sample.
            for pt in front:
                if all(pt[i] <= sample[i] for i in range(n_obj)):
                    hits += 1
                    break

        return vol_bbox * (hits / n_samples)

    def __repr__(self) -> str:
        return (
            f"MultiObjectiveOptimizer(method={self._method!r}, "
            f"pop={self._pop_size}, gen={self._generations}, "
            f"weights={self._weights})"
        )
