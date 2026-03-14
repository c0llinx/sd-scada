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

"""Statistical workload characterisation for SD-SCADA.

Provides :class:`WorkloadProfile` which analyses a list of completed (or
planned) tasks and reports arrival-rate statistics, execution-time
distributions, burstiness indices, utilisation demand, and per-type
proportions.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from sd_scada_workload.src.workload.task import Task


class WorkloadProfile:
    """Statistical characterisation of a workload trace.

    Given a list of :class:`Task` objects, this class computes and caches
    various statistical summaries that are useful for capacity planning,
    scheduler evaluation, and workload comparison.

    Args:
        tasks: List of tasks to profile. Must contain at least one task.

    Raises:
        ValueError: If *tasks* is empty.

    Example:
        >>> profile = WorkloadProfile(tasks)
        >>> print(profile.get_arrival_rate())
        100.5
        >>> print(profile.summary())
    """

    def __init__(self, tasks: List[Task]) -> None:
        if not tasks:
            raise ValueError("Cannot profile an empty task list.")

        # Sort a copy by arrival time.
        self._tasks: List[Task] = sorted(tasks, key=lambda t: t.arrival_time_us)
        self._arrivals_us: np.ndarray = np.array(
            [t.arrival_time_us for t in self._tasks], dtype=np.int64
        )
        self._wcets_us: np.ndarray = np.array(
            [t.wcet_us for t in self._tasks], dtype=np.int64
        )
        self._interarrivals_us: np.ndarray = np.diff(self._arrivals_us).astype(
            np.float64
        )

    # ------------------------------------------------------------------
    # Arrival-rate statistics
    # ------------------------------------------------------------------

    def get_arrival_rate(self) -> float:
        """Compute the average task arrival rate.

        Returns:
            Average arrival rate in tasks per second. Returns ``0.0`` if all
            tasks share the same arrival time.
        """
        duration_us = float(self._arrivals_us[-1] - self._arrivals_us[0])
        if duration_us <= 0:
            return 0.0
        return len(self._tasks) / (duration_us / 1_000_000)

    def get_interarrival_distribution(self) -> Dict[str, Any]:
        """Fit a distribution to the inter-arrival times.

        Attempts to fit an exponential distribution (Poisson arrivals) and
        reports the goodness-of-fit via the Kolmogorov-Smirnov test.

        Returns:
            Dictionary with keys:

            - ``mean_us``: Mean inter-arrival time in microseconds.
            - ``std_us``: Standard deviation of inter-arrival times.
            - ``min_us``: Minimum inter-arrival time.
            - ``max_us``: Maximum inter-arrival time.
            - ``cv``: Coefficient of variation.
            - ``exponential_fit``: Dict with ``scale`` (1/lambda) and
              ``ks_pvalue`` from the K-S test against an exponential CDF.
        """
        if len(self._interarrivals_us) == 0:
            return {
                "mean_us": 0.0,
                "std_us": 0.0,
                "min_us": 0.0,
                "max_us": 0.0,
                "cv": 0.0,
                "exponential_fit": {"scale": 0.0, "ks_pvalue": 0.0},
            }

        ia = self._interarrivals_us
        mean_val = float(np.mean(ia))
        std_val = float(np.std(ia))
        cv = std_val / mean_val if mean_val > 0 else 0.0

        # Fit exponential distribution.
        loc, scale = sp_stats.expon.fit(ia, floc=0)
        ks_stat, ks_pvalue = sp_stats.kstest(ia, "expon", args=(loc, scale))

        return {
            "mean_us": mean_val,
            "std_us": std_val,
            "min_us": float(np.min(ia)),
            "max_us": float(np.max(ia)),
            "cv": cv,
            "exponential_fit": {
                "scale": float(scale),
                "ks_pvalue": float(ks_pvalue),
            },
        }

    # ------------------------------------------------------------------
    # Execution-time statistics
    # ------------------------------------------------------------------

    def get_execution_time_distribution(self) -> Dict[str, Dict[str, float]]:
        """Compute execution-time statistics per task type.

        Uses :attr:`wcet_us` as the representative execution time.

        Returns:
            Dictionary mapping each task type to a sub-dictionary with
            ``min``, ``max``, ``mean``, ``std``, and ``count``.
        """
        type_wcets: Dict[str, List[int]] = {}
        for t in self._tasks:
            type_wcets.setdefault(t.task_type, []).append(t.wcet_us)

        result: Dict[str, Dict[str, float]] = {}
        for ttype, wcets in type_wcets.items():
            arr = np.array(wcets, dtype=np.float64)
            result[ttype] = {
                "min": float(arr.min()),
                "max": float(arr.max()),
                "mean": float(arr.mean()),
                "std": float(arr.std()),
                "count": float(len(arr)),
            }
        return result

    # ------------------------------------------------------------------
    # Burstiness metrics
    # ------------------------------------------------------------------

    def get_burstiness_index(self) -> float:
        """Compute the index of dispersion for inter-arrival times.

        The index of dispersion (IDI) is defined as
        ``variance / mean``. A value of 1.0 corresponds to a Poisson
        process; values greater than 1.0 indicate bursty arrivals.

        Returns:
            Index of dispersion (variance-to-mean ratio). Returns ``0.0``
            if there are fewer than two distinct arrival times.
        """
        if len(self._interarrivals_us) == 0:
            return 0.0

        ia = self._interarrivals_us
        mean_val = float(np.mean(ia))
        if mean_val == 0:
            return 0.0
        return float(np.var(ia)) / mean_val

    def get_coefficient_of_variation(self) -> float:
        """Compute the coefficient of variation (CV) of inter-arrival times.

        The CV is ``std / mean``. For a Poisson process the CV equals 1.0.
        Values > 1.0 suggest bursty arrivals; values < 1.0 suggest more
        regular arrivals.

        Returns:
            Coefficient of variation. Returns ``0.0`` when undefined.
        """
        if len(self._interarrivals_us) == 0:
            return 0.0

        ia = self._interarrivals_us
        mean_val = float(np.mean(ia))
        if mean_val == 0:
            return 0.0
        return float(np.std(ia)) / mean_val

    # ------------------------------------------------------------------
    # Utilisation and proportions
    # ------------------------------------------------------------------

    def get_utilization_demand(self, num_nodes: int) -> float:
        """Estimate the utilisation demand placed on a cluster.

        Utilisation is computed as the total WCET divided by the total
        available compute time (trace duration times the number of nodes).
        A value above 1.0 indicates that the workload cannot be feasibly
        scheduled even under perfect load balancing.

        Args:
            num_nodes: Number of compute nodes in the cluster.

        Returns:
            Fractional utilisation demand (0.0 .. inf). Returns ``0.0`` if
            the trace has zero duration or *num_nodes* is non-positive.
        """
        if num_nodes <= 0:
            return 0.0

        duration_us = float(self._arrivals_us[-1] - self._arrivals_us[0])
        if duration_us <= 0:
            return 0.0

        total_wcet = float(np.sum(self._wcets_us))
        total_capacity = duration_us * num_nodes
        return total_wcet / total_capacity

    def get_task_type_proportions(self) -> Dict[str, float]:
        """Compute the fraction of tasks belonging to each type.

        Returns:
            Dictionary mapping task type names to their proportion
            (0.0 to 1.0).
        """
        counts: Dict[str, int] = {}
        for t in self._tasks:
            counts[t.task_type] = counts.get(t.task_type, 0) + 1

        n = len(self._tasks)
        return {ttype: count / n for ttype, count in counts.items()}

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summary(self) -> pd.DataFrame:
        """Produce a summary DataFrame of all workload profile metrics.

        Returns:
            A :class:`pandas.DataFrame` with one row per metric and columns
            ``metric`` and ``value``.
        """
        rows: List[Dict[str, Any]] = []

        rows.append({"metric": "num_tasks", "value": len(self._tasks)})
        rows.append({
            "metric": "duration_s",
            "value": float(self._arrivals_us[-1] - self._arrivals_us[0]) / 1_000_000,
        })
        rows.append({"metric": "arrival_rate_hz", "value": self.get_arrival_rate()})

        ia_dist = self.get_interarrival_distribution()
        rows.append({
            "metric": "interarrival_mean_us",
            "value": ia_dist["mean_us"],
        })
        rows.append({
            "metric": "interarrival_std_us",
            "value": ia_dist["std_us"],
        })
        rows.append({
            "metric": "interarrival_cv",
            "value": ia_dist["cv"],
        })

        rows.append({
            "metric": "burstiness_index",
            "value": self.get_burstiness_index(),
        })
        rows.append({
            "metric": "coefficient_of_variation",
            "value": self.get_coefficient_of_variation(),
        })

        rows.append({
            "metric": "wcet_mean_us",
            "value": float(np.mean(self._wcets_us)),
        })
        rows.append({
            "metric": "wcet_std_us",
            "value": float(np.std(self._wcets_us)),
        })
        rows.append({
            "metric": "wcet_min_us",
            "value": float(np.min(self._wcets_us)),
        })
        rows.append({
            "metric": "wcet_max_us",
            "value": float(np.max(self._wcets_us)),
        })

        proportions = self.get_task_type_proportions()
        for ttype, prop in sorted(proportions.items()):
            rows.append({
                "metric": f"proportion_{ttype}",
                "value": prop,
            })

        return pd.DataFrame(rows)
