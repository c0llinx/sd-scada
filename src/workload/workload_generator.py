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

"""Synthetic workload trace generator for SD-SCADA simulation.

Generates task streams with configurable arrival patterns (periodic, Poisson,
bursty, mixed) and DAG workloads for evaluating scheduling algorithms under
realistic SCADA/CPS conditions.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from sd_scada_workload.src.workload.task import Task, TaskPriority, TaskStatus
from sd_scada_workload.src.workload.task_graph import TaskGraph, TaskGraphBuilder


# Default task profiles keyed by task type.
_DEFAULT_PROFILES: Dict[str, Dict[str, Any]] = {
    "sensing": {
        "wcet_range_us": (50, 200),
        "deadline_us": 1000,
        "priority": TaskPriority.MEDIUM,
        "memory_mb": 8,
        "data_size_kb": 16,
        "requires_gpu": False,
    },
    "perception": {
        "wcet_range_us": (200, 2000),
        "deadline_us": 5000,
        "priority": TaskPriority.HIGH,
        "memory_mb": 128,
        "data_size_kb": 512,
        "requires_gpu": True,
    },
    "planning": {
        "wcet_range_us": (100, 1000),
        "deadline_us": 3000,
        "priority": TaskPriority.HIGH,
        "memory_mb": 64,
        "data_size_kb": 64,
        "requires_gpu": False,
    },
    "actuation": {
        "wcet_range_us": (20, 100),
        "deadline_us": 500,
        "priority": TaskPriority.CRITICAL,
        "memory_mb": 4,
        "data_size_kb": 8,
        "requires_gpu": False,
    },
    "monitoring": {
        "wcet_range_us": (50, 500),
        "deadline_us": 10000,
        "priority": TaskPriority.LOW,
        "memory_mb": 16,
        "data_size_kb": 32,
        "requires_gpu": False,
    },
}


class WorkloadGenerator:
    """Synthetic workload generator for SD-SCADA experiments.

    Creates streams of :class:`Task` objects and :class:`TaskGraph` DAGs
    using configurable arrival patterns and task profiles.

    The ``config`` dictionary may contain a ``"profiles"`` key that maps task
    type names to profile dictionaries with keys ``wcet_range_us``,
    ``deadline_us``, ``priority``, ``memory_mb``, ``data_size_kb``, and
    ``requires_gpu``.  Missing keys fall back to built-in defaults.

    Args:
        config: Configuration dictionary.
        rng: NumPy random number generator for reproducibility.

    Example:
        >>> rng = numpy.random.default_rng(42)
        >>> gen = WorkloadGenerator(config={}, rng=rng)
        >>> tasks = gen.generate_periodic(rate_hz=100.0, duration_s=1.0,
        ...                               task_profile="sensing")
        >>> len(tasks)
        100
    """

    def __init__(self, config: Dict[str, Any], rng: np.random.Generator) -> None:
        self._config = config
        self._rng = rng
        self._profiles: Dict[str, Dict[str, Any]] = {}

        # Merge user-provided profiles with defaults.
        for ttype, default_prof in _DEFAULT_PROFILES.items():
            user_prof = config.get("profiles", {}).get(ttype, {})
            merged = {**default_prof, **user_prof}
            self._profiles[ttype] = merged

        # Also include any user-defined types not in defaults.
        for ttype, user_prof in config.get("profiles", {}).items():
            if ttype not in self._profiles:
                self._profiles[ttype] = user_prof

        self._task_counter: int = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _create_task(self, task_type: str, arrival_time_us: int) -> Task:
        """Create a single task from a profile.

        Args:
            task_type: The task type string, used to look up the profile.
            arrival_time_us: Absolute arrival time in microseconds.

        Returns:
            A new :class:`Task` instance with randomised WCET within the
            profile range.

        Raises:
            KeyError: If the task type has no associated profile.
        """
        if task_type not in self._profiles:
            raise KeyError(
                f"No profile found for task type '{task_type}'. "
                f"Available: {list(self._profiles.keys())}"
            )

        prof = self._profiles[task_type]
        wcet_min, wcet_max = prof["wcet_range_us"]
        wcet = int(self._rng.integers(wcet_min, wcet_max + 1))

        task_id = f"task_{task_type}_{self._task_counter}"
        self._task_counter += 1

        return Task(
            task_id=task_id,
            task_type=task_type,
            wcet_us=wcet,
            deadline_us=prof["deadline_us"],
            arrival_time_us=arrival_time_us,
            priority=prof["priority"],
            memory_mb=prof["memory_mb"],
            data_size_kb=prof["data_size_kb"],
            requires_gpu=prof.get("requires_gpu", False),
        )

    # ------------------------------------------------------------------
    # Arrival-pattern generators
    # ------------------------------------------------------------------

    def generate_periodic(
        self,
        rate_hz: float,
        duration_s: float,
        task_profile: str,
    ) -> List[Task]:
        """Generate tasks with strictly periodic arrivals.

        Args:
            rate_hz: Task arrival rate in hertz (tasks per second).
            duration_s: Total duration of the generated trace in seconds.
            task_profile: Task type / profile name.

        Returns:
            Ordered list of :class:`Task` objects with evenly spaced arrival
            times.

        Raises:
            ValueError: If *rate_hz* is non-positive.
        """
        if rate_hz <= 0:
            raise ValueError(f"rate_hz must be positive, got {rate_hz}.")

        period_us = int(1_000_000 / rate_hz)
        duration_us = int(duration_s * 1_000_000)

        tasks: List[Task] = []
        t = 0
        while t < duration_us:
            tasks.append(self._create_task(task_profile, arrival_time_us=t))
            t += period_us

        return tasks

    def generate_poisson(
        self,
        rate_hz: float,
        duration_s: float,
        task_profile: str,
    ) -> List[Task]:
        """Generate tasks with Poisson (exponential inter-arrival) arrivals.

        Args:
            rate_hz: Average arrival rate in hertz.
            duration_s: Total duration of the generated trace in seconds.
            task_profile: Task type / profile name.

        Returns:
            Ordered list of :class:`Task` objects with Poisson-distributed
            arrival times.

        Raises:
            ValueError: If *rate_hz* is non-positive.
        """
        if rate_hz <= 0:
            raise ValueError(f"rate_hz must be positive, got {rate_hz}.")

        mean_interarrival_us = 1_000_000 / rate_hz
        duration_us = int(duration_s * 1_000_000)

        tasks: List[Task] = []
        t: float = 0.0
        while t < duration_us:
            tasks.append(
                self._create_task(task_profile, arrival_time_us=int(t))
            )
            interarrival = self._rng.exponential(mean_interarrival_us)
            t += interarrival

        return tasks

    def generate_bursty(
        self,
        base_rate_hz: float,
        burst_prob: float,
        burst_mult: int,
        duration_s: float,
        task_profile: str = "sensing",
    ) -> List[Task]:
        """Generate tasks with bursty arrivals.

        At each base-period tick, there is a probability *burst_prob* that a
        burst occurs. During a burst, *burst_mult* tasks arrive
        simultaneously instead of one.

        Args:
            base_rate_hz: Base arrival rate in hertz.
            burst_prob: Probability of a burst at each period tick
                (0.0 to 1.0).
            burst_mult: Number of tasks generated during a burst.
            duration_s: Total duration of the generated trace in seconds.
            task_profile: Task type / profile name.

        Returns:
            Ordered list of :class:`Task` objects.

        Raises:
            ValueError: If *base_rate_hz* is non-positive or *burst_prob*
                is outside [0, 1].
        """
        if base_rate_hz <= 0:
            raise ValueError(f"base_rate_hz must be positive, got {base_rate_hz}.")
        if not (0.0 <= burst_prob <= 1.0):
            raise ValueError(f"burst_prob must be in [0, 1], got {burst_prob}.")

        period_us = int(1_000_000 / base_rate_hz)
        duration_us = int(duration_s * 1_000_000)

        tasks: List[Task] = []
        t = 0
        while t < duration_us:
            if self._rng.random() < burst_prob:
                # Burst: generate burst_mult tasks at this instant.
                for _ in range(burst_mult):
                    tasks.append(
                        self._create_task(task_profile, arrival_time_us=t)
                    )
            else:
                tasks.append(self._create_task(task_profile, arrival_time_us=t))
            t += period_us

        return tasks

    def generate_mixed(
        self,
        config: Dict[str, Any],
        duration_s: float,
    ) -> List[Task]:
        """Generate a mixed workload combining multiple arrival patterns.

        The *config* dictionary should contain a ``"streams"`` key with a list
        of stream specifications, each containing:

        - ``"pattern"``: one of ``"periodic"``, ``"poisson"``, ``"bursty"``.
        - ``"task_profile"``: task type / profile name.
        - ``"rate_hz"``: arrival rate.
        - (For bursty) ``"burst_prob"`` and ``"burst_mult"``.

        All streams are generated independently and merged into a single
        arrival-time-sorted list.

        Args:
            config: Configuration dictionary with a ``"streams"`` key.
            duration_s: Total duration for all streams in seconds.

        Returns:
            Merged and time-sorted list of :class:`Task` objects.

        Raises:
            ValueError: If an unknown pattern is specified.
        """
        all_tasks: List[Task] = []

        for stream in config.get("streams", []):
            pattern = stream["pattern"]
            profile = stream["task_profile"]
            rate = stream["rate_hz"]

            if pattern == "periodic":
                all_tasks.extend(
                    self.generate_periodic(rate, duration_s, profile)
                )
            elif pattern == "poisson":
                all_tasks.extend(
                    self.generate_poisson(rate, duration_s, profile)
                )
            elif pattern == "bursty":
                all_tasks.extend(
                    self.generate_bursty(
                        base_rate_hz=rate,
                        burst_prob=stream.get("burst_prob", 0.1),
                        burst_mult=stream.get("burst_mult", 5),
                        duration_s=duration_s,
                        task_profile=profile,
                    )
                )
            else:
                raise ValueError(f"Unknown arrival pattern: '{pattern}'.")

        # Sort by arrival time (stable).
        all_tasks.sort(key=lambda t: t.arrival_time_us)
        return all_tasks

    # ------------------------------------------------------------------
    # DAG workload generation
    # ------------------------------------------------------------------

    def generate_dag_workload(
        self,
        num_dags: int,
        arrival_pattern: str = "periodic",
        rate_hz: float = 10.0,
        dag_type: str = "pipeline",
        task_types: Optional[List[str]] = None,
        wcet_range_us: tuple[int, int] = (50, 1000),
        deadline_us: int = 5000,
        edge_prob: float = 0.3,
        tasks_per_dag: int = 5,
    ) -> List[TaskGraph]:
        """Generate a sequence of DAG workloads with configurable arrivals.

        Each DAG is assigned an arrival time based on the chosen arrival
        pattern. Tasks within each DAG share the same arrival time.

        Args:
            num_dags: Number of DAGs to generate.
            arrival_pattern: Arrival pattern for DAGs. One of ``"periodic"``
                or ``"poisson"``.
            rate_hz: DAG arrival rate in hertz.
            dag_type: Topology of each DAG. One of ``"pipeline"``,
                ``"fork_join"``, ``"diamond"``, or ``"random"``.
            task_types: Task types used in the DAG. Defaults to the five
                standard SCADA types.
            wcet_range_us: Range of WCET values for random DAGs.
            deadline_us: End-to-end deadline for each DAG.
            edge_prob: Edge probability for random DAGs.
            tasks_per_dag: Number of tasks per DAG (used for pipeline and
                random topologies).

        Returns:
            List of :class:`TaskGraph` instances ordered by arrival time.

        Raises:
            ValueError: If an unknown *arrival_pattern* or *dag_type* is
                provided.
        """
        if task_types is None:
            task_types = ["sensing", "perception", "planning", "actuation", "monitoring"]

        # Compute arrival times for each DAG.
        arrival_times_us: List[int] = []
        if arrival_pattern == "periodic":
            period_us = int(1_000_000 / rate_hz)
            arrival_times_us = [i * period_us for i in range(num_dags)]
        elif arrival_pattern == "poisson":
            mean_interarrival_us = 1_000_000 / rate_hz
            t: float = 0.0
            for _ in range(num_dags):
                arrival_times_us.append(int(t))
                t += self._rng.exponential(mean_interarrival_us)
        else:
            raise ValueError(f"Unknown arrival pattern: '{arrival_pattern}'.")

        dags: List[TaskGraph] = []
        for idx, arr_time in enumerate(arrival_times_us):
            dag_id = f"dag_{idx}"

            if dag_type == "pipeline":
                types_subset = (task_types * ((tasks_per_dag // len(task_types)) + 1))[
                    :tasks_per_dag
                ]
                wcets = [
                    int(self._rng.integers(wcet_range_us[0], wcet_range_us[1] + 1))
                    for _ in range(tasks_per_dag)
                ]
                tg = TaskGraphBuilder.build_pipeline(
                    task_types=types_subset,
                    wcet_us_list=wcets,
                    deadline_us=deadline_us,
                    arrival_time_us=arr_time,
                    dag_id=dag_id,
                )
            elif dag_type == "fork_join":
                fork_type = task_types[0]
                join_type = task_types[-1]
                n_parallel = max(1, tasks_per_dag - 2)
                par_types = (task_types[1:-1] * (n_parallel // max(1, len(task_types) - 2) + 1))[
                    :n_parallel
                ]
                par_wcets = [
                    int(self._rng.integers(wcet_range_us[0], wcet_range_us[1] + 1))
                    for _ in range(n_parallel)
                ]
                tg = TaskGraphBuilder.build_fork_join(
                    fork_task_type=fork_type,
                    fork_wcet_us=int(
                        self._rng.integers(wcet_range_us[0], wcet_range_us[1] + 1)
                    ),
                    parallel_task_types=par_types,
                    parallel_wcet_us_list=par_wcets,
                    join_task_type=join_type,
                    join_wcet_us=int(
                        self._rng.integers(wcet_range_us[0], wcet_range_us[1] + 1)
                    ),
                    deadline_us=deadline_us,
                    arrival_time_us=arr_time,
                    dag_id=dag_id,
                )
            elif dag_type == "diamond":
                d_types = (task_types * 2)[:4]
                d_wcets = [
                    int(self._rng.integers(wcet_range_us[0], wcet_range_us[1] + 1))
                    for _ in range(4)
                ]
                tg = TaskGraphBuilder.build_diamond(
                    task_types=d_types,
                    wcet_us_list=d_wcets,
                    deadline_us=deadline_us,
                    arrival_time_us=arr_time,
                    dag_id=dag_id,
                )
            elif dag_type == "random":
                tg = TaskGraphBuilder.build_random_dag(
                    num_tasks=tasks_per_dag,
                    edge_prob=edge_prob,
                    rng=self._rng,
                    task_types=task_types,
                    wcet_range_us=wcet_range_us,
                    deadline_us=deadline_us,
                    arrival_time_us=arr_time,
                    dag_id=dag_id,
                )
            else:
                raise ValueError(f"Unknown DAG type: '{dag_type}'.")

            dags.append(tg)

        return dags
