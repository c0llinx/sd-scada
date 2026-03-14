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

"""Autonomous mobile robot (AMR) fleet model for the SD-SCADA simulator.

Each robot in the fleet periodically generates a four-stage control DAG:

    lidar_processing --> path_planning --> obstacle_avoidance --> coordination

LIDAR processing runs at a high frequency (10 Hz per robot), with
path planning and obstacle avoidance depending on the LIDAR output, and
a fleet-wide coordination task aggregating decisions across all robots.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np

from src.workload.task import Task, TaskPriority, TaskStatus
from src.physical_ai.robotic_arm import TaskGraph


# ---------------------------------------------------------------------------
# Per-stage task profiles for a single AMR.
# ---------------------------------------------------------------------------

_AMR_STAGE_PROFILES: List[Dict[str, Any]] = [
    {
        "name": "lidar_processing",
        "wcet_us": 2000,
        "deadline_us": 10000,
        "priority": TaskPriority.HIGH,
        "memory_mb": 256,
        "data_size_kb": 4096,
        "requires_gpu": True,
    },
    {
        "name": "path_planning",
        "wcet_us": 5000,
        "deadline_us": 20000,
        "priority": TaskPriority.MEDIUM,
        "memory_mb": 128,
        "data_size_kb": 512,
        "requires_gpu": False,
    },
    {
        "name": "obstacle_avoidance",
        "wcet_us": 1000,
        "deadline_us": 5000,
        "priority": TaskPriority.HIGH,
        "memory_mb": 64,
        "data_size_kb": 256,
        "requires_gpu": False,
    },
    {
        "name": "coordination",
        "wcet_us": 3000,
        "deadline_us": 50000,
        "priority": TaskPriority.MEDIUM,
        "memory_mb": 32,
        "data_size_kb": 128,
        "requires_gpu": False,
    },
]


@dataclass
class AMRFleet:
    """Model of an autonomous mobile robot fleet.

    The fleet consists of *num_robots* robots, each running a periodic
    control loop that produces LIDAR processing, path planning, obstacle
    avoidance, and inter-robot coordination tasks.

    Attributes:
        fleet_id: Unique identifier for this fleet.
        num_robots: Number of robots in the fleet.
        control_frequency_hz: Per-robot control loop frequency in Hz
            (default 10 Hz, i.e. one cycle every 100 ms).

    Example:
        >>> import numpy as np
        >>> fleet = AMRFleet(fleet_id="fleet_0", num_robots=5)
        >>> tasks = fleet.generate_fleet_tasks(
        ...     duration_s=1.0, rng=np.random.default_rng(42)
        ... )
        >>> len(tasks) > 0
        True
    """

    fleet_id: str
    num_robots: int
    control_frequency_hz: float = 10.0

    # -- task generation ---------------------------------------------------

    def generate_fleet_tasks(
        self,
        duration_s: float,
        rng: np.random.Generator,
    ) -> List[Task]:
        """Generate all fleet control tasks over a simulation duration.

        For each robot, a four-stage DAG is generated at the control
        frequency.  The coordination stage of each robot depends on the
        obstacle-avoidance output of all robots in the same cycle, creating
        a fan-in pattern.

        Args:
            duration_s: Duration of the simulation in seconds.
            rng: Numpy random generator for execution time jitter.

        Returns:
            Flat list of :class:`Task` objects for all robots across all
            control cycles.
        """
        period_us = int(1_000_000 / self.control_frequency_hz)
        num_cycles = int(duration_s * self.control_frequency_hz)
        all_tasks: List[Task] = []

        for cycle_idx in range(num_cycles):
            arrival_us = cycle_idx * period_us

            # Collect obstacle-avoidance task IDs for the coordination
            # fan-in dependency.
            oa_task_ids: List[str] = []

            # Per-robot stages (lidar, path planning, obstacle avoidance).
            per_robot_tasks: List[Task] = []
            for robot_idx in range(self.num_robots):
                dag_id = (
                    f"{self.fleet_id}_r{robot_idx}_cycle_{cycle_idx}"
                )
                prev_task_id = ""

                for stage_idx, profile in enumerate(_AMR_STAGE_PROFILES[:3]):
                    task_id = f"{dag_id}_{profile['name']}"
                    wcet = profile["wcet_us"]
                    actual_exec = int(rng.uniform(0.5 * wcet, wcet))

                    dependencies: List[str] = []
                    if prev_task_id:
                        dependencies.append(prev_task_id)

                    task = Task(
                        task_id=task_id,
                        task_type=profile["name"],
                        wcet_us=wcet,
                        deadline_us=profile["deadline_us"],
                        arrival_time_us=arrival_us,
                        priority=profile["priority"],
                        memory_mb=profile["memory_mb"],
                        data_size_kb=profile["data_size_kb"],
                        actual_exec_us=actual_exec,
                        requires_gpu=profile["requires_gpu"],
                        source_node_id=f"{self.fleet_id}_robot_{robot_idx}",
                        dependencies=dependencies,
                        dag_id=dag_id,
                    )
                    per_robot_tasks.append(task)
                    prev_task_id = task_id

                # The last per-robot stage is obstacle_avoidance.
                oa_task_ids.append(prev_task_id)

            all_tasks.extend(per_robot_tasks)

            # Fleet-wide coordination task depends on all obstacle-avoidance
            # outputs from this cycle.
            coord_profile = _AMR_STAGE_PROFILES[3]
            coord_dag_id = f"{self.fleet_id}_coord_cycle_{cycle_idx}"
            coord_task_id = f"{coord_dag_id}_{coord_profile['name']}"
            wcet = coord_profile["wcet_us"]
            actual_exec = int(rng.uniform(0.5 * wcet, wcet))

            coord_task = Task(
                task_id=coord_task_id,
                task_type=coord_profile["name"],
                wcet_us=wcet,
                deadline_us=coord_profile["deadline_us"],
                arrival_time_us=arrival_us,
                priority=coord_profile["priority"],
                memory_mb=coord_profile["memory_mb"],
                data_size_kb=coord_profile["data_size_kb"],
                actual_exec_us=actual_exec,
                requires_gpu=coord_profile["requires_gpu"],
                source_node_id=self.fleet_id,
                dependencies=list(oa_task_ids),
                dag_id=coord_dag_id,
            )
            all_tasks.append(coord_task)

        return all_tasks

    def get_task_dag(self) -> TaskGraph:
        """Return a single control-cycle DAG for the fleet at time zero.

        Returns:
            A :class:`TaskGraph` representing one fleet control cycle,
            including per-robot stages and the fleet-wide coordination task.
        """
        rng = np.random.default_rng(0)
        period_us = int(1_000_000 / self.control_frequency_hz)
        dag_id = f"{self.fleet_id}_cycle_0"
        dag = TaskGraph(dag_id=dag_id)
        oa_task_ids: List[str] = []

        for robot_idx in range(self.num_robots):
            robot_dag_id = f"{self.fleet_id}_r{robot_idx}_cycle_0"
            prev_task_id = ""

            for profile in _AMR_STAGE_PROFILES[:3]:
                task_id = f"{robot_dag_id}_{profile['name']}"
                wcet = profile["wcet_us"]
                actual_exec = int(rng.uniform(0.5 * wcet, wcet))

                dependencies: List[str] = []
                if prev_task_id:
                    dependencies.append(prev_task_id)

                task = Task(
                    task_id=task_id,
                    task_type=profile["name"],
                    wcet_us=wcet,
                    deadline_us=profile["deadline_us"],
                    arrival_time_us=0,
                    priority=profile["priority"],
                    memory_mb=profile["memory_mb"],
                    data_size_kb=profile["data_size_kb"],
                    actual_exec_us=actual_exec,
                    requires_gpu=profile["requires_gpu"],
                    source_node_id=f"{self.fleet_id}_robot_{robot_idx}",
                    dependencies=dependencies,
                    dag_id=robot_dag_id,
                )
                dag.tasks.append(task)
                if prev_task_id:
                    dag.edges.append((prev_task_id, task_id))
                prev_task_id = task_id

            oa_task_ids.append(prev_task_id)

        # Coordination task.
        coord_profile = _AMR_STAGE_PROFILES[3]
        coord_task_id = f"{dag_id}_{coord_profile['name']}"
        wcet = coord_profile["wcet_us"]
        actual_exec = int(rng.uniform(0.5 * wcet, wcet))

        coord_task = Task(
            task_id=coord_task_id,
            task_type=coord_profile["name"],
            wcet_us=wcet,
            deadline_us=coord_profile["deadline_us"],
            arrival_time_us=0,
            priority=coord_profile["priority"],
            memory_mb=coord_profile["memory_mb"],
            data_size_kb=coord_profile["data_size_kb"],
            actual_exec_us=actual_exec,
            requires_gpu=coord_profile["requires_gpu"],
            source_node_id=self.fleet_id,
            dependencies=list(oa_task_ids),
            dag_id=dag_id,
        )
        dag.tasks.append(coord_task)
        for oa_id in oa_task_ids:
            dag.edges.append((oa_id, coord_task_id))

        return dag

    def __repr__(self) -> str:
        return (
            f"AMRFleet(fleet_id={self.fleet_id!r}, "
            f"num_robots={self.num_robots}, "
            f"freq={self.control_frequency_hz}Hz)"
        )
