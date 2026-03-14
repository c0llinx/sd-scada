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

"""6-DOF robotic arm control loop model for the SD-SCADA simulator.

Each control cycle generates a four-stage DAG:

    sensing --> perception --> planning --> actuation

The stages model joint-encoder reading, forward kinematics, trajectory
interpolation, and motor command dispatch respectively.  Tasks are
generated at the control frequency of the arm (default 1 kHz).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np

from src.workload.task import Task, TaskPriority, TaskStatus


# ---------------------------------------------------------------------------
# Lightweight task graph container (avoids circular import with workload
# module if TaskGraph is defined there later).
# ---------------------------------------------------------------------------

@dataclass
class TaskGraph:
    """A directed acyclic graph (DAG) of tasks.

    Attributes:
        dag_id: Unique identifier for this DAG.
        tasks: Ordered list of tasks in the DAG.
        edges: List of ``(predecessor_id, successor_id)`` dependency edges.
    """

    dag_id: str
    tasks: List[Task] = field(default_factory=list)
    edges: List[Tuple[str, str]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Per-stage task profiles.
# ---------------------------------------------------------------------------

_STAGE_PROFILES: List[Dict[str, Any]] = [
    {
        "name": "sensing",
        "wcet_us": 100,
        "deadline_us": 500,
        "priority": TaskPriority.HIGH,
        "memory_mb": 5,
        "data_size_kb": 10,
        "requires_gpu": False,
    },
    {
        "name": "perception",
        "wcet_us": 300,
        "deadline_us": 2000,
        "priority": TaskPriority.HIGH,
        "memory_mb": 50,
        "data_size_kb": 100,
        "requires_gpu": False,
    },
    {
        "name": "planning",
        "wcet_us": 500,
        "deadline_us": 5000,
        "priority": TaskPriority.MEDIUM,
        "memory_mb": 30,
        "data_size_kb": 20,
        "requires_gpu": False,
    },
    {
        "name": "actuation",
        "wcet_us": 50,
        "deadline_us": 500,
        "priority": TaskPriority.CRITICAL,
        "memory_mb": 2,
        "data_size_kb": 1,
        "requires_gpu": False,
    },
]


@dataclass
class RoboticArm:
    """Model of a 6-DOF robotic arm control loop.

    The arm periodically generates a four-stage task DAG at its control
    frequency:

    1. **Sensing** -- read joint encoders (100 us WCET, 500 us deadline).
    2. **Perception** -- forward kinematics (300 us WCET, 2000 us deadline).
    3. **Planning** -- trajectory interpolation (500 us WCET, 5000 us deadline).
    4. **Actuation** -- send joint commands (50 us WCET, 500 us deadline).

    Attributes:
        arm_id: Unique identifier for this robotic arm.
        num_joints: Number of degrees of freedom (default 6).
        control_frequency_hz: Control loop frequency in Hz (default 1000).
        max_joint_velocity: Maximum angular velocity per joint in rad/s.

    Example:
        >>> import numpy as np
        >>> arm = RoboticArm(arm_id="arm_0")
        >>> tasks = arm.generate_control_tasks(duration_s=0.01,
        ...                                    rng=np.random.default_rng(42))
        >>> len(tasks)  # 10 cycles * 4 stages = 40
        40
    """

    arm_id: str
    num_joints: int = 6
    control_frequency_hz: float = 1000.0
    max_joint_velocity: float = 3.14  # rad/s

    # -- task generation ---------------------------------------------------

    def generate_control_tasks(
        self,
        duration_s: float,
        rng: np.random.Generator,
    ) -> List[Task]:
        """Generate all control-cycle tasks over a simulation duration.

        Args:
            duration_s: Duration of the simulation in seconds.
            rng: Numpy random generator for jittering actual execution
                times.

        Returns:
            Flat list of :class:`Task` objects covering all control cycles
            within the specified duration.
        """
        period_us = int(1_000_000 / self.control_frequency_hz)
        num_cycles = int(duration_s * self.control_frequency_hz)
        tasks: List[Task] = []

        for cycle_idx in range(num_cycles):
            arrival_us = cycle_idx * period_us
            dag = self._build_cycle_dag(cycle_idx, arrival_us, rng)
            tasks.extend(dag.tasks)

        return tasks

    def get_task_dag(self) -> TaskGraph:
        """Return a single control-cycle DAG at time zero.

        This is useful for inspecting the DAG structure without generating
        a full workload trace.

        Returns:
            A :class:`TaskGraph` representing one control cycle.
        """
        rng = np.random.default_rng(0)
        return self._build_cycle_dag(cycle_idx=0, arrival_us=0, rng=rng)

    def get_safety_constraints(self) -> Dict[str, Any]:
        """Return the safety constraints for this robotic arm.

        Returns:
            Dictionary containing maximum allowable latencies per stage,
            the overall control-loop deadline, and the maximum tolerable
            deadline-miss ratio.
        """
        period_us = int(1_000_000 / self.control_frequency_hz)
        return {
            "arm_id": self.arm_id,
            "control_period_us": period_us,
            "max_sensing_latency_us": 500,
            "max_perception_latency_us": 2000,
            "max_planning_latency_us": 5000,
            "max_actuation_latency_us": 500,
            "max_e2e_latency_us": period_us,
            "max_deadline_miss_ratio": 0.001,
            "num_joints": self.num_joints,
            "max_joint_velocity_rad_s": self.max_joint_velocity,
        }

    # -- internal ----------------------------------------------------------

    def _build_cycle_dag(
        self,
        cycle_idx: int,
        arrival_us: int,
        rng: np.random.Generator,
    ) -> TaskGraph:
        """Build a single sensing->perception->planning->actuation DAG.

        Args:
            cycle_idx: Index of the control cycle (used for ID generation).
            arrival_us: Absolute arrival time of the cycle.
            rng: Numpy random generator for actual execution time jitter.

        Returns:
            A :class:`TaskGraph` for one control cycle.
        """
        dag_id = f"{self.arm_id}_cycle_{cycle_idx}"
        dag = TaskGraph(dag_id=dag_id)
        prev_task_id: str = ""

        for stage_idx, profile in enumerate(_STAGE_PROFILES):
            task_id = f"{dag_id}_{profile['name']}"
            # Actual execution time: uniform in [0.5 * WCET, WCET].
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
                source_node_id=self.arm_id,
                dependencies=dependencies,
                dag_id=dag_id,
            )
            dag.tasks.append(task)

            if prev_task_id:
                dag.edges.append((prev_task_id, task_id))
            prev_task_id = task_id

        return dag

    def __repr__(self) -> str:
        return (
            f"RoboticArm(arm_id={self.arm_id!r}, "
            f"joints={self.num_joints}, "
            f"freq={self.control_frequency_hz}Hz)"
        )
