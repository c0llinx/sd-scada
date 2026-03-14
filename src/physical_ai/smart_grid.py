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

"""Smart-grid microgrid frequency and voltage control model.

Each control cycle of the microgrid generates a four-stage DAG:

    voltage_measurement --> frequency_detection --> power_flow_calculation
                                                        |
                                                        v
                                                   relay_control

Voltage and frequency measurements are fused into a power-flow calculation
whose output drives relay control actions.  The cycle runs at 50 Hz
(matching the grid frequency monitoring period).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np

from src.workload.task import Task, TaskPriority, TaskStatus
from src.physical_ai.robotic_arm import TaskGraph


# ---------------------------------------------------------------------------
# Per-stage task profiles for microgrid control.
# ---------------------------------------------------------------------------

_GRID_STAGE_PROFILES: List[Dict[str, Any]] = [
    {
        "name": "voltage_measurement",
        "wcet_us": 200,
        "deadline_us": 2000,
        "priority": TaskPriority.HIGH,
        "memory_mb": 8,
        "data_size_kb": 16,
        "requires_gpu": False,
    },
    {
        "name": "frequency_detection",
        "wcet_us": 150,
        "deadline_us": 2000,
        "priority": TaskPriority.HIGH,
        "memory_mb": 8,
        "data_size_kb": 8,
        "requires_gpu": False,
    },
    {
        "name": "power_flow_calculation",
        "wcet_us": 1000,
        "deadline_us": 10000,
        "priority": TaskPriority.MEDIUM,
        "memory_mb": 64,
        "data_size_kb": 128,
        "requires_gpu": False,
    },
    {
        "name": "relay_control",
        "wcet_us": 100,
        "deadline_us": 1000,
        "priority": TaskPriority.CRITICAL,
        "memory_mb": 4,
        "data_size_kb": 2,
        "requires_gpu": False,
    },
]


@dataclass
class SmartGrid:
    """Model of a microgrid frequency/voltage control system.

    The microgrid consists of *num_buses* electrical buses.  A periodic
    control loop runs at the configured frequency (default 50 Hz) and
    generates a DAG of measurement, detection, calculation, and relay
    control tasks.

    Attributes:
        grid_id: Unique identifier for this microgrid.
        num_buses: Number of electrical buses in the microgrid.
        control_frequency_hz: Control loop frequency in Hz (default 50).

    Example:
        >>> import numpy as np
        >>> grid = SmartGrid(grid_id="grid_0", num_buses=10)
        >>> tasks = grid.generate_grid_tasks(
        ...     duration_s=0.1, rng=np.random.default_rng(42)
        ... )
        >>> len(tasks) > 0
        True
    """

    grid_id: str
    num_buses: int
    control_frequency_hz: float = 50.0

    # -- task generation ---------------------------------------------------

    def generate_grid_tasks(
        self,
        duration_s: float,
        rng: np.random.Generator,
    ) -> List[Task]:
        """Generate all microgrid control tasks over a simulation duration.

        For each control cycle, per-bus voltage measurement and frequency
        detection tasks are created.  A single power-flow calculation
        aggregates all bus measurements (fan-in), and a relay control task
        depends on the power-flow output.

        Args:
            duration_s: Duration of the simulation in seconds.
            rng: Numpy random generator for execution time jitter.

        Returns:
            Flat list of :class:`Task` objects for all control cycles.
        """
        period_us = int(1_000_000 / self.control_frequency_hz)
        num_cycles = int(duration_s * self.control_frequency_hz)
        all_tasks: List[Task] = []

        for cycle_idx in range(num_cycles):
            arrival_us = cycle_idx * period_us
            dag = self._build_cycle_dag(cycle_idx, arrival_us, rng)
            all_tasks.extend(dag.tasks)

        return all_tasks

    def get_task_dag(self) -> TaskGraph:
        """Return a single control-cycle DAG at time zero.

        Returns:
            A :class:`TaskGraph` representing one microgrid control cycle.
        """
        rng = np.random.default_rng(0)
        return self._build_cycle_dag(cycle_idx=0, arrival_us=0, rng=rng)

    # -- internal ----------------------------------------------------------

    def _build_cycle_dag(
        self,
        cycle_idx: int,
        arrival_us: int,
        rng: np.random.Generator,
    ) -> TaskGraph:
        """Build a single microgrid control DAG.

        Structure::

            [bus_0_voltage, bus_0_frequency, bus_1_voltage, ...]
                             \\       |       /
                          power_flow_calculation
                                   |
                             relay_control

        Args:
            cycle_idx: Index of the control cycle.
            arrival_us: Absolute arrival time of the cycle.
            rng: Numpy random generator for execution time jitter.

        Returns:
            A :class:`TaskGraph` for one control cycle.
        """
        dag_id = f"{self.grid_id}_cycle_{cycle_idx}"
        dag = TaskGraph(dag_id=dag_id)
        measurement_task_ids: List[str] = []

        # Per-bus measurement tasks (voltage + frequency).
        vm_profile = _GRID_STAGE_PROFILES[0]
        fd_profile = _GRID_STAGE_PROFILES[1]

        for bus_idx in range(self.num_buses):
            # Voltage measurement.
            vm_id = f"{dag_id}_bus{bus_idx}_voltage_measurement"
            vm_wcet = vm_profile["wcet_us"]
            vm_task = Task(
                task_id=vm_id,
                task_type=vm_profile["name"],
                wcet_us=vm_wcet,
                deadline_us=vm_profile["deadline_us"],
                arrival_time_us=arrival_us,
                priority=vm_profile["priority"],
                memory_mb=vm_profile["memory_mb"],
                data_size_kb=vm_profile["data_size_kb"],
                actual_exec_us=int(rng.uniform(0.5 * vm_wcet, vm_wcet)),
                requires_gpu=vm_profile["requires_gpu"],
                source_node_id=f"{self.grid_id}_bus_{bus_idx}",
                dag_id=dag_id,
            )
            dag.tasks.append(vm_task)
            measurement_task_ids.append(vm_id)

            # Frequency detection.
            fd_id = f"{dag_id}_bus{bus_idx}_frequency_detection"
            fd_wcet = fd_profile["wcet_us"]
            fd_task = Task(
                task_id=fd_id,
                task_type=fd_profile["name"],
                wcet_us=fd_wcet,
                deadline_us=fd_profile["deadline_us"],
                arrival_time_us=arrival_us,
                priority=fd_profile["priority"],
                memory_mb=fd_profile["memory_mb"],
                data_size_kb=fd_profile["data_size_kb"],
                actual_exec_us=int(rng.uniform(0.5 * fd_wcet, fd_wcet)),
                requires_gpu=fd_profile["requires_gpu"],
                source_node_id=f"{self.grid_id}_bus_{bus_idx}",
                dag_id=dag_id,
            )
            dag.tasks.append(fd_task)
            measurement_task_ids.append(fd_id)

        # Power-flow calculation (fan-in from all measurement tasks).
        pf_profile = _GRID_STAGE_PROFILES[2]
        pf_id = f"{dag_id}_power_flow_calculation"
        pf_wcet = pf_profile["wcet_us"]
        pf_task = Task(
            task_id=pf_id,
            task_type=pf_profile["name"],
            wcet_us=pf_wcet,
            deadline_us=pf_profile["deadline_us"],
            arrival_time_us=arrival_us,
            priority=pf_profile["priority"],
            memory_mb=pf_profile["memory_mb"],
            data_size_kb=pf_profile["data_size_kb"],
            actual_exec_us=int(rng.uniform(0.5 * pf_wcet, pf_wcet)),
            requires_gpu=pf_profile["requires_gpu"],
            source_node_id=self.grid_id,
            dependencies=list(measurement_task_ids),
            dag_id=dag_id,
        )
        dag.tasks.append(pf_task)
        for m_id in measurement_task_ids:
            dag.edges.append((m_id, pf_id))

        # Relay control (depends on power-flow calculation).
        rc_profile = _GRID_STAGE_PROFILES[3]
        rc_id = f"{dag_id}_relay_control"
        rc_wcet = rc_profile["wcet_us"]
        rc_task = Task(
            task_id=rc_id,
            task_type=rc_profile["name"],
            wcet_us=rc_wcet,
            deadline_us=rc_profile["deadline_us"],
            arrival_time_us=arrival_us,
            priority=rc_profile["priority"],
            memory_mb=rc_profile["memory_mb"],
            data_size_kb=rc_profile["data_size_kb"],
            actual_exec_us=int(rng.uniform(0.5 * rc_wcet, rc_wcet)),
            requires_gpu=rc_profile["requires_gpu"],
            source_node_id=self.grid_id,
            dependencies=[pf_id],
            dag_id=dag_id,
        )
        dag.tasks.append(rc_task)
        dag.edges.append((pf_id, rc_id))

        return dag

    def __repr__(self) -> str:
        return (
            f"SmartGrid(grid_id={self.grid_id!r}, "
            f"num_buses={self.num_buses}, "
            f"freq={self.control_frequency_hz}Hz)"
        )
