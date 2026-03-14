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

"""Lightweight digital twin state synchroniser for the SD-SCADA simulator.

A :class:`DigitalTwin` maintains a virtual copy of a physical entity's
state and periodically generates synchronisation tasks to keep the twin
aligned with the real-world state.  Divergence between the physical and
digital states is measured as the normalised L2 distance over shared
numeric keys.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np

from src.workload.task import Task, TaskPriority, TaskStatus


@dataclass
class DigitalTwin:
    """A lightweight digital twin that mirrors a physical entity's state.

    The twin stores a snapshot of the physical entity's state and
    periodically generates ``state_sync`` tasks that model the computation
    required to reconcile the digital and physical states.

    Attributes:
        twin_id: Unique identifier for this digital twin.
        physical_entity_id: Identifier of the physical entity being
            mirrored.
        state: Current digital-twin state as a flat key-value dictionary.
        sync_interval_us: Interval between synchronisation cycles in
            microseconds (default 10 000 = 10 ms).

    Example:
        >>> import numpy as np
        >>> dt = DigitalTwin(
        ...     twin_id="twin_arm_0",
        ...     physical_entity_id="arm_0",
        ...     state={"joint_0": 0.0, "joint_1": 1.57},
        ... )
        >>> dt.update_state({"joint_0": 0.1, "joint_1": 1.57})
        >>> dt.get_state()
        {'joint_0': 0.1, 'joint_1': 1.57}
    """

    twin_id: str
    physical_entity_id: str
    state: Dict[str, Any] = field(default_factory=dict)
    sync_interval_us: int = 10_000

    # -- internal bookkeeping ----------------------------------------------
    _last_sync_us: int = field(default=0, repr=False, init=False)
    _update_count: int = field(default=0, repr=False, init=False)

    # -- state management --------------------------------------------------

    def update_state(self, new_state: Dict[str, Any]) -> None:
        """Replace the digital twin's state with *new_state*.

        All existing keys are overwritten; new keys are added.  Keys
        present in the old state but absent in *new_state* are retained
        (partial update semantics).

        Args:
            new_state: Dictionary of state variables to update.
        """
        self.state.update(new_state)
        self._update_count += 1

    def get_state(self) -> Dict[str, Any]:
        """Return a copy of the current digital-twin state.

        Returns:
            Shallow copy of the state dictionary.
        """
        return dict(self.state)

    # -- divergence measurement --------------------------------------------

    def get_divergence(self, physical_state: Dict[str, Any]) -> float:
        """Compute the normalised L2 divergence between the digital twin
        and the physical entity.

        Only keys present in **both** dictionaries whose values are numeric
        (int or float) are compared.  The result is the Euclidean distance
        divided by the number of compared dimensions, providing a
        scale-independent drift metric.

        Args:
            physical_state: Current state of the physical entity.

        Returns:
            Normalised L2 divergence.  Returns ``0.0`` if there are no
            shared numeric keys.
        """
        sum_sq = 0.0
        count = 0

        for key in self.state:
            if key not in physical_state:
                continue
            twin_val = self.state[key]
            phys_val = physical_state[key]

            if isinstance(twin_val, (int, float)) and isinstance(
                phys_val, (int, float)
            ):
                diff = float(twin_val) - float(phys_val)
                sum_sq += diff * diff
                count += 1

        if count == 0:
            return 0.0
        return math.sqrt(sum_sq) / count

    # -- task generation ---------------------------------------------------

    def generate_sync_tasks(
        self,
        duration_s: float,
        rng: np.random.Generator,
    ) -> List[Task]:
        """Generate state-synchronisation tasks over a simulation duration.

        A ``state_sync`` task is emitted at every synchronisation interval.
        The task WCET scales with the number of state variables.

        Args:
            duration_s: Simulation duration in seconds.
            rng: Numpy random generator for execution time jitter.

        Returns:
            List of :class:`Task` objects representing sync operations.
        """
        num_cycles = int(duration_s * 1_000_000 / self.sync_interval_us)
        tasks: List[Task] = []

        # WCET scales with state size: 50 us base + 10 us per state key.
        base_wcet_us = 50 + 10 * max(len(self.state), 1)
        data_size_kb = max(1, len(self.state) * 2)  # ~2 KB per key

        for cycle_idx in range(num_cycles):
            arrival_us = cycle_idx * self.sync_interval_us
            actual_exec = int(rng.uniform(0.5 * base_wcet_us, base_wcet_us))

            task = Task(
                task_id=f"{self.twin_id}_sync_{cycle_idx}",
                task_type="state_sync",
                wcet_us=base_wcet_us,
                deadline_us=self.sync_interval_us,
                arrival_time_us=arrival_us,
                priority=TaskPriority.MEDIUM,
                memory_mb=max(1, len(self.state)),
                data_size_kb=data_size_kb,
                actual_exec_us=actual_exec,
                requires_gpu=False,
                source_node_id=self.physical_entity_id,
                dag_id=f"{self.twin_id}_sync",
            )
            tasks.append(task)

        return tasks

    # -- dunder ------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"DigitalTwin(twin_id={self.twin_id!r}, "
            f"entity={self.physical_entity_id!r}, "
            f"state_keys={len(self.state)}, "
            f"sync_interval_us={self.sync_interval_us})"
        )
