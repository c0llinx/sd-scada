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

"""Loader for real CPS/robotics task traces.

Provides :class:`TraceLoader` which reads task traces from CSV, JSON, and
Parquet files, validates their contents, and computes summary statistics.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from sd_scada_workload.src.workload.task import Task, TaskPriority, TaskStatus

logger = logging.getLogger(__name__)

# Required columns in CSV / Parquet / JSON records.
_REQUIRED_COLUMNS = [
    "arrival_time_us",
    "task_type",
    "wcet_us",
    "deadline_us",
    "priority",
    "memory_mb",
    "data_size_kb",
]

# Mapping from string priority names to TaskPriority enum members.
_PRIORITY_MAP: Dict[str, TaskPriority] = {
    "critical": TaskPriority.CRITICAL,
    "high": TaskPriority.HIGH,
    "medium": TaskPriority.MEDIUM,
    "low": TaskPriority.LOW,
}


class TraceLoader:
    """Loader for real CPS/robotics task traces.

    Supports CSV, JSON, and Parquet file formats. Each record in the file
    corresponds to a single :class:`Task`. The loader validates column
    presence and value ranges, and provides summary statistics.

    Expected columns (CSV / Parquet) or keys (JSON):
        - ``arrival_time_us`` (int): Absolute arrival time in microseconds.
        - ``task_type`` (str): One of the standard SCADA task types.
        - ``wcet_us`` (int): Worst-case execution time in microseconds.
        - ``deadline_us`` (int): Relative deadline in microseconds.
        - ``priority`` (str or int): Priority level name or numeric value.
        - ``memory_mb`` (int): Memory requirement in megabytes.
        - ``data_size_kb`` (int): Data size in kilobytes.

    Optional columns:
        - ``task_id`` (str): Pre-assigned task identifier.
        - ``requires_gpu`` (bool): Whether the task needs a GPU.
        - ``source_node_id`` (str): Originating node identifier.
        - ``data_size_kb`` (int): Already listed above, but also optional
          in some minimal trace formats where a default is acceptable.

    Example:
        >>> loader = TraceLoader()
        >>> tasks = loader.load_csv("/path/to/trace.csv")
        >>> stats = loader.get_trace_statistics(tasks)
    """

    def __init__(self) -> None:
        """Initialise the trace loader."""
        self._task_counter: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_csv(self, path: str) -> List[Task]:
        """Load tasks from a CSV file.

        Args:
            path: Filesystem path to the CSV file.

        Returns:
            List of :class:`Task` objects sorted by arrival time.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If required columns are missing.
        """
        filepath = Path(path)
        if not filepath.exists():
            raise FileNotFoundError(f"CSV file not found: {path}")

        df = pd.read_csv(filepath)
        self._validate_dataframe(df, source=path)
        return self._dataframe_to_tasks(df)

    def load_json(self, path: str) -> List[Task]:
        """Load tasks from a JSON file.

        The JSON file must contain a top-level array of objects, each with
        the required keys.

        Args:
            path: Filesystem path to the JSON file.

        Returns:
            List of :class:`Task` objects sorted by arrival time.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If required keys are missing from any record.
        """
        filepath = Path(path)
        if not filepath.exists():
            raise FileNotFoundError(f"JSON file not found: {path}")

        with open(filepath, "r", encoding="utf-8") as fh:
            records = json.load(fh)

        if not isinstance(records, list):
            raise ValueError(
                f"Expected a JSON array at top level in '{path}', "
                f"got {type(records).__name__}."
            )

        df = pd.DataFrame(records)
        self._validate_dataframe(df, source=path)
        return self._dataframe_to_tasks(df)

    def load_parquet(self, path: str) -> List[Task]:
        """Load tasks from a Parquet file.

        Args:
            path: Filesystem path to the Parquet file.

        Returns:
            List of :class:`Task` objects sorted by arrival time.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If required columns are missing.
        """
        filepath = Path(path)
        if not filepath.exists():
            raise FileNotFoundError(f"Parquet file not found: {path}")

        df = pd.read_parquet(filepath)
        self._validate_dataframe(df, source=path)
        return self._dataframe_to_tasks(df)

    def validate_trace(self, tasks: List[Task]) -> bool:
        """Validate a loaded trace for consistency.

        Checks performed:
            - All arrival times are non-negative.
            - All WCETs are positive.
            - All deadlines are positive and at least as large as the WCET.
            - All memory and data size values are non-negative.
            - Task IDs are unique.

        Args:
            tasks: List of tasks to validate.

        Returns:
            ``True`` if all checks pass, ``False`` otherwise.
        """
        seen_ids: set[str] = set()

        for task in tasks:
            if task.arrival_time_us < 0:
                logger.warning(
                    "Task '%s' has negative arrival_time_us: %d",
                    task.task_id,
                    task.arrival_time_us,
                )
                return False
            if task.wcet_us <= 0:
                logger.warning(
                    "Task '%s' has non-positive wcet_us: %d",
                    task.task_id,
                    task.wcet_us,
                )
                return False
            if task.deadline_us <= 0:
                logger.warning(
                    "Task '%s' has non-positive deadline_us: %d",
                    task.task_id,
                    task.deadline_us,
                )
                return False
            if task.deadline_us < task.wcet_us:
                logger.warning(
                    "Task '%s' has deadline_us (%d) < wcet_us (%d).",
                    task.task_id,
                    task.deadline_us,
                    task.wcet_us,
                )
                return False
            if task.memory_mb < 0:
                logger.warning(
                    "Task '%s' has negative memory_mb: %d",
                    task.task_id,
                    task.memory_mb,
                )
                return False
            if task.data_size_kb < 0:
                logger.warning(
                    "Task '%s' has negative data_size_kb: %d",
                    task.task_id,
                    task.data_size_kb,
                )
                return False
            if task.task_id in seen_ids:
                logger.warning("Duplicate task_id: '%s'.", task.task_id)
                return False
            seen_ids.add(task.task_id)

        return True

    def get_trace_statistics(self, tasks: List[Task]) -> Dict[str, Any]:
        """Compute summary statistics for a loaded trace.

        Args:
            tasks: List of tasks.

        Returns:
            Dictionary with the following keys:

            - ``num_tasks``: Total number of tasks.
            - ``duration_us``: Span from first to last arrival time.
            - ``task_types``: Mapping from task type to count.
            - ``priority_distribution``: Mapping from priority name to count.
            - ``wcet_stats``: Dict with ``min``, ``max``, ``mean``, ``std``
              of WCET values.
            - ``deadline_stats``: Dict with ``min``, ``max``, ``mean``,
              ``std`` of deadline values.
            - ``memory_stats``: Dict with ``min``, ``max``, ``mean`` of
              memory requirements.
            - ``gpu_fraction``: Fraction of tasks requiring a GPU.
            - ``avg_arrival_rate_hz``: Average arrival rate in hertz.
        """
        if not tasks:
            return {
                "num_tasks": 0,
                "duration_us": 0,
                "task_types": {},
                "priority_distribution": {},
                "wcet_stats": {},
                "deadline_stats": {},
                "memory_stats": {},
                "gpu_fraction": 0.0,
                "avg_arrival_rate_hz": 0.0,
            }

        arrivals = [t.arrival_time_us for t in tasks]
        wcets = [t.wcet_us for t in tasks]
        deadlines = [t.deadline_us for t in tasks]
        memories = [t.memory_mb for t in tasks]

        duration_us = max(arrivals) - min(arrivals)

        type_counts: Dict[str, int] = {}
        priority_counts: Dict[str, int] = {}
        gpu_count = 0

        for t in tasks:
            type_counts[t.task_type] = type_counts.get(t.task_type, 0) + 1
            pname = t.priority.name
            priority_counts[pname] = priority_counts.get(pname, 0) + 1
            if t.requires_gpu:
                gpu_count += 1

        n = len(tasks)
        avg_rate = (n / (duration_us / 1_000_000)) if duration_us > 0 else 0.0

        def _stats(values: List[int]) -> Dict[str, float]:
            import numpy as _np

            arr = _np.array(values, dtype=float)
            return {
                "min": float(arr.min()),
                "max": float(arr.max()),
                "mean": float(arr.mean()),
                "std": float(arr.std()),
            }

        return {
            "num_tasks": n,
            "duration_us": duration_us,
            "task_types": type_counts,
            "priority_distribution": priority_counts,
            "wcet_stats": _stats(wcets),
            "deadline_stats": _stats(deadlines),
            "memory_stats": {
                "min": float(min(memories)),
                "max": float(max(memories)),
                "mean": float(sum(memories) / n),
            },
            "gpu_fraction": gpu_count / n,
            "avg_arrival_rate_hz": avg_rate,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _validate_dataframe(self, df: pd.DataFrame, source: str) -> None:
        """Ensure all required columns are present.

        Args:
            df: The DataFrame to validate.
            source: File path string for error messages.

        Raises:
            ValueError: If any required column is missing.
        """
        missing = [col for col in _REQUIRED_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(
                f"Missing required columns in '{source}': {missing}. "
                f"Expected: {_REQUIRED_COLUMNS}"
            )

    def _parse_priority(self, value: Any) -> TaskPriority:
        """Convert a raw priority value to :class:`TaskPriority`.

        Accepts integer values (mapped via ``TaskPriority(int)``) or
        case-insensitive string names.

        Args:
            value: Raw priority from the data source.

        Returns:
            The corresponding :class:`TaskPriority` member.

        Raises:
            ValueError: If the value cannot be mapped.
        """
        if isinstance(value, (int, float)):
            return TaskPriority(int(value))

        if isinstance(value, str):
            key = value.strip().lower()
            if key in _PRIORITY_MAP:
                return _PRIORITY_MAP[key]
            # Try numeric string.
            try:
                return TaskPriority(int(key))
            except (ValueError, KeyError):
                pass

        raise ValueError(
            f"Cannot convert priority value '{value}' to TaskPriority. "
            f"Expected one of {list(_PRIORITY_MAP.keys())} or an integer "
            f"in {[p.value for p in TaskPriority]}."
        )

    def _dataframe_to_tasks(self, df: pd.DataFrame) -> List[Task]:
        """Convert a validated DataFrame to a list of :class:`Task` objects.

        Args:
            df: DataFrame with the required columns.

        Returns:
            List of :class:`Task` objects sorted by arrival time.
        """
        tasks: List[Task] = []

        for _, row in df.iterrows():
            task_id = row.get("task_id", None)
            if task_id is None or (isinstance(task_id, float) and pd.isna(task_id)):
                task_type = str(row["task_type"])
                task_id = f"task_{task_type}_{self._task_counter}"
                self._task_counter += 1

            priority = self._parse_priority(row["priority"])

            task = Task(
                task_id=str(task_id),
                task_type=str(row["task_type"]),
                wcet_us=int(row["wcet_us"]),
                deadline_us=int(row["deadline_us"]),
                arrival_time_us=int(row["arrival_time_us"]),
                priority=priority,
                memory_mb=int(row["memory_mb"]),
                data_size_kb=int(row["data_size_kb"]),
                requires_gpu=bool(row.get("requires_gpu", False)),
                source_node_id=str(row.get("source_node_id", "")),
            )
            tasks.append(task)

        # Sort by arrival time.
        tasks.sort(key=lambda t: t.arrival_time_us)
        return tasks
