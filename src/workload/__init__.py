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

"""Workload module for SD-SCADA.

This module provides task modeling, DAG-based task graphs, synthetic workload
generation, real trace loading, and workload profiling for software-defined
SCADA simulation.
"""

from sd_scada_workload.src.workload.task import Task, TaskPriority, TaskStatus
from sd_scada_workload.src.workload.task_graph import TaskGraph, TaskGraphBuilder
from sd_scada_workload.src.workload.workload_generator import WorkloadGenerator
from sd_scada_workload.src.workload.real_trace_loader import TraceLoader
from sd_scada_workload.src.workload.workload_profile import WorkloadProfile

__all__ = [
    "Task",
    "TaskPriority",
    "TaskStatus",
    "TaskGraph",
    "TaskGraphBuilder",
    "WorkloadGenerator",
    "TraceLoader",
    "WorkloadProfile",
]
