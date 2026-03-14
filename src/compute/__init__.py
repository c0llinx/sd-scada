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

"""Compute module for SD-SCADA workload simulator.

Provides compute-node modelling, container abstraction, resource monitoring,
DVFS-aware energy modelling, and fault injection for edge/fog/cloud tiers.
"""

from src.compute.node import (
    AcceleratorType,
    ComputeNode,
    NodeState,
    NodeType,
)
from src.compute.container import Container
from src.compute.resource_monitor import ResourceMonitor
from src.compute.energy_model import EnergyModel
from src.compute.failure_injector import (
    FailureEvent,
    FailureInjector,
    FailureType,
)

__all__ = [
    "NodeType",
    "AcceleratorType",
    "NodeState",
    "ComputeNode",
    "Container",
    "ResourceMonitor",
    "EnergyModel",
    "FailureType",
    "FailureEvent",
    "FailureInjector",
]
