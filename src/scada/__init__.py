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

"""SCADA module for SD-SCADA workload simulator.

Provides the central SD-SCADA controller, data-plane agents, control-plane
protocol messages, a REST-like northbound API abstraction, a global state
store, and a policy engine for user-defined control policies.
"""

from src.scada.scada_controller import SDScadaController, SystemState
from src.scada.data_plane_agent import DataPlaneAgent
from src.scada.control_plane_protocol import (
    ControlMessage,
    ControlPlaneProtocol,
    MessageType,
)
from src.scada.northbound_api import NorthboundAPI
from src.scada.state_store import StateStore
from src.scada.policy_engine import Policy, PolicyEngine, PolicyType

__all__ = [
    "SDScadaController",
    "SystemState",
    "DataPlaneAgent",
    "ControlMessage",
    "ControlPlaneProtocol",
    "MessageType",
    "NorthboundAPI",
    "StateStore",
    "Policy",
    "PolicyEngine",
    "PolicyType",
]
