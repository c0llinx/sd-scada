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

"""Network module for SD-SCADA workload simulator.

This module provides graph-based network topology modelling, SDN control-plane
logic, per-switch flow tables, link performance models, QoS management, and
IEEE 802.1Qbv time-aware shaper emulation.
"""

from src.network.topology import Link, Switch, Topology
from src.network.flow_table import FlowRule, FlowTable
from src.network.sdn_controller import SDNController
from src.network.link_model import LinkModel
from src.network.qos_manager import QoSClass, QoSManager
from src.network.tsn_shaper import TSNShaper

__all__ = [
    "Topology",
    "Switch",
    "Link",
    "SDNController",
    "FlowRule",
    "FlowTable",
    "LinkModel",
    "QoSClass",
    "QoSManager",
    "TSNShaper",
]
