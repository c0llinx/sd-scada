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

"""Physical AI module for SD-SCADA workload simulator.

Provides domain-specific workload models for robotic arm control loops,
autonomous mobile robot fleets, smart-grid microgrid control, digital twin
state synchronisation, and safety monitoring / watchdog enforcement.
"""

from src.physical_ai.robotic_arm import RoboticArm
from src.physical_ai.amr_fleet import AMRFleet
from src.physical_ai.smart_grid import SmartGrid
from src.physical_ai.digital_twin import DigitalTwin
from src.physical_ai.safety_monitor import SafetyMonitor

__all__ = [
    "RoboticArm",
    "AMRFleet",
    "SmartGrid",
    "DigitalTwin",
    "SafetyMonitor",
]
