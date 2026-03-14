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

"""Baseline scheduler implementations for SD-SCADA evaluation.

This package provides nine baseline scheduling algorithms used to evaluate
the proposed SD-SCADA scheduler against common strategies from the
literature and industry.
"""

from src.scheduler.baselines.round_robin import RoundRobinScheduler
from src.scheduler.baselines.weighted_round_robin import WeightedRoundRobinScheduler
from src.scheduler.baselines.least_loaded import LeastLoadedScheduler
from src.scheduler.baselines.random_scheduler import RandomScheduler
from src.scheduler.baselines.static_partition import StaticPartitionScheduler
from src.scheduler.baselines.edf_global import EDFGlobalScheduler
from src.scheduler.baselines.dqn_scheduler import DQNScheduler
from src.scheduler.baselines.kubernetes_hpa import KubernetesHPAScheduler
from src.scheduler.baselines.traditional_scada import TraditionalScadaScheduler

__all__ = [
    "RoundRobinScheduler",
    "WeightedRoundRobinScheduler",
    "LeastLoadedScheduler",
    "RandomScheduler",
    "StaticPartitionScheduler",
    "EDFGlobalScheduler",
    "DQNScheduler",
    "KubernetesHPAScheduler",
    "TraditionalScadaScheduler",
]
