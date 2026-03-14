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

"""SD-SCADA scheduler package.

Provides the abstract :class:`BaseScheduler` interface, common utilities
(placement results, scoring functions, constraint checking), and the
proposed SD-SCADA 7-stage scheduling algorithm as the core contribution.
"""

from src.scheduler.base_scheduler import BaseScheduler
from src.scheduler.common.placement_result import PlacementResult
from src.scheduler.common.scoring_functions import (
    compute_composite_score,
    compute_deadline_feasibility,
    compute_energy_score,
    compute_latency_score,
    compute_load_balance_index,
    compute_reliability_score,
)
from src.scheduler.common.constraint_checker import ConstraintChecker
from src.scheduler.proposed.sd_scada_scheduler import SDScadaScheduler

__all__ = [
    "BaseScheduler",
    "PlacementResult",
    "ConstraintChecker",
    "SDScadaScheduler",
    "compute_latency_score",
    "compute_energy_score",
    "compute_reliability_score",
    "compute_composite_score",
    "compute_load_balance_index",
    "compute_deadline_feasibility",
]
