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

"""Proposed SD-SCADA scheduling algorithm -- the core contribution.

This sub-package contains the 7-stage scheduling pipeline:

1. State Collection
2. Load Prediction (LSTM-based)
3. Adaptive Graph Partitioning (METIS-inspired)
4. Multi-Objective Placement (NSGA-II / weighted sum)
5. Live Task Migration
6. PID Feedback Control
7. Commit (flow-rule generation)

The main entry-point is :class:`SDScadaScheduler`.
"""

from src.scheduler.proposed.sd_scada_scheduler import SDScadaScheduler
from src.scheduler.proposed.load_predictor import LoadPredictor
from src.scheduler.proposed.partition_manager import PartitionManager
from src.scheduler.proposed.migration_engine import MigrationEngine
from src.scheduler.proposed.latency_estimator import LatencyEstimator
from src.scheduler.proposed.multi_objective_optimizer import MultiObjectiveOptimizer
from src.scheduler.proposed.reinforcement_agent import ReinforcementAgent
from src.scheduler.proposed.feedback_controller import FeedbackController

__all__ = [
    "SDScadaScheduler",
    "LoadPredictor",
    "PartitionManager",
    "MigrationEngine",
    "LatencyEstimator",
    "MultiObjectiveOptimizer",
    "ReinforcementAgent",
    "FeedbackController",
]
