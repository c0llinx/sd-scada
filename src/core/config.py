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

"""Pydantic-based configuration loader with YAML inheritance support."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import yaml
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Helper: deep-merge two dictionaries (overlay wins on leaf conflicts)
# ---------------------------------------------------------------------------

def _deep_merge(base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge *overlay* into a copy of *base*.

    For every key that exists in both dicts and where both values are dicts the
    merge recurses.  Otherwise the overlay value wins.
    """
    merged = copy.deepcopy(base)
    for key, value in overlay.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


# ---------------------------------------------------------------------------
# Pydantic models – one per config section
# ---------------------------------------------------------------------------

class ExperimentConfig(BaseModel):
    """Top-level experiment parameters."""

    name: str = "sd_scada_default"
    seed: int = 42
    num_trials: int = 30
    sim_duration_s: float = 600.0
    warmup_s: float = 30.0
    parallel_workers: int = 8


class LinkConfig(BaseModel):
    """Physical link parameters."""

    bandwidth_mbps: int = 1000
    base_latency_us: int = 50
    jitter_std_us: int = 5
    loss_rate: float = 0.0001


class TSNConfig(BaseModel):
    """Time-Sensitive Networking parameters."""

    enabled: bool = True
    cycle_time_us: int = 500
    guard_band_us: int = 10
    num_priority_queues: int = 8


class NetworkConfig(BaseModel):
    """Network topology parameters."""

    type: str = "fat_tree"
    num_edge_switches: int = 16
    num_agg_switches: int = 8
    num_core_switches: int = 4
    link: LinkConfig = Field(default_factory=LinkConfig)
    tsn: TSNConfig = Field(default_factory=TSNConfig)


class NodeTierConfig(BaseModel):
    """Resource specification for a single compute tier (edge / fog / cloud)."""

    cpu_cores: int = 4
    cpu_freq_ghz: float = 2.0
    memory_gb: int = 8
    accelerator: str = "none"
    gpu_tflops: Optional[float] = None


class EnergyConfig(BaseModel):
    """Energy model parameters."""

    idle_power_w: List[float] = Field(default_factory=lambda: [5.0, 30.0, 200.0])
    peak_power_w: List[float] = Field(default_factory=lambda: [15.0, 150.0, 800.0])
    dvfs_levels: int = 5


class ComputeConfig(BaseModel):
    """Compute-node pool parameters."""

    num_edge_nodes: int = 32
    num_fog_nodes: int = 8
    num_cloud_nodes: int = 4
    edge: NodeTierConfig = Field(
        default_factory=lambda: NodeTierConfig(
            cpu_cores=4, cpu_freq_ghz=2.0, memory_gb=8, accelerator="none"
        )
    )
    fog: NodeTierConfig = Field(
        default_factory=lambda: NodeTierConfig(
            cpu_cores=16, cpu_freq_ghz=3.0, memory_gb=64,
            accelerator="gpu", gpu_tflops=10.0,
        )
    )
    cloud: NodeTierConfig = Field(
        default_factory=lambda: NodeTierConfig(
            cpu_cores=64, cpu_freq_ghz=3.5, memory_gb=256,
            accelerator="gpu", gpu_tflops=100.0,
        )
    )
    energy: EnergyConfig = Field(default_factory=EnergyConfig)


class TaskProfileConfig(BaseModel):
    """Resource / timing profile for a single task type."""

    wcet_us: List[int] = Field(default_factory=lambda: [100, 500])
    deadline_us: int = 1000
    priority: str = "medium"
    memory_mb: int = 10
    data_size_kb: int = 50
    requires_gpu: bool = False


class WorkloadConfig(BaseModel):
    """Workload generation parameters."""

    type: str = "mixed"
    num_task_types: int = 12
    arrival_rate_hz: int = 500
    burst_probability: float = 0.05
    burst_multiplier: int = 10
    task_profiles: Dict[str, TaskProfileConfig] = Field(default_factory=lambda: {
        "sensing": TaskProfileConfig(
            wcet_us=[100, 500], deadline_us=1000, priority="high",
            memory_mb=10, data_size_kb=50,
        ),
        "perception": TaskProfileConfig(
            wcet_us=[500, 5000], deadline_us=10000, priority="high",
            memory_mb=500, data_size_kb=2000, requires_gpu=True,
        ),
        "planning": TaskProfileConfig(
            wcet_us=[1000, 10000], deadline_us=20000, priority="medium",
            memory_mb=200, data_size_kb=100,
        ),
        "actuation": TaskProfileConfig(
            wcet_us=[50, 200], deadline_us=500, priority="critical",
            memory_mb=5, data_size_kb=1,
        ),
        "monitoring": TaskProfileConfig(
            wcet_us=[200, 1000], deadline_us=50000, priority="low",
            memory_mb=50, data_size_kb=500,
        ),
    })


class SDScadaConfig(BaseModel):
    """SD-SCADA controller parameters."""

    control_interval_ms: int = 10
    state_sync_interval_ms: int = 5
    southbound_protocol: str = "grpc"
    northbound_protocol: str = "rest"
    redundancy: str = "active_standby"


class PredictorConfig(BaseModel):
    """Workload predictor parameters."""

    model: str = "lstm"
    lookback_window: int = 50
    prediction_horizon: int = 10
    hidden_size: int = 64
    num_layers: int = 2
    learning_rate: float = 0.001
    retrain_interval: int = 100


class PartitionerConfig(BaseModel):
    """Graph partitioner parameters."""

    method: str = "metis_adaptive"
    rebalance_threshold: float = 0.2
    max_partition_size: int = 50
    edge_weight: str = "communication_cost"


class MigrationConfig(BaseModel):
    """Task migration parameters."""

    enabled: bool = True
    cost_model: str = "state_transfer"
    max_concurrent_migrations: int = 4
    migration_overhead_us: int = 500
    cooldown_ms: int = 100


class OptimizerConfig(BaseModel):
    """Multi-objective optimiser parameters."""

    method: str = "nsga2"
    objectives: List[str] = Field(
        default_factory=lambda: ["latency", "energy", "reliability"]
    )
    weights: List[float] = Field(default_factory=lambda: [0.6, 0.2, 0.2])
    population_size: int = 50
    generations: int = 20


class FeedbackConfig(BaseModel):
    """PID feedback controller parameters."""

    type: str = "pid"
    kp: float = 0.8
    ki: float = 0.1
    kd: float = 0.05
    setpoint_utilization: float = 0.7


class RLConfig(BaseModel):
    """Reinforcement-learning agent parameters."""

    enabled: bool = False
    algorithm: str = "ppo"
    state_dim: int = 128
    action_dim: int = 32
    gamma: float = 0.99
    lr: float = 0.0003
    episodes: int = 5000


class ProposedConfig(BaseModel):
    """All proposed-algorithm sub-configs."""

    predictor: PredictorConfig = Field(default_factory=PredictorConfig)
    partitioner: PartitionerConfig = Field(default_factory=PartitionerConfig)
    migration: MigrationConfig = Field(default_factory=MigrationConfig)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    feedback: FeedbackConfig = Field(default_factory=FeedbackConfig)
    rl: RLConfig = Field(default_factory=RLConfig)


class FaultConfig(BaseModel):
    """Fault injection parameters."""

    enabled: bool = True
    node_crash_rate_per_hour: float = 0.5
    link_failure_rate_per_hour: float = 0.2
    byzantine_rate_per_hour: float = 0.0
    recovery_time_ms: List[int] = Field(default_factory=lambda: [50, 500])
    cascade_probability: float = 0.1


class DQNConfig(BaseModel):
    """DQN baseline hyper-parameters."""

    hidden_size: int = 128
    lr: float = 0.001
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: float = 0.995
    replay_buffer_size: int = 10000
    batch_size: int = 64


class BaselinesConfig(BaseModel):
    """Baseline schedulers configuration."""

    enabled: List[str] = Field(default_factory=lambda: [
        "round_robin",
        "weighted_round_robin",
        "least_loaded",
        "edf_global",
        "static_partition",
        "kubernetes_hpa",
        "dqn_scheduler",
        "traditional_scada",
    ])
    dqn: DQNConfig = Field(default_factory=DQNConfig)


class FullConfig(BaseModel):
    """Root configuration model that aggregates every section."""

    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    network: NetworkConfig = Field(default_factory=NetworkConfig)
    compute: ComputeConfig = Field(default_factory=ComputeConfig)
    workload: WorkloadConfig = Field(default_factory=WorkloadConfig)
    sd_scada: SDScadaConfig = Field(default_factory=SDScadaConfig)
    proposed: ProposedConfig = Field(default_factory=ProposedConfig)
    faults: FaultConfig = Field(default_factory=FaultConfig)
    baselines: BaselinesConfig = Field(default_factory=BaselinesConfig)


# ---------------------------------------------------------------------------
# YAML loader with _base_ inheritance
# ---------------------------------------------------------------------------

def _load_yaml_raw(path: str) -> Dict[str, Any]:
    """Load a YAML file and return its raw dict."""
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    return data


def _resolve_base(raw: Dict[str, Any], config_dir: str) -> Dict[str, Any]:
    """If *raw* contains a ``_base_`` key, load the base config first, then
    overlay the current config on top.  The ``_base_`` path is resolved
    relative to the directory of the current file.
    """
    base_path = raw.pop("_base_", None)
    if base_path is None:
        return raw

    # Resolve relative to the config file's own directory
    abs_base = os.path.normpath(os.path.join(config_dir, base_path))
    base_raw = _load_yaml_raw(abs_base)
    # The base itself might also have a _base_; resolve recursively
    base_dir = os.path.dirname(abs_base)
    base_raw = _resolve_base(base_raw, base_dir)

    return _deep_merge(base_raw, raw)


def load_config(path: str) -> FullConfig:
    """Load a YAML configuration file and return a validated ``FullConfig``.

    Supports ``_base_`` inheritance: if the YAML contains a top-level
    ``_base_`` key whose value is a relative path to another YAML file, the
    base file is loaded first and the current file's values are overlaid on
    top (recursively for nested dicts).

    Parameters
    ----------
    path:
        Filesystem path to the YAML config file.

    Returns
    -------
    FullConfig:
        Fully validated configuration object.
    """
    abs_path = os.path.abspath(path)
    config_dir = os.path.dirname(abs_path)

    raw = _load_yaml_raw(abs_path)
    merged = _resolve_base(raw, config_dir)

    return FullConfig(**merged)
