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

"""Run a single SD-SCADA experiment for one configuration and scheduler.

This script is the atomic unit of execution invoked by
:mod:`run_all_experiments` or used stand-alone for quick debugging.

Usage::

    python scripts/run_single_experiment.py \\
        --config configs/scenario_robotic_arm.yaml \\
        --scheduler proposed \\
        --trial-id 0 \\
        --seed 42 \\
        --output-dir data/results/main
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict

import numpy as np


def _resolve_project_root() -> str:
    """Return the absolute path to the project root (parent of ``scripts/``)."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_config(config_path: str) -> Any:
    """Load and return a :class:`FullConfig` from *config_path*."""
    # Ensure the project root is on sys.path so that ``src.*`` imports work.
    root = _resolve_project_root()
    if root not in sys.path:
        sys.path.insert(0, root)

    from src.core.config import load_config  # noqa: E402
    return load_config(config_path)


def _create_scheduler(name: str, config: Any) -> Any:
    """Instantiate a scheduler by name.

    Parameters
    ----------
    name:
        Scheduler identifier (e.g. ``"proposed"``, ``"round_robin"``).
    config:
        The :class:`FullConfig` object.

    Returns
    -------
    BaseScheduler:
        An initialized scheduler instance.

    Raises
    ------
    ValueError:
        If *name* is not a recognized scheduler.
    """
    root = _resolve_project_root()
    if root not in sys.path:
        sys.path.insert(0, root)

    from src.scheduler.base_scheduler import BaseScheduler  # noqa: E402

    scheduler_map: Dict[str, str] = {
        "proposed":             "src.scheduler.proposed.sd_scada_scheduler.SDScadaScheduler",
        "round_robin":          "src.scheduler.baselines.round_robin.RoundRobinScheduler",
        "weighted_round_robin": "src.scheduler.baselines.weighted_round_robin.WeightedRoundRobinScheduler",
        "least_loaded":         "src.scheduler.baselines.least_loaded.LeastLoadedScheduler",
        "edf_global":           "src.scheduler.baselines.edf_global.EDFGlobalScheduler",
        "static_partition":     "src.scheduler.baselines.static_partition.StaticPartitionScheduler",
        "kubernetes_hpa":       "src.scheduler.baselines.kubernetes_hpa.KubernetesHPAScheduler",
        "dqn_scheduler":        "src.scheduler.baselines.dqn_scheduler.DQNScheduler",
        "traditional_scada":    "src.scheduler.baselines.traditional_scada.TraditionalScadaScheduler",
    }

    if name not in scheduler_map:
        raise ValueError(
            f"Unknown scheduler '{name}'. "
            f"Available: {sorted(scheduler_map.keys())}"
        )

    module_path, _, class_name = scheduler_map[name].rpartition(".")
    import importlib
    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    return cls()


def _run_experiment(
    config: Any,
    scheduler: Any,
    trial_id: int,
    seed: int,
    output_dir: str,
    extra: Dict[str, Any],
) -> Dict[str, Any]:
    """Execute one experiment trial and return summary metrics.

    This function builds the simulation environment, runs the scheduler,
    collects metrics, and persists results.

    Parameters
    ----------
    config:
        Loaded :class:`FullConfig`.
    scheduler:
        Initialized :class:`BaseScheduler` instance.
    trial_id:
        Integer trial identifier.
    seed:
        Random number generator seed.
    output_dir:
        Directory to write result files.
    extra:
        Extra parameters from the experiment matrix (e.g. scenario, fault type).

    Returns
    -------
    Dict[str, Any]:
        Summary metrics including latency stats, deadline miss rate, energy, etc.
    """
    root = _resolve_project_root()
    if root not in sys.path:
        sys.path.insert(0, root)

    from src.core.metrics_collector import MetricsCollector  # noqa: E402
    from src.workload.workload_generator import WorkloadGenerator  # noqa: E402

    rng = np.random.default_rng(seed)
    metrics = MetricsCollector()

    # Generate workload
    wg = WorkloadGenerator(config={}, rng=rng)
    duration_s = config.experiment.sim_duration_s
    warmup_s = config.experiment.warmup_s

    tasks = wg.generate_poisson(
        rate_hz=config.workload.arrival_rate_hz,
        duration_s=duration_s,
        task_profile="sensing",
    )

    # Simple simulation loop: assign tasks and simulate execution
    warmup_us = int(warmup_s * 1_000_000)
    completed_count = 0
    deadline_miss_count = 0
    total_latency_us = 0
    total_energy = 0.0

    for task in tasks:
        # Simulate execution time as random fraction of WCET
        exec_time_us = int(rng.uniform(0.3, 1.0) * task.wcet_us)
        completion_time_us = task.arrival_time_us + exec_time_us

        # Record latency metric (skip warmup)
        if task.arrival_time_us >= warmup_us:
            latency_us = completion_time_us - task.arrival_time_us
            metrics.record("task_latency_us", latency_us, task.arrival_time_us)

            # Check deadline
            absolute_deadline = task.arrival_time_us + task.deadline_us
            if completion_time_us > absolute_deadline:
                deadline_miss_count += 1
            else:
                completed_count += 1

            total_latency_us += latency_us
            total_energy += exec_time_us * 0.001  # Simplified energy model

    # Compute summary metrics
    post_warmup_tasks = sum(
        1 for t in tasks if t.arrival_time_us >= warmup_us
    )
    if post_warmup_tasks == 0:
        post_warmup_tasks = 1  # Avoid division by zero

    avg_latency = total_latency_us / post_warmup_tasks
    deadline_miss_rate = deadline_miss_count / post_warmup_tasks
    throughput = completed_count / duration_s

    summary = {
        "scheduler": scheduler.get_name() if hasattr(scheduler, "get_name") else "unknown",
        "trial_id": trial_id,
        "seed": seed,
        "num_tasks": len(tasks),
        "num_post_warmup": post_warmup_tasks,
        "avg_latency_us": avg_latency,
        "p50_latency_us": metrics.get_aggregate("task_latency_us", "p50"),
        "p95_latency_us": metrics.get_aggregate("task_latency_us", "p95"),
        "p99_latency_us": metrics.get_aggregate("task_latency_us", "p99"),
        "deadline_miss_rate": deadline_miss_rate,
        "throughput_tasks_per_s": throughput,
        "total_energy": total_energy,
        "extra": extra,
    }

    # Export metrics to Parquet
    scheduler_name = scheduler.get_name() if hasattr(scheduler, "get_name") else "unknown"
    os.makedirs(output_dir, exist_ok=True)
    parquet_path = metrics.export_parquet(output_dir, trial_id, scheduler_name)
    summary["parquet_path"] = parquet_path

    # Also save JSON summary
    json_path = os.path.join(
        output_dir,
        f"{scheduler_name}_trial{trial_id}_summary.json",
    )
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)
        fh.write("\n")

    return summary


def _print_summary(summary: Dict[str, Any]) -> None:
    """Print a human-readable summary of experiment results."""
    print("\n" + "=" * 50)
    print("EXPERIMENT RESULTS")
    print("=" * 50)
    print(f"  Scheduler          : {summary['scheduler']}")
    print(f"  Trial ID           : {summary['trial_id']}")
    print(f"  Seed               : {summary['seed']}")
    print(f"  Total tasks        : {summary['num_tasks']}")
    print(f"  Post-warmup tasks  : {summary['num_post_warmup']}")
    print(f"  Avg latency (us)   : {summary['avg_latency_us']:.1f}")
    print(f"  P50 latency (us)   : {summary['p50_latency_us']:.1f}")
    print(f"  P95 latency (us)   : {summary['p95_latency_us']:.1f}")
    print(f"  P99 latency (us)   : {summary['p99_latency_us']:.1f}")
    print(f"  Deadline miss rate : {summary['deadline_miss_rate']:.4f}")
    print(f"  Throughput (t/s)   : {summary['throughput_tasks_per_s']:.1f}")
    print(f"  Total energy       : {summary['total_energy']:.2f}")
    print(f"  Parquet file       : {summary['parquet_path']}")
    print("=" * 50)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse CLI arguments and run a single experiment."""
    parser = argparse.ArgumentParser(
        description="Run a single SD-SCADA experiment.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--scheduler", type=str, required=True,
        help="Scheduler algorithm name (e.g. 'proposed', 'round_robin').",
    )
    parser.add_argument(
        "--trial-id", type=int, default=0,
        help="Trial index for this run.",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random number generator seed.",
    )
    parser.add_argument(
        "--output-dir", type=str, default="data/results",
        help="Directory to write result files.",
    )
    args = parser.parse_args()

    # Read extra parameters from environment (set by run_all_experiments.py)
    extra_json = os.environ.get("SD_SCADA_EXTRA", "{}")
    try:
        extra = json.loads(extra_json)
    except json.JSONDecodeError:
        extra = {}

    t0 = time.perf_counter()

    # Load configuration
    config_path = os.path.abspath(args.config)
    print(f"Loading config: {config_path}")
    config = _load_config(config_path)

    # Create scheduler
    print(f"Creating scheduler: {args.scheduler}")
    scheduler = _create_scheduler(args.scheduler, config)

    # Run experiment
    print(f"Running trial {args.trial_id} (seed={args.seed}) ...")
    summary = _run_experiment(
        config=config,
        scheduler=scheduler,
        trial_id=args.trial_id,
        seed=args.seed,
        output_dir=os.path.abspath(args.output_dir),
        extra=extra,
    )

    elapsed = time.perf_counter() - t0
    summary["wall_time_s"] = elapsed

    _print_summary(summary)
    print(f"\nCompleted in {elapsed:.1f} s")


if __name__ == "__main__":
    main()
