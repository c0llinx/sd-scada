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

"""Pre-generate workload traces for all SD-SCADA experiment scenarios.

Generates synthetic task traces for each scenario configuration, saves them
as Parquet files in ``data/traces/``, and prints summary statistics for
verification.

Usage::

    python scripts/generate_traces.py --output-dir data/traces \\
        --duration 600 --seed 42
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd


def _resolve_project_root() -> str:
    """Return the absolute path to the project root."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _ensure_imports() -> None:
    """Ensure project root is on sys.path for imports."""
    root = _resolve_project_root()
    if root not in sys.path:
        sys.path.insert(0, root)


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

SCENARIOS: Dict[str, Dict[str, Any]] = {
    "robotic_arm": {
        "config_path": "configs/scenario_robotic_arm.yaml",
        "streams": [
            {"pattern": "periodic", "task_profile": "sensing",    "rate_hz": 200.0},
            {"pattern": "periodic", "task_profile": "actuation",  "rate_hz": 100.0},
            {"pattern": "poisson",  "task_profile": "perception", "rate_hz": 50.0},
            {"pattern": "poisson",  "task_profile": "planning",   "rate_hz": 30.0},
            {"pattern": "periodic", "task_profile": "monitoring", "rate_hz": 10.0},
        ],
    },
    "amr_fleet": {
        "config_path": "configs/scenario_amr_fleet.yaml",
        "streams": [
            {"pattern": "periodic",  "task_profile": "sensing",    "rate_hz": 100.0},
            {"pattern": "poisson",   "task_profile": "perception", "rate_hz": 80.0},
            {"pattern": "poisson",   "task_profile": "planning",   "rate_hz": 40.0},
            {"pattern": "periodic",  "task_profile": "actuation",  "rate_hz": 60.0},
            {"pattern": "bursty",    "task_profile": "monitoring", "rate_hz": 20.0,
             "burst_prob": 0.1, "burst_mult": 5},
        ],
    },
    "smart_grid": {
        "config_path": "configs/scenario_smart_grid.yaml",
        "streams": [
            {"pattern": "periodic",  "task_profile": "sensing",    "rate_hz": 500.0},
            {"pattern": "bursty",    "task_profile": "actuation",  "rate_hz": 50.0,
             "burst_prob": 0.05, "burst_mult": 10},
            {"pattern": "poisson",   "task_profile": "monitoring", "rate_hz": 100.0},
            {"pattern": "poisson",   "task_profile": "planning",   "rate_hz": 20.0},
        ],
    },
    "mixed_cps": {
        "config_path": "configs/scenario_mixed_cps.yaml",
        "streams": [
            {"pattern": "periodic",  "task_profile": "sensing",    "rate_hz": 150.0},
            {"pattern": "poisson",   "task_profile": "perception", "rate_hz": 100.0},
            {"pattern": "poisson",   "task_profile": "planning",   "rate_hz": 50.0},
            {"pattern": "periodic",  "task_profile": "actuation",  "rate_hz": 80.0},
            {"pattern": "bursty",    "task_profile": "monitoring", "rate_hz": 30.0,
             "burst_prob": 0.08, "burst_mult": 8},
        ],
    },
}


# ---------------------------------------------------------------------------
# Trace generation
# ---------------------------------------------------------------------------

def _generate_scenario_trace(
    scenario_name: str,
    scenario_def: Dict[str, Any],
    duration_s: float,
    seed: int,
    output_dir: str,
) -> pd.DataFrame:
    """Generate a trace for one scenario and save it as Parquet.

    Parameters
    ----------
    scenario_name:
        Human-readable scenario identifier.
    scenario_def:
        Scenario definition containing stream specifications.
    duration_s:
        Trace duration in seconds.
    seed:
        RNG seed for reproducibility.
    output_dir:
        Directory to write the Parquet file.

    Returns
    -------
    pd.DataFrame:
        The generated trace as a DataFrame.
    """
    _ensure_imports()
    from src.workload.workload_generator import WorkloadGenerator  # noqa: E402

    rng = np.random.default_rng(seed)
    wg = WorkloadGenerator(config={}, rng=rng)

    all_tasks = wg.generate_mixed(
        config={"streams": scenario_def["streams"]},
        duration_s=duration_s,
    )

    # Convert tasks to a DataFrame
    records: List[Dict[str, Any]] = []
    for task in all_tasks:
        records.append({
            "task_id": task.task_id,
            "task_type": task.task_type,
            "arrival_time_us": task.arrival_time_us,
            "wcet_us": task.wcet_us,
            "deadline_us": task.deadline_us,
            "priority": int(task.priority),
            "memory_mb": task.memory_mb,
            "data_size_kb": task.data_size_kb,
            "requires_gpu": task.requires_gpu,
        })

    df = pd.DataFrame(records)

    # Save as Parquet
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{scenario_name}.parquet")
    df.to_parquet(out_path, index=False, engine="pyarrow")
    print(f"  Saved: {out_path} ({len(df)} tasks, {os.path.getsize(out_path) / 1024:.1f} KB)")

    return df


def _print_trace_statistics(scenario_name: str, df: pd.DataFrame) -> None:
    """Print summary statistics for a generated trace."""
    duration_s = (df["arrival_time_us"].max() - df["arrival_time_us"].min()) / 1_000_000
    arrival_rate = len(df) / max(duration_s, 1e-9)

    print(f"\n  --- {scenario_name} ---")
    print(f"  Total tasks       : {len(df)}")
    print(f"  Duration (s)      : {duration_s:.1f}")
    print(f"  Arrival rate (Hz) : {arrival_rate:.1f}")

    # Per-type breakdown
    type_counts = df["task_type"].value_counts()
    for ttype, count in type_counts.items():
        pct = 100.0 * count / len(df)
        subset = df[df["task_type"] == ttype]
        wcet_mean = subset["wcet_us"].mean()
        wcet_std = subset["wcet_us"].std()
        print(
            f"    {ttype:<15} : {count:>7} ({pct:5.1f}%)  "
            f"WCET mean={wcet_mean:.0f} us  std={wcet_std:.0f} us"
        )

    # Deadline tightness
    deadline_mean = df["deadline_us"].mean()
    wcet_mean_all = df["wcet_us"].mean()
    tightness = wcet_mean_all / deadline_mean if deadline_mean > 0 else 0
    print(f"  Avg deadline (us) : {deadline_mean:.0f}")
    print(f"  Deadline tightness: {tightness:.3f} (WCET/deadline)")

    # Memory demand
    mem_total = df["memory_mb"].sum()
    gpu_tasks = df["requires_gpu"].sum()
    print(f"  Total memory (MB) : {mem_total}")
    print(f"  GPU tasks         : {gpu_tasks} ({100 * gpu_tasks / len(df):.1f}%)")


# ---------------------------------------------------------------------------
# Scalability traces
# ---------------------------------------------------------------------------

def _generate_scalability_traces(
    duration_s: float,
    seed: int,
    output_dir: str,
) -> None:
    """Generate traces for scalability experiments at varying rates."""
    _ensure_imports()
    from src.workload.workload_generator import WorkloadGenerator  # noqa: E402

    scalability_rates = [100, 250, 500, 1000, 2500]

    print("\nGenerating scalability traces ...")

    for rate_hz in scalability_rates:
        rng = np.random.default_rng(seed)
        wg = WorkloadGenerator(config={}, rng=rng)
        tasks = wg.generate_poisson(
            rate_hz=rate_hz,
            duration_s=duration_s,
            task_profile="sensing",
        )

        records = []
        for task in tasks:
            records.append({
                "task_id": task.task_id,
                "task_type": task.task_type,
                "arrival_time_us": task.arrival_time_us,
                "wcet_us": task.wcet_us,
                "deadline_us": task.deadline_us,
                "priority": int(task.priority),
                "memory_mb": task.memory_mb,
                "data_size_kb": task.data_size_kb,
                "requires_gpu": task.requires_gpu,
            })

        df = pd.DataFrame(records)
        scalability_dir = os.path.join(output_dir, "scalability")
        os.makedirs(scalability_dir, exist_ok=True)
        out_path = os.path.join(scalability_dir, f"rate_{rate_hz}hz.parquet")
        df.to_parquet(out_path, index=False, engine="pyarrow")
        print(f"  Saved: {out_path} ({len(df)} tasks, rate={rate_hz} Hz)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse CLI arguments and generate all traces."""
    parser = argparse.ArgumentParser(
        description="Pre-generate workload traces for SD-SCADA experiments.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output-dir", type=str, default="data/traces",
        help="Directory to write trace Parquet files.",
    )
    parser.add_argument(
        "--duration", type=float, default=600.0,
        help="Trace duration in seconds.",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Base random seed for reproducibility.",
    )
    args = parser.parse_args()

    output_dir = os.path.abspath(args.output_dir)
    t0 = time.perf_counter()

    print("=" * 60)
    print("SD-SCADA Trace Generator")
    print("=" * 60)
    print(f"  Output directory : {output_dir}")
    print(f"  Duration         : {args.duration} s")
    print(f"  Seed             : {args.seed}")

    # Generate scenario traces
    print("\nGenerating scenario traces ...")
    for idx, (scenario_name, scenario_def) in enumerate(SCENARIOS.items()):
        df = _generate_scenario_trace(
            scenario_name=scenario_name,
            scenario_def=scenario_def,
            duration_s=args.duration,
            seed=args.seed + idx,
            output_dir=output_dir,
        )
        _print_trace_statistics(scenario_name, df)

    # Generate scalability traces
    _generate_scalability_traces(
        duration_s=args.duration,
        seed=args.seed,
        output_dir=output_dir,
    )

    elapsed = time.perf_counter() - t0
    print(f"\nAll traces generated in {elapsed:.1f} s")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
