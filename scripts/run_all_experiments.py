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

"""Master experiment runner for the SD-SCADA evaluation.

Orchestrates the full experiment matrix:

1. **Main comparison** -- 9 schedulers x 4 scenarios x 30 trials.
2. **Scalability** -- 5 node counts x 4 task counts x proposed x 30 trials.
3. **Ablation** -- 7 ablation variants x 30 trials.
4. **Fault tolerance** -- 4 fault types x top-4 algorithms x 30 trials.
5. **Load sweep** -- 10 load levels x top-4 algorithms x 30 trials.

Supports parallel execution via ``--workers`` and incremental ``--resume``
mode that skips experiments whose result files already exist.

Usage::

    python scripts/run_all_experiments.py --config configs/default.yaml \\
        --output-dir data/results --workers 8 --resume
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None  # type: ignore[assignment,misc]

logger = logging.getLogger("sd_scada.run_all")


# ---------------------------------------------------------------------------
# Experiment specification
# ---------------------------------------------------------------------------

@dataclass
class ExperimentSpec:
    """Single experiment to execute."""

    category: str           # e.g. "main", "scalability", "ablation", etc.
    config_path: str        # path to the YAML config file
    scheduler: str          # scheduler name
    trial_id: int           # trial index (0-based)
    seed: int               # RNG seed for this trial
    output_dir: str         # root output directory
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def result_path(self) -> str:
        """Deterministic path for the result Parquet file."""
        extra_tag = ""
        if self.extra:
            tag_str = "_".join(f"{k}{v}" for k, v in sorted(self.extra.items()))
            extra_tag = f"_{tag_str}"
        return os.path.join(
            self.output_dir,
            self.category,
            f"{self.scheduler}{extra_tag}_trial{self.trial_id}.parquet",
        )

    @property
    def uid(self) -> str:
        """Unique identifier for deduplication in resume mode."""
        raw = f"{self.category}|{self.config_path}|{self.scheduler}|{self.trial_id}|{self.extra}"
        return hashlib.md5(raw.encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ALL_SCHEDULERS: List[str] = [
    "proposed",
    "round_robin",
    "weighted_round_robin",
    "least_loaded",
    "edf_global",
    "static_partition",
    "kubernetes_hpa",
    "dqn_scheduler",
    "traditional_scada",
]

SCENARIO_CONFIGS: Dict[str, str] = {
    "robotic_arm":  "configs/scenario_robotic_arm.yaml",
    "amr_fleet":    "configs/scenario_amr_fleet.yaml",
    "smart_grid":   "configs/scenario_smart_grid.yaml",
    "mixed_cps":    "configs/scenario_mixed_cps.yaml",
}

SCALABILITY_NODE_COUNTS: List[int] = [10, 25, 50, 100, 200]
SCALABILITY_TASK_COUNTS: List[int] = [100, 500, 1000, 5000]

ABLATION_CONFIGS: List[str] = [
    "configs/default.yaml",                    # full proposed
    "configs/ablation_no_prediction.yaml",
    "configs/ablation_no_migration.yaml",
    "configs/ablation_static_partition.yaml",
    "configs/default.yaml",                    # no-feedback (overridden at runtime)
    "configs/default.yaml",                    # no-optimizer (overridden at runtime)
    "configs/default.yaml",                    # no-rl (overridden at runtime)
]
ABLATION_NAMES: List[str] = [
    "proposed_full",
    "no_prediction",
    "no_migration",
    "static_partition",
    "no_feedback",
    "no_optimizer",
    "no_rl",
]

FAULT_TYPES: List[str] = ["node_crash", "link_failure", "byzantine", "cascade"]
TOP4_ALGORITHMS: List[str] = ["proposed", "edf_global", "dqn_scheduler", "kubernetes_hpa"]

LOAD_LEVELS: List[float] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

NUM_TRIALS: int = 30
BASE_SEED: int = 42


# ---------------------------------------------------------------------------
# Experiment matrix builders
# ---------------------------------------------------------------------------

def _build_main_comparison(output_dir: str) -> List[ExperimentSpec]:
    """9 schedulers x 4 scenarios x 30 trials = 1 080 experiments."""
    specs: List[ExperimentSpec] = []
    for scenario, config_path in SCENARIO_CONFIGS.items():
        for scheduler in ALL_SCHEDULERS:
            for trial in range(NUM_TRIALS):
                specs.append(ExperimentSpec(
                    category="main",
                    config_path=config_path,
                    scheduler=scheduler,
                    trial_id=trial,
                    seed=BASE_SEED + trial,
                    output_dir=output_dir,
                    extra={"scenario": scenario},
                ))
    return specs


def _build_scalability(output_dir: str) -> List[ExperimentSpec]:
    """5 node counts x 4 task counts x proposed x 30 trials = 600 experiments."""
    specs: List[ExperimentSpec] = []
    for nodes in SCALABILITY_NODE_COUNTS:
        for tasks in SCALABILITY_TASK_COUNTS:
            for trial in range(NUM_TRIALS):
                specs.append(ExperimentSpec(
                    category="scalability",
                    config_path="configs/default.yaml",
                    scheduler="proposed",
                    trial_id=trial,
                    seed=BASE_SEED + trial,
                    output_dir=output_dir,
                    extra={"nodes": nodes, "tasks": tasks},
                ))
    return specs


def _build_ablation(output_dir: str) -> List[ExperimentSpec]:
    """7 ablation variants x 30 trials = 210 experiments."""
    specs: List[ExperimentSpec] = []
    for variant_idx, (config_path, variant_name) in enumerate(
        zip(ABLATION_CONFIGS, ABLATION_NAMES)
    ):
        for trial in range(NUM_TRIALS):
            specs.append(ExperimentSpec(
                category="ablation",
                config_path=config_path,
                scheduler="proposed",
                trial_id=trial,
                seed=BASE_SEED + trial,
                output_dir=output_dir,
                extra={"variant": variant_name},
            ))
    return specs


def _build_fault_tolerance(output_dir: str) -> List[ExperimentSpec]:
    """4 fault types x top-4 algorithms x 30 trials = 480 experiments."""
    specs: List[ExperimentSpec] = []
    for fault_type in FAULT_TYPES:
        for scheduler in TOP4_ALGORITHMS:
            for trial in range(NUM_TRIALS):
                specs.append(ExperimentSpec(
                    category="fault_tolerance",
                    config_path="configs/default.yaml",
                    scheduler=scheduler,
                    trial_id=trial,
                    seed=BASE_SEED + trial,
                    output_dir=output_dir,
                    extra={"fault": fault_type},
                ))
    return specs


def _build_load_sweep(output_dir: str) -> List[ExperimentSpec]:
    """10 load levels x top-4 algorithms x 30 trials = 1 200 experiments."""
    specs: List[ExperimentSpec] = []
    for load_level in LOAD_LEVELS:
        for scheduler in TOP4_ALGORITHMS:
            for trial in range(NUM_TRIALS):
                specs.append(ExperimentSpec(
                    category="load_sweep",
                    config_path="configs/default.yaml",
                    scheduler=scheduler,
                    trial_id=trial,
                    seed=BASE_SEED + trial,
                    output_dir=output_dir,
                    extra={"load": load_level},
                ))
    return specs


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

def _run_single(spec: ExperimentSpec) -> Dict[str, Any]:
    """Execute a single experiment by invoking ``run_single_experiment.py``.

    Returns a result dict with status, elapsed time, and output path.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    single_script = os.path.join(script_dir, "run_single_experiment.py")

    cmd = [
        sys.executable, single_script,
        "--config", spec.config_path,
        "--scheduler", spec.scheduler,
        "--trial-id", str(spec.trial_id),
        "--seed", str(spec.seed),
        "--output-dir", os.path.join(spec.output_dir, spec.category),
    ]

    # Pass extra parameters as environment variables
    env = os.environ.copy()
    if spec.extra:
        env["SD_SCADA_EXTRA"] = json.dumps(spec.extra)

    t0 = time.perf_counter()
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,
            env=env,
        )
        elapsed = time.perf_counter() - t0
        return {
            "uid": spec.uid,
            "category": spec.category,
            "scheduler": spec.scheduler,
            "trial_id": spec.trial_id,
            "status": "ok" if result.returncode == 0 else "error",
            "returncode": result.returncode,
            "elapsed_s": elapsed,
            "result_path": spec.result_path,
            "stderr": result.stderr[-500:] if result.returncode != 0 else "",
        }
    except subprocess.TimeoutExpired:
        elapsed = time.perf_counter() - t0
        return {
            "uid": spec.uid,
            "category": spec.category,
            "scheduler": spec.scheduler,
            "trial_id": spec.trial_id,
            "status": "timeout",
            "returncode": -1,
            "elapsed_s": elapsed,
            "result_path": spec.result_path,
            "stderr": "Timed out after 600s",
        }
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        return {
            "uid": spec.uid,
            "category": spec.category,
            "scheduler": spec.scheduler,
            "trial_id": spec.trial_id,
            "status": "exception",
            "returncode": -1,
            "elapsed_s": elapsed,
            "result_path": spec.result_path,
            "stderr": str(exc),
        }


def _load_completed_uids(checkpoint_path: str) -> set:
    """Load UIDs of previously completed experiments from a checkpoint file."""
    completed: set = set()
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        record = json.loads(line)
                        if record.get("status") == "ok":
                            completed.add(record["uid"])
                    except json.JSONDecodeError:
                        continue
    return completed


def _print_summary(results: List[Dict[str, Any]]) -> None:
    """Print a summary table of experiment results."""
    total = len(results)
    ok = sum(1 for r in results if r["status"] == "ok")
    errors = sum(1 for r in results if r["status"] == "error")
    timeouts = sum(1 for r in results if r["status"] == "timeout")
    exceptions = sum(1 for r in results if r["status"] == "exception")

    print("\n" + "=" * 60)
    print("EXPERIMENT SUMMARY")
    print("=" * 60)
    print(f"  Total experiments : {total}")
    print(f"  Successful        : {ok}")
    print(f"  Errors            : {errors}")
    print(f"  Timeouts          : {timeouts}")
    print(f"  Exceptions        : {exceptions}")

    # Per-category breakdown
    categories: Dict[str, Dict[str, int]] = {}
    for r in results:
        cat = r["category"]
        if cat not in categories:
            categories[cat] = {"ok": 0, "error": 0, "timeout": 0, "exception": 0}
        status = r["status"] if r["status"] in categories[cat] else "exception"
        categories[cat][status] += 1

    print("\n  Per-category breakdown:")
    print(f"  {'Category':<20} {'OK':>6} {'Error':>6} {'Timeout':>8} {'Except':>8}")
    print("  " + "-" * 50)
    for cat, counts in sorted(categories.items()):
        print(
            f"  {cat:<20} {counts['ok']:>6} {counts['error']:>6} "
            f"{counts['timeout']:>8} {counts['exception']:>8}"
        )

    if ok > 0:
        elapsed_times = [r["elapsed_s"] for r in results if r["status"] == "ok"]
        avg_t = sum(elapsed_times) / len(elapsed_times)
        total_t = sum(elapsed_times)
        print(f"\n  Avg time per experiment : {avg_t:.1f} s")
        print(f"  Total compute time      : {total_t:.1f} s ({total_t / 3600:.1f} h)")

    print("=" * 60)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse CLI arguments and run the full experiment matrix."""
    parser = argparse.ArgumentParser(
        description="Run the full SD-SCADA experiment matrix.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml",
        help="Base configuration file (used for shared defaults).",
    )
    parser.add_argument(
        "--output-dir", type=str, default="data/results",
        help="Root directory for result files.",
    )
    parser.add_argument(
        "--workers", type=int, default=8,
        help="Number of parallel worker processes.",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip experiments whose results already exist.",
    )
    args = parser.parse_args()

    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # Build the full experiment matrix
    all_specs: List[ExperimentSpec] = []
    all_specs.extend(_build_main_comparison(output_dir))
    all_specs.extend(_build_scalability(output_dir))
    all_specs.extend(_build_ablation(output_dir))
    all_specs.extend(_build_fault_tolerance(output_dir))
    all_specs.extend(_build_load_sweep(output_dir))

    print(f"Total experiments in matrix: {len(all_specs)}")

    # Resume: skip already-completed experiments
    checkpoint_path = os.path.join(output_dir, "checkpoint.jsonl")
    if args.resume:
        completed_uids = _load_completed_uids(checkpoint_path)
        before = len(all_specs)
        all_specs = [s for s in all_specs if s.uid not in completed_uids]
        skipped = before - len(all_specs)
        if skipped > 0:
            print(f"Resuming: skipping {skipped} completed experiments.")
    else:
        completed_uids = set()

    if not all_specs:
        print("All experiments already completed. Nothing to do.")
        return

    print(f"Running {len(all_specs)} experiments with {args.workers} workers ...")

    # Execute experiments in parallel
    all_results: List[Dict[str, Any]] = []

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        future_to_spec = {
            executor.submit(_run_single, spec): spec for spec in all_specs
        }

        if tqdm is not None:
            iterator = tqdm(
                as_completed(future_to_spec),
                total=len(future_to_spec),
                desc="Experiments",
                unit="exp",
            )
        else:
            iterator = as_completed(future_to_spec)

        with open(checkpoint_path, "a", encoding="utf-8") as ckpt_fh:
            for future in iterator:
                result = future.result()
                all_results.append(result)

                # Append to checkpoint file
                ckpt_fh.write(json.dumps(result, default=str) + "\n")
                ckpt_fh.flush()

                if result["status"] != "ok":
                    msg = (
                        f"[{result['status'].upper()}] "
                        f"{result['category']}/{result['scheduler']} "
                        f"trial={result['trial_id']}: {result['stderr'][:200]}"
                    )
                    if tqdm is not None:
                        iterator.write(msg)  # type: ignore[union-attr]
                    else:
                        print(msg, file=sys.stderr)

    _print_summary(all_results)
    print(f"\nResults written to: {output_dir}")
    print(f"Checkpoint file: {checkpoint_path}")


if __name__ == "__main__":
    main()
