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

"""Multi-trial experiment runner with parallel execution for SD-SCADA.

Provides utilities for running batches of simulation trials across
multiple schedulers, performing scalability sweeps, ablation studies,
fault-tolerance tests, and load-level sweeps. Uses
``multiprocessing.Pool`` for parallelism and ``tqdm`` for progress
reporting.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import time
import traceback
from multiprocessing import Pool
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("sd_scada.simulation.runner")


# ---------------------------------------------------------------------------
# Top-level worker function (must be picklable, hence module-level)
# ---------------------------------------------------------------------------

def _run_trial_worker(args: Tuple[Dict[str, Any], str, int, int]) -> Dict[str, Any]:
    """Worker function executed in a separate process.

    Imports are done locally to avoid pickling issues with multiprocessing.

    Args:
        args: Tuple of (config_dict, scheduler_name, trial_id, seed).

    Returns:
        Dictionary of trial results, or an error dictionary if the trial
        fails.
    """
    config, scheduler_name, trial_id, seed = args
    try:
        from src.simulation.sim_scenario import SimScenario
        scenario = SimScenario(config)
        results = scenario.run_single(
            scheduler_name=scheduler_name,
            trial_id=trial_id,
            seed=seed,
        )
        results["status"] = "success"
        return results
    except Exception as exc:
        error_msg = traceback.format_exc()
        return {
            "scheduler_name": scheduler_name,
            "trial_id": trial_id,
            "seed": seed,
            "status": "error",
            "error": str(exc),
            "traceback": error_msg,
        }


class SimRunner:
    """Multi-trial experiment runner with parallel execution.

    Orchestrates large-scale experiments by running multiple
    (scheduler, trial) combinations in parallel using a
    multiprocessing pool. Supports automatic retry on failure,
    intermediate result saving, and resumption from partial runs.

    Args:
        config: Full configuration dictionary for the experiment.

    Example:
        >>> from src.core.config import load_config
        >>> cfg = load_config("configs/default.yaml")
        >>> runner = SimRunner(cfg.model_dump())
        >>> df = runner.run_experiment(
        ...     scheduler_names=["sd_scada", "round_robin"],
        ...     num_trials=30,
        ...     parallel_workers=8,
        ... )
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self._config: Dict[str, Any] = config
        self._base_seed: int = int(
            config.get("experiment", {}).get("seed", 42)
        )
        self._results_dir: str = config.get("experiment", {}).get(
            "results_dir", "data/results"
        )
        self._max_retries: int = 3

        # Progress tracking.
        self._total_trials: int = 0
        self._completed_trials: int = 0
        self._failed_trials: int = 0
        self._start_time: float = 0.0

    # ------------------------------------------------------------------
    # Main experiment runner
    # ------------------------------------------------------------------

    def run_experiment(
        self,
        scheduler_names: List[str],
        num_trials: int,
        parallel_workers: int = 8,
    ) -> pd.DataFrame:
        """Run a full experiment across multiple schedulers and trials.

        Each (scheduler, trial) combination runs as an independent
        process in a multiprocessing pool. Failed trials are retried
        up to 3 times. Intermediate results are saved after each trial
        completes.

        Args:
            scheduler_names: List of scheduler names to evaluate.
            num_trials: Number of independent trials per scheduler.
            parallel_workers: Number of parallel worker processes.

        Returns:
            A :class:`pandas.DataFrame` with one row per trial
            containing all metrics and metadata columns.
        """
        self._total_trials = len(scheduler_names) * num_trials
        self._completed_trials = 0
        self._failed_trials = 0
        self._start_time = time.monotonic()

        # Build work items.
        work_items: List[Tuple[Dict[str, Any], str, int, int]] = []
        for sched_name in scheduler_names:
            for trial_id in range(num_trials):
                seed = self._base_seed + trial_id
                work_items.append(
                    (copy.deepcopy(self._config), sched_name, trial_id, seed)
                )

        logger.info(
            "Starting experiment: %d schedulers x %d trials = %d total, "
            "%d workers",
            len(scheduler_names),
            num_trials,
            self._total_trials,
            parallel_workers,
        )

        results: List[Dict[str, Any]] = []
        os.makedirs(self._results_dir, exist_ok=True)

        # Attempt to use tqdm for progress reporting.
        try:
            from tqdm import tqdm
            has_tqdm = True
        except ImportError:
            has_tqdm = False

        if parallel_workers <= 1:
            # Sequential execution (useful for debugging).
            iterator = work_items
            if has_tqdm:
                from tqdm import tqdm
                iterator = tqdm(work_items, desc="Trials", unit="trial")

            for item in iterator:
                result = self._run_with_retry(item)
                results.append(result)
                self._save_intermediate(result)
        else:
            # Parallel execution.
            with Pool(processes=parallel_workers) as pool:
                if has_tqdm:
                    from tqdm import tqdm
                    pbar = tqdm(
                        total=self._total_trials,
                        desc="Trials",
                        unit="trial",
                    )
                else:
                    pbar = None

                for result in pool.imap_unordered(
                    _run_trial_worker, work_items,
                ):
                    # Check if retry is needed.
                    if result.get("status") == "error":
                        # Retry logic.
                        sched = result.get("scheduler_name", "")
                        tid = result.get("trial_id", 0)
                        seed = result.get("seed", 0)
                        retry_item = (
                            copy.deepcopy(self._config),
                            sched,
                            tid,
                            seed,
                        )
                        retried = self._run_with_retry(retry_item, max_retries=2)
                        results.append(retried)
                    else:
                        results.append(result)

                    self._completed_trials += 1
                    if pbar is not None:
                        pbar.update(1)
                        progress = self.get_progress()
                        pbar.set_postfix(
                            eta=f"{progress['eta_s']:.0f}s",
                            failed=self._failed_trials,
                        )

                    self._save_intermediate(result)

                if pbar is not None:
                    pbar.close()

        # Build aggregated DataFrame.
        df = self._results_to_dataframe(results)

        # Save final aggregated results.
        final_path = os.path.join(self._results_dir, "experiment_results.csv")
        df.to_csv(final_path, index=False)
        logger.info("Experiment results saved to %s", final_path)

        # Also save as parquet for efficiency.
        try:
            parquet_path = os.path.join(
                self._results_dir, "experiment_results.parquet"
            )
            df.to_parquet(parquet_path, index=False, engine="pyarrow")
            logger.info("Parquet results saved to %s", parquet_path)
        except Exception as exc:
            logger.warning("Could not save Parquet results: %s", exc)

        elapsed = time.monotonic() - self._start_time
        logger.info(
            "Experiment complete: %d/%d trials succeeded in %.1f s",
            self._completed_trials - self._failed_trials,
            self._total_trials,
            elapsed,
        )

        return df

    # ------------------------------------------------------------------
    # Single trial execution
    # ------------------------------------------------------------------

    def run_single_trial(
        self,
        scheduler_name: str,
        trial_id: int,
    ) -> Dict[str, Any]:
        """Run a single trial in the current process.

        Useful for debugging or when parallel execution is not desired.

        Args:
            scheduler_name: Scheduler to evaluate.
            trial_id: Integer trial identifier.

        Returns:
            Dictionary of trial results.
        """
        seed = self._base_seed + trial_id
        from src.simulation.sim_scenario import SimScenario
        scenario = SimScenario(self._config)
        return scenario.run_single(
            scheduler_name=scheduler_name,
            trial_id=trial_id,
            seed=seed,
        )

    # ------------------------------------------------------------------
    # Sweep experiments
    # ------------------------------------------------------------------

    def run_scalability_sweep(
        self,
        node_counts: List[int],
        task_counts: List[int],
        scheduler_names: Optional[List[str]] = None,
        num_trials: int = 5,
        parallel_workers: int = 8,
    ) -> pd.DataFrame:
        """Run a scalability sweep varying node and task counts.

        For each (node_count, task_count, scheduler) combination, runs
        ``num_trials`` independent trials with the modified configuration.

        Args:
            node_counts: List of total compute-node counts to test.
            task_counts: List of arrival rates (tasks/sec) to test.
            scheduler_names: Schedulers to evaluate. Defaults to
                ``["sd_scada"]``.
            num_trials: Number of trials per configuration point.
            parallel_workers: Number of parallel workers.

        Returns:
            DataFrame with results for all configurations.
        """
        if scheduler_names is None:
            scheduler_names = ["sd_scada"]

        all_results: List[Dict[str, Any]] = []

        for num_nodes in node_counts:
            for task_rate in task_counts:
                # Create modified config.
                cfg = copy.deepcopy(self._config)
                # Distribute nodes across tiers (60% edge, 25% fog, 15% cloud).
                n_edge = max(1, int(num_nodes * 0.60))
                n_fog = max(1, int(num_nodes * 0.25))
                n_cloud = max(1, num_nodes - n_edge - n_fog)
                cfg.setdefault("compute", {})["num_edge_nodes"] = n_edge
                cfg["compute"]["num_fog_nodes"] = n_fog
                cfg["compute"]["num_cloud_nodes"] = n_cloud
                cfg.setdefault("workload", {})["arrival_rate_hz"] = task_rate

                logger.info(
                    "Scalability sweep: nodes=%d, rate=%d tasks/s",
                    num_nodes,
                    task_rate,
                )

                runner = SimRunner(cfg)
                df = runner.run_experiment(
                    scheduler_names=scheduler_names,
                    num_trials=num_trials,
                    parallel_workers=parallel_workers,
                )
                df["total_nodes"] = num_nodes
                df["arrival_rate_hz"] = task_rate
                all_results.append(df)

        return pd.concat(all_results, ignore_index=True)

    def run_ablation(
        self,
        ablation_configs: List[str],
        scheduler_names: Optional[List[str]] = None,
        num_trials: int = 10,
        parallel_workers: int = 8,
    ) -> pd.DataFrame:
        """Run an ablation study by disabling specific system components.

        Each ablation config string specifies a component to disable:
        ``"no_predictor"``, ``"no_migration"``, ``"no_tsn"``,
        ``"no_feedback"``, ``"no_partitioner"``.

        Args:
            ablation_configs: List of ablation variant names.
            scheduler_names: Schedulers to evaluate.
            num_trials: Trials per ablation variant.
            parallel_workers: Number of parallel workers.

        Returns:
            DataFrame with results for all ablation variants.
        """
        if scheduler_names is None:
            scheduler_names = ["sd_scada"]

        all_results: List[pd.DataFrame] = []

        # Baseline: full system.
        logger.info("Ablation: running baseline (full system)")
        runner = SimRunner(self._config)
        baseline_df = runner.run_experiment(
            scheduler_names=scheduler_names,
            num_trials=num_trials,
            parallel_workers=parallel_workers,
        )
        baseline_df["ablation"] = "baseline"
        all_results.append(baseline_df)

        # Ablation variants.
        for ablation_name in ablation_configs:
            cfg = copy.deepcopy(self._config)

            if ablation_name == "no_predictor":
                cfg.setdefault("proposed", {}).setdefault(
                    "predictor", {}
                )["model"] = "none"
            elif ablation_name == "no_migration":
                cfg.setdefault("proposed", {}).setdefault(
                    "migration", {}
                )["enabled"] = False
            elif ablation_name == "no_tsn":
                cfg.setdefault("network", {}).setdefault(
                    "tsn", {}
                )["enabled"] = False
            elif ablation_name == "no_feedback":
                cfg.setdefault("proposed", {}).setdefault(
                    "feedback", {}
                )["type"] = "none"
            elif ablation_name == "no_partitioner":
                cfg.setdefault("proposed", {}).setdefault(
                    "partitioner", {}
                )["method"] = "none"
            else:
                logger.warning("Unknown ablation: %s", ablation_name)
                continue

            logger.info("Ablation: running variant '%s'", ablation_name)
            runner = SimRunner(cfg)
            df = runner.run_experiment(
                scheduler_names=scheduler_names,
                num_trials=num_trials,
                parallel_workers=parallel_workers,
            )
            df["ablation"] = ablation_name
            all_results.append(df)

        return pd.concat(all_results, ignore_index=True)

    def run_fault_tolerance(
        self,
        fault_scenarios: List[str],
        scheduler_names: Optional[List[str]] = None,
        num_trials: int = 10,
        parallel_workers: int = 8,
    ) -> pd.DataFrame:
        """Run fault-tolerance experiments with varying failure rates.

        Supported scenarios: ``"no_faults"``, ``"low_faults"``,
        ``"medium_faults"``, ``"high_faults"``, ``"cascade_faults"``.

        Args:
            fault_scenarios: List of fault scenario names.
            scheduler_names: Schedulers to evaluate.
            num_trials: Trials per scenario.
            parallel_workers: Number of parallel workers.

        Returns:
            DataFrame with results for all fault scenarios.
        """
        if scheduler_names is None:
            scheduler_names = ["sd_scada"]

        _FAULT_CONFIGS: Dict[str, Dict[str, Any]] = {
            "no_faults": {
                "enabled": False,
                "node_crash_rate_per_hour": 0.0,
                "link_failure_rate_per_hour": 0.0,
            },
            "low_faults": {
                "enabled": True,
                "node_crash_rate_per_hour": 0.2,
                "link_failure_rate_per_hour": 0.1,
                "cascade_probability": 0.0,
            },
            "medium_faults": {
                "enabled": True,
                "node_crash_rate_per_hour": 1.0,
                "link_failure_rate_per_hour": 0.5,
                "cascade_probability": 0.1,
            },
            "high_faults": {
                "enabled": True,
                "node_crash_rate_per_hour": 5.0,
                "link_failure_rate_per_hour": 2.0,
                "cascade_probability": 0.2,
            },
            "cascade_faults": {
                "enabled": True,
                "node_crash_rate_per_hour": 2.0,
                "link_failure_rate_per_hour": 1.0,
                "cascade_probability": 0.5,
            },
        }

        all_results: List[pd.DataFrame] = []

        for scenario_name in fault_scenarios:
            fault_cfg = _FAULT_CONFIGS.get(scenario_name)
            if fault_cfg is None:
                logger.warning("Unknown fault scenario: %s", scenario_name)
                continue

            cfg = copy.deepcopy(self._config)
            cfg["faults"] = {**cfg.get("faults", {}), **fault_cfg}

            logger.info("Fault tolerance: running scenario '%s'", scenario_name)
            runner = SimRunner(cfg)
            df = runner.run_experiment(
                scheduler_names=scheduler_names,
                num_trials=num_trials,
                parallel_workers=parallel_workers,
            )
            df["fault_scenario"] = scenario_name
            all_results.append(df)

        return pd.concat(all_results, ignore_index=True)

    def run_load_sweep(
        self,
        load_levels: List[float],
        scheduler_names: Optional[List[str]] = None,
        num_trials: int = 10,
        parallel_workers: int = 8,
    ) -> pd.DataFrame:
        """Run a load-level sweep by varying the task arrival rate.

        Each load level is a multiplier applied to the base arrival rate.
        For example, ``load_levels=[0.5, 1.0, 2.0]`` tests 50%, 100%,
        and 200% of the configured arrival rate.

        Args:
            load_levels: List of load multipliers.
            scheduler_names: Schedulers to evaluate.
            num_trials: Trials per load level.
            parallel_workers: Number of parallel workers.

        Returns:
            DataFrame with results for all load levels.
        """
        if scheduler_names is None:
            scheduler_names = ["sd_scada"]

        base_rate = float(
            self._config.get("workload", {}).get("arrival_rate_hz", 500)
        )

        all_results: List[pd.DataFrame] = []

        for level in load_levels:
            cfg = copy.deepcopy(self._config)
            effective_rate = int(base_rate * level)
            cfg.setdefault("workload", {})["arrival_rate_hz"] = effective_rate

            logger.info(
                "Load sweep: level=%.2fx, rate=%d tasks/s",
                level,
                effective_rate,
            )
            runner = SimRunner(cfg)
            df = runner.run_experiment(
                scheduler_names=scheduler_names,
                num_trials=num_trials,
                parallel_workers=parallel_workers,
            )
            df["load_level"] = level
            df["effective_arrival_rate_hz"] = effective_rate
            all_results.append(df)

        return pd.concat(all_results, ignore_index=True)

    # ------------------------------------------------------------------
    # Resume
    # ------------------------------------------------------------------

    def resume(self, results_dir: str) -> pd.DataFrame:
        """Resume an experiment by skipping already-completed trials.

        Scans *results_dir* for intermediate result JSON files and skips
        any (scheduler, trial_id) combinations that already have results.

        Args:
            results_dir: Directory containing intermediate result files.

        Returns:
            DataFrame with combined old and new results.
        """
        completed: Dict[Tuple[str, int], Dict[str, Any]] = {}

        # Scan for existing intermediate results.
        if os.path.exists(results_dir):
            for fname in os.listdir(results_dir):
                if fname.endswith("_intermediate.json"):
                    fpath = os.path.join(results_dir, fname)
                    try:
                        with open(fpath, "r") as f:
                            data = json.load(f)
                        key = (
                            data.get("scheduler_name", ""),
                            data.get("trial_id", -1),
                        )
                        if data.get("status") == "success":
                            completed[key] = data
                    except (json.JSONDecodeError, KeyError):
                        continue

        logger.info(
            "Resume: found %d completed trials in %s",
            len(completed),
            results_dir,
        )

        # Build work items for remaining trials.
        exp_cfg = self._config.get("experiment", {})
        num_trials = exp_cfg.get("num_trials", 30)
        schedulers = self._config.get("baselines", {}).get("enabled", [])
        schedulers.append("sd_scada")

        remaining_items: List[Tuple[Dict[str, Any], str, int, int]] = []
        for sched in schedulers:
            for trial_id in range(num_trials):
                if (sched, trial_id) not in completed:
                    seed = self._base_seed + trial_id
                    remaining_items.append(
                        (copy.deepcopy(self._config), sched, trial_id, seed)
                    )

        if remaining_items:
            logger.info(
                "Resume: %d trials remaining, running...",
                len(remaining_items),
            )
            workers = exp_cfg.get("parallel_workers", 8)
            new_results: List[Dict[str, Any]] = []

            with Pool(processes=workers) as pool:
                for result in pool.imap_unordered(
                    _run_trial_worker, remaining_items
                ):
                    new_results.append(result)
                    self._save_intermediate(result)

            all_results = list(completed.values()) + new_results
        else:
            all_results = list(completed.values())

        return self._results_to_dataframe(all_results)

    # ------------------------------------------------------------------
    # Progress
    # ------------------------------------------------------------------

    def get_progress(self) -> Dict[str, Any]:
        """Return the current progress of the experiment.

        Returns:
            Dictionary with ``completion_pct``, ``completed``,
            ``total``, ``failed``, ``elapsed_s``, and ``eta_s``.
        """
        elapsed = time.monotonic() - self._start_time if self._start_time > 0 else 0
        pct = (
            (self._completed_trials / self._total_trials * 100.0)
            if self._total_trials > 0
            else 0.0
        )
        remaining = self._total_trials - self._completed_trials
        rate = (
            self._completed_trials / elapsed
            if elapsed > 0 and self._completed_trials > 0
            else 0.0
        )
        eta = remaining / rate if rate > 0 else 0.0

        return {
            "completion_pct": pct,
            "completed": self._completed_trials,
            "total": self._total_trials,
            "failed": self._failed_trials,
            "elapsed_s": elapsed,
            "eta_s": eta,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _run_with_retry(
        self,
        work_item: Tuple[Dict[str, Any], str, int, int],
        max_retries: int = 3,
    ) -> Dict[str, Any]:
        """Execute a single trial with automatic retry on failure.

        Args:
            work_item: Tuple of (config, scheduler_name, trial_id, seed).
            max_retries: Maximum number of retry attempts.

        Returns:
            Trial result dictionary.
        """
        for attempt in range(max_retries):
            result = _run_trial_worker(work_item)
            if result.get("status") == "success":
                return result
            logger.warning(
                "Trial failed (attempt %d/%d): scheduler=%s, trial=%d, "
                "error=%s",
                attempt + 1,
                max_retries,
                work_item[1],
                work_item[2],
                result.get("error", "unknown"),
            )

        self._failed_trials += 1
        return result

    def _save_intermediate(self, result: Dict[str, Any]) -> None:
        """Save a single trial result as an intermediate JSON file.

        Args:
            result: Trial result dictionary.
        """
        sched = result.get("scheduler_name", "unknown")
        trial_id = result.get("trial_id", 0)
        fname = f"{sched}_trial{trial_id}_intermediate.json"
        fpath = os.path.join(self._results_dir, fname)

        try:
            # Filter out non-serializable values.
            serializable = {}
            for k, v in result.items():
                try:
                    json.dumps(v)
                    serializable[k] = v
                except (TypeError, ValueError):
                    serializable[k] = str(v)

            with open(fpath, "w") as f:
                json.dump(serializable, f, indent=2)
        except Exception as exc:
            logger.warning(
                "Failed to save intermediate result for %s trial %d: %s",
                sched,
                trial_id,
                exc,
            )

    @staticmethod
    def _results_to_dataframe(
        results: List[Dict[str, Any]],
    ) -> pd.DataFrame:
        """Convert a list of result dictionaries to a DataFrame.

        Flattens nested dictionaries (like ``hook_summary`` and
        ``scheduler_metrics``) into top-level columns.

        Args:
            results: List of trial result dictionaries.

        Returns:
            Flattened DataFrame with one row per trial.
        """
        flat_results: List[Dict[str, Any]] = []
        for result in results:
            flat: Dict[str, Any] = {}
            for key, value in result.items():
                if isinstance(value, dict):
                    # Flatten nested dicts with prefix.
                    for sub_key, sub_val in value.items():
                        flat[f"{key}_{sub_key}"] = sub_val
                else:
                    flat[key] = value
            flat_results.append(flat)

        if not flat_results:
            return pd.DataFrame()

        return pd.DataFrame(flat_results)

    def __repr__(self) -> str:
        progress = self.get_progress()
        return (
            f"SimRunner(completed={progress['completed']}/"
            f"{progress['total']}, "
            f"failed={progress['failed']}, "
            f"pct={progress['completion_pct']:.1f}%)"
        )
