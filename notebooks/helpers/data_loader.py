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

"""Notebook data loading utilities for SD-SCADA experiment results."""

import glob
import json
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats


def load_experiment_results(
    results_dir: str,
    scheduler_name: Optional[str] = None,
) -> pd.DataFrame:
    """Load experiment results from a results directory.

    Searches for JSON and CSV result files within *results_dir*. When
    *scheduler_name* is provided only results matching that scheduler are
    returned.

    Args:
        results_dir: Path to the top-level results directory.
        scheduler_name: Optional scheduler name filter. If ``None``, results
            for all schedulers are returned.

    Returns:
        A :class:`~pandas.DataFrame` containing the loaded results with at
        least columns ``scheduler``, ``trial``, and any metric columns found
        in the result files.
    """
    frames: List[pd.DataFrame] = []

    # Try CSV files first.
    csv_pattern = os.path.join(results_dir, "**", "*.csv")
    for csv_path in sorted(glob.glob(csv_pattern, recursive=True)):
        df = pd.read_csv(csv_path)
        if "scheduler" not in df.columns:
            # Infer scheduler name from parent directory.
            df["scheduler"] = os.path.basename(os.path.dirname(csv_path))
        frames.append(df)

    # Also try JSON result files.
    json_pattern = os.path.join(results_dir, "**", "*.json")
    for json_path in sorted(glob.glob(json_pattern, recursive=True)):
        try:
            with open(json_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, list):
                df = pd.DataFrame(data)
            elif isinstance(data, dict):
                df = pd.DataFrame([data])
            else:
                continue
            if "scheduler" not in df.columns:
                df["scheduler"] = os.path.basename(os.path.dirname(json_path))
            frames.append(df)
        except (json.JSONDecodeError, ValueError):
            continue

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)

    if scheduler_name is not None:
        combined = combined[combined["scheduler"] == scheduler_name].reset_index(drop=True)

    return combined


def load_all_results(results_dir: str) -> pd.DataFrame:
    """Load results for every scheduler found in *results_dir*.

    This is a convenience wrapper around :func:`load_experiment_results` that
    always loads all schedulers.

    Args:
        results_dir: Path to the top-level results directory.

    Returns:
        A :class:`~pandas.DataFrame` with all results.
    """
    return load_experiment_results(results_dir, scheduler_name=None)


def load_metric(
    results_dir: str,
    metric_name: str,
    scheduler_name: Optional[str] = None,
) -> pd.DataFrame:
    """Load a single metric column across experiment results.

    Args:
        results_dir: Path to the top-level results directory.
        metric_name: The name of the metric column to extract.
        scheduler_name: Optional scheduler filter.

    Returns:
        A :class:`~pandas.DataFrame` with columns ``scheduler`` and the
        requested metric. Rows where the metric is missing are dropped.
    """
    df = load_experiment_results(results_dir, scheduler_name=scheduler_name)
    if df.empty:
        return pd.DataFrame(columns=["scheduler", metric_name])

    keep_cols = ["scheduler"]
    if "trial" in df.columns:
        keep_cols.append("trial")
    if metric_name in df.columns:
        keep_cols.append(metric_name)
    else:
        return pd.DataFrame(columns=["scheduler", metric_name])

    return df[keep_cols].dropna(subset=[metric_name]).reset_index(drop=True)


def load_timeseries(
    results_dir: str,
    metric_name: str,
    trial_id: int = 0,
) -> pd.DataFrame:
    """Load time-series data for a specific metric and trial.

    Looks for CSV files that contain both a ``timestamp`` (or ``time``) column
    and the requested *metric_name* column.

    Args:
        results_dir: Path to the top-level results directory.
        metric_name: Metric column to extract.
        trial_id: Trial index to load (default ``0``).

    Returns:
        A :class:`~pandas.DataFrame` with columns ``time``, ``scheduler``, and
        the metric.
    """
    frames: List[pd.DataFrame] = []
    csv_pattern = os.path.join(results_dir, "**", "*.csv")

    for csv_path in sorted(glob.glob(csv_pattern, recursive=True)):
        df = pd.read_csv(csv_path)

        # Normalise time column name.
        time_col = None
        for candidate in ("timestamp", "time", "time_s", "elapsed"):
            if candidate in df.columns:
                time_col = candidate
                break
        if time_col is None or metric_name not in df.columns:
            continue

        df = df.rename(columns={time_col: "time"})

        if "scheduler" not in df.columns:
            df["scheduler"] = os.path.basename(os.path.dirname(csv_path))

        # Filter by trial if column exists.
        if "trial" in df.columns:
            df = df[df["trial"] == trial_id]

        frames.append(df[["time", "scheduler", metric_name]])

    if not frames:
        return pd.DataFrame(columns=["time", "scheduler", metric_name])

    return pd.concat(frames, ignore_index=True).sort_values("time").reset_index(drop=True)


def get_available_schedulers(results_dir: str) -> List[str]:
    """Return a sorted list of scheduler names found in *results_dir*.

    Detection works by looking for sub-directories that contain result files
    (CSV or JSON), as well as by scanning a ``scheduler`` column inside any
    found files.

    Args:
        results_dir: Path to the top-level results directory.

    Returns:
        Sorted list of unique scheduler name strings.
    """
    schedulers: set = set()

    # Check subdirectory names.
    if os.path.isdir(results_dir):
        for entry in os.listdir(results_dir):
            entry_path = os.path.join(results_dir, entry)
            if os.path.isdir(entry_path):
                # Only consider directories that contain result files.
                has_results = any(
                    f.endswith((".csv", ".json"))
                    for f in os.listdir(entry_path)
                    if os.path.isfile(os.path.join(entry_path, f))
                )
                if has_results:
                    schedulers.add(entry)

    # Also look inside loaded data.
    df = load_experiment_results(results_dir)
    if not df.empty and "scheduler" in df.columns:
        schedulers.update(df["scheduler"].unique().tolist())

    return sorted(schedulers)


def get_aggregate_stats(results_dir: str) -> pd.DataFrame:
    """Compute aggregate statistics (mean, std, 95% CI) per scheduler per metric.

    Args:
        results_dir: Path to the top-level results directory.

    Returns:
        A :class:`~pandas.DataFrame` with a multi-level index
        ``(scheduler, statistic)`` and one column per numeric metric. The
        ``statistic`` level contains ``mean``, ``std``, ``ci_lower``, and
        ``ci_upper``.
    """
    df = load_all_results(results_dir)
    if df.empty:
        return pd.DataFrame()

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Exclude 'trial' from metrics if present.
    numeric_cols = [c for c in numeric_cols if c != "trial"]

    if not numeric_cols or "scheduler" not in df.columns:
        return pd.DataFrame()

    records: List[dict] = []
    for sched, group in df.groupby("scheduler"):
        means = group[numeric_cols].mean()
        stds = group[numeric_cols].std(ddof=1)
        n = len(group)

        for stat_name, values in [("mean", means), ("std", stds)]:
            row: Dict[str, object] = {"scheduler": sched, "statistic": stat_name}
            row.update(values.to_dict())
            records.append(row)

        # 95 % confidence interval using t-distribution.
        if n > 1:
            t_crit = stats.t.ppf(0.975, df=n - 1)
            margin = t_crit * stds / np.sqrt(n)
            ci_lower = means - margin
            ci_upper = means + margin
        else:
            ci_lower = means
            ci_upper = means

        for stat_name, values in [("ci_lower", ci_lower), ("ci_upper", ci_upper)]:
            row = {"scheduler": sched, "statistic": stat_name}
            row.update(values.to_dict())
            records.append(row)

    result = pd.DataFrame(records).set_index(["scheduler", "statistic"])
    return result


def filter_warmup(df: pd.DataFrame, warmup_s: float) -> pd.DataFrame:
    """Remove warm-up period from a time-series DataFrame.

    The function looks for a ``time`` column (or common alternatives) and drops
    all rows where the time value is less than *warmup_s*.

    Args:
        df: A time-series :class:`~pandas.DataFrame`.
        warmup_s: Duration (in seconds) of the warm-up period to discard.

    Returns:
        Filtered DataFrame with the warm-up period removed.
    """
    time_col = None
    for candidate in ("time", "timestamp", "time_s", "elapsed"):
        if candidate in df.columns:
            time_col = candidate
            break

    if time_col is None:
        raise ValueError(
            "Cannot find a time column. Expected one of: time, timestamp, time_s, elapsed."
        )

    return df[df[time_col] >= warmup_s].reset_index(drop=True)
