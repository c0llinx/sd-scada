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

"""Export raw SD-SCADA results to aggregated CSV and Parquet files.

Reads individual trial Parquet and JSON files from ``data/results/``,
aggregates across trials (mean, std, confidence intervals), and writes
summary tables for downstream analysis and plotting.

Usage::

    python scripts/export_results.py --input-dir data/results \\
        --output-dir data/results/exported
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
# Data loading
# ---------------------------------------------------------------------------

def _find_parquet_files(input_dir: str) -> List[str]:
    """Recursively find all Parquet files under *input_dir*."""
    parquet_files: List[str] = []
    for dirpath, _, filenames in os.walk(input_dir):
        for fname in filenames:
            if fname.endswith(".parquet"):
                parquet_files.append(os.path.join(dirpath, fname))
    return sorted(parquet_files)


def _find_json_summaries(input_dir: str) -> List[str]:
    """Recursively find all JSON summary files under *input_dir*."""
    json_files: List[str] = []
    for dirpath, _, filenames in os.walk(input_dir):
        for fname in filenames:
            if fname.endswith("_summary.json"):
                json_files.append(os.path.join(dirpath, fname))
    return sorted(json_files)


def _load_json_summaries(json_files: List[str]) -> pd.DataFrame:
    """Load JSON summary files into a single DataFrame.

    Parameters
    ----------
    json_files:
        List of file paths to JSON summary files.

    Returns
    -------
    pd.DataFrame:
        Combined DataFrame of all summary records.
    """
    records: List[Dict[str, Any]] = []
    for fpath in json_files:
        try:
            with open(fpath, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            # Flatten the 'extra' dict into top-level columns
            extra = data.pop("extra", {})
            data.update(extra)
            # Record the source category from the directory name
            category = os.path.basename(os.path.dirname(fpath))
            data["category"] = category
            data["source_file"] = fpath
            records.append(data)
        except (json.JSONDecodeError, IOError) as exc:
            print(f"  Warning: skipping {fpath}: {exc}")
            continue

    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records)


def _load_parquet_metrics(parquet_files: List[str]) -> pd.DataFrame:
    """Load and concatenate all Parquet metric files.

    Parameters
    ----------
    parquet_files:
        List of file paths to Parquet files.

    Returns
    -------
    pd.DataFrame:
        Combined metrics DataFrame.
    """
    frames: List[pd.DataFrame] = []
    for fpath in parquet_files:
        try:
            df = pd.read_parquet(fpath, engine="pyarrow")
            # Add category from directory name
            category = os.path.basename(os.path.dirname(fpath))
            df["category"] = category
            frames.append(df)
        except Exception as exc:
            print(f"  Warning: skipping {fpath}: {exc}")
            continue

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _compute_ci(data: np.ndarray, confidence: float = 0.95) -> Tuple[float, float]:
    """Compute confidence interval bounds using the t-distribution.

    Returns
    -------
    Tuple[float, float]:
        ``(lower_bound, upper_bound)``.
    """
    _ensure_imports()
    from src.utils.statistics import confidence_interval  # noqa: E402

    if data.size < 2:
        mean = float(np.mean(data))
        return mean, mean

    mean, lower, upper = confidence_interval(data, confidence)
    return lower, upper


def _aggregate_summaries(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate JSON summaries across trials.

    Groups by ``(category, scheduler)`` and computes mean, std, and 95%
    confidence intervals for all numeric metric columns.

    Parameters
    ----------
    df:
        DataFrame of individual trial summaries.

    Returns
    -------
    pd.DataFrame:
        Aggregated DataFrame with one row per (category, scheduler) pair.
    """
    if df.empty:
        return df

    # Numeric columns to aggregate
    metric_cols = [
        c for c in df.columns
        if df[c].dtype in (np.float64, np.int64, float, int)
        and c not in ("trial_id", "seed")
    ]

    group_cols = ["category", "scheduler"]
    # Filter to only rows that have the group columns
    valid_groups = [c for c in group_cols if c in df.columns]
    if not valid_groups:
        return df

    rows: List[Dict[str, Any]] = []
    for group_key, group_df in df.groupby(valid_groups):
        if isinstance(group_key, str):
            group_key = (group_key,)
        row: Dict[str, Any] = dict(zip(valid_groups, group_key))
        row["n_trials"] = len(group_df)

        for col in metric_cols:
            values = group_df[col].dropna().to_numpy(dtype=np.float64)
            if values.size == 0:
                continue
            row[f"{col}_mean"] = float(np.mean(values))
            row[f"{col}_std"] = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
            if values.size >= 2:
                ci_lo, ci_hi = _compute_ci(values)
                row[f"{col}_ci_lo"] = ci_lo
                row[f"{col}_ci_hi"] = ci_hi
            else:
                row[f"{col}_ci_lo"] = float(np.mean(values))
                row[f"{col}_ci_hi"] = float(np.mean(values))

        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def _export_csv(df: pd.DataFrame, path: str) -> None:
    """Write a DataFrame to CSV, creating directories as needed."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    df.to_csv(path, index=False)
    print(f"  CSV exported : {path} ({len(df)} rows)")


def _export_parquet(df: pd.DataFrame, path: str) -> None:
    """Write a DataFrame to Parquet, creating directories as needed."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    df.to_parquet(path, index=False, engine="pyarrow")
    size_kb = os.path.getsize(path) / 1024
    print(f"  Parquet exported : {path} ({len(df)} rows, {size_kb:.1f} KB)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse CLI arguments and export results."""
    parser = argparse.ArgumentParser(
        description="Export SD-SCADA results to aggregated CSV and Parquet.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input-dir", type=str, default="data/results",
        help="Directory containing raw result files.",
    )
    parser.add_argument(
        "--output-dir", type=str, default="data/results/exported",
        help="Directory for exported summary files.",
    )
    parser.add_argument(
        "--confidence", type=float, default=0.95,
        help="Confidence level for interval estimation.",
    )
    args = parser.parse_args()

    input_dir = os.path.abspath(args.input_dir)
    output_dir = os.path.abspath(args.output_dir)

    t0 = time.perf_counter()

    print("=" * 60)
    print("SD-SCADA Results Exporter")
    print("=" * 60)
    print(f"  Input directory  : {input_dir}")
    print(f"  Output directory : {output_dir}")
    print(f"  Confidence level : {args.confidence}")

    # Find raw files
    parquet_files = _find_parquet_files(input_dir)
    json_files = _find_json_summaries(input_dir)
    print(f"\n  Found {len(parquet_files)} Parquet files")
    print(f"  Found {len(json_files)} JSON summary files")

    if not parquet_files and not json_files:
        print("\n  No result files found. Run experiments first.")
        return

    os.makedirs(output_dir, exist_ok=True)

    # --- JSON summaries ---
    if json_files:
        print("\nProcessing JSON summaries ...")
        df_summaries = _load_json_summaries(json_files)
        print(f"  Loaded {len(df_summaries)} trial summaries")

        # Export raw summaries
        raw_csv = os.path.join(output_dir, "all_trial_summaries.csv")
        _export_csv(df_summaries, raw_csv)

        # Aggregate across trials
        df_agg = _aggregate_summaries(df_summaries)
        if not df_agg.empty:
            agg_csv = os.path.join(output_dir, "aggregated_summaries.csv")
            _export_csv(df_agg, agg_csv)
            agg_parquet = os.path.join(output_dir, "aggregated_summaries.parquet")
            _export_parquet(df_agg, agg_parquet)

            print(f"\n  Aggregated summary ({len(df_agg)} groups):")
            print(df_agg.to_string(index=False, max_rows=20))

    # --- Parquet metrics ---
    if parquet_files:
        print("\nProcessing Parquet metric files ...")
        df_metrics = _load_parquet_metrics(parquet_files)
        print(f"  Loaded {len(df_metrics)} metric rows")

        # Export full metrics
        full_parquet = os.path.join(output_dir, "all_metrics.parquet")
        _export_parquet(df_metrics, full_parquet)

        # Per-metric aggregation
        if "metric_name" in df_metrics.columns and "scheduler_name" in df_metrics.columns:
            print("\n  Per-metric per-scheduler aggregation:")
            metric_agg_rows: List[Dict[str, Any]] = []
            for (metric, sched), grp in df_metrics.groupby(["metric_name", "scheduler_name"]):
                values = grp["value"].dropna().to_numpy(dtype=np.float64)
                if values.size == 0:
                    continue
                row = {
                    "metric_name": metric,
                    "scheduler_name": sched,
                    "count": values.size,
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
                    "min": float(np.min(values)),
                    "p50": float(np.percentile(values, 50)),
                    "p95": float(np.percentile(values, 95)),
                    "p99": float(np.percentile(values, 99)),
                    "max": float(np.max(values)),
                }
                metric_agg_rows.append(row)

            if metric_agg_rows:
                df_metric_agg = pd.DataFrame(metric_agg_rows)
                metric_agg_csv = os.path.join(output_dir, "metric_aggregation.csv")
                _export_csv(df_metric_agg, metric_agg_csv)
                metric_agg_parquet = os.path.join(output_dir, "metric_aggregation.parquet")
                _export_parquet(df_metric_agg, metric_agg_parquet)

    elapsed = time.perf_counter() - t0
    print(f"\nExport completed in {elapsed:.1f} s")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
