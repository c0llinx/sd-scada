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

"""Centralized time-series metrics store for the SD-SCADA simulator."""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


class MetricsCollector:
    """Append-only time-series metrics store.

    Every recorded sample is a tuple of ``(metric_name, value, timestamp_us,
    tags)``.  Internally samples are grouped by *metric_name* for efficient
    retrieval and aggregation.

    Timestamps are stored as **int64 microseconds** so that latency values
    never lose precision due to floating-point representation.

    Tags are free-form string key/value pairs that allow downstream analysis
    to slice metrics by scheduler name, trial id, node id, etc.

    Usage::

        mc = MetricsCollector()
        mc.record("task_latency_us", 420, timestamp_us=1_000_000,
                   tags={"scheduler": "proposed", "trial": "1"})
        df = mc.get_timeseries("task_latency_us")
        p99 = mc.get_aggregate("task_latency_us", stat="p99")
        mc.export_parquet("results/", trial_id=1, scheduler_name="proposed")
    """

    def __init__(self) -> None:
        # _store[metric_name] -> list of dicts, each dict is one sample.
        self._store: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def record(
        self,
        metric_name: str,
        value: float,
        timestamp_us: int,
        tags: Optional[Dict[str, str]] = None,
    ) -> None:
        """Append a single metric sample.

        Parameters
        ----------
        metric_name:
            Dot-separated or snake_case metric identifier, e.g.
            ``"task_latency_us"`` or ``"node.cpu_util"``.
        value:
            The numeric value of the sample.
        timestamp_us:
            Simulated time in microseconds at which the sample was taken.
        tags:
            Optional dictionary of string key/value metadata (scheduler name,
            trial id, node id, etc.).
        """
        sample: Dict[str, Any] = {
            "timestamp_us": int(timestamp_us),
            "value": value,
        }
        if tags:
            sample.update(tags)
        self._store[metric_name].append(sample)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def get_timeseries(
        self,
        metric_name: str,
        start_us: int = 0,
        end_us: Optional[int] = None,
    ) -> pd.DataFrame:
        """Return a :class:`pandas.DataFrame` for the given metric.

        The DataFrame always contains at least the columns ``timestamp_us``
        and ``value``.  Any tags that were recorded are included as extra
        columns.

        Parameters
        ----------
        metric_name:
            The metric to retrieve.
        start_us:
            Only return samples whose ``timestamp_us >= start_us``.
        end_us:
            Only return samples whose ``timestamp_us <= end_us``.  ``None``
            means no upper bound.

        Returns
        -------
        pd.DataFrame:
            Sorted by ``timestamp_us``.  Empty DataFrame (with correct column
            names) if no samples match.
        """
        samples = self._store.get(metric_name, [])
        if not samples:
            return pd.DataFrame(columns=["timestamp_us", "value"])

        df = pd.DataFrame(samples)
        # Ensure int64 timestamp
        df["timestamp_us"] = df["timestamp_us"].astype("int64")

        mask = df["timestamp_us"] >= start_us
        if end_us is not None:
            mask &= df["timestamp_us"] <= end_us
        df = df.loc[mask].sort_values("timestamp_us").reset_index(drop=True)
        return df

    def get_aggregate(
        self,
        metric_name: str,
        stat: str = "mean",
        start_us: int = 0,
        end_us: Optional[int] = None,
    ) -> float:
        """Compute a scalar aggregate over the recorded values.

        Parameters
        ----------
        metric_name:
            The metric to aggregate.
        stat:
            One of ``"mean"``, ``"p50"``, ``"p95"``, ``"p99"``, ``"p99.9"``,
            ``"max"``, ``"min"``, ``"std"``, ``"sum"``, ``"count"``.
        start_us:
            Lower time bound (inclusive, microseconds).
        end_us:
            Upper time bound (inclusive, microseconds).  ``None`` = no bound.

        Returns
        -------
        float:
            The aggregate value, or ``float('nan')`` if no samples match.

        Raises
        ------
        ValueError:
            If *stat* is not a recognised aggregation function name.
        """
        df = self.get_timeseries(metric_name, start_us=start_us, end_us=end_us)
        if df.empty:
            return float("nan")

        values = df["value"].to_numpy(dtype=np.float64)

        stat_lower = stat.lower()
        if stat_lower == "mean":
            return float(np.mean(values))
        if stat_lower == "p50":
            return float(np.percentile(values, 50))
        if stat_lower == "p95":
            return float(np.percentile(values, 95))
        if stat_lower == "p99":
            return float(np.percentile(values, 99))
        if stat_lower == "p99.9":
            return float(np.percentile(values, 99.9))
        if stat_lower == "max":
            return float(np.max(values))
        if stat_lower == "min":
            return float(np.min(values))
        if stat_lower == "std":
            return float(np.std(values))
        if stat_lower == "sum":
            return float(np.sum(values))
        if stat_lower == "count":
            return float(len(values))

        raise ValueError(
            f"Unknown aggregate stat '{stat}'. "
            "Supported: mean, p50, p95, p99, p99.9, max, min, std, sum, count."
        )

    def get_all_metrics(self) -> List[str]:
        """Return a sorted list of all metric names that have been recorded."""
        return sorted(self._store.keys())

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export_parquet(
        self,
        path: str,
        trial_id: int,
        scheduler_name: str,
    ) -> str:
        """Export **all** metrics to a single Parquet file.

        The output DataFrame has columns: ``metric_name``, ``timestamp_us``,
        ``value``, ``trial_id``, ``scheduler_name``, plus any tag columns.

        Parameters
        ----------
        path:
            Directory in which to write the file.  Created if it does not
            exist.
        trial_id:
            Integer trial identifier added to every row.
        scheduler_name:
            Scheduler label added to every row.

        Returns
        -------
        str:
            Absolute path to the written Parquet file.
        """
        frames: List[pd.DataFrame] = []
        for metric_name in sorted(self._store):
            df = self.get_timeseries(metric_name)
            if df.empty:
                continue
            df.insert(0, "metric_name", metric_name)
            frames.append(df)

        if not frames:
            # Nothing to export; write an empty Parquet
            combined = pd.DataFrame(
                columns=["metric_name", "timestamp_us", "value",
                          "trial_id", "scheduler_name"]
            )
        else:
            combined = pd.concat(frames, ignore_index=True)

        combined["trial_id"] = trial_id
        combined["scheduler_name"] = scheduler_name

        os.makedirs(path, exist_ok=True)
        out_file = os.path.join(
            path,
            f"{scheduler_name}_trial{trial_id}.parquet",
        )
        combined.to_parquet(out_file, index=False, engine="pyarrow")
        return os.path.abspath(out_file)

    def export_csv(self, path: str) -> str:
        """Export **all** metrics to a single CSV file.

        Parameters
        ----------
        path:
            File path (including filename) for the CSV output.  Parent
            directories are created if necessary.

        Returns
        -------
        str:
            Absolute path to the written CSV file.
        """
        frames: List[pd.DataFrame] = []
        for metric_name in sorted(self._store):
            df = self.get_timeseries(metric_name)
            if df.empty:
                continue
            df.insert(0, "metric_name", metric_name)
            frames.append(df)

        if not frames:
            combined = pd.DataFrame(
                columns=["metric_name", "timestamp_us", "value"]
            )
        else:
            combined = pd.concat(frames, ignore_index=True)

        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        combined.to_csv(path, index=False)
        return os.path.abspath(path)

    # ------------------------------------------------------------------
    # Housekeeping
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Clear all recorded metrics."""
        self._store.clear()

    def __repr__(self) -> str:
        n_metrics = len(self._store)
        n_samples = sum(len(v) for v in self._store.values())
        return f"MetricsCollector(metrics={n_metrics}, samples={n_samples})"
