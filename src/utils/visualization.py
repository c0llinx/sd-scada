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

"""Shared plotting helpers for SD-SCADA evaluation figures.

All functions follow the IEEE two-column style guidelines and use a
consistent colour/marker palette keyed by algorithm name.  Every function
returns a ``(Figure, Axes)`` tuple so callers can further customize the
plot before saving.

Usage::

    fig, ax = plot_cdf({"Proposed": latencies, "RR": rr_latencies},
                       xlabel="Latency (us)")
    fig.savefig("cdf_latency.png", bbox_inches="tight")
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless environments
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.axes import Axes


# ---------------------------------------------------------------------------
# IEEE-style defaults
# ---------------------------------------------------------------------------

_IEEE_STYLE = {
    "figure.figsize": (3.5, 2.625),        # single-column IEEE width
    "figure.dpi": 300,
    "font.size": 8,
    "font.family": "serif",
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "lines.linewidth": 1.0,
    "lines.markersize": 4,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
}


def _apply_style() -> None:
    """Apply the IEEE plot style to matplotlib rcParams."""
    plt.rcParams.update(_IEEE_STYLE)


# ---------------------------------------------------------------------------
# Algorithm styling (colour, marker, linestyle)
# ---------------------------------------------------------------------------

ALGORITHM_STYLE: Dict[str, Dict[str, str]] = {
    "SD-SCADA Proposed":     {"color": "#D62728", "marker": "o", "linestyle": "-"},
    "proposed":              {"color": "#D62728", "marker": "o", "linestyle": "-"},
    "Round Robin":           {"color": "#1F77B4", "marker": "s", "linestyle": "--"},
    "round_robin":           {"color": "#1F77B4", "marker": "s", "linestyle": "--"},
    "Weighted Round Robin":  {"color": "#2CA02C", "marker": "^", "linestyle": "--"},
    "weighted_round_robin":  {"color": "#2CA02C", "marker": "^", "linestyle": "--"},
    "Least Loaded":          {"color": "#FF7F0E", "marker": "D", "linestyle": "-."},
    "least_loaded":          {"color": "#FF7F0E", "marker": "D", "linestyle": "-."},
    "EDF Global":            {"color": "#9467BD", "marker": "v", "linestyle": "-."},
    "edf_global":            {"color": "#9467BD", "marker": "v", "linestyle": "-."},
    "Static Partition":      {"color": "#8C564B", "marker": "P", "linestyle": ":"},
    "static_partition":      {"color": "#8C564B", "marker": "P", "linestyle": ":"},
    "Kubernetes HPA":        {"color": "#E377C2", "marker": "X", "linestyle": ":"},
    "kubernetes_hpa":        {"color": "#E377C2", "marker": "X", "linestyle": ":"},
    "DQN Scheduler":         {"color": "#7F7F7F", "marker": "h", "linestyle": "-"},
    "dqn_scheduler":         {"color": "#7F7F7F", "marker": "h", "linestyle": "-"},
    "Traditional SCADA":     {"color": "#BCBD22", "marker": "*", "linestyle": "--"},
    "traditional_scada":     {"color": "#BCBD22", "marker": "*", "linestyle": "--"},
}

# Fallback colours for algorithms not in the style dict
_FALLBACK_COLORS = [
    "#17BECF", "#AEC7E8", "#FFBB78", "#98DF8A", "#FF9896",
    "#C5B0D5", "#C49C94", "#F7B6D2", "#C7C7C7", "#DBDB8D",
]

_FALLBACK_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h", "*", "p"]


def _get_style(name: str, idx: int = 0) -> Dict[str, str]:
    """Return the style dict for *name*, falling back to a deterministic
    colour/marker based on *idx*.
    """
    if name in ALGORITHM_STYLE:
        return ALGORITHM_STYLE[name]
    return {
        "color": _FALLBACK_COLORS[idx % len(_FALLBACK_COLORS)],
        "marker": _FALLBACK_MARKERS[idx % len(_FALLBACK_MARKERS)],
        "linestyle": "-",
    }


# ---------------------------------------------------------------------------
# Plot functions
# ---------------------------------------------------------------------------

def plot_cdf(
    data_dict: Dict[str, np.ndarray],
    xlabel: str,
    ylabel: str = "CDF",
    title: str = "",
    log_x: bool = False,
) -> Tuple[Figure, Axes]:
    """Plot empirical cumulative distribution functions (CDFs).

    Parameters
    ----------
    data_dict:
        Mapping of algorithm name to 1-D array of observations.
    xlabel:
        Label for the x-axis.
    ylabel:
        Label for the y-axis.
    title:
        Optional plot title.
    log_x:
        If ``True``, use a logarithmic x-axis.

    Returns
    -------
    Tuple[Figure, Axes]:
        Matplotlib figure and axes for further customization.
    """
    _apply_style()
    fig, ax = plt.subplots()

    for idx, (name, values) in enumerate(data_dict.items()):
        values = np.sort(np.asarray(values, dtype=np.float64))
        n = len(values)
        cdf = np.arange(1, n + 1) / n
        style = _get_style(name, idx)
        ax.plot(
            values, cdf,
            label=name,
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markevery=max(1, n // 10),
        )

    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_boxplot(
    data_dict: Dict[str, np.ndarray],
    ylabel: str,
    title: str = "",
) -> Tuple[Figure, Axes]:
    """Plot side-by-side box plots for each algorithm.

    Parameters
    ----------
    data_dict:
        Mapping of algorithm name to 1-D array of observations.
    ylabel:
        Label for the y-axis.
    title:
        Optional plot title.

    Returns
    -------
    Tuple[Figure, Axes]:
        Matplotlib figure and axes.
    """
    _apply_style()
    fig, ax = plt.subplots()

    names = list(data_dict.keys())
    all_data = [np.asarray(data_dict[n], dtype=np.float64) for n in names]

    bp = ax.boxplot(
        all_data,
        labels=names,
        patch_artist=True,
        notch=True,
        showfliers=True,
    )

    for idx, (patch, name) in enumerate(zip(bp["boxes"], names)):
        style = _get_style(name, idx)
        patch.set_facecolor(style["color"])
        patch.set_alpha(0.6)

    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    return fig, ax


def plot_timeseries(
    data_dict: Dict[str, pd.DataFrame],
    xlabel: str = "Time (s)",
    ylabel: str = "",
    title: str = "",
) -> Tuple[Figure, Axes]:
    """Plot time series for multiple algorithms.

    Each DataFrame in *data_dict* must contain columns ``"time"`` (or
    ``"timestamp_us"``) and ``"value"``.  If the column is
    ``"timestamp_us"`` it is automatically converted to seconds.

    Parameters
    ----------
    data_dict:
        Mapping of algorithm name to DataFrame with time and value columns.
    xlabel:
        Label for the x-axis.
    ylabel:
        Label for the y-axis.
    title:
        Optional plot title.

    Returns
    -------
    Tuple[Figure, Axes]:
        Matplotlib figure and axes.
    """
    _apply_style()
    fig, ax = plt.subplots()

    for idx, (name, df) in enumerate(data_dict.items()):
        df = df.copy()
        # Determine time column
        if "time" in df.columns:
            t = df["time"].to_numpy(dtype=np.float64)
        elif "timestamp_us" in df.columns:
            t = df["timestamp_us"].to_numpy(dtype=np.float64) / 1_000_000.0
        else:
            t = np.arange(len(df), dtype=np.float64)

        v = df["value"].to_numpy(dtype=np.float64)
        style = _get_style(name, idx)
        ax.plot(
            t, v,
            label=name,
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markevery=max(1, len(t) // 10),
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_bar_chart(
    data: Dict[str, float],
    ylabel: str,
    title: str = "",
    error_bars: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Tuple[Figure, Axes]:
    """Plot a bar chart with optional error bars.

    Parameters
    ----------
    data:
        Mapping of label to scalar value.
    ylabel:
        Label for the y-axis.
    title:
        Optional plot title.
    error_bars:
        Optional mapping of label to ``(lower_error, upper_error)`` tuples.
        These are *absolute* error magnitudes (not bounds).

    Returns
    -------
    Tuple[Figure, Axes]:
        Matplotlib figure and axes.
    """
    _apply_style()
    fig, ax = plt.subplots()

    names = list(data.keys())
    values = [data[n] for n in names]
    x_pos = np.arange(len(names))

    colors = [_get_style(n, i)["color"] for i, n in enumerate(names)]

    yerr = None
    if error_bars is not None:
        lowers = [error_bars.get(n, (0.0, 0.0))[0] for n in names]
        uppers = [error_bars.get(n, (0.0, 0.0))[1] for n in names]
        yerr = [lowers, uppers]

    ax.bar(x_pos, values, color=colors, alpha=0.8, edgecolor="black",
           linewidth=0.5, yerr=yerr, capsize=3)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig, ax


def plot_heatmap(
    data: np.ndarray,
    xlabels: List[str],
    ylabels: List[str],
    title: str = "",
) -> Tuple[Figure, Axes]:
    """Plot a 2-D heatmap with labeled axes.

    Parameters
    ----------
    data:
        2-D array of shape ``(len(ylabels), len(xlabels))``.
    xlabels:
        Labels for the columns (x-axis).
    ylabels:
        Labels for the rows (y-axis).
    title:
        Optional plot title.

    Returns
    -------
    Tuple[Figure, Axes]:
        Matplotlib figure and axes.
    """
    _apply_style()
    data = np.asarray(data, dtype=np.float64)
    fig, ax = plt.subplots()

    im = ax.imshow(data, aspect="auto", cmap="YlOrRd")
    fig.colorbar(im, ax=ax)

    ax.set_xticks(np.arange(len(xlabels)))
    ax.set_xticklabels(xlabels, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(ylabels)))
    ax.set_yticklabels(ylabels)

    # Annotate cells with their values
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            text_color = "white" if data[i, j] > data.max() * 0.7 else "black"
            ax.text(
                j, i, f"{data[i, j]:.2f}",
                ha="center", va="center",
                color=text_color, fontsize=6,
            )

    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig, ax


def plot_violin(
    data_dict: Dict[str, np.ndarray],
    ylabel: str,
    title: str = "",
) -> Tuple[Figure, Axes]:
    """Plot violin plots for each algorithm.

    Parameters
    ----------
    data_dict:
        Mapping of algorithm name to 1-D array of observations.
    ylabel:
        Label for the y-axis.
    title:
        Optional plot title.

    Returns
    -------
    Tuple[Figure, Axes]:
        Matplotlib figure and axes.
    """
    _apply_style()
    fig, ax = plt.subplots()

    names = list(data_dict.keys())
    all_data = [np.asarray(data_dict[n], dtype=np.float64) for n in names]
    positions = np.arange(len(names))

    parts = ax.violinplot(
        all_data,
        positions=positions,
        showmeans=True,
        showmedians=True,
    )

    # Colour each violin body
    for idx, body in enumerate(parts["bodies"]):
        style = _get_style(names[idx], idx)
        body.set_facecolor(style["color"])
        body.set_alpha(0.6)

    # Style the median / mean lines
    for key in ("cmeans", "cmedians", "cbars", "cmins", "cmaxes"):
        if key in parts:
            parts[key].set_edgecolor("black")
            parts[key].set_linewidth(0.8)

    ax.set_xticks(positions)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig, ax


def plot_radar(
    data: Dict[str, List[float]],
    categories: List[str],
    title: str = "",
) -> Tuple[Figure, Axes]:
    """Plot a radar (spider) chart comparing algorithms across metrics.

    Parameters
    ----------
    data:
        Mapping of algorithm name to a list of values (one per category).
        All lists must have the same length as *categories*.
    categories:
        Names of the axes (metrics) displayed around the radar.
    title:
        Optional plot title.

    Returns
    -------
    Tuple[Figure, Axes]:
        Matplotlib figure and polar axes.
    """
    _apply_style()

    n_cats = len(categories)
    # Compute angle for each axis
    angles = np.linspace(0, 2 * np.pi, n_cats, endpoint=False).tolist()
    # Close the polygon
    angles += angles[:1]

    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})

    for idx, (name, values) in enumerate(data.items()):
        closed_values = list(values) + [values[0]]
        style = _get_style(name, idx)
        ax.plot(
            angles, closed_values,
            label=name,
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markersize=3,
        )
        ax.fill(angles, closed_values, color=style["color"], alpha=0.1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=7)
    if title:
        ax.set_title(title, y=1.08)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    fig.tight_layout()
    return fig, ax


def plot_pareto_front(
    points: np.ndarray,
    labels: Optional[List[str]] = None,
) -> Tuple[Figure, Axes]:
    """Plot a 2-D Pareto front.

    Points on the Pareto front (non-dominated set) are highlighted with
    larger markers and connected by a line.  Dominated points are shown as
    smaller, semi-transparent dots.

    Parameters
    ----------
    points:
        2-D array of shape ``(n, 2)`` where each row is an ``(objective_1,
        objective_2)`` pair.  *Lower* values are assumed to be better for
        both objectives (minimization).
    labels:
        Optional list of labels for each point (same length as *points*).

    Returns
    -------
    Tuple[Figure, Axes]:
        Matplotlib figure and axes.
    """
    _apply_style()
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(
            f"points must have shape (n, 2), got {points.shape}."
        )

    n = points.shape[0]

    # Identify the Pareto front (non-dominated set) for minimization
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_pareto[i]:
            continue
        for j in range(n):
            if i == j or not is_pareto[j]:
                continue
            # j dominates i if j <= i on all objectives and j < i on at least one
            if np.all(points[j] <= points[i]) and np.any(points[j] < points[i]):
                is_pareto[i] = False
                break

    pareto_pts = points[is_pareto]
    dominated_pts = points[~is_pareto]

    fig, ax = plt.subplots()

    # Plot dominated points
    if dominated_pts.size > 0:
        ax.scatter(
            dominated_pts[:, 0], dominated_pts[:, 1],
            c="#AAAAAA", alpha=0.4, s=20, marker="o",
            label="Dominated",
            edgecolors="none",
        )

    # Sort Pareto points by first objective for connected line
    order = np.argsort(pareto_pts[:, 0])
    pareto_sorted = pareto_pts[order]

    ax.plot(
        pareto_sorted[:, 0], pareto_sorted[:, 1],
        "o-", color="#D62728", markersize=6, linewidth=1.2,
        label="Pareto front",
    )

    # Label points if labels are provided
    if labels is not None:
        for i in range(n):
            ax.annotate(
                labels[i],
                (points[i, 0], points[i, 1]),
                fontsize=6,
                textcoords="offset points",
                xytext=(4, 4),
            )

    ax.set_xlabel("Objective 1")
    ax.set_ylabel("Objective 2")
    ax.legend()
    fig.tight_layout()
    return fig, ax
