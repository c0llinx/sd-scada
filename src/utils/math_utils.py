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

"""Numeric and linear-algebra utilities for the SD-SCADA simulator.

All functions operate on NumPy arrays and are designed to be lightweight,
dependency-free (beyond NumPy), and safe for edge cases such as empty
arrays, constant-value inputs, and zero-norm vectors.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np


# ---------------------------------------------------------------------------
# Normalization and scaling
# ---------------------------------------------------------------------------

def normalize(values: np.ndarray) -> np.ndarray:
    """Min-max normalize *values* to the range [0, 1].

    If all values are identical (range is zero), a zero-filled array of the
    same shape is returned to avoid division by zero.

    Parameters
    ----------
    values:
        1-D or N-D array of numeric values.

    Returns
    -------
    np.ndarray:
        Array of the same shape with values rescaled to [0, 1].

    Examples
    --------
    >>> normalize(np.array([2.0, 4.0, 6.0]))
    array([0. , 0.5, 1. ])
    """
    values = np.asarray(values, dtype=np.float64)
    v_min = values.min()
    v_max = values.max()
    rng = v_max - v_min
    if rng == 0.0:
        return np.zeros_like(values)
    return (values - v_min) / rng


def softmax(values: np.ndarray) -> np.ndarray:
    """Compute the softmax (normalized exponentials) of *values*.

    The implementation subtracts the maximum element for numerical stability
    before exponentiating.

    Parameters
    ----------
    values:
        1-D array of real-valued scores.

    Returns
    -------
    np.ndarray:
        Probability distribution of the same shape that sums to 1.0.

    Examples
    --------
    >>> softmax(np.array([1.0, 2.0, 3.0])).sum()
    1.0
    """
    values = np.asarray(values, dtype=np.float64)
    shifted = values - values.max()
    exp_vals = np.exp(shifted)
    total = exp_vals.sum()
    if total == 0.0:
        # Degenerate case: all -inf inputs.
        return np.full_like(values, 1.0 / len(values))
    return exp_vals / total


# ---------------------------------------------------------------------------
# Weighted aggregation
# ---------------------------------------------------------------------------

def weighted_average(values: np.ndarray, weights: np.ndarray) -> float:
    """Compute the weighted average of *values* using *weights*.

    Parameters
    ----------
    values:
        1-D array of numeric values.
    weights:
        1-D array of non-negative weights (same length as *values*).

    Returns
    -------
    float:
        Weighted mean.  Returns ``0.0`` if the sum of weights is zero.

    Raises
    ------
    ValueError:
        If *values* and *weights* have different lengths.

    Examples
    --------
    >>> weighted_average(np.array([10.0, 20.0]), np.array([1.0, 3.0]))
    17.5
    """
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if values.shape != weights.shape:
        raise ValueError(
            f"values and weights must have the same shape, "
            f"got {values.shape} vs {weights.shape}."
        )
    w_sum = weights.sum()
    if w_sum == 0.0:
        return 0.0
    return float(np.dot(values, weights) / w_sum)


def exponential_moving_average(values: np.ndarray, alpha: float) -> np.ndarray:
    """Compute the exponential moving average (EMA) of a 1-D series.

    The EMA at index *i* is defined as::

        ema[0] = values[0]
        ema[i] = alpha * values[i] + (1 - alpha) * ema[i-1]

    Parameters
    ----------
    values:
        1-D array of numeric values.
    alpha:
        Smoothing factor in (0, 1].  Closer to 1 gives more weight to
        recent observations.

    Returns
    -------
    np.ndarray:
        Array of the same length containing the EMA series.

    Raises
    ------
    ValueError:
        If *alpha* is not in the interval (0, 1].

    Examples
    --------
    >>> exponential_moving_average(np.array([1.0, 2.0, 3.0]), alpha=0.5)
    array([1.  , 1.5 , 2.25])
    """
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha}.")
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return values.copy()
    ema = np.empty_like(values)
    ema[0] = values[0]
    for i in range(1, len(values)):
        ema[i] = alpha * values[i] + (1.0 - alpha) * ema[i - 1]
    return ema


# ---------------------------------------------------------------------------
# Percentiles
# ---------------------------------------------------------------------------

def compute_percentile(values: np.ndarray, p: float) -> float:
    """Compute the *p*-th percentile of *values*.

    Parameters
    ----------
    values:
        1-D array of numeric values.
    p:
        Percentile in [0, 100].

    Returns
    -------
    float:
        The *p*-th percentile value.

    Examples
    --------
    >>> compute_percentile(np.arange(100.0), 95)
    94.05
    """
    values = np.asarray(values, dtype=np.float64)
    return float(np.percentile(values, p))


def compute_percentiles(
    values: np.ndarray,
    percentiles: List[float],
) -> Dict[str, float]:
    """Compute multiple percentiles in a single pass and return a labelled dict.

    Parameters
    ----------
    values:
        1-D array of numeric values.
    percentiles:
        List of percentile values, each in [0, 100].

    Returns
    -------
    Dict[str, float]:
        Dictionary mapping ``"p<value>"`` strings (e.g. ``"p50"``, ``"p99"``)
        to the corresponding percentile value.

    Examples
    --------
    >>> compute_percentiles(np.arange(100.0), [50, 95, 99])
    {'p50': 49.5, 'p95': 94.05, 'p99': 98.01}
    """
    values = np.asarray(values, dtype=np.float64)
    results = np.percentile(values, percentiles)
    return {
        f"p{p:g}": float(v)
        for p, v in zip(percentiles, results)
    }


# ---------------------------------------------------------------------------
# Distance and similarity
# ---------------------------------------------------------------------------

def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Compute the Euclidean (L2) distance between vectors *a* and *b*.

    Parameters
    ----------
    a:
        First vector.
    b:
        Second vector (same shape as *a*).

    Returns
    -------
    float:
        Non-negative Euclidean distance.

    Raises
    ------
    ValueError:
        If *a* and *b* have different shapes.

    Examples
    --------
    >>> euclidean_distance(np.array([0, 0]), np.array([3, 4]))
    5.0
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(
            f"Vectors must have the same shape, got {a.shape} vs {b.shape}."
        )
    return float(np.sqrt(np.sum((a - b) ** 2)))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute the cosine similarity between vectors *a* and *b*.

    Parameters
    ----------
    a:
        First vector.
    b:
        Second vector (same shape as *a*).

    Returns
    -------
    float:
        Cosine similarity in [-1, 1].  Returns ``0.0`` if either vector has
        zero norm.

    Raises
    ------
    ValueError:
        If *a* and *b* have different shapes.

    Examples
    --------
    >>> cosine_similarity(np.array([1, 0]), np.array([0, 1]))
    0.0
    >>> cosine_similarity(np.array([1, 0]), np.array([1, 0]))
    1.0
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(
            f"Vectors must have the same shape, got {a.shape} vs {b.shape}."
        )
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


# ---------------------------------------------------------------------------
# Clamping
# ---------------------------------------------------------------------------

def clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp *value* to the interval [*min_val*, *max_val*].

    Parameters
    ----------
    value:
        The value to clamp.
    min_val:
        Lower bound (inclusive).
    max_val:
        Upper bound (inclusive).

    Returns
    -------
    float:
        *value* if it lies within the bounds, otherwise the nearest bound.

    Raises
    ------
    ValueError:
        If *min_val* > *max_val*.

    Examples
    --------
    >>> clamp(1.5, 0.0, 1.0)
    1.0
    >>> clamp(-0.5, 0.0, 1.0)
    0.0
    >>> clamp(0.7, 0.0, 1.0)
    0.7
    """
    if min_val > max_val:
        raise ValueError(
            f"min_val ({min_val}) must be <= max_val ({max_val})."
        )
    if value < min_val:
        return float(min_val)
    if value > max_val:
        return float(max_val)
    return float(value)
