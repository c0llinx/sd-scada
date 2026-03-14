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

"""Statistical utilities: confidence intervals, hypothesis tests, effect sizes.

This module provides the statistical machinery used throughout the SD-SCADA
evaluation pipeline to assess whether observed performance differences between
scheduling algorithms are statistically significant and practically meaningful.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sp_stats


# ---------------------------------------------------------------------------
# Confidence intervals
# ---------------------------------------------------------------------------

def confidence_interval(
    data: np.ndarray,
    confidence: float = 0.95,
) -> Tuple[float, float, float]:
    """Compute a confidence interval for the mean using the t-distribution.

    Parameters
    ----------
    data:
        1-D array of observations. Must contain at least 2 elements.
    confidence:
        Confidence level in (0, 1). Default is 0.95 (95 %).

    Returns
    -------
    Tuple[float, float, float]:
        ``(mean, lower_bound, upper_bound)`` of the confidence interval.

    Raises
    ------
    ValueError:
        If *data* has fewer than 2 elements or *confidence* is out of range.

    Examples
    --------
    >>> mean, lo, hi = confidence_interval(np.arange(100.0), 0.95)
    >>> lo < mean < hi
    True
    """
    data = np.asarray(data, dtype=np.float64)
    if data.size < 2:
        raise ValueError("Need at least 2 data points for a confidence interval.")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}.")

    n = data.size
    mean = float(np.mean(data))
    se = float(sp_stats.sem(data))
    # t critical value for two-tailed interval
    alpha = 1.0 - confidence
    t_crit = float(sp_stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    margin = t_crit * se
    return mean, mean - margin, mean + margin


def bootstrap_ci(
    data: np.ndarray,
    n_bootstrap: int = 10000,
    confidence: float = 0.95,
) -> Tuple[float, float, float]:
    """Compute a bootstrap confidence interval for the mean.

    Uses the percentile method: resample with replacement, compute the mean
    of each resample, and take the ``alpha/2`` and ``1 - alpha/2`` percentiles
    of the bootstrap distribution.

    Parameters
    ----------
    data:
        1-D array of observations.
    n_bootstrap:
        Number of bootstrap resamples.
    confidence:
        Confidence level in (0, 1).

    Returns
    -------
    Tuple[float, float, float]:
        ``(mean, lower_bound, upper_bound)``.

    Raises
    ------
    ValueError:
        If *data* is empty or *confidence* is out of range.

    Examples
    --------
    >>> mean, lo, hi = bootstrap_ci(np.arange(50.0), n_bootstrap=5000)
    >>> lo < mean < hi
    True
    """
    data = np.asarray(data, dtype=np.float64)
    if data.size == 0:
        raise ValueError("Cannot bootstrap an empty array.")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}.")

    rng = np.random.default_rng()
    boot_means = np.empty(n_bootstrap, dtype=np.float64)
    n = data.size
    for i in range(n_bootstrap):
        sample = data[rng.integers(0, n, size=n)]
        boot_means[i] = sample.mean()

    mean = float(np.mean(data))
    alpha = 1.0 - confidence
    lower = float(np.percentile(boot_means, 100.0 * alpha / 2.0))
    upper = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return mean, lower, upper


# ---------------------------------------------------------------------------
# Hypothesis tests
# ---------------------------------------------------------------------------

def welch_t_test(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """Perform Welch's t-test for two independent samples.

    Welch's t-test does not assume equal variances.

    Parameters
    ----------
    a:
        1-D array of observations for sample A.
    b:
        1-D array of observations for sample B.

    Returns
    -------
    Dict[str, float]:
        Dictionary with keys ``"t_stat"``, ``"p_value"``, and ``"df"``
        (Welch-Satterthwaite degrees of freedom).

    Examples
    --------
    >>> result = welch_t_test(np.arange(30.0), np.arange(30.0) + 5)
    >>> result["p_value"] < 0.05
    True
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    t_stat, p_value = sp_stats.ttest_ind(a, b, equal_var=False)

    # Welch-Satterthwaite degrees of freedom
    na, nb = a.size, b.size
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    numerator = (va / na + vb / nb) ** 2
    denominator = (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
    df = numerator / denominator if denominator > 0 else min(na, nb) - 1

    return {
        "t_stat": float(t_stat),
        "p_value": float(p_value),
        "df": float(df),
    }


def mann_whitney_u_test(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """Perform the Mann-Whitney U test (non-parametric).

    Parameters
    ----------
    a:
        1-D array of observations for sample A.
    b:
        1-D array of observations for sample B.

    Returns
    -------
    Dict[str, float]:
        Dictionary with keys ``"U_stat"`` and ``"p_value"``.

    Examples
    --------
    >>> result = mann_whitney_u_test(np.arange(30.0), np.arange(30.0) + 10)
    >>> result["p_value"] < 0.05
    True
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    u_stat, p_value = sp_stats.mannwhitneyu(a, b, alternative="two-sided")
    return {
        "U_stat": float(u_stat),
        "p_value": float(p_value),
    }


def shapiro_wilk_test(data: np.ndarray) -> Dict[str, object]:
    """Perform the Shapiro-Wilk normality test.

    Parameters
    ----------
    data:
        1-D array of observations (minimum 3 elements for a meaningful test).

    Returns
    -------
    Dict[str, object]:
        Dictionary with keys ``"W_stat"``, ``"p_value"``, and ``"is_normal"``
        (boolean, ``True`` if p > 0.05).

    Examples
    --------
    >>> result = shapiro_wilk_test(np.random.default_rng(42).normal(size=50))
    >>> isinstance(result["is_normal"], bool)
    True
    """
    data = np.asarray(data, dtype=np.float64)
    if data.size < 3:
        return {"W_stat": float("nan"), "p_value": float("nan"), "is_normal": False}
    w_stat, p_value = sp_stats.shapiro(data)
    return {
        "W_stat": float(w_stat),
        "p_value": float(p_value),
        "is_normal": bool(p_value > 0.05),
    }


# ---------------------------------------------------------------------------
# Effect sizes
# ---------------------------------------------------------------------------

def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Cohen's d effect size for two independent samples.

    Uses the pooled standard deviation as the denominator::

        d = (mean_a - mean_b) / s_pooled

    Parameters
    ----------
    a:
        1-D array for group A.
    b:
        1-D array for group B.

    Returns
    -------
    float:
        Cohen's d. Positive values indicate that group A has a higher mean.
        Returns ``0.0`` if the pooled standard deviation is zero.

    Examples
    --------
    >>> abs(cohens_d(np.zeros(30), np.ones(30))) > 0.8
    True
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = a.size, b.size
    var_a = np.var(a, ddof=1)
    var_b = np.var(b, ddof=1)
    pooled_std = np.sqrt(((na - 1) * var_a + (nb - 1) * var_b) / (na + nb - 2))
    if pooled_std == 0.0:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / pooled_std)


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Cliff's delta non-parametric effect size.

    Cliff's delta is defined as the probability that a random observation
    from *a* is greater than a random observation from *b*, minus the reverse
    probability.  Values range from -1 to +1.

    Parameters
    ----------
    a:
        1-D array for group A.
    b:
        1-D array for group B.

    Returns
    -------
    float:
        Cliff's delta in [-1, 1].

    Examples
    --------
    >>> cliffs_delta(np.zeros(20), np.ones(20))
    -1.0
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = a.size, b.size
    if na == 0 or nb == 0:
        return 0.0

    # Vectorised comparison using broadcasting
    diff_matrix = a[:, np.newaxis] - b[np.newaxis, :]
    more = np.sum(diff_matrix > 0)
    less = np.sum(diff_matrix < 0)
    return float((more - less) / (na * nb))


# ---------------------------------------------------------------------------
# Multiple-comparison correction
# ---------------------------------------------------------------------------

def bonferroni_correction(p_values: List[float]) -> List[float]:
    """Apply Bonferroni correction to a list of p-values.

    Each p-value is multiplied by the number of comparisons and capped at 1.0.

    Parameters
    ----------
    p_values:
        List of raw (unadjusted) p-values.

    Returns
    -------
    List[float]:
        List of adjusted p-values, each <= 1.0.

    Examples
    --------
    >>> bonferroni_correction([0.01, 0.04, 0.06])
    [0.03, 0.12, 0.18]
    """
    m = len(p_values)
    if m == 0:
        return []
    return [min(p * m, 1.0) for p in p_values]


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def significance_stars(p_value: float) -> str:
    """Return significance stars based on the p-value.

    Convention:
    - ``"***"`` if p < 0.001
    - ``"**"`` if p < 0.01
    - ``"*"`` if p < 0.05
    - ``"n.s."`` otherwise

    Parameters
    ----------
    p_value:
        The (possibly adjusted) p-value.

    Returns
    -------
    str:
        Significance indicator string.

    Examples
    --------
    >>> significance_stars(0.001)
    '**'
    >>> significance_stars(0.0001)
    '***'
    """
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "n.s."


# ---------------------------------------------------------------------------
# Comprehensive algorithm comparison
# ---------------------------------------------------------------------------

def compare_algorithms(
    proposed: np.ndarray,
    baselines: Dict[str, np.ndarray],
) -> pd.DataFrame:
    """Run a comprehensive statistical comparison of the proposed algorithm
    against each baseline.

    For each baseline the function:

    1. Checks normality of both samples (Shapiro-Wilk).
    2. Chooses the appropriate test: Welch's t-test if both are normal,
       Mann-Whitney U otherwise.
    3. Computes an appropriate effect size: Cohen's d if both are normal,
       Cliff's delta otherwise.
    4. Applies Bonferroni correction across all baselines.

    Parameters
    ----------
    proposed:
        1-D array of metric values for the proposed algorithm.
    baselines:
        Dictionary mapping baseline names to 1-D arrays of metric values.

    Returns
    -------
    pd.DataFrame:
        DataFrame with one row per baseline and columns:

        - ``baseline``: baseline name
        - ``proposed_mean``: mean of the proposed algorithm
        - ``proposed_std``: std of the proposed algorithm
        - ``baseline_mean``: mean of the baseline
        - ``baseline_std``: std of the baseline
        - ``proposed_normal``: whether the proposed data passed normality
        - ``baseline_normal``: whether the baseline data passed normality
        - ``test_used``: ``"welch_t"`` or ``"mann_whitney_u"``
        - ``test_stat``: test statistic
        - ``p_value_raw``: unadjusted p-value
        - ``p_value_corrected``: Bonferroni-corrected p-value
        - ``effect_size_method``: ``"cohens_d"`` or ``"cliffs_delta"``
        - ``effect_size``: the computed effect size
        - ``significance``: stars string (``"***"``, ``"**"``, ``"*"``, or ``"n.s."``)

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> proposed = rng.normal(10, 1, size=30)
    >>> baselines = {"rr": rng.normal(15, 1, size=30)}
    >>> df = compare_algorithms(proposed, baselines)
    >>> df.iloc[0]["significance"]
    '***'
    """
    proposed = np.asarray(proposed, dtype=np.float64)

    rows = []
    raw_p_values: List[float] = []

    # Normality of proposed (compute once)
    proposed_normality = shapiro_wilk_test(proposed)
    proposed_is_normal = proposed_normality["is_normal"]

    for name, bl_data in baselines.items():
        bl_data = np.asarray(bl_data, dtype=np.float64)
        bl_normality = shapiro_wilk_test(bl_data)
        bl_is_normal = bl_normality["is_normal"]

        both_normal = proposed_is_normal and bl_is_normal

        if both_normal:
            test_result = welch_t_test(proposed, bl_data)
            test_used = "welch_t"
            test_stat = test_result["t_stat"]
            p_raw = test_result["p_value"]
            es_method = "cohens_d"
            es_value = cohens_d(proposed, bl_data)
        else:
            test_result = mann_whitney_u_test(proposed, bl_data)
            test_used = "mann_whitney_u"
            test_stat = test_result["U_stat"]
            p_raw = test_result["p_value"]
            es_method = "cliffs_delta"
            es_value = cliffs_delta(proposed, bl_data)

        raw_p_values.append(p_raw)
        rows.append({
            "baseline": name,
            "proposed_mean": float(np.mean(proposed)),
            "proposed_std": float(np.std(proposed, ddof=1)),
            "baseline_mean": float(np.mean(bl_data)),
            "baseline_std": float(np.std(bl_data, ddof=1)),
            "proposed_normal": bool(proposed_is_normal),
            "baseline_normal": bool(bl_is_normal),
            "test_used": test_used,
            "test_stat": float(test_stat),
            "p_value_raw": float(p_raw),
            "effect_size_method": es_method,
            "effect_size": float(es_value),
        })

    # Apply Bonferroni correction to all raw p-values
    corrected = bonferroni_correction(raw_p_values)

    for row, p_corr in zip(rows, corrected):
        row["p_value_corrected"] = p_corr
        row["significance"] = significance_stars(p_corr)

    return pd.DataFrame(rows)
