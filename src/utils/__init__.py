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

"""Utility modules: math helpers, statistics, serialization, and visualization."""

from src.utils.math_utils import (
    normalize,
    softmax,
    weighted_average,
    exponential_moving_average,
    compute_percentile,
    compute_percentiles,
    euclidean_distance,
    cosine_similarity,
    clamp,
)
from src.utils.statistics import (
    confidence_interval,
    bootstrap_ci,
    welch_t_test,
    mann_whitney_u_test,
    shapiro_wilk_test,
    cohens_d,
    cliffs_delta,
    bonferroni_correction,
    significance_stars,
    compare_algorithms,
)
from src.utils.serialization import (
    to_json,
    from_json,
    to_msgpack,
    from_msgpack,
    save_json,
    load_json,
)
from src.utils.visualization import (
    plot_cdf,
    plot_boxplot,
    plot_timeseries,
    plot_bar_chart,
    plot_heatmap,
    plot_violin,
    plot_radar,
    plot_pareto_front,
)

__all__ = [
    # math_utils
    "normalize",
    "softmax",
    "weighted_average",
    "exponential_moving_average",
    "compute_percentile",
    "compute_percentiles",
    "euclidean_distance",
    "cosine_similarity",
    "clamp",
    # statistics
    "confidence_interval",
    "bootstrap_ci",
    "welch_t_test",
    "mann_whitney_u_test",
    "shapiro_wilk_test",
    "cohens_d",
    "cliffs_delta",
    "bonferroni_correction",
    "significance_stars",
    "compare_algorithms",
    # serialization
    "to_json",
    "from_json",
    "to_msgpack",
    "from_msgpack",
    "save_json",
    "load_json",
    # visualization
    "plot_cdf",
    "plot_boxplot",
    "plot_timeseries",
    "plot_bar_chart",
    "plot_heatmap",
    "plot_violin",
    "plot_radar",
    "plot_pareto_front",
]
