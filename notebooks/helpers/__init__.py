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

"""Notebook helper modules for SD-SCADA experiment analysis and visualization."""

from notebooks.helpers.plot_style import (
    apply_ieee_style,
    create_figure,
    save_figure,
    ALGORITHM_STYLE,
    COLORS,
    MARKERS,
    LINESTYLES,
    SINGLE_COL_WIDTH,
    DOUBLE_COL_WIDTH,
    FONT_SIZE,
    FONT_FAMILY,
)

from notebooks.helpers.table_formatter import (
    format_latex_table,
    format_multirow_header,
    df_to_latex,
    save_latex_table,
)

from notebooks.helpers.data_loader import (
    load_experiment_results,
    load_all_results,
    load_metric,
    load_timeseries,
    get_available_schedulers,
    get_aggregate_stats,
    filter_warmup,
)

__all__ = [
    # Plot style
    "apply_ieee_style",
    "create_figure",
    "save_figure",
    "ALGORITHM_STYLE",
    "COLORS",
    "MARKERS",
    "LINESTYLES",
    "SINGLE_COL_WIDTH",
    "DOUBLE_COL_WIDTH",
    "FONT_SIZE",
    "FONT_FAMILY",
    # Table formatter
    "format_latex_table",
    "format_multirow_header",
    "df_to_latex",
    "save_latex_table",
    # Data loader
    "load_experiment_results",
    "load_all_results",
    "load_metric",
    "load_timeseries",
    "get_available_schedulers",
    "get_aggregate_stats",
    "filter_warmup",
]
