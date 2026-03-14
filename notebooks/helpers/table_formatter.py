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

"""LaTeX table generator for IEEE-compliant publication tables."""

from typing import Dict, List, Optional, Tuple

import pandas as pd


def format_latex_table(
    df: pd.DataFrame,
    caption: str,
    label: str,
    bold_best: bool = True,
    best_direction: Optional[Dict[str, str]] = None,
    significance_stars: Optional[Dict[Tuple[str, str], str]] = None,
) -> str:
    """Generate a complete LaTeX table with booktabs from a DataFrame.

    Args:
        df: DataFrame where rows are algorithms and columns are metrics.
        caption: Table caption text.
        label: LaTeX label for cross-referencing (e.g., ``tab:results``).
        bold_best: If True, bold the best value in each column.
        best_direction: Dict mapping column name to ``"min"`` or ``"max"``.
            Columns not present default to ``"min"`` (lower is better).
        significance_stars: Dict mapping ``(algorithm, metric)`` tuples to a
            star string (e.g., ``"*"``, ``"**"``). Stars are appended after the
            cell value.

    Returns:
        A string containing the complete LaTeX table environment.
    """
    if best_direction is None:
        best_direction = {}
    if significance_stars is None:
        significance_stars = {}

    num_cols = len(df.columns)
    col_spec = "l" + "c" * num_cols

    # Determine best values per column for bolding.
    best_idx: Dict[str, str] = {}
    if bold_best:
        for col in df.columns:
            direction = best_direction.get(col, "min")
            try:
                numeric_col = pd.to_numeric(df[col], errors="coerce")
                if direction == "min":
                    best_idx[col] = numeric_col.idxmin()
                else:
                    best_idx[col] = numeric_col.idxmax()
            except (ValueError, TypeError):
                pass

    # Build LaTeX lines.
    lines: List[str] = []
    lines.append("\\begin{table}[htbp]")
    lines.append("  \\centering")
    lines.append(f"  \\caption{{{caption}}}")
    lines.append(f"  \\label{{{label}}}")
    lines.append(f"  \\begin{{tabular}}{{{col_spec}}}")
    lines.append("    \\toprule")

    # Header row.
    header = "    \\textbf{Algorithm}"
    for col in df.columns:
        header += f" & \\textbf{{{col}}}"
    header += " \\\\"
    lines.append(header)
    lines.append("    \\midrule")

    # Data rows.
    for algo in df.index:
        row_parts: List[str] = [f"    {algo}"]
        for col in df.columns:
            val = df.loc[algo, col]
            cell = _format_value(val)

            # Append significance stars if present.
            star = significance_stars.get((algo, col), "")
            if star:
                cell = f"{cell}$^{{{star}}}$"

            # Bold the best value.
            if bold_best and col in best_idx and best_idx[col] == algo:
                cell = f"\\textbf{{{cell}}}"

            row_parts.append(cell)
        lines.append(" & ".join(row_parts) + " \\\\")

    lines.append("    \\bottomrule")
    lines.append("  \\end{tabular}")
    lines.append("\\end{table}")

    return "\n".join(lines)


def format_multirow_header(headers: List[Tuple[str, int]]) -> str:
    """Generate a multi-row LaTeX header with ``\\multicolumn``.

    Args:
        headers: A list of ``(label, span)`` tuples. Each tuple defines one
            header group where *label* is the displayed text and *span* is the
            number of columns it covers.

    Returns:
        A LaTeX string with ``\\multicolumn`` directives and a ``\\cmidrule``
        underline for each group.
    """
    parts: List[str] = []
    cmidrule_parts: List[str] = []
    col_cursor = 1  # LaTeX columns are 1-indexed.

    for label, span in headers:
        if span > 1:
            parts.append(f"\\multicolumn{{{span}}}{{c}}{{{label}}}")
        else:
            parts.append(label)
        cmidrule_parts.append(f"\\cmidrule(lr){{{col_cursor}-{col_cursor + span - 1}}}")
        col_cursor += span

    header_line = "    " + " & ".join(parts) + " \\\\"
    cmidrule_line = "    " + " ".join(cmidrule_parts)

    return header_line + "\n" + cmidrule_line


def df_to_latex(df: pd.DataFrame, **kwargs) -> str:
    """Convenience wrapper around :func:`format_latex_table`.

    If ``caption`` or ``label`` are not provided they default to empty strings.

    Args:
        df: DataFrame where rows are algorithms and columns are metrics.
        **kwargs: Forwarded to :func:`format_latex_table`.

    Returns:
        A LaTeX table string.
    """
    kwargs.setdefault("caption", "")
    kwargs.setdefault("label", "")
    return format_latex_table(df, **kwargs)


def save_latex_table(latex: str, path: str) -> None:
    """Write a LaTeX table string to a file.

    Args:
        latex: The LaTeX table string (e.g., output of
            :func:`format_latex_table`).
        path: Destination file path. Parent directories are created if they do
            not exist.
    """
    import os

    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(latex)
        fh.write("\n")
    print(f"Saved LaTeX table: {path}")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _format_value(val) -> str:
    """Format a cell value as a string suitable for LaTeX."""
    if isinstance(val, float):
        if abs(val) >= 1000:
            return f"{val:,.1f}"
        elif abs(val) >= 1:
            return f"{val:.2f}"
        elif abs(val) >= 0.01:
            return f"{val:.3f}"
        else:
            return f"{val:.2e}"
    return str(val)
