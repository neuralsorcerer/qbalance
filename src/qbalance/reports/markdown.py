# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List

from qbalance.reports.common import (
    _load_matrix_snapshot,
    _report_tables,
    matrix_results,
    write_report,
)
from qbalance.utils import _published_output_path, _resolve_output_directory


def _code_span(value: str) -> str:
    """Show a label literally on one line, including embedded backticks."""
    text = " ".join(value.splitlines())
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * (longest + 1)
    # CommonMark trims one surrounding space unless the span is all spaces.
    # Padding also separates an embedded backtick from either delimiter.
    if longest or (text.startswith(" ") and text.endswith(" ") and text.strip(" ")):
        text = f" {text} "
    return f"{fence}{text}{fence}"


def _table_cell(value: str) -> str:
    """Escape a value so it stays inside its own markdown table cell.

    Strategy keys are built from free-form spec fields, so an unescaped pipe
    splits the row into an extra column and misaligns the whole table.
    """
    # A table parser consumes the escape before a pipe. The code span then
    # displays existing backslashes literally.
    return value.replace("|", "\\|")


def render_markdown(matrix_json: Path, out_dir: Path) -> Path:
    """Write a Markdown report of a matrix run to ``out_dir/report.md``.

    Trials are grouped by backend, then by strategy (see
    :func:`~qbalance.reports.common.strategy_key`).  Each strategy row gives
    the mean depth, two-qubit operations, estimated error and compile time
    over its trials (see :func:`~qbalance.reports.common.aggregate`) and how
    many trials recorded a failed stage.  Rows are sorted by mean depth,
    then by mean two-qubit operations.

    Args:
        matrix_json: Matrix results written by ``run_matrix``.
        out_dir: Directory to write into; created if missing.

    Returns:
        The path of the written report.

    Raises:
        ValueError: If the matrix JSON cannot be read or has an unusable shape.
    """
    # Read and validate before touching out_dir, so a bad matrix leaves no
    # empty report directory behind.
    matrix_json = Path(matrix_json).absolute()
    requested = Path(out_dir) / "report.md"
    destination = _resolve_output_directory(requested.parent) / requested.name
    data, source_stat = _load_matrix_snapshot(matrix_json)
    content = _render_markdown_content(matrix_results(data), matrix_json.name)
    return _published_output_path(
        requested,
        write_report(matrix_json, destination, content, source_stat=source_stat),
    )


def _render_markdown_content(results: List[Dict[str, Any]], matrix_name: str) -> str:
    """Render validated matrix rows without reading or writing files."""
    lines = []
    lines.append("# qbalance report\n")
    lines.append(f"Matrix: {_code_span(matrix_name)}\n")
    for backend, items in _report_tables(results):
        lines.append(f"## Backend: {_code_span(backend)}\n")
        lines.append(
            "| Strategy | mean depth | mean 2q ops | mean est error | mean compile time (s) | failed trials |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|")
        for sk, agg, failed in items:
            lines.append(
                f"| {_code_span(_table_cell(sk))} | {agg['depth']} | {agg['two_qubit_ops']} | "
                f"{agg['estimated_error']} | {agg['compile_time_s']} | {failed} |"
            )
        lines.append("")
    return "\n".join(lines)
