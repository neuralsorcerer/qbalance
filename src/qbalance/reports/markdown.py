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
    aggregate,
    failed_trials,
    load_matrix,
    matrix_results,
    sort_value,
    strategy_key,
    write_report,
)


def _code_span(value: str) -> str:
    """Show a label literally on one line, including embedded backticks."""
    text = " ".join(value.splitlines())
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * (longest + 1)
    # Padding prevents a backtick at either end from extending the delimiter.
    padding = " " if longest or (text.startswith(" ") and text.endswith(" ")) else ""
    return f"{fence}{padding}{text}{padding}{fence}"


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
    results = matrix_results(load_matrix(matrix_json))
    content = _render_markdown_content(results, Path(matrix_json).name)
    return write_report(matrix_json, Path(out_dir) / "report.md", content)


def _render_markdown_content(results: List[Dict[str, Any]], matrix_name: str) -> str:
    """Render validated matrix rows without reading or writing files."""
    # group by backend -> strategy
    grouped: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for r in results:
        b = r["backend"]
        sk = strategy_key(r["strategy"])
        grouped.setdefault(b, {}).setdefault(sk, []).append(r)

    lines = []
    lines.append("# qbalance report\n")
    lines.append(f"Matrix: {_code_span(matrix_name)}\n")
    for backend, strat_map in grouped.items():
        lines.append(f"## Backend: {_code_span(backend)}\n")
        lines.append(
            "| Strategy | mean depth | mean 2q ops | mean est error | mean compile time (s) | failed trials |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|")
        # sort by depth then 2q
        items = []
        for sk, rows in strat_map.items():
            agg = aggregate(rows)
            items.append((sk, agg, f"{failed_trials(rows)}/{len(rows)}"))
        items.sort(
            key=lambda t: (
                sort_value(t[1].get("depth")),
                sort_value(t[1].get("two_qubit_ops")),
            )
        )
        for sk, agg, failed in items:
            lines.append(
                f"| {_code_span(_table_cell(sk))} | {agg['depth']:.4g} | {agg['two_qubit_ops']:.4g} | {agg['estimated_error']:.4g} | {agg['compile_time_s']:.4g} | {failed} |"
            )
        lines.append("")
    return "\n".join(lines)
