# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from qbalance.errors import OptionalDependencyError
from qbalance.reports.common import (
    _load_matrix_snapshot,
    _report_tables,
    matrix_results,
    write_report,
)
from qbalance.utils import _published_output_path, _resolve_output_directory


def render_html(matrix_json: Path, out_dir: Path) -> Path:
    """Write an HTML report of a matrix run to ``out_dir/report.html``.

    The tables are those of :func:`~qbalance.reports.markdown.render_markdown`.
    Every value taken from the matrix file is HTML-escaped.

    Args:
        matrix_json: Matrix results written by ``run_matrix``.
        out_dir: Directory to write into; created if missing.

    Returns:
        The path of the written report.

    Raises:
        OptionalDependencyError: If jinja2 is not installed.
        ValueError: If the matrix JSON cannot be read or has an unusable shape.
    """
    matrix_json = Path(matrix_json).absolute()
    requested = Path(out_dir) / "report.html"
    destination = _resolve_output_directory(requested.parent) / requested.name
    data, source_stat = _load_matrix_snapshot(matrix_json)
    content = _render_html_content(matrix_results(data), matrix_json.name)
    return _published_output_path(
        requested,
        write_report(matrix_json, destination, content, source_stat=source_stat),
    )


def _render_html_content(results: List[Dict[str, Any]], matrix_name: str) -> str:
    """Render validated matrix rows without reading or writing files."""
    try:
        from jinja2 import Template
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyError(
            "jinja2 is required (install qbalance[report])"
        ) from e

    model: List[Dict[str, Any]] = []
    for backend, items in _report_tables(results):
        rows: List[Dict[str, Any]] = []
        for sk, agg, failed in items:
            rows.append(
                {
                    "strategy": sk,
                    "depth": agg["depth"],
                    "twoq": agg["two_qubit_ops"],
                    "err": agg["estimated_error"],
                    "compile": agg["compile_time_s"],
                    "failed": failed,
                }
            )
        model.append({"backend": backend, "rows": rows})

    # Backend names and strategy keys come from the matrix file, which is data
    # the report's reader did not necessarily write.  Without autoescape those
    # land in the document as live markup.
    tpl = Template(
        """<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<title>qbalance report</title>
<style>
body { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 24px; }
table { border-collapse: collapse; width: 100%; margin: 12px 0 24px; }
th, td { border: 1px solid #ddd; padding: 8px; }
th { background: #f7f7f7; text-align: left; }
code { background: #f3f3f3; padding: 1px 4px; border-radius: 4px; }
</style>
</head>
<body>
<h1>qbalance report</h1>
<p>Matrix: <code>{{ matrix_name }}</code></p>
{% for b in model %}
<h2>Backend: {{ b.backend }}</h2>
<table>
<thead>
<tr><th>Strategy</th><th>mean depth</th><th>mean 2q ops</th><th>mean est error</th><th>mean compile time (s)</th><th>failed trials</th></tr>
</thead>
<tbody>
{% for r in b.rows %}
<tr>
<td><code>{{ r.strategy }}</code></td>
<td>{{ r.depth }}</td>
<td>{{ r.twoq }}</td>
<td>{{ r.err }}</td>
<td>{{ r.compile }}</td>
<td>{{ r.failed }}</td>
</tr>
{% endfor %}
</tbody>
</table>
{% endfor %}
</body>
</html>""",
        autoescape=True,
    )
    return str(tpl.render(model=model, matrix_name=matrix_name))
