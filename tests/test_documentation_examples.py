# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import doctest
import re
import runpy
import sys
from pathlib import Path

import pytest

from qbalance import StrategySpec
from qbalance.backends import resolve_backend
from qbalance.transpile.pipeline import compile_ensemble


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        (None, "https://neuralsorcerer.github.io/qbalance/"),
        ("https://docs.example.org/project", "https://docs.example.org/project"),
        ("", ""),
    ],
)
def test_documentation_base_url(monkeypatch, base_url, expected):
    if base_url is None:
        monkeypatch.delenv("SPHINX_HTML_BASEURL", raising=False)
    else:
        monkeypatch.setenv("SPHINX_HTML_BASEURL", base_url)
    # The configuration prepends src to sys.path when Sphinx reads it.
    monkeypatch.setattr(sys, "path", sys.path.copy())
    config = Path(__file__).resolve().parents[1] / "docs" / "conf.py"

    assert runpy.run_path(str(config))["html_baseurl"] == expected


def test_documented_ensemble_example():
    pytest.importorskip("qiskit_aer")
    pytest.importorskip("mthree")

    reference = Path(__file__).resolve().parents[1] / "docs" / "api-references.md"
    blocks = re.findall(
        r"^```pycon\n(.*?)^```$", reference.read_text(encoding="utf-8"), re.M | re.S
    )
    setup = next(block for block in blocks if ">>> def ghz(" in block)
    ensemble = next(
        block
        for block in blocks
        if ">>> from qbalance.execution.ensemble import run_ensemble" in block
    )
    example = doctest.DocTestParser().get_doctest(
        f"{setup}\n{ensemble}",
        {
            "StrategySpec": StrategySpec,
            "backend": resolve_backend("fake:generic:5"),
            "compile_ensemble": compile_ensemble,
        },
        "run_ensemble example",
        str(reference),
        0,
    )
    runner = doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE)
    result = runner.run(example)
    assert result.attempted > 0 and result.failed == 0
