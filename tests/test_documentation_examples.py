# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import doctest
import re
from pathlib import Path

import pytest

from qbalance import StrategySpec
from qbalance.backends import resolve_backend
from qbalance.transpile.pipeline import compile_ensemble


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
