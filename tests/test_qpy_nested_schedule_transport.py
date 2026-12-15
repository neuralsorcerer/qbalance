# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Instruction
from qiskit.circuit.library import HGate
from qiskit.providers.fake_provider import GenericBackendV2

from qbalance import load_qpy_circuits, save_dataset
from qbalance.cache import fingerprint_circuit
from qbalance.utils import _circuit_schedule, _remember_circuit_schedule


def _embed(child, placement):
    parent = QuantumCircuit(1, 1, name="enclosing_program")
    if placement == "branch":
        parent.if_else((parent.clbits[0], True), child, None, [0], [])
    else:
        if placement == "definition":
            operation = Instruction("opaque", 1, 0, [])
            operation.definition = child
        else:
            argument = child if placement == "argument" else (child,)
            operation = Instruction("opaque", 1, 0, [argument])
        parent.append(operation, [0], copy=False)
    return parent


def _embedded(parent, placement):
    operation = parent.data[0].operation
    if placement == "branch":
        return operation.blocks[0]
    if placement == "definition":
        return operation.definition
    (argument,) = operation.params
    return argument if placement == "argument" else argument[0]


@pytest.mark.parametrize("placement", ["branch", "definition", "argument", "tuple"])
def test_qpy_preserves_a_nested_compiler_schedule(tmp_path, placement):
    logical = QuantumCircuit(1, name="timed_body")
    logical.h(0)
    logical.x(0)
    child = transpile(
        logical,
        GenericBackendV2(1, basis_gates=["h", "x"], seed=2),
        optimization_level=0,
        scheduling_method="asap",
    )
    source = _embed(child, placement)
    expected = _circuit_schedule(_embedded(source, placement))
    assert expected is not None

    delayed = child.copy()
    delayed._op_start_times = [start + 10 for start in child.op_start_times]
    delayed._duration = child._duration + 10
    alternate = _embed(delayed, placement)
    assert fingerprint_circuit(source) != fingerprint_circuit(alternate)

    dataset = save_dataset(tmp_path / "dataset", [source])
    (restored,) = load_qpy_circuits(dataset.root / dataset.records[0].artifact)
    assert getattr(restored, "op_start_times", None) is None
    restored_child = _embedded(restored, placement)
    assert _circuit_schedule(restored_child) == expected
    assert _circuit_schedule(_embedded(source, placement)) == expected
    if placement == "definition":
        assert restored_child.name == child.name
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)


def test_qpy_omits_a_stale_nested_schedule(tmp_path):
    child = QuantumCircuit(1, name="edited_body")
    child.x(0)
    child._op_start_times = [0]
    child._duration = 10
    child._unit = "dt"
    _remember_circuit_schedule(child)
    child.data[0] = child.data[0].replace(operation=HGate())
    source = _embed(child, "argument")
    assert _circuit_schedule(_embedded(source, "argument")) is None

    dataset = save_dataset(tmp_path / "dataset", [source])
    (restored,) = load_qpy_circuits(dataset.root / dataset.records[0].artifact)
    assert getattr(_embedded(restored, "argument"), "op_start_times", None) is None
