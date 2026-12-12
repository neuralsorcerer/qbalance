# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import pytest
from qiskit import QuantumCircuit, qpy
from qiskit.circuit import Parameter, ParameterVector

from qbalance import load_qpy_circuits, save_dataset


@pytest.mark.parametrize(
    "operator", ["sub", "truediv", "pow", "rsub", "rtruediv", "rpow"]
)
def test_standalone_qpy_preserves_noncommutative_parameters(tmp_path, operator):
    left = Parameter("left")
    vector = ParameterVector("angles", 2)
    right = vector[1] - 0.25 * vector[0] + 0.5
    angle = getattr(left, f"__{operator}__")(right)
    circuit = QuantumCircuit(1, name="rotation")
    circuit.rx(angle, 0)
    bindings = {left: 0.8, vector[0]: 0.7, vector[1]: 1.2}
    expected = circuit.assign_parameters(bindings).data[0].operation.params[0]

    saved = save_dataset(tmp_path / "dataset", [circuit])
    path = saved.root / saved.records[0].artifact
    (qbalance_loaded,) = load_qpy_circuits(path)
    with path.open("rb") as stream:
        (qiskit_loaded,) = qpy.load(stream)

    for restored in (qbalance_loaded, qiskit_loaded):
        assert set(restored.parameters) == set(bindings)
        actual = restored.assign_parameters(bindings).data[0].operation.params[0]
        assert actual == pytest.approx(expected)


def test_standalone_qpy_preserves_custom_definition_and_global_phase(tmp_path):
    a = Parameter("a")
    b = Parameter("b")
    definition = QuantumCircuit(1, name="nested")
    definition.rx(a - 0.25 * b, 0)
    circuit = QuantumCircuit(1, name="preserved")
    circuit.global_phase = a / (b + 0.25)
    circuit.append(definition.to_gate(), [0])
    bindings = {a: 0.8, b: 0.5}
    expected = circuit.assign_parameters(bindings)

    saved = save_dataset(tmp_path / "dataset", [circuit])
    path = saved.root / saved.records[0].artifact
    (restored,) = load_qpy_circuits(path)
    with path.open("rb") as stream:
        (raw,) = qpy.load(stream)

    for loaded in (restored, raw):
        assert set(loaded.parameters) == set(bindings)
        bound = loaded.assign_parameters(bindings)
        assert bound.global_phase == pytest.approx(expected.global_phase)
        operation = bound.data[0].operation.definition.data[0].operation
        assert operation.params == pytest.approx([0.675])
