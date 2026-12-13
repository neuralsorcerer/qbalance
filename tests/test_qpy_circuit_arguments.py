# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import pytest
from qiskit import QuantumCircuit, qpy
from qiskit.circuit import IfElseOp, Instruction, Parameter

from qbalance import load_qpy_circuits


@pytest.mark.parametrize("version", [13, 17, 18])
def test_load_stock_circuit_arguments_preserves_parameter_binding(tmp_path, version):
    if version > qpy.QPY_VERSION:
        pytest.skip(f"QPY v{version} is unavailable in this Qiskit release")

    angle = Parameter("angle")
    argument = QuantumCircuit(1, name="argument", metadata={"embedded": ["original"]})
    argument.rz(angle / 3, 0)
    argument.append(Instruction("coefficient", 1, 0, [angle * (2 + 3j)]), [0])
    source = QuantumCircuit(1, 1, name="source", metadata={"label": "original"})
    source.append(Instruction("direct", 1, 0, [argument, None], label="direct"), [0])
    source.append(Instruction("mixed", 1, 0, [7, argument]), [0])
    source.append(Instruction("tuple_argument", 1, 0, [("literal", argument)]), [0])
    with source.if_test((source.clbits[0], False)):
        source.x(0)

    definition = QuantumCircuit(1, name="definition")
    definition.append(Instruction("nested", 1, 0, [argument]), [0])
    nested = QuantumCircuit(1, name="nested")
    nested.append(definition.to_instruction(), [0])

    path = tmp_path / "arguments.qpy"
    with path.open("wb") as handle:
        qpy.dump([source, nested], handle, version=version)
    original_bytes = path.read_bytes()
    restored, restored_nested = load_qpy_circuits(path)

    assert path.read_bytes() == original_bytes
    assert restored.metadata == source.metadata
    assert restored.data[0].operation.label == "direct"
    assert set(restored.parameters) == set(restored_nested.parameters) == {angle}
    if version == 13:
        direct_argument = restored.data[0].operation.params[0]
        mixed_argument = restored.data[1].operation.params[1]
        for circuit in (direct_argument, mixed_argument):
            assert circuit.name == argument.name
            assert circuit.metadata == argument.metadata
    bound = restored.assign_parameters({angle: 0.75})
    direct, omitted = bound.data[0].operation.params
    scalar, mixed = bound.data[1].operation.params
    assert omitted is None
    assert scalar == 7
    for circuit in (direct, mixed):
        assert isinstance(circuit, QuantumCircuit)
        assert circuit.data[0].operation.params == pytest.approx([0.25])
        assert circuit.data[1].operation.params == pytest.approx([1.5 + 2.25j])

    ((label, literal),) = bound.data[2].operation.params
    assert label == "literal"
    assert set(literal.parameters) == {angle}
    condition = bound.data[3].operation
    assert isinstance(condition, IfElseOp)
    assert condition.condition == (bound.clbits[0], False)
    assert condition.blocks[0].count_ops() == {"x": 1}

    bound_nested = restored_nested.assign_parameters({angle: 0.75})
    (inner,) = bound_nested.data[0].operation.definition.data[0].operation.params
    assert inner.data[1].operation.params == pytest.approx([1.5 + 2.25j])
