# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from io import BytesIO

import pytest
from qiskit import QuantumCircuit, qpy, transpile
from qiskit.circuit import (
    AnnotatedOperation,
    ControlledGate,
    InverseModifier,
    Parameter,
)
from qiskit.circuit.library import CRXGate, RXGate
from qiskit.quantum_info import Operator
from qiskit.transpiler import CouplingMap

from qbalance import load_qpy_circuits
from qbalance._qpy import _restore_annotated_parameters, dump_qpy, load_qpy
from qbalance.dataset import save_dataset


def _annotated_rotation(angle):
    return AnnotatedOperation(RXGate(angle, label="rotated"), InverseModifier())


@pytest.mark.parametrize("version", sorted({14, qpy.QPY_VERSION}))
@pytest.mark.parametrize("shared_parameter", [False, True])
def test_standalone_qpy_restores_annotation_bindings(
    tmp_path, version, shared_parameter
):
    angle = Parameter("angle")
    circuit = QuantumCircuit(1)
    circuit.append(_annotated_rotation(angle), [0])
    if shared_parameter:
        circuit.ry(angle, 0)
    path = tmp_path / "annotated.qpy"
    with path.open("wb") as handle:
        qpy.dump(circuit, handle, version=version)

    (restored,) = load_qpy_circuits(path)
    assert set(restored.parameters) == {angle}
    annotation = restored.assign_parameters({angle: 0.42}).data[0].operation
    assert annotation.base_op.params == [0.42]
    assert annotation.base_op.label == "rotated"
    assert annotation.modifiers == [InverseModifier()]


@pytest.mark.parametrize("container", ["gate", "instruction", "annotated_gate", "if"])
def test_qpy_restores_annotations_in_nested_circuits(container):
    angle = Parameter("angle")
    circuit = QuantumCircuit(1, 1)
    metadata = {} if container == "annotated_gate" else {"owner": "nested"}

    if container == "if":
        with circuit.if_test((circuit.clbits[0], True)):
            circuit.append(_annotated_rotation(angle / 2), [0])
        circuit.data[0].operation.blocks[0].metadata = metadata
    else:
        definition = QuantumCircuit(1, name="body")
        definition.append(_annotated_rotation(angle / 2), [0])
        operation = (
            definition.to_instruction()
            if container == "instruction"
            else definition.to_gate()
        )
        operation.definition.metadata = metadata
        if container == "annotated_gate":
            operation = AnnotatedOperation(operation, InverseModifier())
        circuit.append(operation, [0])

    def nested(program):
        operation = program.data[0].operation
        if container == "if":
            return operation.blocks[0]
        if container == "annotated_gate":
            operation = operation.base_op
        return operation.definition

    buffer = BytesIO()
    dump_qpy(qpy, circuit, buffer)
    buffer.seek(0)
    (restored,) = load_qpy(qpy, buffer)
    assert set(restored.parameters) == {angle}
    assert set(nested(restored).parameters) == {angle}
    assert nested(restored).metadata == metadata
    bound = nested(restored.assign_parameters({angle: 0.42}))
    assert bound.data[0].operation.base_op.params == [0.21]


@pytest.mark.parametrize("control_state", [0, 1])
def test_qpy_restores_annotations_in_controlled_gate_definition(control_state):
    angle = Parameter("angle")
    definition = QuantumCircuit(2)
    definition.append(AnnotatedOperation(CRXGate(-angle), InverseModifier()), [0, 1])
    operation = ControlledGate(
        "controlled_rotation",
        2,
        [angle],
        num_ctrl_qubits=1,
        ctrl_state=control_state,
        base_gate=RXGate(angle),
        definition=definition,
    )
    circuit = QuantumCircuit(2)
    circuit.append(operation, [0, 1])
    buffer = BytesIO()
    dump_qpy(qpy, circuit, buffer)
    buffer.seek(0)

    (restored,) = load_qpy(qpy, buffer)
    bound = restored.assign_parameters({angle: 0.42})
    controlled = bound.data[0].operation
    assert controlled.ctrl_state == control_state
    assert controlled._definition.data[0].operation.base_op.params == [-0.42]
    assert Operator(bound).equiv(Operator(circuit.assign_parameters({angle: 0.42})))


def test_qpy_dataset_preserves_annotation_layout_delay_and_schedule(tmp_path):
    logical = QuantumCircuit(1)
    logical.x(0)
    mapped = transpile(
        logical,
        basis_gates=["x"],
        coupling_map=CouplingMap.from_line(2),
        initial_layout=[1],
    ).copy_empty_like()
    angle = Parameter("angle")
    mapped.append(_annotated_rotation(angle), [1])
    mapped.delay(12.5, 0, unit="ns")
    mapped.metadata = {"owner": "scheduled"}
    mapped._op_start_times = [0, 0]
    mapped._duration = 16
    mapped._unit = "ns"

    dataset = save_dataset(tmp_path / "dataset", [mapped])
    (restored,) = dataset.load_circuits()

    assert (
        restored.layout.initial_index_layout() == mapped.layout.initial_index_layout()
    )
    assert restored.metadata == mapped.metadata
    assert restored.op_start_times == [0, 0]
    assert restored.data[1].operation.duration == 12.5
    assert restored.data[1].operation.unit == "ns"
    assert restored.assign_parameters({angle: 0.42}).data[
        0
    ].operation.base_op.params == [0.42]


def test_bound_annotations_do_not_require_a_rebuild():
    circuit = QuantumCircuit(1)
    circuit.append(_annotated_rotation(0.42), [0])

    assert _restore_annotated_parameters(circuit) is circuit
