# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from enum import IntEnum
from io import BytesIO

import numpy as np
import pytest
from qiskit import QuantumCircuit, qpy, transpile
from qiskit.circuit import (
    AnnotatedOperation,
    ControlledGate,
    ControlModifier,
    InverseModifier,
    Parameter,
    PowerModifier,
)
from qiskit.circuit.annotated_operation import _canonicalize_modifiers
from qiskit.circuit.library import CRXGate, RXGate, RZGate, XGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator
from qiskit.transpiler import CouplingMap

from qbalance import load_qpy_circuits
from qbalance._qpy import _restore_annotated_parameters, dump_qpy, load_qpy
from qbalance.cache import fingerprint_circuit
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


def test_qpy_preserves_wide_annotated_controls_and_modifier_order():
    angle = Parameter("angle")
    state = (1 << 63) | (1 << 32) | 9

    def program(mask):
        modifiers = [
            ControlModifier(2, 1),
            ControlModifier(64, mask),
            InverseModifier(),
            ControlModifier(33, (1 << 32) | 2),
            PowerModifier(3),
        ]
        annotation = AnnotatedOperation(RXGate(angle), modifiers)
        circuit = QuantumCircuit(annotation.num_qubits, name="wide_control")
        circuit.append(annotation, circuit.qubits)
        return circuit

    source = program(state)
    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    stream.seek(0)
    (plain,) = qpy.load(stream)
    stream.seek(0)
    (restored,) = load_qpy(qpy, stream)

    original = source.data[0].operation
    carrier = plain.data[0].operation
    assert carrier.modifiers == [
        ControlModifier(2, 1),
        ControlModifier(32, (1 << 31) | 1),
        ControlModifier(32, 9),
        InverseModifier(),
        ControlModifier(1, 1),
        ControlModifier(32, 2),
        PowerModifier(3.0),
    ]
    assert _canonicalize_modifiers(carrier.modifiers) == _canonicalize_modifiers(
        original.modifiers
    )
    assert restored.data[0].operation.modifiers == original.modifiers
    assert type(restored.data[0].operation.modifiers[-1].power) is int
    assert tuple(restored.parameters) == (angle,)
    assert restored.assign_parameters({angle: 0.44}).data[
        0
    ].operation.base_op.params == [0.44]
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(program(state - 1)) != fingerprint_circuit(source)


@pytest.mark.parametrize(
    ("parameterized", "enum_power"), [(False, False), (True, False), (False, True)]
)
def test_qpy_preserves_exact_integer_annotation_power(parameterized, enum_power):
    class Powers(IntEnum):
        ODD = (1 << 53) + 1

    power = Powers.ODD if enum_power else int(Powers.ODD)
    angle = Parameter("angle")

    def program(exponent):
        base = RXGate(angle, label="rotation") if parameterized else XGate()
        operation = AnnotatedOperation(
            base, [InverseModifier(), PowerModifier(3), PowerModifier(exponent)]
        )
        circuit = QuantumCircuit(1, name="exact_power")
        circuit.append(operation, [0])
        return circuit

    source = program(power)
    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    stream.seek(0)
    (plain,) = qpy.load(stream)
    stream.seek(0)
    (restored,) = load_qpy(qpy, stream)

    assert restored.data[0].operation.modifiers == [
        InverseModifier(),
        PowerModifier(3),
        PowerModifier(power),
    ]
    assert all(
        type(modifier.power) is int
        for modifier in restored.data[0].operation.modifiers[1:]
    )
    assert fingerprint_circuit(source) == fingerprint_circuit(restored)
    assert fingerprint_circuit(program(power - 1)) != fingerprint_circuit(source)
    assert tuple(restored.parameters) == ((angle,) if parameterized else ())
    if parameterized:
        source = source.assign_parameters({angle: 0.45})
        restored = restored.assign_parameters({angle: 0.45})
    else:
        assert Operator(restored).equiv(Operator(XGate()))
    assert Operator(source).equiv(Operator(restored))
    with pytest.raises(QiskitError, match="qbalance_exact_annotated_power"):
        Operator(plain)


@pytest.mark.parametrize(
    ("dtype", "magnitude"),
    [
        (np.int32, -3),
        (np.int64, (1 << 53) + 1),
        (np.uint64, (1 << 64) - 1),
        (np.longlong, -((1 << 53) + 1)),
        (np.ulonglong, (1 << 64) - 1),
    ],
)
def test_qpy_preserves_numpy_integer_annotation_powers(dtype, magnitude):
    angle = Parameter("angle")
    source = QuantumCircuit(1, name="numpy_integer_power")
    source.append(
        AnnotatedOperation(
            RXGate(angle), [PowerModifier(3), PowerModifier(dtype(magnitude))]
        ),
        [0],
    )
    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    (plain,) = qpy.load(BytesIO(stream.getvalue()))
    (restored,) = load_qpy(qpy, BytesIO(stream.getvalue()))

    if abs(magnitude) >= 1 << 53:
        assert plain.data[0].operation.name == "qbalance_exact_annotated_power"
    else:
        plain_power = plain.data[0].operation.modifiers[1].power
        assert type(plain_power) is float and plain_power == magnitude
    first, selected = restored.data[0].operation.modifiers
    assert type(first.power) is int and first.power == 3
    assert type(selected.power) is dtype
    assert int(selected.power) == magnitude
    assert tuple(restored.parameters) == (angle,)
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)


@pytest.mark.parametrize(
    "power",
    [
        pytest.param(np.float32(0.125), id="float32"),
        pytest.param(np.float64(-0.0), id="signed-zero"),
        pytest.param(np.longdouble(0.125), id="exact-longdouble"),
        pytest.param(
            np.nextafter(np.longdouble(3.0), np.longdouble(4.0)),
            id="next-longdouble",
        ),
    ],
)
def test_qpy_preserves_numpy_floating_annotation_powers(power):
    angle = Parameter("angle")
    source = QuantumCircuit(1, name="numpy_floating_power")
    source.append(
        AnnotatedOperation(RXGate(angle), [PowerModifier(3), PowerModifier(power)]),
        [0],
    )
    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    (plain,) = qpy.load(BytesIO(stream.getvalue()))
    (restored,) = load_qpy(qpy, BytesIO(stream.getvalue()))

    if power != float(power):
        assert plain.data[0].operation.name == "qbalance_exact_annotated_power"
    else:
        plain_power = plain.data[0].operation.modifiers[1].power
        assert type(plain_power) is float
        assert plain_power.hex() == float(power).hex()
    first, selected = restored.data[0].operation.modifiers
    assert type(first.power) is int and first.power == 3
    assert type(selected.power) is type(power)
    assert selected.power == power
    assert np.signbit(selected.power) == np.signbit(power)
    assert tuple(restored.parameters) == (angle,)
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)


@pytest.mark.parametrize("power", [3, -7, (1 << 52) + 1])
def test_qpy_preserves_native_integer_power_type_and_matrix(power):
    angle = Parameter("angle")

    def program(exponent):
        gate = AnnotatedOperation(RZGate(angle), PowerModifier(exponent))
        circuit = QuantumCircuit(1, name="native_power")
        circuit.append(gate, [0])
        return circuit

    source = program(power)
    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    stream.seek(0)
    (plain,) = qpy.load(stream)
    stream.seek(0)
    (restored,) = load_qpy(qpy, stream)
    assert type(plain.data[0].operation.modifiers[0].power) is float
    assert plain.data[0].operation.modifiers == [PowerModifier(float(power))]
    assert type(restored.data[0].operation.modifiers[0].power) is int
    assert restored.data[0].operation.modifiers == [PowerModifier(power)]
    assert tuple(restored.parameters) == (angle,)

    fingerprint = fingerprint_circuit(source)
    assert fingerprint_circuit(restored) == fingerprint
    assert fingerprint_circuit(program(float(power))) != fingerprint
    bound_source = source.assign_parameters({angle: 0.3})
    bound_restored = restored.assign_parameters({angle: 0.3})
    np.testing.assert_array_equal(
        Operator(bound_source).data, Operator(bound_restored).data
    )
