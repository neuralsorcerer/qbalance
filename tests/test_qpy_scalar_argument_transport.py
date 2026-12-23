# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import pytest
from qiskit import QuantumCircuit, qpy
from qiskit.circuit import AnnotatedOperation, ClassicalRegister, Gate, Instruction
from qiskit.circuit.classical import expr
from qiskit.circuit.library import XGate
from qiskit.quantum_info import Operator

from qbalance import load_dataset, load_qpy_circuits, save_dataset
from qbalance.cache import fingerprint_circuit


@pytest.mark.parametrize("annotated", [False, True])
def test_qpy_preserves_scalar_arguments_inside_control_flow(tmp_path, annotated):
    circuit = QuantumCircuit(1, 1, name="scalar_payloads")
    integer = (1 << 53) + 1
    unsigned = np.uint64((1 << 63) + 1)
    small = np.float32(0.125)
    complex_scalar = np.complex64(2 + 3j)
    instruction = Instruction(
        "opaque_payload",
        1,
        0,
        [integer, unsigned, (small, (True, complex_scalar), unsigned)],
    )
    operation = AnnotatedOperation(instruction, []) if annotated else instruction
    with circuit.if_test((circuit.clbits[0], True), label="payload branch"):
        circuit.append(operation, [0])
    saved = save_dataset(tmp_path / "dataset", [circuit])
    artifact = saved.root / saved.records[0].artifact

    (restored,) = load_qpy_circuits(artifact)
    branch = restored.data[0].operation.blocks[0]
    payload = branch.data[0].operation
    if annotated:
        assert isinstance(payload, AnnotatedOperation)
        payload = payload.base_op
    (
        actual_integer,
        actual_unsigned,
        (actual_small, (flag, actual_complex), nested_unsigned),
    ) = payload.params
    assert type(actual_integer) is int and actual_integer == integer
    assert type(actual_unsigned) is np.uint64 and actual_unsigned == unsigned
    assert type(nested_unsigned) is np.uint64 and nested_unsigned == unsigned
    assert type(actual_small) is np.float32 and actual_small == small
    assert type(actual_complex) is np.complex64 and actual_complex == complex_scalar
    assert flag is True

    with artifact.open("rb") as stream:
        (native,) = qpy.load(stream)
    assert native.data[0].operation.label == "payload branch"


def test_dataset_preserves_legacy_named_register_instruction_arguments(tmp_path):
    numeric = ClassicalRegister(2, "\x000")
    named = ClassicalRegister(2, "\x00payload")
    empty = ClassicalRegister(2, "")
    definition = QuantumCircuit(1, 6, name="implementation")
    definition.x(0)

    def program(direct):
        circuit = QuantumCircuit(1, name="register_payload")
        circuit.add_register(numeric, named, empty)
        instruction = Instruction(
            "opaque_payload",
            1,
            6,
            [direct, (named, (empty, numeric[0])), expr.lift(numeric)],
        )
        instruction.definition = definition
        circuit.append(instruction, circuit.qubits, circuit.clbits)
        return circuit

    source = program(numeric)
    saved = save_dataset(tmp_path / "dataset", [source])
    (restored,) = load_dataset(saved.root).load_circuits()
    assert fingerprint_circuit(source) == fingerprint_circuit(restored)
    assert fingerprint_circuit(source) != fingerprint_circuit(program(numeric[0]))

    def expected_arguments(circuit, *, carrier=False):
        direct, nested, unnamed = circuit.cregs
        reference = expr.lift if carrier else lambda register: register
        return [
            reference(direct),
            (reference(nested), (reference(unnamed), direct[0])),
            expr.lift(direct),
        ]

    assert source.data[0].operation.params == expected_arguments(source)
    assert restored.data[0].operation.params == expected_arguments(restored)
    with (saved.root / saved.records[0].artifact).open("rb") as stream:
        (plain,) = qpy.load(stream)
    plain_instruction = plain.data[0].operation
    assert plain_instruction.params == expected_arguments(
        plain, carrier=qpy.QPY_VERSION < 18
    )
    assert plain_instruction.definition == definition


def test_dataset_preserves_list_instruction_arguments(tmp_path):
    definition = QuantumCircuit(1, name="implementation")
    definition.x(0)
    child = QuantumCircuit(1, name="argument", metadata={"kind": "list payload"})
    child.z(0)
    number = np.float32(0.25)

    def program(value):
        source = QuantumCircuit(1, name="list_arguments")
        instruction = Instruction("opaque_payload", 1, 0, [value])
        instruction.definition = definition
        source.append(instruction, [0])
        return source

    source = program([True, (number, [], child), [0, False]])
    saved = save_dataset(tmp_path / "dataset", [source])
    (restored,) = load_dataset(saved.root).load_circuits()
    (argument,) = restored.data[0].operation.params
    assert type(argument) is list
    assert type(argument[1]) is tuple
    assert type(argument[1][0]) is np.float32 and argument[1][0] == number
    assert argument[1][1] == []
    assert argument[1][2] == child
    assert argument[1][2].name == child.name
    assert argument[1][2].metadata == child.metadata
    assert type(argument[2]) is list
    assert argument[0] is True and argument[2][1] is False
    assert fingerprint_circuit(source) == fingerprint_circuit(restored)
    assert fingerprint_circuit(source) != fingerprint_circuit(
        program((True, (number, (), child), (0, False)))
    )

    with (saved.root / saved.records[0].artifact).open("rb") as stream:
        (plain,) = qpy.load(stream)
    (carrier,) = plain.data[0].operation.params
    assert type(carrier) is tuple
    assert carrier[1][1] == () and carrier[2] == (0, False)
    assert Operator(plain).equiv(Operator(XGate()))
    assert Operator(restored).equiv(Operator(XGate()))


@pytest.mark.parametrize("kind", [Instruction, Gate])
def test_qpy_fingerprint_distinguishes_exact_integer_arguments(kind):
    integer = (1 << 53) + 1

    def circuit_argument(value):
        circuit = QuantumCircuit(1, name="exact_integer")
        operation = (
            Gate("large_integer", 1, [value])
            if kind is Gate
            else Instruction("large_integer", 1, 0, [value])
        )
        circuit.append(operation, [0])
        return circuit

    source = circuit_argument(integer)
    assert fingerprint_circuit(source) == fingerprint_circuit(source)
    assert fingerprint_circuit(source) != fingerprint_circuit(
        circuit_argument(integer - 1)
    )


@pytest.mark.parametrize("placement", ["direct", "tuple", "annotated"])
@pytest.mark.parametrize(
    "integer",
    [(1 << 63) + 1, -(1 << 63) - 1, (1 << 15000) + 1],
    ids=["positive", "negative", "arbitrary_precision"],
)
def test_qpy_preserves_unbounded_integer_instruction_arguments(
    tmp_path, placement, integer
):
    def program(value):
        params = [(17, (value,))] if placement == "tuple" else [value]
        instruction = Instruction("integer_payload", 1, 0, params)
        definition = QuantumCircuit(1, name="implementation")
        definition.x(0)
        instruction.definition = definition
        if placement == "annotated":
            instruction = AnnotatedOperation(instruction, [])
        body = QuantumCircuit(1, name="body")
        body.append(instruction, [0])
        outer = Instruction("outer", 1, 0, [])
        outer.definition = body
        circuit = QuantumCircuit(1, name="large_integer")
        circuit.append(outer, [0])
        return circuit

    def payload(circuit):
        operation = circuit.data[0].operation.definition.data[0].operation
        return operation.base_op if placement == "annotated" else operation

    def argument(operation):
        (value,) = operation.params
        if placement == "tuple":
            sibling, (value,) = value
            assert sibling == 17
        return value

    source = program(integer)
    saved = save_dataset(tmp_path / "dataset", [source])
    (restored,) = saved.load_circuits()
    assert type(argument(payload(restored))) is int
    assert argument(payload(restored)) == integer
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(program(hex(integer))) != fingerprint_circuit(source)
    assert fingerprint_circuit(program(integer + 1)) != fingerprint_circuit(source)

    with (saved.root / saved.records[0].artifact).open("rb") as stream:
        (plain,) = qpy.load(stream)
    plain_payload = payload(plain)
    assert argument(plain_payload) == hex(integer)
    assert Operator(plain_payload.definition).equiv(Operator(XGate()))
