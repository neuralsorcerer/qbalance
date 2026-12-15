# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import pytest
from qiskit import QuantumCircuit, qpy
from qiskit.circuit import AnnotatedOperation, Gate, Instruction

from qbalance import load_qpy_circuits, save_dataset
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
