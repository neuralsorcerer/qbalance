# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from io import BytesIO
from struct import pack
from uuid import UUID

import pytest
from qiskit import ClassicalRegister, QuantumCircuit, qpy
from qiskit.circuit import (
    AnnotatedOperation,
    IfElseOp,
    InverseModifier,
    Parameter,
    ParameterVector,
)

from qbalance._qpy import _uses_rust_qpy
from qbalance._qpy_cache_safety import cache_safe_circuit
from qbalance._qpy_rust_fingerprint import normalize_qpy_fingerprint
from qbalance.cache import fingerprint_circuit


def _custom_circuit(theta, *, reverse=False, token="a27dcdee4ea34f34973467bdadd2849d"):
    definition = QuantumCircuit(1, name=f"rotation_{token}")
    if reverse:
        definition.ry(theta, 0)
    else:
        definition.rx(theta, 0)
    circuit = QuantumCircuit(1, name="symbolic")
    circuit.append(definition.to_gate(), [0])
    circuit.metadata = {"identifier": token}
    return circuit


def test_custom_gate_fingerprint_preserves_definition_and_parameter_uuid():
    theta = Parameter("theta")
    circuit = _custom_circuit(theta)
    expected = fingerprint_circuit(circuit)

    assert {fingerprint_circuit(circuit) for _ in range(4)} == {expected}
    assert fingerprint_circuit(_custom_circuit(theta, reverse=True)) != expected
    assert fingerprint_circuit(_custom_circuit(Parameter("theta"))) != expected
    assert theta in circuit.parameters


@pytest.mark.skipif(_uses_rust_qpy(qpy), reason="requires the Python QPY writer")
def test_legacy_fingerprint_stabilizes_nested_operations_without_changing_qpy_dump():
    theta = Parameter("theta")
    definition = _custom_circuit(theta)
    circuit = QuantumCircuit(1, name="annotated")
    circuit.append(AnnotatedOperation(definition.to_gate(), InverseModifier()), [0])
    circuit.append(_custom_circuit(theta, reverse=True).to_gate(), [0])

    assert len({fingerprint_circuit(circuit) for _ in range(4)}) == 1

    ordinary_dumps = []
    for _ in range(2):
        buffer = BytesIO()
        qpy.dump(circuit, buffer)
        ordinary_dumps.append(buffer.getvalue())
        buffer.seek(0)
        assert qpy.load(buffer)[0].parameters == circuit.parameters
    assert ordinary_dumps[0] != ordinary_dumps[1]


@pytest.mark.skipif(
    qpy.QPY_VERSION not in (16, 17) or _uses_rust_qpy(qpy),
    reason="requires a Python QPY writer with unordered expression symbols",
)
def test_legacy_fingerprint_stabilizes_loaded_expression_symbol_order():
    left = Parameter("a", uuid=UUID(int=6))
    right = Parameter("b", uuid=UUID(int=1006))
    circuit = QuantumCircuit(1, name="simple")
    circuit.ry(left + right, 0)

    payload = _qpy_bytes(circuit, qpy.QPY_VERSION)
    assert (
        len({fingerprint_circuit(qpy.load(BytesIO(payload))[0]) for _ in range(32)})
        == 1
    )


def test_custom_gate_fingerprint_distinguishes_uuid_like_names_and_metadata():
    theta = Parameter("theta")
    circuit = _custom_circuit(theta)
    second = _custom_circuit(theta, token="b27dcdee4ea34f34973467bdadd2849d")
    second.metadata = circuit.metadata.copy()
    assert fingerprint_circuit(circuit) != fingerprint_circuit(second)

    second = circuit.copy()
    second.metadata = {"identifier": "b27dcdee4ea34f34973467bdadd2849d"}
    assert fingerprint_circuit(circuit) != fingerprint_circuit(second)


def _qpy_bytes(circuit, version):
    buffer = BytesIO()
    qpy.dump(circuit, buffer, version=version)
    return buffer.getvalue()


@pytest.mark.parametrize("version", [17, 18])
def test_rust_fingerprint_normalizes_nested_registries_and_base_references(version):
    if not _uses_rust_qpy(qpy) or version > qpy.QPY_VERSION:
        pytest.skip("requires a Rust writer for this QPY format")

    def program(parameter, axes):
        circuit = QuantumCircuit(2, 1, name="nested")
        with circuit.switch(circuit.clbits[0]) as case:
            with case(0):
                for axis in axes:
                    definition = QuantumCircuit(1, name=f"rotation_{axis}_73")
                    getattr(definition, f"r{axis}")(parameter, 0)
                    circuit.append(
                        AnnotatedOperation(definition.to_gate(), InverseModifier()), [0]
                    )
            with case(case.DEFAULT):
                circuit.x(1)
        return circuit

    theta = Parameter("theta")
    circuit = program(theta, "xzyx")
    expected = normalize_qpy_fingerprint(_qpy_bytes(circuit, version))
    assert expected.startswith(b"qbalance:qpy-fingerprint:")
    assert {
        normalize_qpy_fingerprint(_qpy_bytes(circuit, version)) for _ in range(12)
    } == {expected}
    assert (
        normalize_qpy_fingerprint(_qpy_bytes(program(theta, "zxyx"), version))
        != expected
    )
    assert (
        normalize_qpy_fingerprint(
            _qpy_bytes(program(Parameter("theta"), "xzyx"), version)
        )
        != expected
    )


@pytest.mark.skipif(qpy.QPY_VERSION != 18, reason="requires QPY v18 register tags")
def test_rust_fingerprint_preserves_register_condition_tags_and_unknown_payloads():
    register = ClassicalRegister(2, "\x000")
    body = QuantumCircuit(1, 2)
    body.x(0)

    def program(condition):
        circuit = QuantumCircuit(1, name="condition")
        circuit.add_register(register)
        circuit.append(IfElseOp(condition, body), circuit.qubits, circuit.clbits)
        return circuit

    register_test = _qpy_bytes(program((register, 1)), 18)
    bit_test = _qpy_bytes(program((register[0], True)), 18)
    assert normalize_qpy_fingerprint(register_test) != normalize_qpy_fingerprint(
        bit_test
    )
    assert normalize_qpy_fingerprint(register_test[:-1]) == register_test[:-1]
    assert normalize_qpy_fingerprint(bit_test + b"\x00") == bit_test + b"\x00"


def test_cache_requires_tagged_conditions_for_nul_prefixed_registers():
    register = ClassicalRegister(2, "\x000")
    circuit = QuantumCircuit(1)
    circuit.add_register(register)
    with circuit.if_test((register, 1)):
        circuit.x(0)

    assert cache_safe_circuit(circuit) is (qpy.QPY_VERSION >= 18)


@pytest.mark.skipif(qpy.QPY_VERSION != 18, reason="requires a QPY v18 vector table")
def test_rust_fingerprint_normalizes_vectors_in_bases_phases_and_pauli_times():
    from qiskit.circuit.library import PauliEvolutionGate, RXGate, RYGate, RZGate
    from qiskit.quantum_info import SparsePauliOp

    first = ParameterVector("first", 2)
    second = ParameterVector("second", 2)
    third = ParameterVector("third", 2)
    late = ParameterVector("late", 1)

    def program(phase, time, vector=third):
        circuit = QuantumCircuit(1, name="vectors", global_phase=phase)
        circuit.append(AnnotatedOperation(RXGate(first[0]), InverseModifier()), [0])
        expression = second[1] - 0.25 * vector[0]
        circuit.append(AnnotatedOperation(RYGate(expression), InverseModifier()), [0])
        circuit.append(AnnotatedOperation(RZGate(late[0]), InverseModifier()), [0])
        circuit.append(PauliEvolutionGate(SparsePauliOp("Z"), time=time), [0])
        return circuit

    circuit = program(first[0], third[1])
    expected = fingerprint_circuit(circuit)
    assert {fingerprint_circuit(circuit) for _ in range(24)} == {expected}
    assert fingerprint_circuit(program(third[1], third[1])) != expected
    assert fingerprint_circuit(program(first[0], first[0])) != expected
    assert (
        fingerprint_circuit(program(first[0], third[1], ParameterVector("third", 2)))
        != expected
    )


@pytest.mark.parametrize("version", [17, 18])
def test_rust_fingerprint_preserves_expression_uuid_references(version):
    if not _uses_rust_qpy(qpy) or version > qpy.QPY_VERSION:
        pytest.skip("requires a Rust writer for this QPY format")
    vector = ParameterVector("theta", 2)
    scalar = Parameter("theta")
    circuit = QuantumCircuit(1, name="expression")
    circuit.rx(vector[0] - scalar + 0.25 * vector[1], 0)

    payload = _qpy_bytes(circuit, version)
    normalized = normalize_qpy_fingerprint(payload)
    assert normalized.startswith(b"qbalance:qpy-fingerprint:")
    assert {
        normalize_qpy_fingerprint(_qpy_bytes(qpy.load(BytesIO(payload))[0], version))
        for _ in range(16)
    } == {normalized}

    changed = QuantumCircuit(1, name="expression")
    changed.rx(vector[1] - scalar + 0.25 * vector[0], 0)
    assert normalize_qpy_fingerprint(_qpy_bytes(changed, version)) != normalized


@pytest.mark.skipif(qpy.QPY_VERSION != 18, reason="requires a QPY v18 vector table")
def test_rust_fingerprint_preserves_vector_metadata_and_invalid_references():
    root = UUID("35c3540c-9960-43fa-9428-16846ee6fba5")

    def program(name, size):
        vector = ParameterVector(name, size, uuid=root)
        circuit = QuantumCircuit(1, name="vector_metadata")
        circuit.rx(vector[1], 0)
        return circuit

    name = b"vector"
    payload = _qpy_bytes(program(name.decode(), 2), 18)
    normalized = normalize_qpy_fingerprint(payload)
    assert normalized.startswith(b"qbalance:qpy-fingerprint:")
    assert (
        normalize_qpy_fingerprint(_qpy_bytes(program("renamed", 2), 18)) != normalized
    )
    assert (
        normalize_qpy_fingerprint(_qpy_bytes(program(name.decode(), 3), 18))
        != normalized
    )

    row = pack("!HQ16s", len(name), 2, root.bytes) + name
    invalid_row = pack("!HQ16s", len(name), 1, root.bytes) + name
    assert payload.count(row) == 1
    invalid = payload.replace(row, invalid_row, 1)
    assert normalize_qpy_fingerprint(invalid) == invalid
