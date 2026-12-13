# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from io import BytesIO

import numpy as np
import pytest
from qiskit import QuantumCircuit, qpy
from qiskit.circuit import AnnotatedOperation, InverseModifier
from qiskit.circuit.library import Isometry, StatePreparation, UCGate, UCPauliRotGate
from qiskit.quantum_info import Operator, Statevector

from qbalance import load_qpy_circuits, save_dataset
from qbalance._qpy import dump_qpy, load_qpy
from qbalance.cache import (
    fingerprint_circuit,
    get_entry,
    load_compiled_ensemble,
    save_compiled,
)


def _circuit(operation):
    circuit = QuantumCircuit(operation.num_qubits, name="preparation")
    circuit.append(operation, circuit.qubits)
    return circuit


def _round_trip(circuit):
    stream = BytesIO()
    dump_qpy(qpy, circuit, stream)
    stream.seek(0)
    (restored,) = load_qpy(qpy, stream)
    return restored


@pytest.mark.parametrize(
    "state", [[2**-0.5, 2**-0.5 * 1j], "r1", 1], ids=["amplitudes", "label", "mask"]
)
def test_dataset_preserves_inverse_state_preparation(tmp_path, state):
    options = {"num_qubits": 2} if isinstance(state, int) else {}
    operation = StatePreparation(state, inverse=True, label="prepare", **options)
    circuit = _circuit(operation)
    saved = save_dataset(tmp_path / "dataset", [circuit])
    (restored,) = load_qpy_circuits(saved.root / saved.records[0].artifact)
    result = restored.data[0].operation

    assert type(result) is StatePreparation
    assert result.label == operation.label
    assert result.name == operation.name
    assert fingerprint_circuit(restored) == fingerprint_circuit(circuit)
    assert Operator(restored).equiv(Operator(circuit))
    forward = _circuit(StatePreparation(state, **options))
    if not isinstance(state, int):
        assert not Operator(restored).equiv(Operator(forward))
    assert fingerprint_circuit(restored) != fingerprint_circuit(forward)


def test_forward_state_preparation_remains_readable_by_plain_qpy():
    source = _circuit(StatePreparation("r1"))
    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    stream.seek(0)
    (restored,) = qpy.load(stream)

    assert type(restored.data[0].operation) is StatePreparation
    assert Operator(restored).equiv(Operator(source))


def test_qpy_preserves_multiplexer_controls_and_diagonal_under_annotation():
    identity, flip = np.eye(2), np.array([[0, 1], [1, 0]])
    matrices = [identity, identity, flip, flip]
    multiplexer = UCGate(matrices, up_to_diagonal=True)
    multiplexer.label = "simplified"
    source = _circuit(AnnotatedOperation(multiplexer, InverseModifier()))
    restored = _round_trip(source)

    annotation = restored.data[0].operation
    result = annotation.base_op
    assert type(result) is UCGate
    assert result.simp_contr == multiplexer.simp_contr
    assert result.simp_contr == (True, {1})
    assert result.up_to_diagonal
    assert result.label == "simplified"
    assert annotation.modifiers == [InverseModifier()]
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    full = UCGate(matrices, up_to_diagonal=False)
    full.label = multiplexer.label
    assert fingerprint_circuit(source) != fingerprint_circuit(
        _circuit(AnnotatedOperation(full, InverseModifier()))
    )
    assert Operator(restored).equiv(Operator(source))


def test_qpy_preserves_uniformly_controlled_pauli_rotation():
    rotation = UCPauliRotGate([0.25, 0.5], "Y")
    source = _circuit(rotation)
    restored = _round_trip(source)
    result = restored.data[0].operation

    assert type(result) is UCPauliRotGate
    assert result.rot_axes == "Y"
    assert result.params == [0.25, 0.5]
    assert Operator(restored).equiv(Operator(source))


def test_cache_preserves_isometry_ancilla_options(tmp_path):
    operation = Isometry([[0], [1]], 1, 2, epsilon=1e-8)
    source = _circuit(operation)
    swapped_ancillas = _circuit(Isometry([[0], [1]], 2, 1, epsilon=1e-8))
    entry = get_entry("isometry", tmp_path / "cache")
    save_compiled(entry, [source], {"depth": 1})
    (restored,), metrics = load_compiled_ensemble(entry)
    result = restored.data[0].operation

    assert metrics == {"depth": 1}
    assert type(result) is Isometry
    assert (result.num_ancillas_zero, result.num_ancillas_dirty) == (1, 2)
    assert result._epsilon == 1e-8
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(source) != fingerprint_circuit(swapped_ancillas)
    assert Statevector.from_instruction(restored).equiv(
        Statevector.from_instruction(source)
    )


def test_qpy_preserves_uniform_superposition_integer_and_width():
    from qiskit.circuit import library

    gate = getattr(library, "UniformSuperpositionGate", None)
    if gate is None:
        pytest.skip("UniformSuperpositionGate is unavailable in this Qiskit version")
    source = _circuit(gate(3, num_qubits=4))
    restored = _round_trip(source)
    result = restored.data[0].operation

    assert type(result) is gate
    assert result.num_qubits == 4
    assert result.params == [3]
    assert type(result.params[0]) is int
    assert Operator(restored).equiv(Operator(source))
