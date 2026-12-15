# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from copy import copy

import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Clbit

from qbalance.execution.ensemble import run_ensemble
from qbalance.execution.runner import run_counts
from qbalance.mitigation.mthree import apply_mthree_mitigation, mitigate_twirled_counts


@pytest.mark.parametrize("entrypoint", ["direct", "ensemble"])
def test_mthree_corrects_two_readouts_from_one_physical_qubit(entrypoint):
    pytest.importorskip("mthree")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit_aer.noise import NoiseModel, ReadoutError

    class BalancedCalibrationSimulator(aer.AerSimulator):
        def configuration(self):
            configuration = copy(super().configuration())
            # M3 uses its hardware-style balanced calibration for this backend.
            configuration.simulator = False
            return configuration

    noise = NoiseModel()
    noise.add_all_qubit_readout_error(ReadoutError([[0.9, 0.1], [0.2, 0.8]]))
    backend = BalancedCalibrationSimulator(
        noise_model=noise, seed_simulator=123, max_parallel_threads=1
    )
    circuit = QuantumCircuit(1, 2)
    circuit.measure(0, 0)
    circuit.x(0)
    circuit.measure(0, 1)

    shots, seed = 4_000, 21
    counts = run_counts(backend, circuit, shots=shots, seed_simulator=seed)
    assert 0.65 < counts["10"] / shots < 0.8

    if entrypoint == "direct":
        probabilities = apply_mthree_mitigation(backend, counts, [0, 0])
    else:
        result = run_ensemble(
            backend, [circuit], {}, shots=shots, seed=seed, mthree=True
        )
        assert result.counts == counts
        assert result.mthree_error is None
        probabilities = result.mthree_probs

    assert probabilities is not None
    assert probabilities["10"] > 0.98
    assert sum(probabilities.values()) == pytest.approx(1.0)


@pytest.mark.parametrize("repeated", [False, True])
def test_mthree_recovers_slots_omitted_from_qiskit_counts_format(repeated):
    pytest.importorskip("mthree")
    aer = pytest.importorskip("qiskit_aer")

    circuit = QuantumCircuit(1, 1)
    circuit.add_bits([Clbit()])
    if repeated:
        circuit.measure(0, 0)
    circuit.x(0)
    circuit.measure(0, 1 if repeated else 0)

    backend = aer.AerSimulator(max_parallel_threads=1)
    raw = backend.run(circuit, shots=8, seed_simulator=3).result().get_counts()
    original = dict(raw)
    expected = "10" if repeated else "01"
    qubits, slots = ([0, 0], [1, 0]) if repeated else ([0], [0])

    probabilities = apply_mthree_mitigation(backend, raw, qubits, clbits=slots)

    assert probabilities == {expected: 1.0}
    assert dict(raw) == original


@pytest.mark.parametrize("spaced_first", [False, True])
def test_mthree_merges_member_outcomes_with_different_register_formats(spaced_first):
    pytest.importorskip("mthree")
    aer = pytest.importorskip("qiskit_aer")

    spaced = QuantumCircuit(
        QuantumRegister(1), ClassicalRegister(1, "low"), ClassicalRegister(1, "high")
    )
    flat = QuantumCircuit(1, 2)
    circuits = [spaced, flat] if spaced_first else [flat, spaced]
    backend = aer.AerSimulator(max_parallel_threads=1)
    for circuit in circuits:
        circuit.x(0)
        circuit.measure(0, 0)
        circuit.x(0)
        circuit.measure(0, 1)
    raw = backend.run(circuits, shots=8, seed_simulator=4).result().get_counts()

    probabilities = mitigate_twirled_counts(backend, raw, [{}, {}], [0, 0], seed=7)

    assert probabilities == {"0 1" if spaced_first else "01": 1.0}
