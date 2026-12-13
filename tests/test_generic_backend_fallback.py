# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import warnings

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.utils import optionals

from qbalance.execution import run_counts


def test_generic_backend_runs_without_aer_when_warnings_are_errors():
    circuit = QuantumCircuit(2, 2)
    circuit.measure([0, 1], [0, 1])
    with optionals.HAS_AER.disable_locally(), warnings.catch_warnings():
        warnings.simplefilter("error")
        backend = GenericBackendV2(num_qubits=2, seed=1)
        backend.set_options(initial_statevector=np.array([0, 0, 1, 0], dtype=complex))

        counts = run_counts(backend, circuit, shots=8, seed_simulator=7)

    assert counts == {"10": 8}


def test_generic_backend_runs_cutting_without_aer_when_warnings_are_errors():
    pytest.importorskip("qiskit_addon_cutting")
    from qbalance.cutting import prepare_cutting_experiment, run_cutting_experiment

    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.x(0)
    circuit.x(1)
    circuit.measure([0, 1], [0, 1])
    experiment = prepare_cutting_experiment(circuit, 1)
    assert experiment is not None
    assert len(experiment.subexperiments) == 2

    with optionals.HAS_AER.disable_locally(), warnings.catch_warnings():
        warnings.simplefilter("error")
        backend = GenericBackendV2(num_qubits=2, seed=1)
        parity = run_cutting_experiment(
            experiment, experiment.subexperiments, backend, shots=8, seed=7
        )

    assert parity == -1.0


@pytest.mark.parametrize(
    ("message", "module", "category"),
    [
        ("another backend warning", GenericBackendV2.__module__, RuntimeWarning),
        ("Aer not found using BasicSimulator and no noise", __name__, RuntimeWarning),
        (
            "Aer not found using BasicSimulator and no noise",
            GenericBackendV2.__module__,
            UserWarning,
        ),
    ],
)
def test_generic_backend_keeps_unrelated_warnings(
    monkeypatch, message, module, category
):
    def warn_when_starting_simulator(_):
        warnings.warn_explicit(message, category, __file__, 1, module=module)

    monkeypatch.setattr(GenericBackendV2, "_setup_sim", warn_when_starting_simulator)
    circuit = QuantumCircuit(2, 2)
    circuit.measure([0, 1], [0, 1])
    with optionals.HAS_AER.disable_locally(), warnings.catch_warnings():
        warnings.simplefilter("error")
        backend = GenericBackendV2(num_qubits=2, seed=1)

        with pytest.raises(category, match=message):
            run_counts(backend, circuit, shots=8)
