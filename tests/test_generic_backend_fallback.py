# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.utils import optionals

from qbalance._warnings import warning_filter_lock
from qbalance.backends.aer import _aer_from_backend
from qbalance.execution import run_counts
from qbalance.execution.runner import _submit_backend_job


def test_generic_backend_runs_without_aer_when_warnings_are_errors():
    circuit = QuantumCircuit(2, 2)
    circuit.measure([0, 1], [0, 1])
    with optionals.HAS_AER.disable_locally(), warnings.catch_warnings():
        warnings.simplefilter("error")
        backend = GenericBackendV2(num_qubits=2, seed=1)
        backend.set_options(initial_statevector=np.array([0, 0, 1, 0], dtype=complex))

        counts = run_counts(backend, circuit, shots=8, seed_simulator=7)

    assert counts == {"10": 8}


@pytest.mark.parametrize("convert_to_aer", [False, True])
def test_generic_backend_without_generated_noise_data_keeps_explicit_readout_noise(
    convert_to_aer,
):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit.transpiler import InstructionProperties

    backend = GenericBackendV2(num_qubits=2, noise_info=False)
    backend.target.update_instruction_properties(
        "measure", (0,), InstructionProperties(error=0.25)
    )
    circuit = QuantumCircuit(2, 1)
    circuit.x(0)
    circuit.measure(0, 0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        if convert_to_aer:
            backend = _aer_from_backend(backend, aer.AerSimulator)
        counts = run_counts(backend, circuit, shots=1024, seed_simulator=7)

    assert sum(counts.values()) == 1024
    assert counts["0"] / 1024 == pytest.approx(0.25, abs=0.05)


def test_mthree_calibrates_generic_backend_without_generated_noise_data():
    pytest.importorskip("qiskit_aer")
    pytest.importorskip("mthree")
    from qiskit.transpiler import InstructionProperties

    from qbalance.execution.ensemble import run_ensemble

    backend = GenericBackendV2(num_qubits=2, noise_info=False)
    backend.target.update_instruction_properties(
        "measure", (0,), InstructionProperties(error=0.25)
    )
    circuit = QuantumCircuit(2, 1)
    circuit.x(0)
    circuit.measure(0, 0)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = run_ensemble(backend, [circuit], {}, shots=4096, seed=7, mthree=True)

    assert result.mthree_error is None
    assert result.mthree_probs["1"] > 0.97


def test_generic_backend_keeps_unrelated_aer_noise_warning(monkeypatch):
    pytest.importorskip("qiskit_aer")
    from qiskit_aer.noise import NoiseModel

    def warn(*args, **kwargs):
        warnings.warn_explicit(
            "unrelated noise warning",
            UserWarning,
            __file__,
            1,
            module="qiskit_aer.noise.noise_model",
        )

    monkeypatch.setattr(NoiseModel, "from_backend", warn)
    backend = GenericBackendV2(num_qubits=2, noise_info=False)
    circuit = QuantumCircuit(2, 1)
    circuit.measure(0, 0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning, match="unrelated noise warning"):
            run_counts(backend, circuit, shots=8)


@pytest.mark.parametrize("conversion", [False, True])
def test_backend_warning_filters_hold_a_shared_reentrant_guard(conversion):
    def lock_available():
        acquired = warning_filter_lock.acquire(blocking=False)
        if acquired:
            warning_filter_lock.release()
        return acquired

    def check(*args, **kwargs):
        assert lock_available()
        with ThreadPoolExecutor(max_workers=1) as executor:
            assert not executor.submit(lock_available).result(timeout=10)
        return "ran"

    if conversion:

        class Simulator:
            from_backend = staticmethod(check)

        assert _aer_from_backend(None, Simulator) == "ran"
    else:
        check.__module__ = GenericBackendV2.__module__
        with optionals.HAS_AER.disable_locally():
            assert _submit_backend_job(check, None, {}) == "ran"
    assert lock_available()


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
