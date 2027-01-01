import json
import sys
from math import prod
from types import SimpleNamespace

import numpy as np
import pytest

from qbalance.execution.ensemble import instance_flip_maps, run_ensemble, split_shots
from qbalance.mitigation.zne import (
    fold_global,
    parity_expectation_value,
    zne_extrapolate_counts,
    zne_sampling_overhead,
)
from tests.circuit_comparison import without_final_measurements


@pytest.mark.parametrize("addon_available", [True, False])
def test_narrow_dynamic_circuit_runs_uncut_in_matrix(
    tmp_path, monkeypatch, addon_available
):
    pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    from qbalance import StrategySpec
    from qbalance.benchmarking.matrix import run_matrix
    from qbalance.dataset import save_dataset

    if addon_available:
        pytest.importorskip("qiskit_addon_cutting")
    else:
        monkeypatch.setitem(sys.modules, "qiskit_addon_cutting", None)
    circuit = QuantumCircuit(1, 2, name="narrow_dynamic")
    circuit.x(0)
    circuit.measure(0, 0)
    circuit.reset(0)
    circuit.measure(0, 1)

    source = tmp_path / "dataset"
    save_dataset(source, [circuit])
    result = run_matrix(
        source,
        ["aer:simulator"],
        [StrategySpec(cutting=True, max_subcircuit_qubits=1)],
        tmp_path / "matrix.json",
        execute=True,
        shots=8,
    )
    metrics = json.loads(result.read_text(encoding="utf-8"))["results"][0]["metrics"]
    assert "cutting_error" not in metrics
    assert metrics["cut_count"] == 0
    assert metrics["counts"] == {"01": 8}


def test_cut_partitions_use_independent_reproducible_samples():
    pytest.importorskip("qiskit_addon_cutting")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    from qbalance.cutting import prepare_cutting_experiment, run_cutting_experiment

    circuit = QuantumCircuit(2, 2)
    circuit.h([0, 1])
    circuit.measure([0, 1], [0, 1])
    experiment = prepare_cutting_experiment(circuit, max_subcircuit_qubits=1)
    simulator = aer.AerSimulator()

    def sample(seed):
        return run_cutting_experiment(
            experiment, experiment.subexperiments, simulator, shots=1, seed=seed
        )

    # Independent |+> qubits have zero parity on average. Restarting the same
    # simulator seed in both partitions produces identical bits for every seed.
    assert {sample(seed) for seed in range(20)} == {-1.0, 1.0}
    assert sample(0) == sample(0)
    boundary_seed = (1 << 63) - 1
    assert sample(boundary_seed) == sample(boundary_seed)


def test_cutting_backend_without_a_simulator_seed():
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit import QuantumCircuit
    from qiskit.providers.basic_provider import BasicSimulator

    from qbalance.cutting import prepare_cutting_experiment, run_cutting_experiment

    class UnseededBackend(BasicSimulator):
        def run(self, circuits, *, shots, memory):
            return super().run(circuits, shots=shots, memory=memory)

    circuit = QuantumCircuit(2, 2)
    circuit.x([0, 1])
    circuit.measure([0, 1], [0, 1])
    experiment = prepare_cutting_experiment(circuit, max_subcircuit_qubits=1)
    backend = UnseededBackend()
    assert (
        run_cutting_experiment(
            experiment, experiment.subexperiments, backend, shots=4, seed=1
        )
        == 1.0
    )
    assert "run" not in vars(backend)


def test_mthree_preserves_a_classically_stored_bit():
    pytest.importorskip("mthree")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(1, 2)
    circuit.store(circuit.clbits[1], True)
    circuit.x(0)
    circuit.measure(0, 0)
    result = run_ensemble(
        aer.AerSimulator(), [circuit], {}, shots=8, seed=0, mthree=True
    )
    assert result.counts == {"11": 8}
    assert result.mthree_error is None
    assert result.mthree_probs == {"11": 1.0}


@pytest.mark.parametrize("nested", [False, True])
def test_static_indexed_store_keeps_independent_readouts_mitigatable(nested):
    pytest.importorskip("mthree")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr

    circuit = QuantumCircuit(1, 2)
    circuit.x(0)
    circuit.measure(0, 0)
    if nested:
        with circuit.for_loop(range(1)):
            circuit.store(expr.index(circuit.cregs[0], 1), True)
    else:
        circuit.store(expr.index(circuit.cregs[0], 1), True)
    original = circuit.copy()

    result = run_ensemble(
        aer.AerSimulator(),
        [circuit],
        {},
        shots=8,
        seed=0,
        mthree=True,
        zne_factors=() if nested else (1, 3),
    )
    assert result.counts == {"11": 8}
    assert result.parity_clbits == (0,)
    assert result.mthree_error is None
    assert result.mthree_probs == {"11": 1.0}
    if not nested:
        assert result.zne_error is None
        assert result.zne_probs == {"11": 1.0}
    assert circuit == original


@pytest.mark.parametrize("expression", ["bit", "indexed_bit", "register"])
def test_double_negation_preserves_the_measured_output(expression):
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr

    from qbalance.utils import measurement_mitigation_layout

    aer = pytest.importorskip("qiskit_aer")
    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.measure([0, 1], [0, 1])
    if expression == "register":
        destination = circuit.cregs[0]
        complement = expr.bit_not
    else:
        destination = (
            expr.index(circuit.cregs[0], 0)
            if expression == "indexed_bit"
            else circuit.clbits[0]
        )
        complement = expr.logic_not
    circuit.store(destination, complement(complement(destination)))

    result = run_ensemble(
        aer.AerSimulator(), [circuit], {}, shots=8, seed=0, zne_factors=(1, 3)
    )

    assert result.counts == {"01": 8}
    assert result.parity_clbits is None
    assert result.parity_error is None
    assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == -1.0
    assert measurement_mitigation_layout(circuit) == ([0, 1], [0, 1])
    assert result.zne_error is None
    assert result.zne_probs == {"01": 1.0}


def test_static_indexed_store_overwrites_only_the_addressed_measurement():
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr

    from qbalance.utils import measured_output_clbits, measurement_mitigation_layout

    circuit = QuantumCircuit(2, 2)
    circuit.measure([0, 1], [0, 1])
    circuit.store(expr.index(circuit.cregs[0], 1), True)
    assert measured_output_clbits(circuit) == (0,)
    with pytest.raises(ValueError, match=r"classical bits \[1\]"):
        measurement_mitigation_layout(circuit)
    with pytest.raises(ValueError, match="all measurements are terminal"):
        fold_global(circuit, 3)


@pytest.mark.parametrize("final_measurement", [False, True])
def test_parity_resolves_a_branch_controlled_by_initial_classical_memory(
    final_measurement,
):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(1, 3)
    circuit.x(0)
    with circuit.if_test((circuit.clbits[0], 0)) as otherwise:
        circuit.store(circuit.clbits[1], True)
    with otherwise:
        circuit.measure(0, 1)
    if final_measurement:
        circuit.measure(0, 2)

    result = run_ensemble(aer.AerSimulator(), [circuit], {}, shots=8, seed=0)

    assert result.counts == ({"110": 8} if final_measurement else {"010": 8})
    assert result.parity_error is None
    assert result.parity_clbits == ((2,) if final_measurement else ())
    assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == (
        -1.0 if final_measurement else 1.0
    )


@pytest.mark.parametrize(
    "expression, expected", [("literal", "111"), ("nested", "011")]
)
def test_static_indexed_store_reads_only_the_addressed_bit(expression, expected):
    pytest.importorskip("mthree")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr, types

    circuit = QuantumCircuit(1, 3)
    circuit.x(0)
    circuit.measure(0, 0)
    circuit.store(circuit.clbits[1], True)
    value = expr.index(circuit.cregs[0], 1)
    if expression == "nested":
        value = expr.equal(expr.cast(expr.logic_not(value), types.Uint(2)), 1)
    circuit.store(circuit.clbits[2], value)

    result = run_ensemble(
        aer.AerSimulator(),
        [circuit],
        {},
        shots=8,
        seed=0,
        mthree=True,
        zne_factors=(1, 3),
    )
    assert result.counts == {expected: 8}
    assert result.parity_clbits == (0,)
    assert result.mthree_error is None
    assert result.mthree_probs == {expected: 1.0}
    assert result.zne_error is None
    assert result.zne_probs == {expected: 1.0}


def test_static_indexed_readout_feedforward_is_still_detected():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr

    circuit = QuantumCircuit(1, 2)
    circuit.x(0)
    circuit.measure(0, 0)
    circuit.store(circuit.clbits[1], expr.index(circuit.cregs[0], 0))
    result = run_ensemble(
        aer.AerSimulator(),
        [circuit],
        {},
        shots=8,
        seed=0,
        mthree=True,
        zne_factors=(1, 3),
    )
    assert result.counts == {"11": 8}
    assert result.mthree_probs is None
    assert "measurement feedback" in result.mthree_error
    assert result.zne_probs is None
    assert "all measurements are terminal" in result.zne_error


def test_mthree_calibrates_the_active_generic_simulator_readout_model():
    pytest.importorskip("mthree")
    pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.providers.fake_provider import GenericBackendV2
    from qiskit_aer.noise import NoiseModel, ReadoutError

    backend = GenericBackendV2(2, seed=0)
    circuit = QuantumCircuit(2, 1)
    circuit.measure(0, 0)
    # GenericBackendV2 lazily installs its default model on first execution.
    backend.run(circuit, shots=1, seed_simulator=0).result()
    noise_model = NoiseModel()
    noise_model.add_readout_error(ReadoutError([[0.65, 0.35], [0.35, 0.65]]), [0])
    backend.set_options(noise_model=noise_model)

    result = run_ensemble(backend, [circuit], {}, shots=30_000, seed=2, mthree=True)
    assert result.counts["0"] / 30_000 == pytest.approx(0.65, abs=0.03)
    assert result.mthree_error is None
    assert result.mthree_probs["0"] > 0.97
    assert backend.options.noise_model is noise_model


@pytest.mark.parametrize("backend_kind", ["generic", "aer"])
def test_mthree_calibrates_on_a_native_basis_without_x(backend_kind):
    pytest.importorskip("mthree")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit, transpile
    from qiskit.providers.fake_provider import GenericBackendV2
    from qiskit_aer.noise import NoiseModel, ReadoutError

    generic = GenericBackendV2(3, basis_gates=["rz", "sx", "cx"], seed=0)
    backend = (
        generic if backend_kind == "generic" else aer.AerSimulator.from_backend(generic)
    )
    circuit = QuantumCircuit(3, 1)
    circuit.x(2)
    circuit.measure(2, 0)
    compiled = transpile(circuit, backend=backend, optimization_level=0)
    assert "x" not in compiled.count_ops()
    backend.run(compiled, shots=1, seed_simulator=0).result()
    noise_model = NoiseModel()
    noise_model.add_readout_error(ReadoutError([[0.7, 0.3], [0.3, 0.7]]), [2])
    backend.set_options(noise_model=noise_model)

    result = run_ensemble(backend, [compiled], {}, shots=30_000, seed=2, mthree=True)
    assert result.counts["1"] / 30_000 == pytest.approx(0.7, abs=0.03)
    assert result.mthree_error is None
    assert result.mthree_probs["1"] > 0.97
    assert backend.options.noise_model is noise_model


@pytest.mark.parametrize("method", ["automatic", "stabilizer"])
def test_mthree_calibrates_when_aer_filters_native_x_from_its_runtime_basis(method):
    pytest.importorskip("mthree")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Measure
    from qiskit.circuit.library import SXGate, XGate
    from qiskit.transpiler import Target
    from qiskit_aer.noise import NoiseModel, ReadoutError

    target = Target(num_qubits=2)
    for gate in (XGate(), SXGate(), Measure()):
        target.add_instruction(gate, {(0,): None, (1,): None})
    noise = NoiseModel(basis_gates=["sx"])
    noise.add_readout_error(ReadoutError([[0.8, 0.2], [0.3, 0.7]]), [1])
    backend = aer.AerSimulator(
        target=target, method=method, noise_model=noise, max_parallel_threads=1
    )
    basis = backend.configuration().basis_gates
    assert "x" in target.operation_names and "x" not in basis
    circuit = QuantumCircuit(2, 1)
    circuit.sx(1)
    circuit.sx(1)
    circuit.measure(1, 0)

    result = run_ensemble(backend, [circuit], {}, shots=15_000, seed=8, mthree=True)

    assert result.counts["1"] / 15_000 == pytest.approx(0.7, abs=0.03)
    assert result.mthree_error is None
    assert result.mthree_probs["1"] > 0.97
    assert backend.options.noise_model is noise
    assert backend.configuration().basis_gates == basis


def test_mthree_calibration_representation_keeps_x_noise_outside_aer_basis():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Measure
    from qiskit.circuit.library import SXGate, XGate
    from qiskit.transpiler import Target
    from qiskit_aer.noise import NoiseModel, pauli_error

    from qbalance.mitigation.mthree import _calibration_system

    target = Target(num_qubits=1)
    for gate in (XGate(), SXGate(), Measure()):
        target.add_instruction(gate, {(0,): None})
    noise = NoiseModel(basis_gates=["sx"])
    noise.add_quantum_error(pauli_error([("X", 1.0)]), "x", [0])
    backend = aer.AerSimulator(target=target, noise_model=noise, max_parallel_threads=1)
    backend.set_options(basis_gates=["sx"])
    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.measure(0, 0)

    calibration = _calibration_system(backend, seed=11)
    result = calibration.run([circuit], shots=8).result()

    assert result.get_counts() == {"0": 8}
    assert circuit.count_ops() == {"x": 1, "measure": 1}
    assert "x" not in backend.configuration().basis_gates


def test_mthree_calibrates_on_the_measured_qubits_native_basis():
    pytest.importorskip("mthree")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Gate, Measure, Parameter
    from qiskit.circuit.library import RZGate, SXGate, XGate
    from qiskit.transpiler import Target
    from qiskit_aer.noise import NoiseModel, ReadoutError

    target = Target(num_qubits=2)
    target.add_instruction(XGate(), {(0,): None})
    target.add_instruction(SXGate(), {(1,): None})
    target.add_instruction(RZGate(Parameter("angle")), {(0,): None, (1,): None})
    target.add_instruction(Measure(), {(0,): None, (1,): None})

    class SparseSimulator(aer.AerSimulator):
        @property
        def target(self):
            return target

        def run(self, circuits, **kwargs):
            for circuit in circuits if isinstance(circuits, list) else [circuits]:
                for entry in circuit.data:
                    gate = entry.operation
                    if isinstance(gate, Gate):
                        qubits = tuple(
                            circuit.find_bit(bit).index for bit in entry.qubits
                        )
                        if not target.instruction_supported(
                            operation_name=gate.name,
                            qargs=qubits,
                            parameters=gate.params,
                        ):
                            raise ValueError(
                                f"unsupported calibration {gate.name} on {qubits}"
                            )
            return super().run(circuits, **kwargs)

    backend = SparseSimulator()
    noise_model = NoiseModel(basis_gates=["x", "sx", "rz"])
    noise_model.add_readout_error(ReadoutError([[0.7, 0.3], [0.3, 0.7]]), [1])
    backend.set_options(noise_model=noise_model)
    assert "x" in backend.configuration().basis_gates
    circuit = QuantumCircuit(2, 1)
    circuit.sx(1)
    circuit.sx(1)
    circuit.measure(1, 0)

    result = run_ensemble(backend, [circuit], {}, shots=30_000, seed=2, mthree=True)

    assert result.counts["1"] / 30_000 == pytest.approx(0.7, abs=0.03)
    assert result.mthree_error is None
    assert result.mthree_probs["1"] > 0.97


@pytest.mark.parametrize(
    ("native_name", "conflicting_x"),
    [
        pytest.param("drive_x", False, id="drive_x_only"),
        pytest.param("drive_x", True, id="drive_x_with_conflict"),
        pytest.param("rx_pi", False, id="rx_pi"),
        pytest.param("rx_pi_2", False, id="rx_pi_2"),
    ],
)
def test_mthree_calibrates_with_the_target_registration_for_x(
    native_name, conflicting_x
):
    from math import pi

    pytest.importorskip("mthree")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Measure
    from qiskit.circuit.library import HGate, RXGate, SXGate, XGate
    from qiskit.providers.basic_provider import BasicSimulator
    from qiskit.transpiler import Target

    from qbalance import StrategySpec
    from qbalance.transpile.pipeline import compile_ensemble

    physical_qubit = 0 if native_name == "drive_x" else 1
    qubits = (physical_qubit,)
    target = Target(num_qubits=physical_qubit + 1)
    target.add_instruction(HGate(), {qubits: None})
    if native_name == "drive_x":
        if conflicting_x:
            target.add_instruction(SXGate(), {qubits: None}, name="x")
        target.add_instruction(XGate(), {qubits: None}, name=native_name)
    else:
        target.add_instruction(XGate(), {(0,): None})
        native_angle = pi if native_name == "rx_pi" else pi / 2
        target.add_instruction(RXGate(native_angle), {qubits: None}, name=native_name)
    target.add_instruction(Measure(), {(i,): None for i in range(target.num_qubits)})
    simulator = BasicSimulator()
    submitted_gates = []

    class TargetDispatchSimulator(BasicSimulator):
        def configuration(self):
            return SimpleNamespace(
                num_qubits=target.num_qubits, max_shots=10_000, simulator=True
            )

        def run(self, run_input, *, shots, seed_simulator=None, **options):
            physical = []
            for circuit in run_input if isinstance(run_input, list) else [run_input]:
                dispatched = circuit.copy_empty_like()
                for entry in circuit.data:
                    name = entry.operation.name
                    physical_qubits = tuple(
                        circuit.find_bit(bit).index for bit in entry.qubits
                    )
                    if name == "barrier":
                        operation = entry.operation
                    else:
                        if not self.target.instruction_supported(
                            operation_name=name, qargs=physical_qubits
                        ) or not self.target.instruction_supported(
                            operation_name=name,
                            qargs=physical_qubits,
                            parameters=entry.operation.params,
                        ):
                            raise ValueError(
                                f"Unsupported {name!r} on {physical_qubits}"
                            )
                        operation = self.target.operation_from_name(name)
                    if name not in {"barrier", "measure"}:
                        submitted_gates.append((name, physical_qubits))
                    dispatched.append(operation, entry.qubits, entry.clbits)
                physical.append(dispatched)
            return simulator.run(physical, shots=shots, seed_simulator=seed_simulator)

    backend = TargetDispatchSimulator(target=target)
    circuit = QuantumCircuit(target.num_qubits, 1)
    circuit.h(physical_qubit)
    circuit.measure(physical_qubit, 0)
    instances, metrics = compile_ensemble(
        circuit, backend, StrategySpec(optimization_level=0, mthree=True)
    )
    shots = 256
    result = run_ensemble(backend, instances, metrics, shots=shots, seed=7, mthree=True)

    assert set(result.counts) == {"0", "1"}
    assert sum(result.counts.values()) == shots
    assert result.mthree_error is None
    # On an ideal channel, a calibration using X leaves the observed distribution intact.
    assert result.mthree_probs == pytest.approx(
        {outcome: count / shots for outcome, count in result.counts.items()}
    )
    pulse_count = 2 if native_name == "rx_pi_2" else 1
    assert submitted_gates == [("h", qubits)] + [(native_name, qubits)] * pulse_count


def test_aer_executes_and_mthree_calibrates_a_fixed_rotation_alias(monkeypatch):
    from math import pi

    pytest.importorskip("mthree")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Measure
    from qiskit.circuit.library import RXGate
    from qiskit.transpiler import Target
    from qiskit_aer.noise import NoiseModel, ReadoutError

    from qbalance.execution.runner import run_counts
    from qbalance.transpile._target_operations import make_target_alias_gate

    pulse = RXGate(pi)
    target = Target(num_qubits=1)
    target.add_instruction(pulse, {(0,): None}, name="rx_pi")
    target.add_instruction(Measure(), {(0,): None})
    noise = NoiseModel(basis_gates=["rx"])
    noise.add_all_qubit_readout_error(ReadoutError([[0.93, 0.07], [0.2, 0.8]]))
    backend = aer.AerSimulator(target=target, noise_model=noise, max_parallel_threads=1)
    run = aer.AerSimulator.run
    submitted_gates = []

    def record_run(self, run_input, **kwargs):
        if self is backend:
            circuits = run_input if isinstance(run_input, list) else [run_input]
            submitted_gates.extend(
                entry.operation.name
                for instance in circuits
                for entry in instance.data
                if entry.operation.name not in {"barrier", "measure"}
            )
        return run(self, run_input, **kwargs)

    monkeypatch.setattr(aer.AerSimulator, "run", record_run)
    circuit = QuantumCircuit(1, 1)
    circuit.append(make_target_alias_gate("rx_pi", pulse), [0])
    circuit.measure(0, 0)
    original = circuit.copy()

    shots, seed = 4_000, 21
    counts = run_counts(backend, circuit, shots=shots, seed_simulator=seed)
    result = run_ensemble(backend, [circuit], {}, shots=shots, seed=seed, mthree=True)

    assert counts["1"] / shots == pytest.approx(0.8, abs=0.04)
    assert result.counts == counts
    assert result.mthree_error is None
    assert result.mthree_probs["1"] > 0.98
    assert submitted_gates == ["rx", "rx", "rx"]
    assert circuit == original
    assert circuit.count_ops() == {"rx_pi": 1, "measure": 1}
    assert set(backend.target.operation_names) == {"rx_pi", "measure"}


@pytest.mark.parametrize(
    ("label", "outcome"), [(None, "0"), ("", "0"), ("caller_label", "1")]
)
@pytest.mark.parametrize("native_name", ["rx_pi", "drive_x", "precise_u"])
def test_aer_readout_pulse_alias_retains_its_noise_binding(native_name, label, outcome):
    from math import pi

    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Measure
    from qiskit.circuit.library import RXGate, UGate, XGate
    from qiskit.transpiler import Target
    from qiskit_aer.noise import NoiseModel, pauli_error

    from qbalance.execution.runner import run_counts
    from qbalance.transpile._target_operations import make_target_alias_gate

    pulse = {
        "rx_pi": RXGate(pi),
        "drive_x": XGate(),
        "precise_u": UGate(pi, -pi / 2, pi / 2),
    }[native_name]
    target = Target(num_qubits=2)
    target.add_instruction(pulse, {(1,): None}, name=native_name)
    target.add_instruction(Measure(), {(1,): None})
    noise = NoiseModel(basis_gates=[pulse.name])
    noise.add_quantum_error(pauli_error([("X", 1.0)]), native_name, [1])
    backend = aer.AerSimulator(target=target, noise_model=noise, max_parallel_threads=1)
    circuit = QuantumCircuit(2, 1)
    alias = make_target_alias_gate(native_name, pulse)
    alias.label = label
    circuit.append(alias, [1])
    circuit.measure(1, 0)
    original = circuit.copy()

    assert run_counts(backend, circuit, shots=8, seed_simulator=0) == {outcome: 8}
    assert circuit == original
    assert circuit.data[0].operation.name == native_name
    assert circuit.data[0].operation.label == label


@pytest.mark.parametrize(
    ("caller", "registration", "noise_label", "outcome"),
    [
        (None, None, None, "1"),
        (None, None, "calibrated_unitary", "0"),
        (None, "target_label", "target_label", "0"),
        ("caller_label", "target_label", "target_label", "1"),
        ("caller_label", "target_label", "caller_label", "0"),
    ],
)
def test_aer_dispatches_a_renamed_typed_unitary(
    caller, registration, noise_label, outcome
):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Measure
    from qiskit.circuit.library import UnitaryGate, XGate
    from qiskit.transpiler import Target
    from qiskit_aer.noise import NoiseModel, pauli_error

    from qbalance.execution.runner import run_counts

    name = "calibrated_unitary"
    target = Target(num_qubits=2)
    target.add_instruction(
        UnitaryGate(XGate(), label=registration).copy(name), {(1,): None}
    )
    target.add_instruction(Measure(), {(1,): None})
    noise = NoiseModel(basis_gates=["unitary"])
    if noise_label is not None:
        noise.add_quantum_error(pauli_error([("X", 1.0)]), noise_label, [1])
    backend = aer.AerSimulator(target=target, noise_model=noise, max_parallel_threads=1)
    circuit = QuantumCircuit(2, 1)
    circuit.append(UnitaryGate(XGate(), label=caller).copy(name), [1])
    circuit.measure(1, 0)

    assert run_counts(backend, circuit, shots=8, seed_simulator=0) == {outcome: 8}
    assert circuit.data[0].operation.name == name
    assert circuit.data[0].operation.label == caller
    assert target.operation_from_name(name).label == registration


@pytest.mark.parametrize("mismatch", ["matrix", "wire"])
def test_aer_checks_the_registration_before_lowering_a_renamed_unitary(mismatch):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Measure
    from qiskit.circuit.library import UnitaryGate, XGate, ZGate
    from qiskit.transpiler import Target

    from qbalance.execution.runner import run_counts

    name = "calibrated_unitary"
    target = Target(num_qubits=2)
    target.add_instruction(UnitaryGate(XGate()).copy(name), {(1,): None})
    target.add_instruction(Measure(), {(0,): None, (1,): None})
    backend = aer.AerSimulator(target=target, max_parallel_threads=1)
    circuit = QuantumCircuit(2, 1)
    wire = 0 if mismatch == "wire" else 1
    gate = ZGate() if mismatch == "matrix" else XGate()
    circuit.append(UnitaryGate(gate).copy(name), [wire])
    circuit.measure(wire, 0)

    with pytest.raises(aer.AerError, match=f"unknown instruction: {name}"):
        run_counts(backend, circuit, shots=8, seed_simulator=0)


@pytest.mark.parametrize("aliased", [False, True], ids=["native", "alias"])
@pytest.mark.parametrize(
    ("kind", "ideal", "with_pulse_noise"),
    [
        ("linear", "11", "10"),
        ("permutation", "10", "11"),
        ("controlled", "11", "10"),
        ("isometry", "1", "0"),
        ("hamiltonian", "1", "0"),
    ],
)
def test_aer_dispatches_exact_array_pulses(kind, ideal, with_pulse_noise, aliased):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Measure
    from qiskit.circuit.library import (
        HamiltonianGate,
        Isometry,
        LinearFunction,
        PermutationGate,
        UnitaryGate,
        XGate,
    )
    from qiskit.transpiler import Target
    from qiskit_aer.noise import NoiseModel, pauli_error

    from qbalance.execution.runner import run_counts

    pulse = {
        "linear": LinearFunction([[1, 0], [1, 1]]),
        "permutation": PermutationGate([1, 0]),
        "controlled": UnitaryGate(XGate()).control(1, annotated=False),
        "isometry": Isometry(np.asarray([0, 1]), 0, 0),
        "hamiltonian": HamiltonianGate(XGate().to_matrix(), np.pi / 2),
    }[kind]
    wires = tuple(range(2, 2 - pulse.num_qubits, -1))
    name = "calibrated_array" if aliased else pulse.name
    target = Target(num_qubits=3)
    target.add_instruction(XGate(), {(wire,): None for wire in wires})
    target.add_instruction(Measure(), {(wire,): None for wire in wires})
    target.add_instruction(pulse, {wires: None}, name=name)
    noise = NoiseModel(basis_gates=["x", "unitary"])
    noise.add_quantum_error(
        pauli_error([("I" * (len(wires) - 1) + "X", 1.0)]),
        name if aliased else "unitary",
        wires,
    )
    backend = aer.AerSimulator(target=target, noise_model=noise, max_parallel_threads=1)
    circuit = QuantumCircuit(target.num_qubits, len(wires))
    if len(wires) == 2:
        circuit.x(wires[0])
    pulse_index = len(circuit.data)
    circuit.append(pulse.copy(name), wires)
    circuit.measure(wires, range(len(wires)))

    expected = with_pulse_noise if aliased else ideal
    assert run_counts(backend, circuit, shots=8, seed_simulator=0) == {expected: 8}
    entry = circuit.data[pulse_index]
    assert entry.operation.name == name
    assert entry.qubits == tuple(circuit.qubits[wire] for wire in wires)


def test_aer_checks_dense_array_pulse_memory_before_conversion():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Measure
    from qiskit.circuit.library import PermutationGate
    from qiskit.transpiler import Target

    from qbalance.execution.runner import run_counts

    wires = tuple(range(9))
    pulse = PermutationGate(list(reversed(wires)))
    target = Target(num_qubits=len(wires))
    target.add_instruction(pulse, {wires: None})
    target.add_instruction(Measure(), {(0,): None})
    backend = aer.AerSimulator(target=target, max_memory_mb=1, max_parallel_threads=1)
    circuit = QuantumCircuit(len(wires), 1)
    circuit.append(pulse, wires)
    circuit.measure(0, 0)

    with pytest.raises(ValueError, match="simulator memory limit"):
        run_counts(backend, circuit, shots=8, seed_simulator=0)


def test_aer_dispatches_a_swap_alias_with_its_ordered_noise_binding():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Measure
    from qiskit.circuit.library import SwapGate, XGate
    from qiskit.transpiler import Target
    from qiskit_aer.noise import NoiseModel, pauli_error

    from qbalance.execution.runner import run_counts
    from qbalance.mitigation import fold_global_for_backend
    from qbalance.transpile._target_operations import make_target_alias_gate

    gate = SwapGate()
    target = Target(num_qubits=2)
    target.add_instruction(gate, {(1, 0): None}, name="routed_swap")
    target.add_instruction(XGate(), {(0,): None})
    target.add_instruction(Measure(), {(0,): None, (1,): None})
    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.append(make_target_alias_gate("routed_swap", gate), [1, 0])
    circuit.measure(range(2), range(2))
    original = circuit.copy()

    for noise_qubits, expected in [([1, 0], "00"), ([0, 1], "10")]:
        noise = NoiseModel(basis_gates=["x", "swap"])
        noise.add_quantum_error(pauli_error([("IX", 1.0)]), "routed_swap", noise_qubits)
        backend = aer.AerSimulator(
            target=target, noise_model=noise, max_parallel_threads=1
        )
        assert run_counts(backend, circuit, shots=8, seed_simulator=0) == {expected: 8}

    assert circuit == original
    assert circuit.data[1].operation.name == "routed_swap"

    folded = fold_global_for_backend(circuit, SimpleNamespace(target=target), 3)
    swaps = [
        (
            entry.operation.name,
            tuple(folded.find_bit(bit).index for bit in entry.qubits),
        )
        for entry in folded.data
        if entry.operation.num_qubits == 2
    ]
    assert swaps == [("routed_swap", (1, 0))] * 3


@pytest.mark.parametrize(
    ("control_state", "clean", "noisy"), [(0, "01", "00"), (1, "11", "10")]
)
def test_aer_dispatches_a_cx_alias_with_its_ordered_noise_binding(
    control_state, clean, noisy
):
    from io import BytesIO

    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit, qpy
    from qiskit.circuit import Measure
    from qiskit.circuit.library import CXGate, XGate
    from qiskit.transpiler import Target
    from qiskit_aer.noise import NoiseModel, pauli_error

    from qbalance.execution.runner import run_counts
    from qbalance.mitigation import fold_global_for_backend
    from qbalance.transpile._target_operations import make_target_alias_gate

    gate = CXGate(ctrl_state=control_state)
    target = Target(num_qubits=2)
    target.add_instruction(gate, {(1, 0): None}, name="bridge_cx")
    target.add_instruction(XGate(), {(1,): None})
    target.add_instruction(Measure(), {(0,): None, (1,): None})
    circuit = QuantumCircuit(2, 2)
    if control_state:
        circuit.x(1)
    circuit.append(make_target_alias_gate("bridge_cx", gate), [1, 0])
    circuit.measure(range(2), range(2))
    original = circuit.copy()

    for noise_qubits, expected in [([1, 0], noisy), ([0, 1], clean), (None, noisy)]:
        noise = NoiseModel(basis_gates=["x", "cx"])
        error = pauli_error([("XI", 1.0)])
        if noise_qubits is None:
            noise.add_all_qubit_quantum_error(error, "bridge_cx")
        else:
            noise.add_quantum_error(error, "bridge_cx", noise_qubits)
        backend = aer.AerSimulator(
            target=target,
            noise_model=noise,
            method="stabilizer",
            max_parallel_threads=1,
        )
        assert run_counts(backend, circuit, shots=8, seed_simulator=0) == {expected: 8}

    assert circuit == original
    folded = fold_global_for_backend(circuit, SimpleNamespace(target=target), 3)
    entanglers = [entry for entry in folded.data if entry.operation.num_qubits == 2]
    assert [entry.operation.name for entry in entanglers] == ["bridge_cx"] * 3
    assert all(
        entry.qubits == (folded.qubits[1], folded.qubits[0]) for entry in entanglers
    )

    labelled = QuantumCircuit(2)
    labelled.append(
        make_target_alias_gate(
            "bridge_cx", CXGate(label="author", ctrl_state=control_state)
        ),
        [1, 0],
    )
    with BytesIO() as stream:
        qpy.dump(labelled, stream)
        stream.seek(0)
        (restored,) = qpy.load(stream)
    (entry,) = restored.data
    assert entry.operation.name == "bridge_cx"
    assert entry.operation.label == "author"
    assert entry.qubits == (restored.qubits[1], restored.qubits[0])
    assert entry.operation.definition.data[0].operation.ctrl_state == control_state


@pytest.mark.parametrize("registration", ["cx_o0", "bridge_cx", "cx"])
@pytest.mark.parametrize("local", [False, True])
def test_aer_applies_open_cx_noise_after_the_full_gate(registration, local):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Measure
    from qiskit.circuit.library import CXGate, XGate
    from qiskit.transpiler import Target
    from qiskit_aer.noise import NoiseModel, amplitude_damping_error, pauli_error

    from qbalance.execution.runner import run_counts
    from qbalance.transpile._target_operations import make_target_alias_gate

    gate = CXGate(ctrl_state=0)
    target = Target(num_qubits=2)
    target.add_instruction(gate, {(0, 1): None}, name=registration)
    target.add_instruction(XGate(), {(0,): None, (1,): None})
    target.add_instruction(Measure(), {(0,): None, (1,): None})
    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.append(
        (
            gate
            if registration in {gate.name, "cx"}
            else make_target_alias_gate(registration, gate)
        ),
        [0, 1],
    )
    circuit.measure(range(2), range(2))
    original = circuit.copy()

    noise = NoiseModel(basis_gates=["x", "cx"])
    error = pauli_error([("I", 1.0)]).tensor(amplitude_damping_error(1.0))
    if local:
        noise.add_quantum_error(error, registration, [0, 1])
    else:
        noise.add_all_qubit_quantum_error(error, registration)
    noise.add_quantum_error(pauli_error([("X", 1.0)]), "x", [1])
    backend = aer.AerSimulator(target=target, noise_model=noise, max_parallel_threads=1)

    # The open gate leaves |01> unchanged. Its own error then relaxes the
    # control to zero, and the synthetic target correction has no X noise.
    assert run_counts(backend, circuit, shots=8, seed_simulator=0) == {"00": 8}
    assert circuit == original


@pytest.mark.parametrize("alias", [False, True])
@pytest.mark.parametrize("closed_name", ["cx", "cy", "cz"])
def test_aer_open_control_uses_exact_unitary_when_correction_is_outside_basis(
    alias, closed_name
):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Measure
    from qiskit.circuit.library import CXGate, CYGate, CZGate, XGate
    from qiskit.transpiler import Target
    from qiskit_aer.noise import NoiseModel, amplitude_damping_error, pauli_error

    from qbalance.execution.runner import run_counts
    from qbalance.transpile._target_operations import make_target_alias_gate

    gate_type = {"cx": CXGate, "cy": CYGate, "cz": CZGate}[closed_name]
    gate = gate_type(ctrl_state=0)
    name = "open_drive" if alias else gate.name
    target = Target(num_qubits=2)
    target.add_instruction(gate, {(0, 1): None}, name=name)
    target.add_instruction(Measure(), {(0,): None, (1,): None})
    error = pauli_error([("I", 1.0)]).tensor(amplitude_damping_error(1.0))
    noise = NoiseModel(basis_gates=[closed_name])
    noise.add_quantum_error(error, name, [0, 1])
    simulator = aer.AerSimulator(
        target=target, noise_model=noise, max_parallel_threads=1
    )

    circuit = QuantumCircuit(2, 2)
    circuit.unitary(XGate().to_matrix(), [0])
    circuit.append(make_target_alias_gate(name, gate) if alias else gate, [0, 1])
    circuit.measure([0, 1], [0, 1])

    # With the control high, the open gate leaves the target at zero.
    # Relaxation then brings the control to zero as well.
    assert run_counts(simulator, circuit, shots=8, seed_simulator=0) == {"00": 8}


@pytest.mark.parametrize("alias", [False, True])
def test_aer_does_not_apply_x_noise_to_internal_open_cx_corrections(alias):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Measure
    from qiskit.circuit.library import CXGate
    from qiskit.transpiler import Target
    from qiskit_aer.noise import NoiseModel, pauli_error

    from qbalance.execution.runner import run_counts
    from qbalance.transpile._target_operations import make_target_alias_gate

    gate = CXGate(ctrl_state=0)
    name = "open_drive" if alias else gate.name
    target = Target(num_qubits=2)
    target.add_instruction(gate, {(0, 1): None}, name=name)
    target.add_instruction(Measure(), {(0,): None, (1,): None})
    noise = NoiseModel(basis_gates=["x", "cx"])
    noise.add_all_qubit_quantum_error(pauli_error([("X", 1.0)]), "x")
    simulator = aer.AerSimulator(
        target=target, noise_model=noise, max_parallel_threads=1
    )

    circuit = QuantumCircuit(2, 2)
    circuit.append(make_target_alias_gate(name, gate) if alias else gate, [0, 1])
    circuit.measure([0, 1], [0, 1])

    assert run_counts(simulator, circuit, shots=8, seed_simulator=0) == {"10": 8}


@pytest.mark.parametrize("closed_name", ["cy", "cz"])
def test_aer_open_control_pauli_accepts_native_stabilizer_execution(closed_name):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Measure
    from qiskit.circuit.library import CYGate, CZGate, XGate
    from qiskit.transpiler import Target
    from qiskit_aer.noise import NoiseModel, pauli_error, reset_error

    from qbalance.execution.runner import run_counts

    gate_type = {"cy": CYGate, "cz": CZGate}[closed_name]
    gate = gate_type(ctrl_state=0)
    target = Target(num_qubits=2)
    target.add_instruction(gate, {(0, 1): None})
    target.add_instruction(XGate(), {(0,): None})
    target.add_instruction(Measure(), {(0,): None, (1,): None})
    error = pauli_error([("I", 1.0)]).tensor(reset_error(1.0))
    noise = NoiseModel(basis_gates=["x", closed_name[1], closed_name])
    noise.add_quantum_error(error, gate.name, [0, 1])
    simulator = aer.AerSimulator(
        target=target, noise_model=noise, method="stabilizer", max_parallel_threads=1
    )

    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.append(gate, [0, 1])
    circuit.measure([0, 1], [0, 1])

    assert run_counts(simulator, circuit, shots=8, seed_simulator=0) == {"00": 8}


@pytest.mark.parametrize("gate_name", ["cz", "ecr", "iswap", "rz"])
def test_aer_runs_exact_target_aliases_and_preserves_their_noise(gate_name):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Measure
    from qiskit.circuit.library import (
        CZGate,
        ECRGate,
        RZGate,
        UnitaryGate,
        XGate,
        iSwapGate,
    )
    from qiskit.quantum_info import Operator
    from qiskit.transpiler import Target
    from qiskit_aer.noise import NoiseModel, QuantumError

    from qbalance.execution.runner import run_counts
    from qbalance.transpile._target_operations import make_target_alias_gate

    gate = {"cz": CZGate(), "ecr": ECRGate(), "iswap": iSwapGate(), "rz": RZGate(0.3)}[
        gate_name
    ]
    width = gate.num_qubits
    qubits = tuple(range(width))
    name = "calibrated_gate"
    target = Target(num_qubits=width)
    target.add_instruction(gate, {qubits: None}, name=name)
    target.add_instruction(XGate(), {(qubit,): None for qubit in qubits})
    target.add_instruction(Measure(), {(qubit,): None for qubit in qubits})

    program = QuantumCircuit(width, width)
    program.x(0)
    program.append(make_target_alias_gate(name, gate), qubits)
    clean_program = program.copy()
    clean_program.append(UnitaryGate(Operator(gate).adjoint()), qubits)
    clean_program.measure(qubits, qubits)
    simulator = aer.AerSimulator(target=target, max_parallel_threads=1)
    assert run_counts(simulator, clean_program, shots=8, seed_simulator=1) == {
        "1".zfill(width): 8
    }

    reset = QuantumCircuit(width)
    reset.reset(qubits)
    noise = NoiseModel(basis_gates=["x", "cz", "ecr", "rz", "unitary"])
    noise.add_quantum_error(QuantumError(reset), name, qubits)
    noisy = aer.AerSimulator(target=target, noise_model=noise, max_parallel_threads=1)
    program.measure(qubits, qubits)
    original = program.copy()
    assert run_counts(noisy, program, shots=8, seed_simulator=1) == {"0" * width: 8}
    assert program == original


def test_aer_dispatches_a_native_u_alias_inside_a_loop_with_its_noise_binding():
    from math import pi

    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import ForLoopOp, Measure, Parameter
    from qiskit.circuit.library import RZGate, UGate
    from qiskit.transpiler import Target
    from qiskit_aer.noise import NoiseModel, pauli_error

    from qbalance.execution.runner import run_counts
    from qbalance.transpile._target_operations import make_target_alias_gate

    target = Target(num_qubits=2)
    pulse = UGate(pi, -pi / 2, pi / 2)
    target.add_instruction(pulse, {(1,): None}, name="drive_u")
    target.add_instruction(RZGate(Parameter("angle")), {(1,): None})
    target.add_instruction(Measure(), {(1,): None})
    target.add_instruction(ForLoopOp, name="for_loop")
    iteration = Parameter("iteration")
    body = QuantumCircuit(1, 1, global_phase=0.13)
    body.append(make_target_alias_gate("drive_u", pulse), [0])
    body.rz(iteration / 4, 0)
    body.measure(0, 0)
    circuit = QuantumCircuit(2, 2, global_phase=0.37)
    circuit.append(
        ForLoopOp(range(1, 2), iteration, body, label="calibrated_loop"), [1], [1]
    )
    original = circuit.copy()
    clean = aer.AerSimulator(target=target, max_parallel_threads=1)
    noise = NoiseModel(basis_gates=["u", "rz"])
    noise.add_quantum_error(pauli_error([("X", 1.0)]), "drive_u", [1])
    noisy = aer.AerSimulator(target=target, noise_model=noise, max_parallel_threads=1)

    assert run_counts(clean, circuit, shots=8, seed_simulator=3) == {"10": 8}
    assert run_counts(noisy, circuit, shots=8, seed_simulator=3) == {"00": 8}

    assert circuit == original
    (loop,) = circuit.data
    assert loop.operation.params[:2] == [range(1, 2), iteration]
    assert loop.qubits == (circuit.qubits[1],)
    assert loop.clbits == (circuit.clbits[1],)
    (original_body,) = loop.operation.blocks
    assert list(original_body.parameters) == [iteration]
    assert original_body.data[0].operation.name == "drive_u"
    assert original_body.data[0].operation.label is None
    assert original_body.data[-1].clbits == (original_body.clbits[0],)


def test_aer_preserves_a_switch_label_when_dispatching_a_native_alias(monkeypatch):
    from math import pi

    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Measure, SwitchCaseOp
    from qiskit.circuit.controlflow import CASE_DEFAULT
    from qiskit.circuit.library import UGate
    from qiskit.transpiler import Target
    from qiskit_aer.noise import NoiseModel, pauli_error

    from qbalance.execution.runner import run_counts
    from qbalance.transpile._target_operations import make_target_alias_gate

    pulse = UGate(pi, -pi / 2, pi / 2)
    target = Target(num_qubits=2)
    target.add_instruction(pulse, {(1,): None}, name="drive_u")
    target.add_instruction(Measure(), {(1,): None})
    target.add_instruction(SwitchCaseOp, name="switch_case")
    clean = aer.AerSimulator(target=target, max_parallel_threads=1)
    noise = NoiseModel(basis_gates=["u"])
    noise.add_quantum_error(pauli_error([("X", 1.0)]), "drive_u", [1])
    noisy = aer.AerSimulator(target=target, noise_model=noise, max_parallel_threads=1)
    submitted = []
    run = aer.AerSimulator.run

    def record_run(self, run_input, **kwargs):
        if self is noisy:
            submitted.extend(run_input if isinstance(run_input, list) else [run_input])
        return run(self, run_input, **kwargs)

    monkeypatch.setattr(aer.AerSimulator, "run", record_run)
    measured = QuantumCircuit(1, 2, global_phase=0.13, metadata={"selected": True})
    measured.append(make_target_alias_gate("drive_u", pulse), [0])
    measured.measure(0, 1)
    otherwise = QuantumCircuit(1, 2, global_phase=0.19, metadata={"selected": False})
    otherwise.measure(0, 1)
    circuit = QuantumCircuit(2, 3, global_phase=0.37, metadata={"source": "readout"})
    circuit.append(
        SwitchCaseOp(
            circuit.clbits[1],
            [((0, 1), measured), (CASE_DEFAULT, otherwise)],
            label="readout_switch",
        ),
        [1],
        [1, 2],
    )
    original = circuit.copy()

    assert run_counts(clean, circuit, shots=8, seed_simulator=3) == {"100": 8}
    assert run_counts(noisy, circuit, shots=8, seed_simulator=3) == {"000": 8}

    (program,) = submitted
    (entry,) = program.data
    assert isinstance(entry.operation, SwitchCaseOp)
    assert entry.operation.label == "readout_switch"
    assert entry.operation.target == program.clbits[1]
    assert entry.qubits == (program.qubits[1],)
    assert entry.clbits == (program.clbits[1], program.clbits[2])
    (values, body), (remaining, default) = entry.operation.cases_specifier()
    assert values == (0, 1)
    assert remaining == (CASE_DEFAULT,)
    assert body.metadata == measured.metadata
    assert body.global_phase == measured.global_phase
    assert body.data[0].operation.name == "u"
    assert body.data[0].operation.label == "drive_u"
    assert body.data[-1].clbits == (body.clbits[1],)
    assert default == otherwise
    assert default.metadata == otherwise.metadata
    assert program.metadata == circuit.metadata
    assert program.global_phase == circuit.global_phase
    assert circuit == original
    assert circuit.data[0].operation.label == "readout_switch"
    assert circuit.data[0].operation.blocks[0].data[0].operation.name == "drive_u"


@pytest.mark.parametrize(
    ("native_name", "pulses", "sign"),
    [
        pytest.param("rx_pi", 1, 1, id="alias-full"),
        pytest.param("rx_pi_2", 2, 1, id="alias-half"),
        pytest.param("rx", 1, 1, id="canonical-positive-full"),
        pytest.param("rx", 1, -1, id="canonical-negative-full"),
        pytest.param("rx", 2, 1, id="canonical-positive-half"),
        pytest.param("rx", 2, -1, id="canonical-negative-half"),
    ],
)
def test_aer_applies_the_logical_x_noise_label_once_after_fixed_rx_synthesis(
    native_name, pulses, sign
):
    from math import pi

    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Measure
    from qiskit.circuit.library import RXGate, XGate
    from qiskit.transpiler import Target
    from qiskit_aer.noise import NoiseModel, pauli_error

    from qbalance import StrategySpec
    from qbalance.execution.runner import run_counts
    from qbalance.transpile.pipeline import compile_ensemble

    angle = sign * pi / pulses
    target = Target(num_qubits=2)
    target.add_instruction(XGate(), {(0,): None})
    target.add_instruction(RXGate(angle), {(1,): None}, name=native_name)
    target.add_instruction(Measure(), {(0,): None, (1,): None})
    noise = NoiseModel(basis_gates=["x", "rx"])
    noise.add_quantum_error(pauli_error([("X", 1.0)]), "caller_pulse", [1])
    backend = aer.AerSimulator(target=target, noise_model=noise, max_parallel_threads=1)
    circuit = QuantumCircuit(2, 1)
    circuit.append(XGate(label="caller_pulse"), [1])
    circuit.measure(1, 0)

    (compiled,), _ = compile_ensemble(
        circuit, backend, StrategySpec(optimization_level=0, layout_method="trivial")
    )

    expected = [(native_name, [angle], None)] * (pulses - 1) + [
        (native_name, [angle], "caller_pulse"),
        ("measure", [], None),
    ]
    submitted = [
        (entry.operation.name, entry.operation.params, entry.operation.label)
        for entry in compiled.data
    ]
    assert submitted == expected
    assert run_counts(backend, compiled, shots=8, seed_simulator=0) == {"0": 8}


@pytest.mark.parametrize(("labeled_pulse", "outcome"), [(0, "0"), (1, "1")])
def test_aer_preserves_a_label_on_native_rx_halves_at_optimization_level_three(
    labeled_pulse, outcome
):
    from math import pi

    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Measure
    from qiskit.circuit.library import RXGate
    from qiskit.transpiler import Target
    from qiskit_aer.noise import NoiseModel, pauli_error

    from qbalance import StrategySpec
    from qbalance.execution.runner import run_counts
    from qbalance.transpile.pipeline import compile_ensemble

    target = Target(num_qubits=1)
    target.add_instruction(RXGate(pi / 2), {(0,): None})
    target.add_instruction(Measure(), {(0,): None})
    noise = NoiseModel(basis_gates=["rx"])
    noise.add_quantum_error(pauli_error([("Z", 1.0)]), "caller_pulse", [0])
    backend = aer.AerSimulator(target=target, noise_model=noise, max_parallel_threads=1)
    circuit = QuantumCircuit(1, 1)
    labels = [None, None]
    labels[labeled_pulse] = "caller_pulse"
    for label in labels:
        circuit.append(RXGate(pi / 2, label=label), [0])
    circuit.measure(0, 0)

    (compiled,), _ = compile_ensemble(
        circuit, backend, StrategySpec(optimization_level=3, layout_method="trivial")
    )

    assert [
        (entry.operation.name, entry.operation.params, entry.operation.label)
        for entry in compiled.data
    ] == [("rx", [pi / 2], label) for label in labels] + [("measure", [], None)]
    assert run_counts(backend, compiled, shots=8, seed_simulator=0) == {outcome: 8}


def test_mthree_rejects_mixed_physical_readout_maps():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    first = QuantumCircuit(2, 1)
    first.x(0)
    first.measure(0, 0)
    second = QuantumCircuit(2, 1)
    second.x(1)
    second.measure(1, 0)

    result = run_ensemble(
        aer.AerSimulator(),
        [first, second],
        {"measurement_flip_maps": [{}, {}]},
        shots=8,
        seed=0,
        mthree=True,
    )
    assert result.counts == {"1": 8}
    assert result.mthree_probs is None
    assert "same readout layout" in result.mthree_error


@pytest.mark.parametrize(("second_width", "second_slot"), [(2, 1), (3, 0)])
@pytest.mark.parametrize("shots", [1, 8])
def test_ensemble_validates_the_classical_slots_of_sampled_instances(
    second_width, second_slot, shots, monkeypatch
):
    from qiskit import QuantumCircuit
    from qiskit.providers.basic_provider import BasicSimulator

    first = QuantumCircuit(1, 2)
    first.x(0)
    first.measure(0, 0)
    second = QuantumCircuit(1, second_width)
    second.x(0)
    second.measure(0, second_slot)
    metrics = {"measurement_flip_maps": [{}, {}]}

    backend = BasicSimulator()
    execute = backend.run
    submitted = []

    def track_run(circuit, **kwargs):
        submitted.append(circuit)
        return execute(circuit, **kwargs)

    monkeypatch.setattr(backend, "run", track_run)
    if shots == 1:
        result = run_ensemble(backend, [first, second], metrics, shots=shots, seed=0)
        assert submitted == [first]
        assert result.counts == {"01": 1}
        assert result.parity_clbits == (0,)
    else:
        with pytest.raises(ValueError, match="same classical measurement slots"):
            run_ensemble(backend, [first, second], metrics, shots=shots, seed=0)
        assert submitted == []


@pytest.mark.parametrize("split_first", [False, True])
@pytest.mark.parametrize("mthree", [False, True])
def test_ensemble_keeps_one_count_key_for_different_register_formats(
    split_first, mthree
):
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.providers.basic_provider import BasicSimulator

    flat = QuantumCircuit(1, 2)
    split = QuantumCircuit(
        QuantumRegister(1), ClassicalRegister(1, "a"), ClassicalRegister(1, "b")
    )
    for circuit in (flat, split):
        circuit.x(0)
        circuit.measure(0, 0)
    instances = [split, flat] if split_first else [flat, split]
    key = "0 1" if split_first else "01"

    if mthree:
        pytest.importorskip("mthree")
        aer = pytest.importorskip("qiskit_aer")
        backend = aer.AerSimulator()
    else:
        backend = BasicSimulator()
    result = run_ensemble(
        backend,
        instances,
        {"measurement_flip_maps": [{}, {}]},
        shots=16,
        seed=0,
        mthree=mthree,
        zne_factors=(1, 3),
    )

    assert result.counts == {key: 16}
    assert result.zne_error is None
    assert result.zne_probs == {key: 1.0}
    assert result.mthree_error is None
    if mthree:
        assert result.mthree_probs == {key: 1.0}


def test_workload_parity_ignores_stored_nonmeasurement_bits(tmp_path):
    pytest.importorskip("mthree")
    pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

    from qbalance import StrategySpec, Workload
    from qbalance.dataset import save_dataset

    qubits = QuantumRegister(1, "q")
    measured = ClassicalRegister(1, "m")
    stored = ClassicalRegister(1, "s")
    circuit = QuantumCircuit(qubits, measured, stored, name="stored_output")
    circuit.store(stored[0], True)
    circuit.x(0)
    circuit.measure(0, measured[0])
    dataset = save_dataset(tmp_path / "dataset", [circuit])

    result = (
        Workload.from_dataset(dataset)
        .set_target("aer:simulator")
        .adjust(
            strategies=[StrategySpec(mthree=True, zne=True)],
            execute=True,
            shots=16,
            cache_root=tmp_path / "cache",
        )
    )
    metrics = result.evaluation_history["stored_output"][0].metrics
    for key in ("raw_parity_expval", "mitigated_parity_expval", "zne_parity_expval"):
        assert metrics[key] == -1.0


def test_measured_output_slots_follow_control_flow_bit_mapping():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(2, 3)
    circuit.store(circuit.clbits[0], True)
    circuit.x(0)
    with circuit.if_test((circuit.clbits[0], 1)):
        circuit.measure(0, circuit.clbits[2])
    circuit.measure(1, circuit.clbits[1])
    result = run_ensemble(aer.AerSimulator(), [circuit], {}, shots=8, seed=0)
    assert result.counts == {"101": 8}
    assert result.parity_clbits == (1, 2)
    assert result.parity_error is None
    assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == -1.0


@pytest.mark.parametrize("overwriter", ["for", "if-else", "switch"])
def test_measured_output_slots_exclude_definite_control_flow_stores(overwriter):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(2, 3)
    circuit.measure(0, 0)
    circuit.measure(1, 2)
    if overwriter == "for":
        with circuit.for_loop(range(1)):
            circuit.store(circuit.clbits[0], True)
    elif overwriter == "if-else":
        with circuit.if_test((circuit.clbits[1], 0)) as otherwise:
            circuit.store(circuit.clbits[0], True)
        with otherwise:
            circuit.store(circuit.clbits[0], False)
    else:
        with circuit.switch(circuit.clbits[1]) as case:
            with case(0):
                circuit.store(circuit.clbits[0], True)
            with case(1):
                circuit.store(circuit.clbits[0], True)

    result = run_ensemble(aer.AerSimulator(), [circuit], {}, shots=8, seed=0)
    assert result.counts == {"001": 8}
    assert result.parity_clbits == (2,)
    assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == 1.0


def test_zero_trip_loop_cannot_measure_or_overwrite_readout_slots():
    from qiskit import QuantumCircuit

    from qbalance.execution import run_counts
    from qbalance.utils import measured_output_clbits, measurement_mitigation_layout

    circuit = QuantumCircuit(2, 3)
    circuit.measure(0, 0)
    with circuit.for_loop(range(0)):
        circuit.measure(1, 2)
        circuit.store(circuit.clbits[0], True)

    assert measured_output_clbits(circuit) == (0,)
    assert measurement_mitigation_layout(circuit) == ([0], [0])

    unmeasured = QuantumCircuit(1, 1)
    with unmeasured.for_loop(range(0)):
        unmeasured.measure(0, 0)
    with pytest.raises(ValueError, match="has no measurements"):
        run_counts(object(), unmeasured, shots=4)


@pytest.mark.parametrize("branch", ["if_test", "while_loop"])
def test_mthree_ignores_measurements_in_a_statically_inactive_branch(branch):
    aer = pytest.importorskip("qiskit_aer")
    pytest.importorskip("mthree")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr

    from qbalance.utils import measured_output_clbits, measurement_mitigation_layout

    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.measure(0, 0)
    condition = expr.logic_and(circuit.clbits[0], False)
    with getattr(circuit, branch)(condition):
        circuit.measure(1, 1)

    assert measured_output_clbits(circuit) == (0,)
    assert measurement_mitigation_layout(circuit) == ([0], [0])
    result = run_ensemble(
        aer.AerSimulator(max_parallel_threads=1),
        [circuit],
        {},
        shots=8,
        seed=0,
        mthree=True,
    )
    assert result.counts == {"01": 8}
    assert result.mthree_error is None
    assert result.mthree_probs == {"01": 1.0}


@pytest.mark.parametrize("register", [False, True])
@pytest.mark.parametrize("negated", [False, True])
def test_readout_parity_resolves_a_direct_classical_self_comparison(register, negated):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr

    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.measure(0, 0)
    operand = circuit.cregs[0] if register else circuit.clbits[0]
    compare = expr.not_equal if negated else expr.equal

    def measure_or_store(measure):
        if measure:
            circuit.measure(1, 1)
        else:
            circuit.store(circuit.clbits[1], True)

    with circuit.if_test(compare(operand, operand)) as otherwise:
        measure_or_store(not negated)
    with otherwise:
        measure_or_store(negated)

    result = run_ensemble(
        aer.AerSimulator(max_parallel_threads=1), [circuit], {}, shots=8, seed=0
    )
    assert result.counts == {"01": 8}
    assert result.parity_clbits is None
    assert result.parity_error is None


@pytest.mark.parametrize("jump", ["break_loop", "continue_loop"])
def test_loop_jump_excludes_unreachable_measurement_from_parity_and_m3(jump):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    from qbalance.utils import measurement_mitigation_layout

    circuit = QuantumCircuit(1, 2)
    circuit.store(circuit.clbits[1], True)
    with circuit.for_loop(range(2)):
        getattr(circuit, jump)()
        circuit.measure(0, 1)
    circuit.measure(0, 0)

    result = run_ensemble(aer.AerSimulator(), [circuit], {}, shots=8, seed=0)

    assert result.counts == {"10": 8}
    assert result.parity_clbits == (0,)
    assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == 1.0
    assert measurement_mitigation_layout(circuit) == ([0], [0])


@pytest.mark.parametrize("jump", ["break_loop", "continue_loop"])
def test_loop_jump_keeps_reachable_measurement_before_an_unreachable_store(jump):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(1, 2)
    circuit.x(0)
    with circuit.for_loop(range(2)):
        circuit.measure(0, 0)
        getattr(circuit, jump)()
        circuit.store(circuit.clbits[0], False)

    result = run_ensemble(aer.AerSimulator(), [circuit], {}, shots=8, seed=0)

    assert result.counts == {"01": 8}
    assert result.parity_clbits == (0,)
    assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == -1.0


@pytest.mark.parametrize("jump", ["break_loop", "continue_loop"])
def test_loop_store_before_jump_removes_an_overwritten_readout(jump):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(2, 2)
    circuit.measure(0, 0)
    with circuit.for_loop(range(2)):
        circuit.barrier(0)
        circuit.store(circuit.clbits[0], True)
        getattr(circuit, jump)()
    circuit.measure(1, 1)

    result = run_ensemble(aer.AerSimulator(), [circuit], {}, shots=8, seed=0)

    assert result.counts == {"01": 8}
    assert result.parity_clbits == (1,)
    assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == 1.0


@pytest.mark.parametrize("store_before_break", [False, True])
def test_parity_tracks_the_readout_on_each_loop_exit_path(store_before_break):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(2, 3)
    overwritten, condition, measured = circuit.clbits
    circuit.measure(0, overwritten)
    with circuit.for_loop(range(2)):
        circuit.barrier(0)
        with circuit.if_test((condition, 0)):
            if store_before_break:
                circuit.store(overwritten, True)
            circuit.break_loop()
        circuit.store(overwritten, True)
    circuit.measure(1, measured)

    result = run_ensemble(aer.AerSimulator(), [circuit], {}, shots=8, seed=0)

    assert result.counts == ({"001": 8} if store_before_break else {"000": 8})
    assert result.parity_clbits == ((2,) if store_before_break else (0, 2))
    assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == 1.0


def test_exhaustive_loop_jumps_skip_a_measurement_after_the_branches():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    from qbalance.utils import measurement_mitigation_layout

    circuit = QuantumCircuit(1, 2)
    circuit.store(circuit.clbits[1], True)
    with circuit.for_loop(range(2)):
        with circuit.if_test((circuit.clbits[1], 0)) as otherwise:
            circuit.break_loop()
        with otherwise:
            circuit.continue_loop()
        circuit.measure(0, 1)
    circuit.measure(0, 0)

    result = run_ensemble(aer.AerSimulator(), [circuit], {}, shots=8, seed=0)

    assert result.counts == {"10": 8}
    assert result.parity_clbits == (0,)
    assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == 1.0
    assert measurement_mitigation_layout(circuit) == ([0], [0])


@pytest.mark.parametrize("control", ["if", "else", "while"])
def test_literal_condition_excludes_an_overwritten_readout(control):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr

    circuit = QuantumCircuit(2, 2)
    circuit.measure(0, 0)
    if control == "if":
        with circuit.if_test(expr.lift(True)):
            circuit.store(circuit.clbits[0], True)
    elif control == "else":
        with circuit.if_test(expr.lift(False)) as otherwise:
            circuit.barrier(0)
        with otherwise:
            circuit.store(circuit.clbits[0], True)
    else:
        with circuit.while_loop(expr.lift(True)):
            circuit.barrier(0)
            circuit.store(circuit.clbits[0], True)
            circuit.break_loop()
    circuit.measure(1, 1)

    result = run_ensemble(aer.AerSimulator(), [circuit], {}, shots=8, seed=0)

    assert result.counts == {"01": 8}
    assert result.parity_clbits == (1,)
    assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == 1.0


@pytest.mark.parametrize("overwrite_before_break", [False, True])
def test_literal_true_while_outputs_only_survive_through_break(overwrite_before_break):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr

    circuit = QuantumCircuit(2, 3)
    loop_readout, condition, readout = circuit.clbits
    with circuit.while_loop(expr.lift(True)):
        with circuit.if_test((condition, 1)):
            if overwrite_before_break:
                circuit.store(loop_readout, True)
            circuit.break_loop()
        circuit.x(0)
        circuit.measure(0, loop_readout)
        circuit.store(condition, True)
    circuit.measure(1, readout)

    result = run_ensemble(aer.AerSimulator(), [circuit], {}, shots=8, seed=0)

    assert result.counts == {"011": 8}
    assert result.parity_clbits == ((2,) if overwrite_before_break else (0, 2))


@pytest.mark.parametrize("control", ["if", "while"])
def test_false_literal_condition_cannot_measure_a_readout_slot(control):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr

    from qbalance.utils import measurement_mitigation_layout

    circuit = QuantumCircuit(2, 2)
    circuit.measure(0, 0)
    circuit.store(circuit.clbits[1], True)
    branch = circuit.if_test if control == "if" else circuit.while_loop
    with branch(expr.lift(False)):
        circuit.measure(1, 1)

    result = run_ensemble(aer.AerSimulator(), [circuit], {}, shots=8, seed=0)

    assert result.counts == {"10": 8}
    assert result.parity_clbits == (0,)
    assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == 1.0
    assert measurement_mitigation_layout(circuit) == ([0], [0])


@pytest.mark.parametrize("jump", ["break_loop", "continue_loop"])
@pytest.mark.parametrize("store", ["feedback", "overwrite"])
def test_mthree_ignores_unreachable_store_after_loop_jump(jump, store):
    from qiskit import QuantumCircuit

    from qbalance.utils import measurement_mitigation_layout

    circuit = QuantumCircuit(1, 2)
    measured, extra = circuit.clbits
    circuit.measure(0, measured)
    with circuit.for_loop(range(2)):
        getattr(circuit, jump)()
        if store == "feedback":
            circuit.store(extra, measured)
        else:
            circuit.store(measured, False)

    assert measurement_mitigation_layout(circuit) == ([0], [0])


@pytest.mark.parametrize("store", ["feedback", "overwrite"])
def test_mthree_ignores_store_after_exhaustive_loop_jumps(store):
    from qiskit import QuantumCircuit

    from qbalance.utils import measurement_mitigation_layout

    circuit = QuantumCircuit(1, 3)
    measured, condition, extra = circuit.clbits
    circuit.measure(0, measured)
    with circuit.for_loop(range(2)):
        with circuit.if_test((condition, 0)) as otherwise:
            circuit.break_loop()
        with otherwise:
            circuit.continue_loop()
        if store == "feedback":
            circuit.store(extra, measured)
        else:
            circuit.store(measured, False)

    assert measurement_mitigation_layout(circuit) == ([0], [0])


def test_mthree_allows_read_after_a_definite_loop_store_and_fresh_measurement():
    pytest.importorskip("mthree")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(1, 2)
    measured, extra = circuit.clbits
    circuit.x(0)
    circuit.measure(0, measured)
    with circuit.for_loop(range(2)):
        circuit.barrier(0)
        circuit.store(measured, False)
        circuit.store(extra, measured)
        circuit.break_loop()
    circuit.measure(0, measured)

    result = run_ensemble(
        aer.AerSimulator(), [circuit], {}, shots=8, seed=0, mthree=True
    )

    assert result.counts == {"01": 8}
    assert result.mthree_error is None
    assert result.mthree_probs == {"01": 1.0}


@pytest.mark.parametrize("iterations", [0, 1])
def test_loop_after_measurement_only_blocks_mitigation_if_reachable(iterations):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    from qbalance.transpile.suppression import apply_measurement_twirling

    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.measure(0, 0)
    with circuit.for_loop(range(iterations)):
        circuit.x(0)
    twirled, flips = apply_measurement_twirling(circuit, seed=0)

    result = run_ensemble(
        aer.AerSimulator(),
        [twirled],
        {"measurement_flip_map": flips},
        shots=8,
        seed=0,
        zne_factors=(1, 3),
    )
    assert result.counts == {"1": 8}
    if iterations == 0:
        assert flips == {0: 1}
        assert result.zne_error is None
        assert result.zne_probs == {"1": 1.0}
    else:
        assert flips == {}
        assert result.zne_probs is None
        assert "all measurements are terminal" in result.zne_error


@pytest.mark.parametrize("logical_op", ["and", "or"])
@pytest.mark.parametrize("ambiguous", [False, True])
def test_parity_uses_boolean_conditions_to_refine_stored_values(logical_op, ambiguous):
    from itertools import product

    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr

    aer = pytest.importorskip("qiskit_aer")
    simulator = aer.AerSimulator()
    for a, b in product((0, 1), repeat=2):
        circuit = QuantumCircuit(3, 3)
        for qubit, value in enumerate((a, b)):
            if value:
                circuit.x(qubit)
            circuit.measure(qubit, qubit)
        left, right, output = circuit.clbits
        if logical_op == "and":
            condition = expr.logic_not(expr.logic_and(left, right))
            store = expr.logic_or(expr.logic_not(left), False)
            take_readout = not (a and b)
        else:
            condition = expr.logic_or(left, right)
            store = expr.logic_and(left, True)
            take_readout = a or b
        if ambiguous:
            store = expr.logic_not(store)
        with circuit.if_test(condition) as otherwise:
            circuit.x(2)
            circuit.measure(2, output)
        with otherwise:
            circuit.store(output, store)

        result = run_ensemble(simulator, [circuit], {}, shots=8, seed=0)
        expected = f"{int(take_readout or ambiguous)}{b}{a}"
        assert result.counts == {expected: 8}
        assert result.parity_clbits is None
        if ambiguous:
            assert "classical slots [2]" in result.parity_error
        else:
            assert result.parity_error is None


@pytest.mark.parametrize("widen_after_truncation", [False, True])
@pytest.mark.parametrize("store_high_bit", [False, True])
def test_parity_refines_only_bits_retained_by_an_unsigned_cast(
    widen_after_truncation, store_high_bit
):
    from itertools import product

    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr, types

    aer = pytest.importorskip("qiskit_aer")
    simulator = aer.AerSimulator()
    for low, high in product((0, 1), repeat=2):
        circuit = QuantumCircuit(3, 3)
        for qubit, value in enumerate((low, high)):
            if value:
                circuit.x(qubit)
            circuit.measure(qubit, qubit)
        low_slot, high_slot, output = circuit.clbits
        selector = expr.cast(circuit.cregs[0], types.Uint(1))
        if widen_after_truncation:
            selector = expr.cast(selector, types.Uint(4))
        with circuit.if_test(expr.equal(selector, 0)) as otherwise:
            circuit.store(output, high_slot if store_high_bit else low_slot)
        with otherwise:
            circuit.x(2)
            circuit.measure(2, output)

        result = run_ensemble(simulator, [circuit], {}, shots=8, seed=0)
        last_bit = low or (high if store_high_bit else 0)
        assert result.counts == {f"{last_bit}{high}{low}": 8}
        if store_high_bit:
            assert "classical slots [2]" in result.parity_error
        else:
            assert result.parity_error is None
            assert result.parity_clbits is None
            assert parity_expectation_value(result.counts) == (-1.0 if high else 1.0)


@pytest.mark.parametrize(("source_width", "high_bit"), [(2, 0), (2, 1), (1, 0)])
def test_parity_tracks_individual_bits_of_a_register_store(source_width, high_bit):
    from itertools import product

    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit.classical import expr, types

    aer = pytest.importorskip("qiskit_aer")
    simulator = aer.AerSimulator()
    for low, choice in product((0, 1), repeat=2):
        qubits = QuantumRegister(3, "q")
        source = ClassicalRegister(source_width, "source")
        selector = ClassicalRegister(1, "selector")
        output = ClassicalRegister(2, "output")
        circuit = QuantumCircuit(qubits, source, selector, output)
        for qubit, value in enumerate((low, choice)):
            if value:
                circuit.x(qubit)
        circuit.measure(0, source[0])
        circuit.measure(1, selector[0])
        if high_bit:
            circuit.store(source[1], True)
        with circuit.if_test((selector[0], 1)) as otherwise:
            circuit.x(2)
            circuit.measure(2, output[1])
        with otherwise:
            value = expr.cast(source, types.Uint(2)) if source_width == 1 else source
            circuit.store(output, value)

        result = run_ensemble(simulator, [circuit], {}, shots=8, seed=0)
        source_bits = f"{high_bit * 2 + low:0{source_width}b}"
        expected = f"{choice or high_bit}{0 if choice else low} {choice} {source_bits}"
        assert result.counts == {expected: 8}
        output_slot = source_width + 2
        if high_bit:
            assert f"classical slots [{output_slot}]" in result.parity_error
            assert result.parity_clbits is None
        else:
            assert result.parity_error is None
            assert result.parity_clbits == (0, source_width, output_slot)
            parity = parity_expectation_value(
                result.counts, clbits=result.parity_clbits
            )
            assert parity == (-1.0 if low else 1.0)


def test_optional_control_flow_store_preserves_possible_readout():
    from qiskit import QuantumCircuit

    from qbalance.utils import measured_output_clbits

    circuit = QuantumCircuit(2, 3)
    circuit.measure(0, 0)
    circuit.measure(1, 2)
    with circuit.if_test((circuit.clbits[1], 0)):
        circuit.store(circuit.clbits[0], True)
    assert measured_output_clbits(circuit) == (0, 2)


def _measurement_or_store_circuit(*, aer_store=False):
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.measure(0, 0)
    circuit.x(1)
    with circuit.if_test((circuit.clbits[0], 1)) as otherwise:
        circuit.measure(1, 1)
    with otherwise:
        if aer_store:
            _append_aer_store(circuit, 1, 1, True)
        else:
            circuit.store(circuit.clbits[1], True)
    # Both arms leave 1 in slot 1 and the final store hides the selector.
    circuit.store(circuit.clbits[0], False)
    return circuit


def _append_aer_store(circuit, qubit, clbit, value):
    from qiskit.circuit import Store
    from qiskit.circuit.classical import expr
    from qiskit_aer.library.control_flow_instructions import AerStore

    bit = circuit.clbits[clbit]
    operation = Store(expr.lift(bit), expr.lift(value))
    if qubit is None:
        circuit.append(AerStore(0, 0, operation), [], [])
    else:
        circuit.append(AerStore(1, 1, operation), [qubit], [bit])


def test_aer_store_overwrite_removes_the_measurement_slot():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    from qbalance.utils import measured_output_clbits

    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    _append_aer_store(circuit, None, 0, True)

    result = run_ensemble(
        aer.AerSimulator(),
        [circuit],
        {},
        shots=8,
        seed=0,
        mthree=True,
        zne_factors=(1, 3),
    )

    assert result.counts == {"1": 8}
    assert measured_output_clbits(circuit) == ()
    assert result.parity_clbits == ()
    assert result.parity_error is None
    assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == 1.0
    assert "overwrite the last measurement" in result.mthree_error
    assert "all measurements are terminal" in result.zne_error


def test_aer_store_on_one_branch_can_obscure_measurement_parity():
    aer = pytest.importorskip("qiskit_aer")

    result = run_ensemble(
        aer.AerSimulator(),
        [_measurement_or_store_circuit(aer_store=True)],
        {},
        shots=128,
        seed=3,
        zne_factors=(1,),
        zne_degree=0,
    )

    assert result.counts == {"10": 128}
    assert "classical slots [1]" in result.parity_error
    assert result.parity_clbits is None
    assert result.parity_error in result.zne_error
    assert result.zne_probs is None


@pytest.mark.parametrize(("factors", "degree"), [((1,), 0), ((1, 3), 1)])
def test_ambiguous_measurement_parity_preserves_counts_and_skips_zne(
    factors, degree, monkeypatch
):
    aer = pytest.importorskip("qiskit_aer")

    from qbalance.execution import ensemble

    def reject_zne(*args, **kwargs):
        pytest.fail(
            "ambiguous measurement parity should prevent ZNE folding and fitting"
        )

    monkeypatch.setattr(ensemble, "fold_global_for_backend", reject_zne)
    monkeypatch.setattr(ensemble, "zne_extrapolate_counts", reject_zne)
    result = run_ensemble(
        aer.AerSimulator(),
        [_measurement_or_store_circuit()],
        {},
        shots=128,
        seed=3,
        mthree=True,
        zne_factors=factors,
        zne_degree=degree,
    )

    assert result.counts == {"10": 128}
    assert result.parity_clbits is None
    assert "classical slots [1]" in result.parity_error
    assert "control-flow block" in result.mthree_error
    assert result.mthree_probs is None
    assert result.zne_probs is None
    assert result.zne_realized_factors is None
    assert result.parity_error in result.zne_error


@pytest.mark.parametrize("shots", [1, 8])
def test_ensemble_checks_parity_provenance_of_every_sampled_instance(shots):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    first = QuantumCircuit(2, 2)
    first.x(1)
    first.measure(1, 1)

    result = run_ensemble(
        aer.AerSimulator(),
        [first, _measurement_or_store_circuit()],
        {"measurement_flip_maps": [{}, {}]},
        shots=shots,
        seed=3,
    )

    assert result.counts == {"10": shots}
    assert result.zne_error is None
    if shots == 1:
        assert result.parity_clbits == (1,)
        assert result.parity_error is None
    else:
        assert result.parity_clbits is None
        assert "classical slots [1]" in result.parity_error


@pytest.mark.parametrize(
    "destination",
    [
        "bit",
        "register",
        "literal_index",
        "aer_store",
        "xor_false",
        "and_true",
        "or_false",
        "register_bit_and",
    ],
)
def test_identity_classical_store_keeps_measurement_parity_and_mitigation(destination):
    pytest.importorskip("mthree")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr

    from qbalance.transpile.suppression import apply_measurement_twirling
    from qbalance.utils import measured_output_clbits

    circuit = QuantumCircuit(1, 2)
    circuit.x(0)
    circuit.measure(0, 0)
    if destination == "register":
        circuit.store(circuit.cregs[0], circuit.cregs[0])
    elif destination == "literal_index":
        circuit.store(expr.index(circuit.cregs[0], 0), circuit.clbits[0])
    elif destination == "aer_store":
        _append_aer_store(circuit, 0, 0, circuit.clbits[0])
    elif destination == "xor_false":
        circuit.store(circuit.clbits[0], expr.bit_xor(circuit.clbits[0], False))
    elif destination == "and_true":
        circuit.store(circuit.clbits[0], expr.logic_and(True, circuit.clbits[0]))
    elif destination == "or_false":
        circuit.store(circuit.clbits[0], expr.logic_or(False, circuit.clbits[0]))
    elif destination == "register_bit_and":
        circuit.store(circuit.cregs[0], expr.bit_and(3, circuit.cregs[0]))
    else:
        circuit.store(circuit.clbits[0], circuit.clbits[0])

    assert measured_output_clbits(circuit) == (0,)
    twirled, flips = apply_measurement_twirling(circuit, seed=0)
    assert flips == {0: 1}
    result = run_ensemble(
        aer.AerSimulator(),
        [twirled],
        {"measurement_flip_map": flips},
        shots=8,
        seed=0,
        mthree=True,
        zne_factors=(1, 3),
    )

    assert result.counts == {"01": 8}
    assert result.parity_clbits == (0,)
    assert result.parity_error is None
    assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == -1.0
    assert result.mthree_error is None
    assert result.mthree_probs == {"01": 1.0}
    assert result.zne_error is None
    assert result.zne_realized_factors == [1.0, 3.0]
    assert result.zne_probs == {"01": 1.0}


@pytest.mark.parametrize("runtime_operand", [False, True], ids=["mask", "runtime"])
def test_non_neutral_store_does_not_keep_measurement_provenance(runtime_operand):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr

    circuit = QuantumCircuit(1, 2)
    scratch, readout = circuit.clbits
    circuit.x(0)
    circuit.measure(0, readout)
    if runtime_operand:
        circuit.store(scratch, True)
        circuit.store(readout, expr.bit_xor(readout, scratch))
    else:
        register = circuit.cregs[0]
        circuit.store(register, expr.bit_and(register, 1))

    result = run_ensemble(
        aer.AerSimulator(max_parallel_threads=1),
        [circuit],
        {},
        shots=8,
        seed=0,
        zne_factors=(1, 3),
    )
    assert result.counts == ({"01": 8} if runtime_operand else {"00": 8})
    assert result.parity_clbits == ()
    assert "all measurements are terminal" in result.zne_error


def test_parity_ignores_a_measurement_slot_overwritten_in_every_shot():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    circuit.store(circuit.clbits[0], True)
    result = run_ensemble(
        aer.AerSimulator(),
        [circuit],
        {},
        shots=8,
        seed=0,
        mthree=True,
        zne_factors=(1, 3),
    )
    assert result.counts == {"1": 8}
    assert result.parity_clbits == ()
    assert result.parity_error is None
    assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == 1.0
    assert "overwrite the last measurement" in result.mthree_error
    assert "all measurements are terminal" in result.zne_error


@pytest.mark.parametrize("reader", ["condition", "nested-condition", "store"])
def test_mthree_rejects_measurement_feedback_but_keeps_counts(reader):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(2, 3)
    circuit.x(0)
    circuit.measure(0, 0)
    if reader == "condition":
        with circuit.if_test((circuit.clbits[0], 1)):
            circuit.x(1)
        circuit.measure(1, 1)
    elif reader == "nested-condition":
        with circuit.if_test((circuit.clbits[2], 0)):
            with circuit.if_test((circuit.clbits[0], 1)):
                circuit.x(1)
        circuit.measure(1, 1)
    else:
        circuit.store(circuit.clbits[1], circuit.clbits[0])

    result = run_ensemble(
        aer.AerSimulator(), [circuit], {}, shots=8, seed=0, mthree=True
    )
    assert result.counts == {"011": 8}
    assert result.mthree_probs is None
    assert "measurement feedback" in result.mthree_error


def test_mthree_allows_condition_using_a_bit_that_was_unconditionally_replaced():
    pytest.importorskip("mthree")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.measure(0, 0)
    circuit.store(circuit.clbits[0], False)
    with circuit.if_test((circuit.clbits[0], 1)):
        circuit.x(1)
    circuit.measure([0, 1], [0, 1])

    result = run_ensemble(
        aer.AerSimulator(), [circuit], {}, shots=8, seed=0, mthree=True
    )
    assert result.counts == {"01": 8}
    assert result.mthree_error is None
    assert result.mthree_probs == {"01": 1.0}


def test_mthree_rejects_a_lossy_projection():
    from qbalance.mitigation.mthree import _KeyLayout

    counts = {"00": 1, "11": 1}
    with pytest.raises(ValueError, match="outside the measurement map vary"):
        _KeyLayout(counts, clbits=[0]).project(counts)


@pytest.mark.parametrize("conditional", [False, True])
def test_mthree_rejects_overwritten_readouts_until_a_fresh_measurement(conditional):
    from qiskit import QuantumCircuit

    from qbalance.utils import measured_qubits_by_clbit

    circuit = QuantumCircuit(1, 2)
    circuit.measure(0, 1)
    if conditional:
        with circuit.if_test((circuit.clbits[0], 0)):
            circuit.store(circuit.clbits[1], True)
    else:
        circuit.store(circuit.clbits[1], True)
    with pytest.raises(ValueError, match="overwrite the last measurement"):
        measured_qubits_by_clbit(circuit)
    circuit.measure(0, 1)
    assert measured_qubits_by_clbit(circuit) == [0]


@pytest.mark.parametrize("degree", [11, 49])
def test_high_degree_zne_overhead_matches_interpolation_weights(degree):
    factors = list(range(1, 2 * degree + 2, 2))
    # In a square fit the analytic Lagrange interpolation weights at zero
    # give a reference independent of the least-squares implementation.
    weights = [
        prod(-x / (point - x) for x in factors if x != point) for point in factors
    ]
    expected = len(factors) * sum(w**2 for w in weights)
    assert zne_sampling_overhead(factors, degree=degree) == pytest.approx(
        expected, rel=1e-10
    )
    assert zne_extrapolate_counts(
        factors, [{"00": 10}] * len(factors), degree=degree
    ) == {"00": 1.0}


@pytest.mark.parametrize("repeat_factor", [False, True])
@pytest.mark.parametrize("degree", [48, 49])
def test_high_degree_zne_preserves_a_linear_intercept_through_cancellation(
    repeat_factor,
    degree,
):
    factors = list(range(1, 100, 2))
    counts = [{"0": 640 + factor, "1": 384 - factor} for factor in factors]
    if repeat_factor:
        # Both observations at scale 49 contribute equally to the fit.
        index = factors.index(49)
        counts[index] = {"0": 690, "1": 334}
        factors.append(49)
        counts.append({"0": 1376, "1": 672})

    expected = {"0": 0.625, "1": 0.375}
    assert zne_extrapolate_counts(factors, counts, degree=degree) == expected
    assert (
        zne_extrapolate_counts(factors[::-1], counts[::-1], degree=degree) == expected
    )


def test_zne_overhead_counts_unfolded_run_even_when_it_is_outside_fit(monkeypatch):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(1, 1)
    circuit.h(0)
    circuit.measure(0, 0)
    backend = aer.AerSimulator()
    backend_run = backend.run
    shot_budgets = []

    def record_run(run_input, **options):
        shot_budgets.append(options["shots"])
        return backend_run(run_input, **options)

    monkeypatch.setattr(backend, "run", record_run)
    factors = (3, 5)
    result = run_ensemble(backend, [circuit], {}, shots=64, seed=0, zne_factors=factors)
    assert result.zne_error is None
    assert result.zne_realized_factors == [3.0, 5.0]
    assert shot_budgets == [64, 64, 64]
    # Interpolation at zero gives weights 5/2 and -3/2 for scales 3 and 5.
    assert zne_sampling_overhead(factors) == pytest.approx(
        len(shot_budgets) * ((5 / 2) ** 2 + (-3 / 2) ** 2)
    )


@pytest.mark.parametrize("proportional", [False, True])
def test_zne_compares_member_shot_proportions_for_partial_histograms(proportional):
    from qiskit import QuantumCircuit
    from qiskit.providers.basic_provider import BasicSimulator

    class PartialSimulator(BasicSimulator):
        def run(self, circuit, **options):
            if "_fold" in circuit.name and (
                proportional or circuit.name.startswith("odd")
            ):
                options["shots"] //= 2
            return super().run(circuit, **options)

    even = QuantumCircuit(1, 1, name="even")
    even.z(0)
    even.measure(0, 0)
    odd = QuantumCircuit(1, 1, name="odd")
    odd.x(0)
    odd.measure(0, 0)

    result = run_ensemble(
        PartialSimulator(),
        [even, odd],
        {"measurement_flip_maps": [{}, {}]},
        shots=16,
        seed=0,
        zne_factors=(1, 3),
    )

    assert result.counts == {"0": 8, "1": 8}
    if proportional:
        assert result.zne_error is None
        assert result.zne_probs == {"0": 0.5, "1": 0.5}
    else:
        assert "same observed shot proportions" in result.zne_error
        assert result.zne_probs is None


def test_zne_clips_intercept_with_finite_weights_whose_sum_overflows():
    factors = 1 + 2 * np.spacing(1.0) * np.arange(22)
    # Interpolation weights at zero alternate sign for increasing positive
    # factors. Matching them with +/-1 parities gives a huge intercept.
    counts = [{str(index % 2): 1} for index in range(len(factors))]
    assert zne_extrapolate_counts(factors, counts, degree=21) == {"0": 1.0}


@pytest.mark.parametrize("with_missing_class", [False, True])
def test_zne_pools_same_scale_shots_for_distribution_shape(with_missing_class):
    if with_missing_class:
        factors = [1, 3, 3, 5]
        counts = [{"00": 10}, {"01": 7}, {"10": 3}, {"00": 10}]
        expected = {"00": 0.5, "01": 0.35, "10": 0.15}
    else:
        factors = [3, 1, 1, 5]
        counts = [{"00": 10}, {"00": 9}, {"11": 3}, {"11": 10}]
        expected = {"00": 0.75, "11": 0.25}

    assert zne_extrapolate_counts(factors, counts) == pytest.approx(expected)
    counts[1], counts[2] = counts[2], counts[1]
    assert zne_extrapolate_counts(factors, counts) == pytest.approx(expected)


def test_zne_fits_only_selected_classical_outputs():
    counts = [{"0 0": 4, "1 0": 6}, {"0 0": 9, "1 0": 1}]
    assert parity_expectation_value(counts[0]) == pytest.approx(-0.2)
    assert parity_expectation_value(counts[0], clbits=(0,)) == 1.0
    assert zne_extrapolate_counts([1, 3], counts, clbits=(0,)) == pytest.approx(
        {"0 0": 0.4, "1 0": 0.6}
    )


def test_zne_fold_reuses_the_same_classical_variable_declaration():
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(1, 2, global_phase=0.3)
    circuit.reset(0)
    circuit.x(0)
    flag = circuit.add_var("flag", True)
    circuit.store(circuit.clbits[1], flag)
    circuit.measure(0, 0)

    folded = fold_global(circuit, 3)
    assert list(folded.iter_vars()) == [flag]
    assert folded.global_phase == pytest.approx(0.3)
    assert [entry.operation.name for entry in folded.data] == [
        "reset",
        "x",
        "x",
        "x",
        "store",
        "store",
        "measure",
    ]


@pytest.mark.parametrize("authored", [False, True], ids=["default", "authored"])
def test_global_fold_inverts_linear_function_and_its_stored_definition(authored):
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import LinearFunction
    from qiskit.quantum_info import Operator

    gate = LinearFunction([[0, 0, 1], [1, 0, 0], [0, 1, 1]])
    if authored:
        body = QuantumCircuit(3, global_phase=0.2, name="authored_linear")
        body.x(0)
        body.s(2)
        gate.definition = body
    circuit = QuantumCircuit(3)
    circuit.append(gate, circuit.qubits)

    folded = fold_global(circuit, 3)

    assert len(folded) == 3
    inverse = folded.data[1].operation
    assert type(inverse) is LinearFunction
    np.testing.assert_allclose(
        Operator(folded).data, Operator(circuit).data, atol=1e-14
    )
    if authored:
        assert inverse.definition.global_phase == pytest.approx(2 * np.pi - 0.2)


@pytest.mark.parametrize(
    ("kind", "arguments"),
    [
        ("HamiltonianGate", (np.array([[0, 1], [1, 0]]), np.pi / 2)),
        ("PauliGate", ("X",)),
        ("PermutationGate", ([2, 0, 1],)),
        ("RVGate", (0.1, 0.2, 0.3)),
        ("StatePreparation", ("01",)),
        ("UnitaryGate", (np.array([[0, 1], [1, 0]]),)),
    ],
)
def test_global_fold_inverts_stored_gate_definitions(kind, arguments):
    from qiskit import QuantumCircuit
    from qiskit.circuit import Delay, library
    from qiskit.quantum_info import Operator

    gate_class = getattr(library, kind)
    gate = gate_class(*arguments)
    if kind == "PermutationGate":
        body = QuantumCircuit(3, name="authored_permutation")
        body.swap(0, 1)
        body.swap(0, 2)
    else:
        body = gate.copy().definition
    definition = QuantumCircuit(gate.num_qubits, name="scheduled_definition")
    definition.delay(21, 0, unit="ns")
    definition.compose(body, inplace=True)
    definition.global_phase += 0.2
    definition.metadata["duration_source"] = "authored"
    gate.definition = definition
    circuit = QuantumCircuit(gate.num_qubits)
    circuit.append(gate, circuit.qubits)

    folded = fold_global(circuit, 3)

    inverse = folded.data[1].operation
    assert type(inverse) is gate_class
    assert inverse.definition.metadata == definition.metadata
    delay = inverse.definition.data[-1].operation
    assert isinstance(delay, Delay)
    assert (delay.duration, delay.unit) == (21, "ns")
    np.testing.assert_allclose(
        Operator(folded.decompose()).data,
        Operator(circuit.decompose()).data,
        atol=1e-14,
    )


def test_zne_keeps_leading_native_initialization_outside_the_fold():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    from qbalance import StrategySpec
    from qbalance.transpile.pipeline import compile_ensemble

    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.initialize("1", [1])
    circuit.x(1)
    circuit.measure([0, 1], [0, 1])
    backend = aer.AerSimulator()
    instances, metrics = compile_ensemble(
        circuit, backend, StrategySpec(optimization_level=0, zne=True)
    )
    assert instances[0].count_ops()["initialize"] == 1

    folded = fold_global(instances[0], 3)
    assert folded.data[0].operation.name == "initialize"
    assert folded.count_ops() == {"initialize": 1, "x": 6, "measure": 2}

    result = run_ensemble(
        backend, instances, metrics, shots=8, seed=0, zne_factors=(1, 3)
    )
    assert result.counts == {"01": 8}
    assert result.zne_error is None
    assert result.zne_probs == {"01": 1.0}


@pytest.mark.parametrize("preparation", ["reset", "initialize"])
def test_zne_preserves_noisy_delays_before_leading_preparation(preparation):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit_aer.noise import NoiseModel, pauli_error

    from qbalance.execution import run_counts
    from qbalance.mitigation.zne import fold_global_for_backend

    circuit = QuantumCircuit(2, 1)
    circuit.delay(7, 1)
    circuit.delay(10, 0)
    if preparation == "reset":
        circuit.reset(0)
    else:
        circuit.initialize("0", [0])
    circuit.x(0)
    circuit.measure(0, 0)

    folded = fold_global(circuit, 3)
    assert [entry.operation.name for entry in folded.data[:2]] == ["delay", preparation]
    delay_wires = [
        folded.find_bit(entry.qubits[0]).index
        for entry in folded.data
        if entry.operation.name == "delay"
    ]
    assert delay_wires == [0, 1, 1, 1]

    noise = NoiseModel()
    noise.add_quantum_error(pauli_error([("X", 1.0)]), "delay", [0])
    backend = aer.AerSimulator(noise_model=noise)
    folded = fold_global_for_backend(circuit, backend, 3)
    assert run_counts(backend, circuit, shots=8, seed_simulator=0) == {"1": 8}
    assert run_counts(backend, folded, shots=8, seed_simulator=0) == {"1": 8}


def test_zne_refuses_initialization_that_resets_an_already_used_wire():
    from qiskit import QuantumCircuit
    from qiskit.circuit.exceptions import CircuitError

    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.initialize("10", [0, 1])
    circuit.measure([0, 1], [0, 1])

    with pytest.raises(
        CircuitError, match="Global folding cannot invert an Initialize"
    ):
        fold_global(circuit, 3)


def test_zne_reverses_parameterized_static_loop_iterations():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator
    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import UnrollForLoops

    circuit = QuantumCircuit(1, 1, global_phase=0.2)
    index = Parameter("index")
    with circuit.for_loop(range(1, 4), index):
        circuit.rx(index * 0.23, 0)
        circuit.rz(0.3, 0)

    folded = fold_global(circuit, 3)
    assert [list(entry.operation.params[0]) for entry in folded.data] == [
        [1, 2, 3],
        [3, 2, 1],
        [1, 2, 3],
    ]
    unroll = PassManager(UnrollForLoops())
    np.testing.assert_allclose(
        Operator(unroll.run(folded)).data,
        Operator(unroll.run(circuit)).data,
        atol=1e-12,
    )

    circuit.measure(0, 0)
    result = run_ensemble(
        aer.AerSimulator(), [circuit], {}, shots=32, seed=0, zne_factors=(1, 3)
    )
    assert result.zne_error is None
    assert result.zne_realized_factors == [1.0, 3.0]
    assert sum(result.zne_probs.values()) == pytest.approx(1.0)


@pytest.mark.parametrize("seed", [(1 << 63) - 1, 1 << 90])
def test_zne_and_twirl_seeds_survive_signed_backend_limit(seed):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(1, 1)
    circuit.h(0)
    circuit.measure(0, 0)
    result = run_ensemble(
        aer.AerSimulator(),
        [circuit, circuit],
        {"measurement_flip_maps": [{}, {}]},
        shots=32,
        seed=seed,
        zne_factors=(1, 3, 5),
    )
    assert sum(result.counts.values()) == 32
    assert result.zne_error is None
    assert result.zne_realized_factors == [1.0, 3.0, 5.0]


@pytest.mark.parametrize(
    "reference_padding, expected_padding",
    [({}, {}), ({"11 1": 0, "10 0": 0}, {"11 1": 0.0})],
    ids=["absent-keys", "zero-count-keys"],
)
def test_zne_missing_parity_uses_observed_outcomes_and_preserves_fixed_bits(
    reference_padding, expected_padding
):
    # The right register is unwritten and always zero. Odd outcomes were
    # observed at factors 3 and 5, so the fallback should use factor 3.
    factors = [5, 1, 3]
    counts = [
        {"00 0": 5, "10 0": 5},
        {"00 0": 10, **reference_padding},
        {"10 0": 6, "01 0": 4, "00 1": 0},
    ]
    result = zne_extrapolate_counts(factors, counts)
    # Parities (1, -1, 0) at factors (1, 3, 5) give an intercept of 3/4.
    # The odd class gets 1/8 of the mass, split 60/40 as measured at factor 3.
    assert result == pytest.approx(
        {"00 0": 7 / 8, "10 0": 3 / 40, "01 0": 1 / 20, **expected_padding}
    )


@pytest.mark.parametrize("count", [20, 30])
@pytest.mark.parametrize("extra_factors", [0, 1])
def test_zne_rejects_an_unrepresentable_overhead_without_a_warning(
    count, extra_factors
):
    factors = [10**12 + 2 * i + 1 for i in range(count)]
    with pytest.raises(ValueError, match="numerical range"):
        zne_sampling_overhead(factors, degree=count - 1 - extra_factors)


@pytest.mark.parametrize(
    "factors, degree, reason",
    [
        ((1.0, 3.0, float("nan")), 1, "scale must be"),
        ((1.0, 2.0, 3.0), 2, "distinct"),
        ((1.0, 3.0, 5.0), True, "degree must be"),
    ],
    ids=["invalid-late-factor", "duplicate-realized-scales", "invalid-degree"],
)
def test_invalid_zne_plan_runs_only_the_unfolded_circuit(
    monkeypatch, factors, degree, reason
):
    from qiskit import QuantumCircuit
    from qiskit.providers.basic_provider import BasicSimulator

    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.measure(0, 0)
    simulator = BasicSimulator()
    original_run = simulator.run
    submissions = []

    def track_run(circuit, **kwargs):
        submissions.append(circuit.count_ops()["x"])
        return original_run(circuit, **kwargs)

    monkeypatch.setattr(simulator, "run", track_run)
    outcome = run_ensemble(
        simulator,
        [circuit],
        {},
        shots=8,
        seed=1,
        zne_factors=factors,
        zne_degree=degree,
    )

    assert submissions == [1]
    assert outcome.counts == {"1": 8}
    assert outcome.zne_realized_factors is None
    assert outcome.zne_probs is None
    assert reason in outcome.zne_error


def test_zne_accepts_a_numpy_sequence_of_factors():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.measure(0, 0)
    outcome = run_ensemble(
        aer.AerSimulator(),
        [circuit],
        {},
        shots=8,
        seed=1,
        zne_factors=np.array([1.0, 3.0]),
    )

    assert outcome.zne_realized_factors == [1.0, 3.0]
    assert outcome.zne_probs == {"1": 1.0}
    assert outcome.zne_error is None


def test_zne_rebases_inverse_gates_on_basic_simulator(caplog):
    from qiskit import QuantumCircuit
    from qiskit.providers.basic_provider import BasicSimulator

    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.csx(0, 1)
    circuit.csx(0, 1)
    circuit.measure(range(2), range(2))
    outcome = run_ensemble(
        BasicSimulator(), [circuit], {}, shots=8, seed=1, zne_factors=(1.0, 3.0)
    )

    assert outcome.counts == {"11": 8}
    assert outcome.zne_error is None
    assert outcome.zne_probs == {"11": 1.0}
    assert "Could not rebase" not in caplog.text


@pytest.mark.parametrize("gate_name", ["x", "rx"])
@pytest.mark.parametrize("nested", [False, True])
def test_zne_folds_durable_native_aliases_with_conflicting_canonical_names(
    gate_name, nested
):
    from io import BytesIO
    from math import pi
    from types import SimpleNamespace

    from qiskit import QuantumCircuit, qpy
    from qiskit.circuit import ForLoopOp, Gate, Measure
    from qiskit.circuit.library import RXGate, XGate, YGate
    from qiskit.quantum_info import Operator
    from qiskit.transpiler import Target

    from qbalance.mitigation import fold_global_for_backend

    if gate_name == "x":
        native, conflict = XGate(), YGate()
    else:
        native, conflict = RXGate(pi), RXGate(pi / 2)
    alias = f"{gate_name}_native"
    physical_qubit = 1 if nested else 0
    target = Target(num_qubits=physical_qubit + 1)
    placement = {(physical_qubit,): None}
    target.add_instruction(conflict, placement, name=gate_name)
    target.add_instruction(native, placement, name=alias)
    target.add_instruction(Measure(), placement)
    if nested:
        target.add_instruction(ForLoopOp, name="for_loop")

    named = Gate(alias, 1, native.params)
    named.definition = QuantumCircuit(1)
    named.definition.append(native, [0])
    circuit = QuantumCircuit(target.num_qubits, 1, global_phase=0.3)
    if nested:
        with circuit.for_loop(range(3)):
            circuit.append(named, [physical_qubit])
    else:
        circuit.append(named, [physical_qubit])
    circuit.measure(physical_qubit, 0)
    stream = BytesIO()
    qpy.dump(circuit, stream)
    stream.seek(0)
    (restored,) = qpy.load(stream)

    folded = fold_global_for_backend(restored, SimpleNamespace(target=target), 3)

    if nested:
        assert [entry.operation.name for entry in folded.data] == ["for_loop"] * 3 + [
            "measure"
        ]
        for entry in folded.data[:-1]:
            assert folded.find_bit(entry.qubits[0]).index == physical_qubit
            assert [op.operation.name for op in entry.operation.blocks[0].data] == [
                alias
            ]
    else:
        assert [entry.operation.name for entry in folded.data] == [alias] * 3 + [
            "measure"
        ]
        assert [entry.operation.name for entry in restored.data] == [alias, "measure"]

    def unitary_part(program):
        if not nested:
            return without_final_measurements(program)
        # Compose the body phases explicitly, since Qiskit 2.0's loop
        # unrolling pass does not preserve them.
        unrolled = QuantumCircuit(program.num_qubits, global_phase=program.global_phase)
        for entry in program.data[:-1]:
            for _ in entry.operation.params[0]:
                unrolled.compose(
                    entry.operation.blocks[0], qubits=[physical_qubit], inplace=True
                )
        return unrolled

    expected_operator = Operator(unitary_part(circuit))
    actual_operator = Operator(unitary_part(folded))
    assert actual_operator.data == pytest.approx(expected_operator.data, abs=1e-14)


@pytest.mark.parametrize("gate_name", ["cz", "ecr", "rz"])
def test_zne_rebases_an_inverse_with_an_alias_only_target(gate_name):
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import CZGate, ECRGate, RZGate
    from qiskit.quantum_info import Operator
    from qiskit.transpiler import Target

    from qbalance.mitigation.zne import fold_global_for_backend
    from qbalance.strategies import StrategySpec
    from qbalance.transpile.pipeline import compile_one

    native = {
        "cz": CZGate(label="pulse"),
        "ecr": ECRGate(label="pulse"),
        "rz": RZGate(0.23, label="pulse"),
    }[gate_name]
    wires = tuple(range(native.num_qubits))
    target = Target(num_qubits=native.num_qubits)
    target.add_instruction(native, {wires: None}, name="native_pulse")
    inverse_name = "native_pulse"
    if gate_name == "rz":
        inverse_name = "inverse_pulse"
        target.add_instruction(native.inverse(), {wires: None}, name=inverse_name)
    backend = SimpleNamespace(target=target)
    circuit = QuantumCircuit(native.num_qubits, global_phase=0.42)
    circuit.append(native, wires)
    compiled, _ = compile_one(circuit, backend, StrategySpec(optimization_level=0))

    folded = fold_global_for_backend(compiled, backend, 3)

    assert [entry.operation.name for entry in folded.data] == [
        "native_pulse",
        inverse_name,
        "native_pulse",
    ]
    assert all(entry.operation.label == "pulse" for entry in folded.data)
    assert Operator(folded).data == pytest.approx(Operator(circuit).data, abs=1e-14)


@pytest.mark.parametrize(
    "gate_kind", ["unitary", "permutation", "linear", "other-pulse"]
)
def test_zne_keeps_native_array_inverses_on_calibrated_pulses(gate_kind):
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import (
        LinearFunction,
        PermutationGate,
        RXGate,
        UnitaryGate,
        XGate,
    )
    from qiskit.quantum_info import Operator
    from qiskit.transpiler import InstructionProperties, Target

    from qbalance.mitigation import fold_global_for_backend
    from qbalance.strategies import StrategySpec
    from qbalance.transpile.pipeline import compile_one

    pulse = {
        "unitary": UnitaryGate(XGate()),
        "permutation": PermutationGate([1, 0]),
        "linear": LinearFunction([[1, 0], [1, 1]]),
        "other-pulse": UnitaryGate(RXGate(0.37)),
    }[gate_kind].copy("native_pulse")
    pulse.label = "noise_label"
    wires = tuple(range(pulse.num_qubits, 0, -1))
    target = Target(num_qubits=pulse.num_qubits + 1)
    target.add_instruction(pulse, {wires: InstructionProperties(error=0.12)})
    inverse_name = pulse.name
    if gate_kind == "other-pulse":
        inverse_name = "native_inverse"
        target.add_instruction(
            pulse.inverse().copy("a_pulse_for_another_wire"), {(0,): None}
        )
        target.add_instruction(pulse.inverse().copy(inverse_name), {wires: None})
    backend = SimpleNamespace(target=target)
    circuit = QuantumCircuit(target.num_qubits, global_phase=0.42)
    circuit.append(pulse, wires)
    spec = StrategySpec(optimization_level=0, layout_method="trivial")
    compiled, _ = compile_one(circuit, backend, spec)

    folded = fold_global_for_backend(compiled, backend, 3)

    assert [entry.operation.name for entry in folded.data] == [
        pulse.name,
        inverse_name,
        pulse.name,
    ]
    assert all(entry.operation.label == pulse.label for entry in folded.data)
    assert all(
        entry.qubits == tuple(folded.qubits[wire] for wire in wires)
        for entry in folded.data
    )
    assert Operator.from_circuit(folded).data == pytest.approx(
        Operator(circuit).data, abs=1e-14
    )


@pytest.mark.parametrize("gate_name", ["cz", "rz"])
@pytest.mark.parametrize("in_loop", [False, True])
def test_zne_reuses_a_calibrated_alias_when_it_supports_the_inverse(gate_name, in_loop):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import ForLoopOp, Measure, Parameter
    from qiskit.circuit.library import CZGate, RZGate
    from qiskit.transpiler import Target
    from qiskit_aer.noise import NoiseModel, pauli_error

    from qbalance.execution.runner import run_counts
    from qbalance.mitigation import fold_global_for_backend
    from qbalance.transpile._target_operations import make_target_alias_gate

    registration = CZGate() if gate_name == "cz" else RZGate(Parameter("angle"))
    pulse = CZGate() if gate_name == "cz" else RZGate(0.23)
    qubits = tuple(range(pulse.num_qubits, 0, -1))
    alias = "calibrated_pulse"
    target = Target(num_qubits=pulse.num_qubits + 1)
    target.add_instruction(registration, {qubits: None})
    target.add_instruction(registration, {qubits: None}, name=alias)
    target.add_instruction(Measure(), {(qubit,): None for qubit in qubits})
    if in_loop:
        target.add_instruction(ForLoopOp, name="for_loop")
    noise = NoiseModel(basis_gates=[gate_name])
    noise.add_quantum_error(
        pauli_error([("X" + "I" * (pulse.num_qubits - 1), 1.0)]), alias, qubits
    )
    backend = aer.AerSimulator(target=target, noise_model=noise, max_parallel_threads=1)
    circuit = QuantumCircuit(target.num_qubits, pulse.num_qubits)
    named = make_target_alias_gate(alias, pulse)
    if in_loop:
        with circuit.for_loop(range(3)):
            circuit.append(named, qubits)
    else:
        circuit.append(named, qubits)
    circuit.measure(qubits, range(pulse.num_qubits))

    folded = fold_global_for_backend(circuit, backend, 3)

    expected = {"1" + "0" * (pulse.num_qubits - 1): 8}
    assert run_counts(backend, circuit, shots=8, seed_simulator=2) == expected
    assert run_counts(backend, folded, shots=8, seed_simulator=2) == expected
    operations = [entry.operation for entry in folded.data[:3]]
    if in_loop:
        operations = [entry.blocks[0].data[0].operation for entry in operations]
    assert [entry.name for entry in operations] == [alias] * 3
    if gate_name == "rz":
        assert [entry.params[0] for entry in operations] == [0.23, -0.23, 0.23]


def test_zne_preserves_the_noise_label_of_a_fixed_rx_alias_inverse():
    from math import pi

    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Measure
    from qiskit.circuit.library import RXGate
    from qiskit.transpiler import Target
    from qiskit_aer.noise import NoiseModel, pauli_error

    from qbalance.execution.runner import run_counts
    from qbalance.mitigation import fold_global_for_backend
    from qbalance.transpile._target_operations import make_target_alias_gate

    pulse = RXGate(pi)
    target = Target(num_qubits=1)
    target.add_instruction(pulse, {(0,): None}, name="rx_pi")
    target.add_instruction(Measure(), {(0,): None})
    noise = NoiseModel(basis_gates=["rx"])
    noise.add_quantum_error(pauli_error([("X", 1.0)]), "caller_pulse", [0])
    backend = aer.AerSimulator(target=target, noise_model=noise, max_parallel_threads=1)
    alias = make_target_alias_gate("rx_pi", pulse)
    alias.label = "caller_pulse"
    circuit = QuantumCircuit(1, 1)
    circuit.append(alias, [0])
    circuit.measure(0, 0)

    folded = fold_global_for_backend(circuit, backend, 3)

    # Each RX(pi) would prepare 1 from 0, and the label-bound error flips it back.
    assert run_counts(backend, circuit, shots=8, seed_simulator=0) == {"0": 8}
    assert run_counts(backend, folded, shots=8, seed_simulator=0) == {"0": 8}
    assert [(entry.operation.name, entry.operation.label) for entry in folded.data] == [
        ("rx_pi", "caller_pulse"),
        ("rx_pi", "caller_pulse"),
        ("rx_pi", "caller_pulse"),
        ("measure", None),
    ]


@pytest.mark.parametrize("in_loop", [False, True])
def test_zne_preserves_the_noise_label_of_a_native_x_inverse(in_loop):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit_aer.noise import NoiseModel, pauli_error

    from qbalance.execution.runner import run_counts
    from qbalance.mitigation import fold_global_for_backend

    noise = NoiseModel(basis_gates=["x"])
    noise.add_all_qubit_quantum_error(pauli_error([("X", 1.0)]), "drive_x")
    backend = aer.AerSimulator(noise_model=noise, max_parallel_threads=1)
    circuit = QuantumCircuit(1, 1)
    if in_loop:
        with circuit.for_loop(range(3)):
            circuit.x(0, label="drive_x")
    else:
        circuit.x(0, label="drive_x")
    circuit.measure(0, 0)

    folded = fold_global_for_backend(circuit, backend, 3)

    # The noise cancels each X, including the inverse copy contributed by ZNE.
    assert run_counts(backend, circuit, shots=8, seed_simulator=0) == {"0": 8}
    assert run_counts(backend, folded, shots=8, seed_simulator=0) == {"0": 8}


@pytest.mark.parametrize("invalid", [True, 1.5])
def test_ensemble_rejects_nonintegral_shot_splits(invalid):
    with pytest.raises(ValueError, match="shots must be a positive integer"):
        split_shots(invalid, 1)
    with pytest.raises(ValueError, match="instances must be a positive integer"):
        split_shots(2, invalid)
    assert split_shots(np.int64(3), np.int64(2)) == [2, 1]


def test_single_instance_refuses_inconsistent_recorded_flip_maps():
    with pytest.raises(ValueError, match="expected 1 measurement flip maps"):
        instance_flip_maps({"measurement_flip_maps": [{}, {0: 1}]}, 1)


def test_run_counts_only_sends_seed_options_the_backend_supports():
    from qiskit import QuantumCircuit
    from qiskit.providers.basic_provider import BasicSimulator

    from qbalance.execution import run_counts

    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.measure(0, 0)
    # BasicSimulator.run takes **kwargs but warns on unsupported options.
    assert run_counts(
        BasicSimulator(), circuit, shots=4, seed_simulator=2, seed_transpiler=3
    ) == {"1": 4}
