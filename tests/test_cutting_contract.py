# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import replace
from math import pi, sqrt
from types import SimpleNamespace

import pytest
from qiskit import QuantumCircuit
from qiskit.providers import Options
from qiskit.providers.basic_provider import BasicSimulator

from qbalance.cutting import (
    CuttingExperiment,
    evaluate_cutting_experiment,
    find_cuts_best_effort,
    prepare_cutting_experiment,
    run_cutting_experiment,
)


@pytest.fixture
def partially_measured_cut():
    pytest.importorskip("qiskit_addon_cutting")
    circuit = QuantumCircuit(3, 2)
    circuit.x(1)
    circuit.cz(0, 1)
    circuit.x(2)
    circuit.measure([0, 1], [0, 1])
    return prepare_cutting_experiment(circuit, 2)


def test_cut_sampler_recovers_classical_register_order(partially_measured_cut):
    experiment = partially_measured_cut
    compiled = {}
    for label, circuits in experiment.subexperiments.items():
        compiled[label] = []
        for circuit in circuits:
            reordered = QuantumCircuit(*circuit.qregs, name=circuit.name)
            reordered.add_bits(list(reversed(circuit.clbits)))
            reordered.add_register(*circuit.cregs)
            for entry in circuit.data:
                reordered.append(entry)
            compiled[label].append(reordered)

    assert run_cutting_experiment(
        experiment, compiled, BasicSimulator(), shots=8, seed=0
    ) == pytest.approx(-1.0)
    measured = compiled[0][0]
    assert tuple(measured.clbits) == tuple(
        reversed(experiment.subexperiments[0][0].clbits)
    )


@pytest.mark.parametrize("copy_returns_self", [False, True])
def test_cut_sampler_uses_original_backend_without_copying_or_mutating_it(
    partially_measured_cut, copy_returns_self
):
    class ProviderBackend(BasicSimulator):
        def __copy__(self):
            if copy_returns_self:
                return self
            raise TypeError("provider connection cannot be copied")

    experiment = partially_measured_cut
    backend = ProviderBackend()

    assert run_cutting_experiment(
        experiment, experiment.subexperiments, backend, shots=8, seed=0
    ) == pytest.approx(-1.0)
    assert "run" not in vars(backend)


@pytest.mark.parametrize(
    "change, message",
    [
        ("drop-readout", "changed a reconstruction readout"),
        ("drop-subexperiment", "wrong number of subexperiments"),
        ("extra-partition", "partitions do not match"),
    ],
)
def test_cut_sampler_validates_compiled_readouts_before_submission(
    partially_measured_cut, change, message
):
    class NoSubmissionBackend(BasicSimulator):
        def run(self, *args, **kwargs):
            pytest.fail("an invalid compiled cutting experiment reached the backend")

    experiment = partially_measured_cut
    compiled = {
        label: list(circuits) for label, circuits in experiment.subexperiments.items()
    }
    if change == "drop-readout":
        # Drop the measurement from the last partition, preserving its
        # observable register. A sampler can then silently fill it with zeros.
        source = compiled[1][0]
        result = source.copy_empty_like()
        for entry in source.data:
            if entry.operation.name != "measure":
                result.append(entry)
        compiled[1][0] = result
    elif change == "drop-subexperiment":
        compiled[1].pop()
    else:
        compiled["extra"] = compiled[1]

    with pytest.raises(ValueError, match=message):
        run_cutting_experiment(experiment, compiled, NoSubmissionBackend(), shots=8)


@pytest.mark.parametrize("options_style", ["explicit", "ignores_memory", "mapping"])
def test_cut_sampler_reconstructs_joint_counts_without_shot_memory(options_style):
    pytest.importorskip("qiskit_addon_cutting")

    class CountsOnlyBackend(BasicSimulator):
        def run(self, run_input, *, shots, seed_simulator):
            return super().run(
                run_input, shots=shots, seed_simulator=seed_simulator, memory=False
            )

    class IgnoresMemoryBackend(CountsOnlyBackend):
        def run(self, run_input, *, shots, seed_simulator, memory):
            return super().run(run_input, shots=shots, seed_simulator=seed_simulator)

    class CountsOnlyOptionsBackend(BasicSimulator):
        @classmethod
        def _default_options(cls):
            return Options(shots=1024, seed_simulator=None)

        def run(self, run_input, **options):
            assert options.keys() <= self.options.keys()
            return BasicSimulator().run(run_input, memory=False, **options)

    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.x(1)
    circuit.measure([0, 1], [0, 1])
    experiment = prepare_cutting_experiment(circuit, 1)

    expected = run_cutting_experiment(
        experiment, experiment.subexperiments, BasicSimulator(), shots=40, seed=7
    )
    backend = {
        "explicit": CountsOnlyBackend,
        "ignores_memory": IgnoresMemoryBackend,
        "mapping": CountsOnlyOptionsBackend,
    }[options_style]()
    actual = run_cutting_experiment(
        experiment, experiment.subexperiments, backend, shots=40, seed=7
    )

    assert actual == pytest.approx(expected)
    assert "run" not in vars(backend)


def test_cut_sampler_rejects_missing_readout(partially_measured_cut):
    from qiskit.result.models import ExperimentResultData

    class NoReadoutBackend(BasicSimulator):
        def run(self, run_input, **options):
            result = super().run(run_input, **options).result()
            for entry in result.results:
                entry.data = ExperimentResultData()
            return SimpleNamespace(result=lambda: result)

    experiment = partially_measured_cut
    with pytest.raises(ValueError, match="neither shot memory nor counts"):
        run_cutting_experiment(
            experiment, experiment.subexperiments, NoReadoutBackend(), shots=8, seed=0
        )


@pytest.mark.parametrize(
    "level, message",
    [("job", "failed the cutting job"), ("experiment", "failed cut subexperiment 0")],
)
def test_cut_sampler_rejects_failed_results(partially_measured_cut, level, message):
    class FailedBackend(BasicSimulator):
        def run(self, run_input, **options):
            result = super().run(run_input, **options).result()
            failure = result if level == "job" else result.results[0]
            failure.success = False
            failure.status = "Calibration fault"
            return SimpleNamespace(result=lambda: result)

    experiment = partially_measured_cut
    with pytest.raises(ValueError, match=f"{message}: Calibration fault"):
        run_cutting_experiment(
            experiment, experiment.subexperiments, FailedBackend(), shots=8, seed=0
        )


@pytest.mark.parametrize("representation", ["memory", "counts"])
def test_cut_sampler_rejects_high_outcome_bits(partially_measured_cut, representation):
    from qiskit.result.models import ExperimentResultData

    class WideReadoutBackend(BasicSimulator):
        def run(self, run_input, **options):
            result = super().run(run_input, **options).result()
            for circuit, entry in zip(run_input, result.results, strict=True):
                invalid = hex(1 << circuit.num_clbits)
                if representation == "memory":
                    entry.data = ExperimentResultData(memory=[invalid] * entry.shots)
                else:
                    entry.data = ExperimentResultData(counts={invalid: entry.shots})
            return SimpleNamespace(result=lambda: result)

    experiment = partially_measured_cut
    with pytest.raises(ValueError, match=r"does not fit \d+ classical bits"):
        run_cutting_experiment(
            experiment, experiment.subexperiments, WideReadoutBackend(), shots=8, seed=0
        )


def test_cut_subexperiment_limit_counts_nonzero_qpd_terms():
    pytest.importorskip("qiskit_addon_cutting")
    circuit = QuantumCircuit(2, 2)
    circuit.rzx(pi / 2, 0, 1)
    circuit.rzx(pi / 2, 0, 1)
    circuit.measure([0, 1], [0, 1])

    experiment = prepare_cutting_experiment(circuit, 1, max_subexperiments=72)

    assert len(experiment.coefficients) == 36
    assert experiment.metadata["num_subexperiments"] == 72
    with pytest.raises(ValueError, match="needs 72 subexperiments"):
        prepare_cutting_experiment(circuit, 1, max_subexperiments=71)


@pytest.mark.parametrize("width", [0, True, 1.5])
@pytest.mark.parametrize("prepare", [prepare_cutting_experiment, find_cuts_best_effort])
def test_cutting_requires_a_positive_integral_width(prepare, width):
    with pytest.raises(
        ValueError, match="max_subcircuit_qubits must be a positive integer"
    ):
        prepare(QuantumCircuit(1), width)


@pytest.mark.parametrize("limit", [0, False, 1.5, float("nan"), float("inf")])
def test_cutting_requires_a_positive_integral_subexperiment_limit(limit):
    circuit = QuantumCircuit(2, 2)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])

    with pytest.raises(
        ValueError, match="max_subexperiments must be a positive integer"
    ):
        prepare_cutting_experiment(circuit, 1, max_subexperiments=limit)


@pytest.mark.parametrize("inside_definition", [False, True])
def test_cutting_ignores_a_zero_qubit_global_phase_gate(inside_definition):
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit.circuit.library import GlobalPhaseGate

    circuit = QuantumCircuit(3, 2)
    operations = QuantumCircuit(3) if inside_definition else circuit
    operations.x(1)
    operations.append(GlobalPhaseGate(pi / 3), [])
    if inside_definition:
        circuit.append(operations.to_gate(), range(3))
    circuit.measure([0, 1], [0, 1])

    experiment = prepare_cutting_experiment(circuit, 1)

    assert run_cutting_experiment(
        experiment, experiment.subexperiments, BasicSimulator(), shots=8, seed=0
    ) == pytest.approx(-1.0)


@pytest.mark.parametrize("directive", ["barrier", "delay"])
def test_cutting_ignores_scheduling_directives_exposed_by_unrolling(directive):
    pytest.importorskip("qiskit_addon_cutting")
    body = QuantumCircuit(3)
    body.x(0)
    body.h(1)
    body.h(1)
    if directive == "barrier":
        body.barrier()
    else:
        body.delay(8, 2)
    circuit = QuantumCircuit(3, 3)
    circuit.append(body.to_instruction(), circuit.qubits)
    circuit.measure(circuit.qubits, circuit.clbits)

    experiment = prepare_cutting_experiment(circuit, 1)

    assert experiment.metadata["cut_count"] == 0
    assert experiment.metadata["subcircuit_widths"] == [1, 1]
    assert experiment.metadata["num_subexperiments"] == 2
    assert run_cutting_experiment(
        experiment, experiment.subexperiments, BasicSimulator(), shots=8, seed=0
    ) == pytest.approx(-1.0)


def test_cutting_expands_nested_two_qubit_instruction_definitions():
    pytest.importorskip("qiskit_addon_cutting")
    body = QuantumCircuit(2, name="independent_gates")
    body.x(0)
    body.h(1)
    body.h(1)
    body.barrier()
    wrapper = QuantumCircuit(2, name="wrapper")
    wrapper.append(body.to_instruction(), [1, 0])
    circuit = QuantumCircuit(2, 1)
    circuit.append(wrapper.to_instruction(), circuit.qubits)
    circuit.measure(1, 0)

    experiment = prepare_cutting_experiment(circuit, 1)

    assert experiment.metadata["cut_count"] == 0
    assert experiment.metadata["subcircuit_widths"] == [1, 1]
    assert run_cutting_experiment(
        experiment, experiment.subexperiments, BasicSimulator(), shots=8, seed=0
    ) == pytest.approx(-1.0)


def test_cutting_expands_an_oversized_native_initialize():
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit import transpile

    circuit = QuantumCircuit(2, 2)
    # The reset in Initialize matters when the prepared wire has already run X.
    circuit.x(1)
    circuit.initialize("01")
    circuit.measure(circuit.qubits, circuit.clbits)

    experiment = prepare_cutting_experiment(circuit, 1)

    assert experiment.metadata["subcircuit_widths"] == [1, 1]
    assert experiment.metadata["sampling_overhead"] == pytest.approx(1.0)
    backend = BasicSimulator()
    compiled = {
        label: transpile(circuits, backend=backend, optimization_level=0)
        for label, circuits in experiment.subexperiments.items()
    }
    assert run_cutting_experiment(
        experiment, compiled, backend, shots=8, seed=0
    ) == pytest.approx(-1.0)


def test_interleaved_wire_cuts_keep_every_segment_and_final_observable():
    pytest.importorskip("qiskit_addon_cutting")
    circuit = QuantumCircuit(7, 1)
    # Dense interactions alternate between two separate groups. The finder
    # cuts wire 0, then wire 3, then wire 0 again.
    for control, target in ((0, 1), (3, 4), (0, 2), (3, 5), (0, 6)):
        for _ in range(3):
            circuit.cx(control, target)
    circuit.rz(0.37, 6)
    circuit.measure(0, 0)

    experiment = prepare_cutting_experiment(circuit, 2, max_subexperiments=3000)

    assert experiment.metadata["cut_types"] == ["Wire Cut"] * 3
    assert experiment.metadata["subcircuit_widths"] == [2] * 5
    assert experiment.metadata["num_subexperiments"] == 2560
    observed = [
        label
        for label, observables in experiment.subobservables.items()
        if "Z" in observables[0].to_label()
    ]
    final_segment = [
        label
        for label, subexperiments in experiment.subexperiments.items()
        if any(
            entry.operation.name == "rz" and entry.operation.params == [0.37]
            for entry in subexperiments[0].data
        )
    ]
    assert len(final_segment) == 1
    assert observed == final_segment


def test_cutting_rejects_an_oversized_partition(monkeypatch):
    pytest.importorskip("qiskit_addon_cutting")
    circuit = QuantumCircuit(3, 1)
    circuit.cx(0, 1)
    circuit.cx(1, 2)
    circuit.measure(2, 0)
    monkeypatch.setattr(
        "qbalance.cutting.addon_cutting.find_cuts_best_effort",
        lambda compact, *args, **kwargs: (compact, {}),
    )

    with pytest.raises(ValueError, match="partition width 3 exceeds the limit of 2"):
        prepare_cutting_experiment(circuit, 2)


def test_fitting_components_preserve_defined_state_preparation():
    pytest.importorskip("qiskit_addon_cutting")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import transpile

    circuit = QuantumCircuit(4, 3)
    amplitude = 1 / sqrt(2)
    circuit.initialize([amplitude, 0, 0, 0, 0, 0, 0, amplitude], [0, 1, 2])
    circuit.x(3)
    circuit.measure([0, 1, 3], [0, 1, 2])

    experiment = prepare_cutting_experiment(circuit, 3)

    assert experiment.metadata["cut_count"] == 0
    assert experiment.metadata["subcircuit_widths"] == [3, 1]
    backend = aer.AerSimulator()
    compiled = {
        label: transpile(subexperiments, backend, optimization_level=0)
        for label, subexperiments in experiment.subexperiments.items()
    }
    assert run_cutting_experiment(
        experiment, compiled, backend, shots=32, seed=3
    ) == pytest.approx(-1.0)


def test_cutting_uses_defined_two_qubit_gate_without_matrix_method():
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit import transpile

    definition = QuantumCircuit(2)
    definition.cx(0, 1)
    gate = definition.to_gate(label="defined_cx")
    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.append(gate, [0, 1])
    circuit.x(1)
    circuit.measure([0, 1], [0, 1])

    experiment = prepare_cutting_experiment(circuit, 1)

    assert experiment.metadata["cut_types"] == ["Gate Cut"]
    assert experiment.metadata["subcircuit_widths"] == [1, 1]
    assert circuit.data[1].operation == gate
    backend = BasicSimulator()
    compiled = {
        label: transpile(subexperiments, backend, optimization_level=0)
        for label, subexperiments in experiment.subexperiments.items()
    }
    assert run_cutting_experiment(
        experiment, compiled, backend, shots=4096, seed=4
    ) == pytest.approx(-1.0, abs=0.15)


def test_cut_prunes_zero_weight_maps_before_enumerating():
    pytest.importorskip("qiskit_addon_cutting")
    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    for _ in range(20):
        circuit.rxx(0, 0, 1)
    circuit.measure([0, 1], [0, 1])

    experiment = prepare_cutting_experiment(circuit, 1, max_subexperiments=2)

    assert len(experiment.coefficients) == 1
    assert experiment.metadata["num_subexperiments"] == 2
    assert run_cutting_experiment(
        experiment, experiment.subexperiments, BasicSimulator(), shots=8, seed=4
    ) == pytest.approx(-1.0)


@pytest.mark.parametrize("metadata", [{}, {"num_subexperiments": 100}])
def test_cut_shot_total_uses_executed_subexperiment_count(metadata):
    pytest.importorskip("qiskit_addon_cutting")
    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.x(1)
    circuit.measure([0, 1], [0, 1])
    experiment = replace(prepare_cutting_experiment(circuit, 1), metadata=metadata)

    def compile_subexperiment(subexperiment):
        return [subexperiment], {"depth": 2, "size": 2, "width": 1, "two_qubit_ops": 0}

    result = evaluate_cutting_experiment(
        experiment, BasicSimulator(), compile_subexperiment, execute=True, shots=4
    )

    assert "exec_error" not in result
    assert result["num_subexperiments"] == 2
    assert result["cut_shots_total"] == 8
    assert result["cut_parity_expval"] == pytest.approx(1.0)


def test_cut_ignores_store_to_an_unmeasured_bit():
    pytest.importorskip("qiskit_addon_cutting")
    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.x(1)
    circuit.measure(0, 0)
    circuit.store(circuit.clbits[1], True)

    experiment = prepare_cutting_experiment(circuit, 1)

    assert experiment.measured_qubits == [0]
    assert run_cutting_experiment(
        experiment, experiment.subexperiments, BasicSimulator(), shots=4, seed=5
    ) == pytest.approx(-1.0)


def test_cut_ignores_a_classical_write_in_a_zero_trip_loop():
    pytest.importorskip("qiskit_addon_cutting")
    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.h(1)
    circuit.h(1)
    circuit.measure([0, 1], [0, 1])
    with circuit.for_loop(range(0)):
        circuit.store(circuit.clbits[0], False)

    experiment = prepare_cutting_experiment(circuit, 1)
    assert experiment.measured_qubits == [0, 1]
    assert run_cutting_experiment(
        experiment, experiment.subexperiments, BasicSimulator(), shots=4, seed=5
    ) == pytest.approx(-1.0)


def test_cut_rejects_store_overwriting_a_measurement():
    pytest.importorskip("qiskit_addon_cutting")
    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.measure(0, 0)
    circuit.store(circuit.clbits[0], True)

    with pytest.raises(ValueError, match="only terminal measurements"):
        prepare_cutting_experiment(circuit, 1)


@pytest.mark.parametrize("in_loop", [False, True])
def test_cut_rejects_control_using_a_standalone_classical_variable(in_loop):
    pytest.importorskip("qiskit_addon_cutting")
    circuit = QuantumCircuit(2, 2)

    def add_condition():
        flag = circuit.add_var("flag", True)
        with circuit.if_test(flag):
            circuit.x(0)

    if in_loop:
        with circuit.for_loop(range(1)):
            add_condition()
    else:
        add_condition()
    circuit.measure([0, 1], [0, 1])

    with pytest.raises(ValueError, match="uses classical data"):
        prepare_cutting_experiment(circuit, 1)


def test_cut_sampler_rejects_an_affected_aer_variable_read(monkeypatch):
    aer = pytest.importorskip("qiskit_aer")
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit.circuit.classical import expr, types

    circuit = QuantumCircuit(1, 2)
    flag = circuit.add_var("flag", expr.lift(1, types.Uint(2)))
    circuit.store(circuit.clbits[1], expr.equal(flag, 1))
    circuit.measure(0, 0)
    experiment = CuttingExperiment({0: [circuit]}, [], {}, [0])

    def fail_if_submitted(*args, **kwargs):
        pytest.fail("the cut subexperiment must be rejected before job submission")

    backend = aer.AerSimulator()
    monkeypatch.setattr(aer, "__version__", "0.18.4")
    monkeypatch.setattr(backend, "run", fail_if_submitted)
    with pytest.raises(ValueError, match="Aer 0.18.4.*standalone classical variables"):
        run_cutting_experiment(experiment, experiment.subexperiments, backend, shots=4)
