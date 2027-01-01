# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from copy import deepcopy
from dataclasses import replace
from decimal import Decimal, FloatOperation, localcontext
from fractions import Fraction
from math import pi, prod, sqrt
from types import SimpleNamespace

import numpy as np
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


def test_cut_parity_ignores_unrelated_measured_register(partially_measured_cut):
    from qiskit import ClassicalRegister, QuantumRegister

    experiment = partially_measured_cut
    compiled = {}
    for label, circuits in experiment.subexperiments.items():
        compiled[label] = []
        for circuit in circuits:
            auxiliary = QuantumRegister(1, "auxiliary")
            readout = ClassicalRegister(1, "unrelated_readout")
            augmented = QuantumCircuit(*circuit.qregs, auxiliary, readout)
            augmented.add_bits(list(reversed(circuit.clbits)))
            augmented.add_register(*reversed(circuit.cregs))
            for entry in circuit.data:
                augmented.append(entry)
            augmented.x(auxiliary[0])
            augmented.measure(auxiliary[0], readout[0])
            compiled[label].append(augmented)

    assert run_cutting_experiment(
        experiment, compiled, BasicSimulator(), shots=32, seed=0
    ) == pytest.approx(-1.0)


def test_cut_sampler_preserves_timing_and_layout_with_loose_bits(
    partially_measured_cut,
):
    from qiskit import transpile
    from qiskit.circuit import Clbit
    from qiskit.providers.fake_provider import GenericBackendV2

    experiment = partially_measured_cut
    scheduling_backend = GenericBackendV2(2, seed=0)
    compiled = {
        label: transpile(
            circuits,
            backend=scheduling_backend,
            optimization_level=0,
            scheduling_method="alap",
        )
        for label, circuits in experiment.subexperiments.items()
    }
    originals = []
    for circuits in compiled.values():
        for circuit in circuits:
            # SamplerV2 needs a named register for this extra memory slot.
            circuit.add_bits([Clbit()])
            circuit.metadata["schedule_probe"] = len(originals)
            originals.append(circuit)

    class ScheduleCheckingSimulator(BasicSimulator):
        def run(self, run_input, **options):
            for circuit in run_input:
                original = originals[circuit.metadata["schedule_probe"]]
                assert circuit is not original
                assert circuit.layout == original.layout
                assert circuit.op_start_times == original.op_start_times
                assert circuit._duration == original._duration
                assert circuit._unit == original._unit
            return super().run(run_input, **options)

    assert run_cutting_experiment(
        experiment, compiled, ScheduleCheckingSimulator(), shots=8, seed=0
    ) == pytest.approx(-1.0)


@pytest.mark.parametrize("use_binder", [False, True])
def test_cutting_partitions_independent_static_loop_gates(use_binder):
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit.circuit import ForLoopOp

    circuit = QuantumCircuit(3, 1)
    indices = range(1, 4)
    with circuit.for_loop(indices) as parameter:
        circuit.rx(parameter * pi / 2 if use_binder else pi, 2)
        circuit.barrier(0, 2)
        circuit.z(0)
    circuit.measure(2, 0)

    experiment = prepare_cutting_experiment(circuit, 1)

    assert experiment is not None
    assert experiment.metadata["subcircuit_widths"] == [1, 1]
    assert experiment.metadata["cut_count"] == 0
    assert experiment.metadata["sampling_overhead"] == 1.0
    loops = {}
    for batch in experiment.subexperiments.values():
        (subexperiment,) = batch
        (loop,) = [
            entry.operation
            for entry in subexperiment.data
            if isinstance(entry.operation, ForLoopOp)
        ]
        indexset, binder, body = loop.params
        assert indexset == indices
        (entry,) = body.data
        loops[entry.operation.name] = binder
    assert loops == {"rx": parameter if use_binder else None, "z": None}

    aer = pytest.importorskip("qiskit_aer")
    assert run_cutting_experiment(
        experiment,
        experiment.subexperiments,
        aer.AerSimulator(max_parallel_threads=1),
        shots=8,
        seed=0,
    ) == pytest.approx(-1.0)


def test_cutting_partitions_nested_static_loops_with_bound_parameters():
    aer = pytest.importorskip("qiskit_aer")
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit.circuit import ForLoopOp

    circuit = QuantumCircuit(3, 1)
    with circuit.for_loop(range(1, 3)) as outer:
        circuit.x(0)
        with circuit.for_loop(range(1, 4)) as inner:
            circuit.rx((outer + inner) * pi, 2)
            circuit.barrier(0, 1, 2)
            circuit.z(0)
    circuit.measure(2, 0)
    experiment = prepare_cutting_experiment(circuit, 1)

    assert experiment is not None
    assert experiment.metadata["subcircuit_widths"] == [1, 1]
    assert experiment.metadata["cut_count"] == 0
    for (subexperiment,) in experiment.subexperiments.values():
        (outer_loop,) = [
            entry.operation
            for entry in subexperiment.data
            if isinstance(entry.operation, ForLoopOp)
        ]
        (inner_loop,) = [
            entry.operation
            for entry in outer_loop.blocks[0].data
            if isinstance(entry.operation, ForLoopOp)
        ]
        assert outer_loop.params[0] == range(1, 3)
        assert inner_loop.params[0] == range(1, 4)
        if inner_loop.params[1] is not None:
            assert outer_loop.params[1] == outer
            assert inner_loop.params[1] == inner

    assert run_cutting_experiment(
        experiment,
        experiment.subexperiments,
        aer.AerSimulator(max_parallel_threads=1),
        shots=8,
        seed=0,
    ) == pytest.approx(-1.0)


@pytest.mark.parametrize("free_parameter", [False, True])
def test_cut_sampler_distinguishes_bound_loop_parameters_inside_a_branch(
    free_parameter,
):
    aer = pytest.importorskip("qiskit_aer")
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit.circuit import ForLoopOp, Parameter
    from qiskit.circuit.classical import expr

    circuit = QuantumCircuit(2, 1)
    circuit.x(0)
    with circuit.for_loop(range(1, 4)) as angle:
        circuit.rx(angle * pi / 2, 1)
    circuit.measure(1, 0)
    experiment = prepare_cutting_experiment(circuit, 1)
    assert experiment is not None

    compiled = {}
    for label, circuits in experiment.subexperiments.items():
        compiled[label] = []
        for subexperiment in circuits:
            wrapped = subexperiment.copy_empty_like()
            for entry in subexperiment.data:
                if isinstance(entry.operation, ForLoopOp):
                    with wrapped.if_test(expr.lift(True)):
                        wrapped.append(entry)
                        if free_parameter:
                            wrapped.rz(Parameter("free_angle"), entry.qubits[0])
                else:
                    wrapped.append(entry)
            compiled[label].append(wrapped)

    backend = aer.AerSimulator(max_parallel_threads=1)
    if free_parameter:
        with pytest.raises(ValueError, match="number of parameters"):
            run_cutting_experiment(experiment, compiled, backend, shots=8, seed=19)
    else:
        assert run_cutting_experiment(
            experiment, compiled, backend, shots=8, seed=19
        ) == pytest.approx(-1.0)


def test_cut_sampler_runs_a_repeated_bound_loop_with_an_early_break():
    aer = pytest.importorskip("qiskit_aer")
    pytest.importorskip("qiskit_addon_cutting")

    circuit = QuantumCircuit(2, 1)
    with circuit.for_loop([1, 1, 2]) as index:
        circuit.rx(index * pi, 1)
        circuit.break_loop()
    circuit.z(0)
    circuit.measure(1, 0)
    experiment = prepare_cutting_experiment(circuit, 1)
    assert experiment is not None

    assert run_cutting_experiment(
        experiment,
        experiment.subexperiments,
        aer.AerSimulator(max_parallel_threads=1),
        shots=8,
        seed=0,
    ) == pytest.approx(-1.0)


def test_cut_finder_splits_static_loops_without_changing_wires_or_phase():
    pytest.importorskip("qiskit_addon_cutting")

    circuit = QuantumCircuit(3)
    body = QuantumCircuit(3, global_phase=pi / 3)
    body.x(2)
    body.z(0)
    circuit.for_loop(range(3), None, body, [2, 1, 0], [])

    planned, metadata = find_cuts_best_effort(circuit, 1)

    assert metadata["cuts"] == []
    assert metadata["sampling_overhead"] == 1.0
    assert metadata["minimum_reached"]
    assert planned.qubits == circuit.qubits
    assert len(planned.data) == 2
    phases = []
    wires = {}
    for entry in planned.data:
        (block,) = entry.operation.blocks
        assert entry.operation.params[0] == range(3)
        (gate,) = block.data
        (wire,) = entry.qubits
        wires[gate.operation.name] = planned.find_bit(wire).index
        phases.append(block.global_phase)
    assert wires == {"x": 0, "z": 2}
    assert sum(phases) == pytest.approx(pi / 3)


def test_cut_finder_ignores_oversized_zero_trip_loop():
    pytest.importorskip("qiskit_addon_cutting")

    circuit = QuantumCircuit(3)
    circuit.x(0)
    with circuit.for_loop(range(0)):
        circuit.cx(0, 1)
    circuit.x(2)
    authored = circuit.copy()

    planned, metadata = find_cuts_best_effort(circuit, 1)

    assert metadata == {"cuts": [], "sampling_overhead": 1.0, "minimum_reached": True}
    expected = QuantumCircuit(3)
    expected.x(0)
    expected.x(2)
    assert planned == expected
    assert circuit == authored


def test_cutting_partitions_static_loops_with_independent_resets():
    pytest.importorskip("qiskit_addon_cutting")
    aer = pytest.importorskip("qiskit_aer")

    circuit = QuantumCircuit(2)
    circuit.x(0)
    with circuit.for_loop(range(3)):
        circuit.x(1)
        circuit.reset(0)

    planned, metadata = find_cuts_best_effort(circuit, 1)

    assert metadata["cuts"] == []
    loop_operations = {}
    for entry in planned.get_instructions("for_loop"):
        (wire,) = entry.qubits
        (operation,) = entry.operation.blocks[0].data
        loop_operations[planned.find_bit(wire).index] = operation.operation.name
    assert loop_operations == {0: "reset", 1: "x"}

    experiment = prepare_cutting_experiment(circuit.measure_all(inplace=False), 1)

    assert experiment.metadata["subcircuit_widths"] == [1, 1]
    assert experiment.metadata["cut_count"] == 0
    assert experiment.metadata["sampling_overhead"] == 1.0
    assert (
        run_cutting_experiment(
            experiment,
            experiment.subexperiments,
            aer.AerSimulator(max_parallel_threads=1),
            shots=8,
            seed=5,
        )
        == -1.0
    )


@pytest.mark.parametrize("mode", ["finder", "experiment"])
@pytest.mark.parametrize(
    "jump, expected", [("break_loop", -1.0), ("continue_loop", 1.0)]
)
def test_cutting_splits_static_loops_at_unconditional_jumps(mode, jump, expected):
    pytest.importorskip("qiskit_addon_cutting")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit.circuit import ClassicalRegister, ForLoopOp

    from qbalance.execution import run_counts
    from qbalance.mitigation.zne import parity_expectation_value

    circuit = QuantumCircuit(3)
    circuit.x(2)
    with circuit.for_loop(range(1, 4)) as index:
        circuit.rx(index * pi, 0)
        circuit.x(1)
        getattr(circuit, jump)()
        circuit.cx(0, 2)
    authored = circuit.copy()

    def measured(source):
        result = source.copy()
        readout = ClassicalRegister(3, "readout")
        result.add_register(readout)
        result.measure(range(3), readout)
        return result

    backend = aer.AerSimulator(max_parallel_threads=1)
    uncut = run_counts(backend, measured(circuit), shots=8, seed_simulator=5)
    assert parity_expectation_value(uncut) == expected
    if mode == "finder":
        planned, metadata = find_cuts_best_effort(circuit, 1)
        assert metadata["cuts"] == []
        loops = [
            entry for entry in planned.data if isinstance(entry.operation, ForLoopOp)
        ]
        assert [len(entry.qubits) for entry in loops] == [1, 1]
        for entry in loops:
            body = entry.operation.blocks[0]
            assert body.data[-1].operation.name == jump
            assert body.data[-1].operation.num_qubits == 1
        counts = run_counts(backend, measured(planned), shots=8, seed_simulator=5)
        assert parity_expectation_value(counts) == expected
    else:
        experiment = prepare_cutting_experiment(measured(circuit), 1)
        assert experiment.metadata["subcircuit_widths"] == [1, 1, 1]
        assert experiment.metadata["cut_count"] == 0
        assert (
            run_cutting_experiment(
                experiment, experiment.subexperiments, backend, shots=8, seed=5
            )
            == expected
        )
    assert circuit == authored


def test_cut_search_leaves_a_fitting_wide_loop_intact():
    pytest.importorskip("qiskit_addon_cutting")

    circuit = QuantumCircuit(7, 2)
    circuit.x(0)
    circuit.barrier(0, 2, label="qbalance-cut-2")
    with circuit.for_loop(range(2)):
        circuit.cx(0, 1)
        circuit.cx(1, 2)
    circuit.x(3)
    for i in range(3, 6):
        circuit.cx(i, i + 1)
    circuit.measure([2, 6], [0, 1])

    unitary = circuit.remove_final_measurements(inplace=False)
    plan, metadata = find_cuts_best_effort(unitary, 3)
    (loop,) = plan.get_instructions("for_loop")
    assert loop.qubits == tuple(unitary.qubits[:3])
    assert loop.operation == unitary.data[2].operation
    (barrier,) = plan.get_instructions("barrier")
    assert barrier.operation.label == "qbalance-cut-2"
    ((kind, index),) = metadata["cuts"]
    assert kind == "Gate Cut"
    assert set(plan.data[index].qubits) <= set(unitary.qubits[3:])

    experiment = prepare_cutting_experiment(circuit, 3)
    assert experiment is not None
    assert experiment.metadata["cut_count"] == 1
    assert sorted(experiment.metadata["subcircuit_widths"]) == [1, 3, 3]

    aer = pytest.importorskip("qiskit_aer")
    assert run_cutting_experiment(
        experiment,
        experiment.subexperiments,
        aer.AerSimulator(max_parallel_threads=1),
        shots=1024,
        seed=17,
    ) == pytest.approx(1.0, abs=0.05)


@pytest.mark.parametrize("nested", [False, True])
def test_cut_sampler_rejects_free_parameters_alongside_a_loop_binder(nested):
    aer = pytest.importorskip("qiskit_aer")
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit.circuit import Parameter

    circuit = QuantumCircuit(2, 1)
    angle = Parameter("angle")
    with circuit.for_loop(range(1, 4)) as parameter:
        if nested:
            with circuit.for_loop(range(1, 3)) as inner:
                circuit.rx(parameter * inner * angle, 1)
        else:
            circuit.rx(parameter * angle, 1)
        circuit.z(0)
    circuit.measure(1, 0)
    experiment = prepare_cutting_experiment(circuit, 1)
    assert experiment is not None

    with pytest.raises(ValueError, match="number of parameters"):
        run_cutting_experiment(
            experiment, experiment.subexperiments, aer.AerSimulator(), shots=8
        )


def test_cut_sampler_runs_an_aer_batch_with_conditionals_on_unused_qubits():
    aer = pytest.importorskip("qiskit_aer")
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit import ClassicalRegister, QuantumRegister

    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    experiment = prepare_cutting_experiment(circuit, 1)
    assert experiment is not None
    compiled = {
        label: list(batch) for label, batch in experiment.subexperiments.items()
    }
    batch = next(iter(compiled.values()))
    assert len(batch) > 1
    first = batch[0]
    aux = QuantumRegister(2, "auxiliary")
    selector = ClassicalRegister(1, "selector")
    branched = QuantumCircuit(aux, *first.qregs, *first.cregs, selector)
    branched.measure(aux[1], selector[0])
    with branched.if_test((selector[0], 0)):
        branched.z(first.qubits[0])
    with branched.if_test((selector[0], 1)):
        branched.z(aux[0])
    for entry in first.data:
        branched.append(entry)
    batch[0] = branched
    backend = aer.AerSimulator(enable_truncation=True, max_parallel_threads=1)

    expected = run_cutting_experiment(
        experiment, experiment.subexperiments, backend, shots=64, seed=11
    )
    actual = run_cutting_experiment(experiment, compiled, backend, shots=64, seed=11)

    assert actual == pytest.approx(expected)
    assert backend.options.enable_truncation is True


@pytest.mark.parametrize("alias_noise, expected_parity", [(False, -1.0), (True, 1.0)])
def test_cut_sampler_preserves_aer_native_alias_calibration(
    alias_noise, expected_parity
):
    aer = pytest.importorskip("qiskit_aer")
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit.circuit import Measure
    from qiskit.circuit.library import XGate, ZGate
    from qiskit.transpiler import Target
    from qiskit_aer.noise import NoiseModel, pauli_error

    from qbalance import StrategySpec
    from qbalance.transpile import compile_one

    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.z(1)
    circuit.measure([0, 1], [0, 1])
    experiment = prepare_cutting_experiment(circuit, 1)
    assert experiment is not None
    assert len(experiment.subexperiments) == 2

    target = Target(num_qubits=1)
    target.add_instruction(XGate(), {(0,): None}, name="drive_x")
    target.add_instruction(ZGate(), {(0,): None})
    target.add_instruction(Measure(), {(0,): None})
    noise = None
    if alias_noise:
        noise = NoiseModel(basis_gates=["x", "z"])
        noise.add_quantum_error(pauli_error([("X", 1.0)]), "drive_x", [0])
    backend = aer.AerSimulator(target=target, noise_model=noise, max_parallel_threads=1)
    spec = StrategySpec(optimization_level=0)
    compiled = {
        label: [compile_one(subcircuit, backend, spec)[0] for subcircuit in batch]
        for label, batch in experiment.subexperiments.items()
    }
    (pulse_circuit,) = [
        subcircuit
        for batch in compiled.values()
        for subcircuit in batch
        if "drive_x" in subcircuit.count_ops()
    ]

    parity = run_cutting_experiment(experiment, compiled, backend, shots=8, seed=7)

    assert parity == pytest.approx(expected_parity)
    assert pulse_circuit.data[0].operation.name == "drive_x"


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


@pytest.mark.parametrize("inside_branch", [False, True])
@pytest.mark.parametrize("change", ["wrap_readout", "write_qpd_flag"])
def test_cut_sampler_validates_readouts_inside_instruction_definitions(
    change, inside_branch
):
    pytest.importorskip("qiskit_addon_cutting")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit.circuit import IfElseOp, Instruction, Measure
    from qiskit.circuit.classical import expr

    class MacroSimulator(aer.AerSimulator):
        def run(self, circuits, **options):
            expanded = []
            for part in circuits:
                flat = part.copy_empty_like()
                for entry in part.data:
                    if isinstance(entry.operation, IfElseOp):
                        # Each test branch has a literal true condition.
                        flat.compose(
                            entry.operation.blocks[0],
                            entry.qubits,
                            entry.clbits,
                            inplace=True,
                        )
                    else:
                        flat.append(entry)
                expanded.append(flat.decompose(gates_to_decompose="readout_macro"))
            return super().run(expanded, **options)

    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.h(1)
    circuit.h(1)
    circuit.measure([0, 1], [0, 1])
    experiment = prepare_cutting_experiment(circuit, 1)
    compiled = {
        label: list(parts) for label, parts in experiment.subexperiments.items()
    }
    label = next(iter(compiled))
    original = compiled[label][0]
    replacement = original.copy_empty_like()

    def append_macro(body, qubits, clbits):
        macro = Instruction("readout_macro", body.num_qubits, body.num_clbits, [])
        macro.definition = body
        if inside_branch:
            with replacement.if_test(expr.lift(True)):
                replacement.append(macro, qubits, clbits)
        else:
            replacement.append(macro, qubits, clbits)

    for entry in original.data:
        if change == "wrap_readout" and isinstance(entry.operation, Measure):
            body = QuantumCircuit(1, 1)
            body.measure(0, 0)
            append_macro(body, entry.qubits, entry.clbits)
        else:
            replacement.append(entry)
    if change == "write_qpd_flag":
        qpd = next(reg for reg in original.cregs if reg.name == "qpd_measurements")
        body = QuantumCircuit(qpd)
        body.store(qpd[0], True)
        append_macro(body, [], [qpd[0]])
    compiled[label][0] = replacement
    backend = MacroSimulator(max_parallel_threads=1)

    if change == "write_qpd_flag":
        with pytest.raises(ValueError, match="changed a reconstruction readout"):
            run_cutting_experiment(experiment, compiled, backend, shots=8, seed=0)
    else:
        assert run_cutting_experiment(
            experiment, compiled, backend, shots=8, seed=0
        ) == pytest.approx(-1.0)


@pytest.mark.parametrize("clear_flag", [False, True])
def test_cut_sampler_validates_classical_writes_to_the_qpd_register(
    clear_flag, monkeypatch
):
    pytest.importorskip("qiskit_addon_cutting")
    aer = pytest.importorskip("qiskit_aer")

    circuit = QuantumCircuit(2, 2)
    circuit.x([0, 1])
    circuit.measure([0, 1], [0, 1])
    experiment = prepare_cutting_experiment(circuit, 1)
    compiled = {
        label: [subexperiment.copy() for subexperiment in group]
        for label, group in experiment.subexperiments.items()
    }
    first = next(iter(compiled.values()))[0]
    qpd = next(
        register for register in first.cregs if register.name == "qpd_measurements"
    )
    first.store(qpd[0], True)
    backend = aer.AerSimulator()

    if clear_flag:
        first.store(qpd[0], False)
        parity = run_cutting_experiment(experiment, compiled, backend, shots=8, seed=1)
        assert parity == 1.0
        return

    def unexpected_submission(*args, **kwargs):
        pytest.fail("a classical write changed a QPD flag before submission")

    monkeypatch.setattr(backend, "run", unexpected_submission)
    with pytest.raises(ValueError, match="changed a reconstruction readout"):
        run_cutting_experiment(experiment, compiled, backend, shots=8, seed=1)


def test_cut_sampler_allows_conditional_measurements_into_ancillary_slots():
    pytest.importorskip("qiskit_addon_cutting")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister

    circuit = QuantumCircuit(2, 2)
    circuit.x([0, 1])
    circuit.measure([0, 1], [0, 1])
    experiment = prepare_cutting_experiment(circuit, 1)
    compiled = {
        label: [part.copy() for part in group]
        for label, group in experiment.subexperiments.items()
    }
    first = next(iter(compiled.values()))[0]
    observable = next(
        reg for reg in first.cregs if reg.name == "observable_measurements"
    )
    ancillary = ClassicalRegister(1, "ancillary")
    first.add_register(ancillary)
    with first.if_test((observable[0], 1)):
        first.measure(0, ancillary[0])

    assert (
        run_cutting_experiment(
            experiment,
            compiled,
            aer.AerSimulator(max_parallel_threads=1),
            shots=8,
            seed=1,
        )
        == 1.0
    )


def test_cut_sampler_rejects_a_reconstruction_slot_measured_on_only_some_paths():
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit import ClassicalRegister

    class NoSubmissionBackend(BasicSimulator):
        def run(self, *args, **kwargs):
            pytest.fail(
                "a conditionally missing reconstruction readout reached the backend"
            )

    circuit = QuantumCircuit(2, 2)
    circuit.x([0, 1])
    circuit.measure([0, 1], [0, 1])
    experiment = prepare_cutting_experiment(circuit, 1)
    compiled = {
        label: list(group) for label, group in experiment.subexperiments.items()
    }
    first = next(iter(compiled.values()))
    conditional = first[0].copy_empty_like()
    observable = next(
        reg for reg in conditional.cregs if reg.name == "observable_measurements"
    )
    selector = ClassicalRegister(1, "selector")
    conditional.add_register(selector)
    conditional.h(0)
    conditional.measure(0, selector[0])
    with conditional.if_test((selector[0], 1)):
        conditional.measure(0, observable[0])
    first[0] = conditional

    with pytest.raises(ValueError, match="reconstruction readout"):
        run_cutting_experiment(experiment, compiled, NoSubmissionBackend(), shots=8)


@pytest.mark.parametrize(
    ("clear_flag", "measure", "expected"),
    [(False, False, None), (True, False, 1.0), (False, True, -1.0)],
)
def test_cut_sampler_requires_readout_for_a_nonzero_classical_qpd_flag(
    clear_flag, measure, expected
):
    pytest.importorskip("qiskit_addon_cutting")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister
    from qiskit.quantum_info import PauliList
    from qiskit_addon_cutting.qpd import WeightType

    circuit = QuantumCircuit(1)
    observable = ClassicalRegister(1, "observable_measurements")
    qpd = ClassicalRegister(1, "qpd_measurements")
    circuit.add_register(observable, qpd)
    circuit.store(qpd[0], True)
    if clear_flag:
        circuit.store(qpd[0], False)
    if measure:
        # Aer now supplies memory. The identity observable ignores this bit.
        circuit.measure(0, observable[0])
    partitions = {0: [circuit]}
    experiment = CuttingExperiment(
        partitions, [(1.0, WeightType.EXACT)], {0: PauliList(["I"])}, [0]
    )
    backend = aer.AerSimulator(max_parallel_threads=1)

    if expected is None:
        with pytest.raises(ValueError, match="potentially nonzero classical QPD flag"):
            run_cutting_experiment(experiment, partitions, backend, shots=4, seed=0)
    else:
        assert (
            run_cutting_experiment(experiment, partitions, backend, shots=4, seed=0)
            == expected
        )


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


@pytest.mark.parametrize("layout", ["gate_cut", "wide_readout_with_identity_partition"])
def test_z_parity_matches_addon_reconstruction_for_the_same_shots(layout, monkeypatch):
    addon = pytest.importorskip("qiskit_addon_cutting")
    from qiskit.primitives import BackendSamplerV2

    from qbalance.execution.runner import _offset_simulator_seed

    if layout == "gate_cut":
        width = 1
        circuit = QuantumCircuit(3, 3)
        circuit.ry(0.7, 0)
        circuit.cx(0, 1)
        circuit.x(2)
        circuit.measure([0, 1, 2], [2, 1, 0])
    else:
        width = 9
        circuit = QuantumCircuit(10, 9)
        circuit.ry(0.7, 0)
        for qubit in range(1, width):
            circuit.cx(qubit - 1, qubit)
        circuit.x(9)
        circuit.measure(range(width), range(width))

    experiment = prepare_cutting_experiment(circuit, width)
    backend = BasicSimulator()
    seed, shots = 479, 1500
    samples = {
        label: BackendSamplerV2(
            backend=backend,
            options={
                "default_shots": shots,
                "seed_simulator": _offset_simulator_seed(seed, i),
            },
        )
        .run(subexperiments)
        .result()
        for i, (label, subexperiments) in enumerate(experiment.subexperiments.items())
    }
    (expected,) = addon.reconstruct_expectation_values(
        samples, experiment.coefficients, experiment.subobservables
    )

    def unexpected_slow_path(*args, **kwargs):
        pytest.fail("a single Z observable should use joint shot parity aggregation")

    monkeypatch.setattr(addon, "reconstruct_expectation_values", unexpected_slow_path)
    actual = run_cutting_experiment(
        experiment, experiment.subexperiments, backend, shots, seed
    )

    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_cut_reconstruction_preserves_cancellation_between_partition_products():
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit import ClassicalRegister, QuantumRegister
    from qiskit.quantum_info import PauliList
    from qiskit_addon_cutting.qpd import WeightType

    class FixedMemoryBackend(BasicSimulator):
        # The first two terms both have product 9 / 7**3, from different
        # partitions. Their coefficients cancel and leave the third term.
        numerators = iter(((3, 3, 7), (3, 1, 7), (1, 3, 7)))

        def run(self, run_input, **options):
            result = super().run(run_input, **options).result()
            for entry, numerator in zip(
                result.results, next(self.numerators), strict=True
            ):
                odd = (entry.shots - numerator) // 2
                entry.data.memory = ["0x1"] * odd + ["0x0"] * (entry.shots - odd)
            return SimpleNamespace(result=lambda: result)

    circuit = QuantumCircuit(
        QuantumRegister(1, "q"),
        ClassicalRegister(1, "observable_measurements"),
        ClassicalRegister(1, "qpd_measurements"),
    )
    circuit.measure(0, 0)
    experiment = CuttingExperiment(
        subexperiments={label: [circuit] * 3 for label in range(3)},
        coefficients=[(weight, WeightType.EXACT) for weight in (1e16, -1e16, 1.0)],
        subobservables={label: PauliList(["Z"]) for label in range(3)},
        measured_qubits=[0, 1, 2],
    )

    actual = run_cutting_experiment(
        experiment, experiment.subexperiments, FixedMemoryBackend(), shots=7, seed=2
    )

    assert actual == 1.0


def test_cut_partitions_do_not_share_aer_shot_seeds():
    pytest.importorskip("qiskit_addon_cutting")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister

    class RecordingSimulator(aer.AerSimulator):
        def run(self, circuits, **options):
            result = super().run(circuits, **options).result()
            self.memories.append(result.get_memory())
            assert not result.results[0].metadata["measure_sampling"]
            return SimpleNamespace(result=lambda: result)

    circuit = QuantumCircuit(2, 2)
    circuit.h([0, 1])
    circuit.measure([0, 1], [0, 1])
    experiment = prepare_cutting_experiment(circuit, 1)
    compiled = {}
    for label, (subexperiment,) in experiment.subexperiments.items():
        dynamic = subexperiment.copy()
        verification = ClassicalRegister(1, "verification")
        dynamic.add_register(verification)
        readout = next(r for r in dynamic.cregs if r.name == "observable_measurements")
        with dynamic.if_test((readout[0], 1)):
            dynamic.x(0)
        dynamic.measure(0, verification[0])
        compiled[label] = [dynamic]

    backend = RecordingSimulator(max_parallel_threads=1)
    backend.memories = []
    first = run_cutting_experiment(experiment, compiled, backend, shots=64, seed=0)
    # With neighboring job seeds, Aer's per-shot seed increments reuse 63 of
    # 64 random streams in both partitions, biasing their product estimator.
    assert backend.memories[0][1:] != backend.memories[1][:-1]

    second = run_cutting_experiment(experiment, compiled, backend, shots=64, seed=0)
    assert backend.memories[:2] == backend.memories[2:]
    assert first == second


def test_cut_sampler_seeds_each_backend_batch_separately():
    pytest.importorskip("qiskit_addon_cutting")

    class LimitedSimulator(BasicSimulator):
        @property
        def max_circuits(self):
            return 2

        def run(self, circuits, **options):
            assert 0 < len(circuits) <= self.max_circuits
            self.seeds.append(options["seed_simulator"])
            return super().run(circuits, **options)

    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    experiment = prepare_cutting_experiment(circuit, max_subcircuit_qubits=1)
    backend = LimitedSimulator()
    backend.seeds = []
    shots, seed = 16, (1 << 63) - 1
    result = run_cutting_experiment(
        experiment, experiment.subexperiments, backend, shots, seed
    )

    assert len(backend.seeds) == len(set(backend.seeds)) == 6
    assert backend.seeds[0] == seed
    assert all(0 <= item < 1 << 63 for item in backend.seeds)
    before = backend.seeds.copy()
    assert (
        run_cutting_experiment(
            experiment, experiment.subexperiments, backend, shots, seed
        )
        == result
    )
    assert backend.seeds == before * 2


@pytest.mark.parametrize("limit", [None, 2], ids=["run-only", "legacy-limit"])
def test_cut_sampler_runs_backends_without_backendv2_properties(limit):
    pytest.importorskip("qiskit_addon_cutting")
    batches = []

    class RunnableBackend:
        def run(self, circuits, *, shots, memory, seed_simulator):
            batches.append(len(circuits))
            return BasicSimulator().run(
                circuits, shots=shots, memory=memory, seed_simulator=seed_simulator
            )

    class LimitedLegacyBackend(RunnableBackend):
        def configuration(self):
            return SimpleNamespace(max_experiments=limit)

    class ReferenceSimulator(BasicSimulator):
        @property
        def max_circuits(self):
            return limit

    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    experiment = prepare_cutting_experiment(circuit, 1)
    reference = run_cutting_experiment(
        experiment, experiment.subexperiments, ReferenceSimulator(), shots=16, seed=7
    )
    backend = RunnableBackend() if limit is None else LimitedLegacyBackend()

    reconstructed = run_cutting_experiment(
        experiment, experiment.subexperiments, backend, shots=16, seed=7
    )

    assert batches == ([6, 6] if limit is None else [2] * 6)
    assert reconstructed == reference


@pytest.mark.filterwarnings("error::DeprecationWarning")
def test_cut_sampler_runs_ibm_fake_backend_with_warnings_as_errors():
    pytest.importorskip("qiskit_addon_cutting")
    pytest.importorskip("qiskit_aer")
    fake_provider = pytest.importorskip("qiskit_ibm_runtime.fake_provider")
    from qiskit import transpile

    circuit = QuantumCircuit(2, 2)
    circuit.x([0, 1])
    circuit.measure([0, 1], [0, 1])
    experiment = prepare_cutting_experiment(circuit, 1)
    backend = fake_provider.FakeManilaV2()
    backend.set_options(max_parallel_threads=1)
    compiled = {
        label: transpile(circuits, backend, optimization_level=0, seed_transpiler=2)
        for label, circuits in experiment.subexperiments.items()
    }

    parity = run_cutting_experiment(experiment, compiled, backend, shots=128, seed=2)

    assert 0.0 < parity <= 1.0


@pytest.mark.parametrize("seed", [None, 7], ids=["backend-default", "explicit"])
def test_cut_sampler_respects_configured_backend_seed(seed):
    pytest.importorskip("qiskit_addon_cutting")

    class RecordingSimulator(BasicSimulator):
        def run(self, circuits, **options):
            result = super().run(circuits, **options).result()
            seeds.append(result.results[0].seed_simulator)
            memories.append(result.get_memory())
            return SimpleNamespace(result=lambda: result)

    circuit = QuantumCircuit(2, 2)
    circuit.h([0, 1])
    circuit.measure([0, 1], [0, 1])
    experiment = prepare_cutting_experiment(circuit, 1)
    backend = RecordingSimulator(seed_simulator=112)
    seeds = []
    memories = []

    first = run_cutting_experiment(
        experiment, experiment.subexperiments, backend, shots=32, seed=seed
    )
    second = run_cutting_experiment(
        experiment, experiment.subexperiments, backend, shots=32, seed=seed
    )

    assert seeds[0] == (112 if seed is None else seed)
    assert len(set(seeds[:2])) == 2
    assert seeds[:2] == seeds[2:]
    assert memories[:2] == memories[2:]
    assert first == second
    assert backend.options.seed_simulator == 112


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


def test_cut_sampler_combines_equivalent_count_keys(partially_measured_cut):
    from qiskit.result.models import ExperimentResultData

    class PaddedBinaryBackend(BasicSimulator):
        def run(self, run_input, **options):
            options["memory"] = False
            result = super().run(run_input, **options).result()
            for entry in result.results:
                counts = {}
                for key, frequency in entry.data.counts.items():
                    digits = f"{int(key, 16):b}"
                    counts[f"0b{digits}"] = frequency // 2
                    counts[f"0b0{digits}"] = frequency - frequency // 2
                entry.data = ExperimentResultData(counts=counts)
            return SimpleNamespace(result=lambda: result)

    experiment = partially_measured_cut
    assert run_cutting_experiment(
        experiment, experiment.subexperiments, PaddedBinaryBackend(), shots=8, seed=0
    ) == pytest.approx(-1.0)


def test_cut_sampler_rejects_a_single_text_value_as_shot_memory(partially_measured_cut):
    from qiskit.result.models import ExperimentResultData

    class TextMemoryBackend(BasicSimulator):
        def run(self, run_input, **options):
            result = super().run(run_input, **options).result()
            for entry in result.results:
                entry.data = ExperimentResultData(memory="0" * entry.shots)
            return SimpleNamespace(result=lambda: result)

    experiment = partially_measured_cut
    with pytest.raises(ValueError, match="invalid shot memory"):
        run_cutting_experiment(
            experiment, experiment.subexperiments, TextMemoryBackend(), shots=8, seed=0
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
    with pytest.raises(ValueError, match=r"does not fit \d+ (classical )?bits"):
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


@pytest.mark.parametrize("prepare", [prepare_cutting_experiment, find_cuts_best_effort])
@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("max_backjumps", True),
        ("max_backjumps", 0.5),
        ("max_backjumps", -1),
        ("max_gamma", np.bool_(True)),
        ("max_gamma", float("nan")),
        ("max_gamma", 0.5),
        ("max_gamma", "2"),
    ],
)
def test_cutting_validates_search_limits_even_when_no_search_is_needed(
    prepare, option, value
):
    with pytest.raises(ValueError, match=rf"{option} must be"):
        prepare(QuantumCircuit(1), 1, **{option: value})


@pytest.mark.parametrize("prepare", [prepare_cutting_experiment, find_cuts_best_effort])
@pytest.mark.parametrize(("backjumps", "gamma"), [(0, 1.25), (None, float("inf"))])
def test_cutting_retains_valid_search_limits(prepare, backjumps, gamma):
    pytest.importorskip("qiskit_addon_cutting")
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)

    result = prepare(circuit, 1, max_backjumps=backjumps, max_gamma=gamma)

    metadata = result[1] if isinstance(result, tuple) else result.metadata
    assert metadata["sampling_overhead"] == pytest.approx(9.0)


@pytest.mark.parametrize("prepare", [prepare_cutting_experiment, find_cuts_best_effort])
@pytest.mark.parametrize("gamma", [Decimal("1.25"), Decimal("Infinity")])
def test_cut_search_preserves_decimal_context(prepare, gamma):
    pytest.importorskip("qiskit_addon_cutting")
    circuit = QuantumCircuit(2)
    circuit.cx(0, 1)

    with localcontext() as context:
        context.clear_flags()
        context.traps[FloatOperation] = True
        result = prepare(circuit, 1, max_gamma=gamma)
        assert not any(context.flags.values())

    metadata = result[1] if isinstance(result, tuple) else result.metadata
    assert metadata["sampling_overhead"] == 9.0


@pytest.mark.parametrize("limit", [0, False, 1.5, float("nan"), float("inf")])
@pytest.mark.parametrize("width", [1, 2])
def test_cutting_requires_a_positive_integral_subexperiment_limit(limit, width):
    circuit = QuantumCircuit(2, 2)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])

    with pytest.raises(
        ValueError, match="max_subexperiments must be a positive integer"
    ):
        prepare_cutting_experiment(circuit, width, max_subexperiments=limit)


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


@pytest.mark.parametrize(
    "name", ["delay", "barrier", "cut_wire", "qpd_measure", "QpD_Measure"]
)
def test_cutting_preserves_a_gate_that_shares_a_reserved_name(name):
    pytest.importorskip("qiskit_addon_cutting")
    definition = QuantumCircuit(1, name=name)
    definition.x(0)
    circuit = QuantumCircuit(2, 1)
    circuit.append(definition.to_gate(), [0])
    circuit.measure(0, 0)

    experiment = prepare_cutting_experiment(circuit, 1)

    assert experiment.metadata["cut_count"] == 0
    assert run_cutting_experiment(
        experiment, experiment.subexperiments, BasicSimulator(), shots=8, seed=0
    ) == pytest.approx(-1.0)


@pytest.mark.parametrize("name", ["move", "csxdg", "swap"])
def test_cut_finder_uses_the_actual_gate_under_a_reserved_name(name):
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit.circuit.library import CXGate, UnitaryGate

    gate = UnitaryGate(CXGate().to_matrix())
    gate.name = name
    circuit = QuantumCircuit(2)
    circuit.append(gate, [0, 1])

    _, metadata = find_cuts_best_effort(circuit, 1)

    assert metadata["sampling_overhead"] == pytest.approx(9.0)


@pytest.mark.parametrize("repetitions, cut_kind", [(1, "Gate Cut"), (3, "Wire Cut")])
def test_cut_finder_keeps_the_original_definition_of_an_uncut_gate(
    repetitions, cut_kind
):
    pytest.importorskip("qiskit_addon_cutting")

    body = QuantumCircuit(2, name="calibrated_entangler")
    body.cx(0, 1)
    gate = body.to_gate(label="physical pulse")
    circuit = QuantumCircuit(3, 1)
    for target in (1, 2):
        for _ in range(repetitions):
            circuit.cx(0, target)
    circuit.append(gate, [2, 0])
    circuit.measure(2, 0)

    unitary = circuit.remove_final_measurements(inplace=False)
    planned, metadata = find_cuts_best_effort(unitary, 2)
    ((kind, index),) = metadata["cuts"]
    assert kind == cut_kind
    (retained,) = planned.get_instructions(gate.name)
    assert retained.qubits == (unitary.qubits[2], unitary.qubits[0])
    assert retained.operation == gate
    assert retained.operation.label == gate.label
    assert index < len(planned.data) - 1

    experiment = prepare_cutting_experiment(circuit, 2)
    assert experiment is not None
    partitions = [
        batch
        for batch in experiment.subexperiments.values()
        if batch[0].get_instructions(gate.name)
    ]
    (untouched,) = partitions
    for subexperiment in untouched:
        (entry,) = subexperiment.get_instructions(gate.name)
        assert entry.operation == gate
        assert entry.operation.label == gate.label


@pytest.mark.parametrize("parameterized", [False, True])
@pytest.mark.parametrize("connected", [False, True])
def test_cut_search_preserves_gates_without_cutting_matrices(parameterized, connected):
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit.circuit import Gate, Parameter
    from qiskit.circuit.library import RZZGate

    gate = (
        RZZGate(Parameter("theta"), label="deferred")
        if parameterized
        else Gate("hardware_entangler", 2, [], label="native")
    )
    fitting = QuantumCircuit(2)
    fitting.append(gate, [1, 0])
    unchanged, metadata = find_cuts_best_effort(fitting, 2)
    assert metadata["cuts"] == []
    assert unchanged == fitting

    circuit = QuantumCircuit(3 if connected else 5, 1)
    wires = [0, 1] if connected else [3, 4]
    circuit.compose(fitting, qubits=wires, inplace=True)
    if not connected:
        circuit.cx(0, 1)
    circuit.cx(0, 2)
    circuit.measure(2, 0)
    plan, metadata = find_cuts_best_effort(
        circuit.remove_final_measurements(inplace=False), 2
    )
    assert len(metadata["cuts"]) == 1
    (retained,) = plan.get_instructions(gate.name)
    assert retained.qubits == tuple(plan.qubits[i] for i in reversed(wires))
    assert retained.operation == gate
    assert retained.operation.label == gate.label

    experiment = prepare_cutting_experiment(circuit, 2)
    assert experiment is not None
    assert experiment.metadata["cut_count"] == 1
    expected_widths = [1, 2] if connected else [1, 2, 2]
    assert sorted(experiment.metadata["subcircuit_widths"]) == expected_widths
    (local_batch,) = [
        batch
        for batch in experiment.subexperiments.values()
        if batch[0].get_instructions(gate.name)
    ]
    for subexperiment in local_batch:
        (retained,) = subexperiment.get_instructions(gate.name)
        assert retained.operation == gate
        assert retained.operation.label == gate.label


@pytest.mark.parametrize("plan", [find_cuts_best_effort, prepare_cutting_experiment])
def test_cut_search_keeps_definitions_containing_an_opaque_native_gate(plan):
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit.circuit import Gate

    definition = QuantumCircuit(2, name="wrapped_entangler")
    definition.x(1)
    definition.append(Gate("hardware_entangler", 2, []), [0, 1])
    wrapper = definition.to_gate(label="hardware implementation")
    circuit = QuantumCircuit(3)
    circuit.x(0)
    circuit.append(wrapper, [0, 1])
    circuit.cx(1, 2)
    authored = circuit.copy()

    if plan is find_cuts_best_effort:
        planned, metadata = plan(circuit, 2)
        assert metadata["cuts"] == [("Gate Cut", 2)]
        retained = [planned]
    else:
        experiment = plan(circuit, 2)
        assert experiment.metadata["cut_types"] == ["Gate Cut"]
        assert sorted(experiment.metadata["subcircuit_widths"]) == [1, 2]
        (retained,) = [
            group
            for group in experiment.subexperiments.values()
            if group[0].get_instructions(wrapper.name)
        ]

    for component in retained:
        (entry,) = component.get_instructions(wrapper.name)
        assert entry.operation.label == wrapper.label
        assert entry.operation.definition == definition
    assert circuit == authored


@pytest.mark.parametrize("kind", ["gate", "wire"])
def test_cut_finder_rejects_classical_bits_in_already_marked_circuits(kind):
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit.circuit import Clbit
    from qiskit.circuit.library import CXGate
    from qiskit_addon_cutting.instructions import CutWire
    from qiskit_addon_cutting.qpd import TwoQubitQPDGate

    circuit = QuantumCircuit(2)
    circuit.add_bits([Clbit()])
    if kind == "gate":
        circuit.append(TwoQubitQPDGate.from_instruction(CXGate()), [0, 1])
    else:
        circuit.append(CutWire(), [0])
    circuit.measure(0, 0)

    with pytest.raises(ValueError, match="no classical registers or bits"):
        find_cuts_best_effort(circuit, 1)


def test_cut_finder_uses_a_reproducible_search_for_equal_cost_cuts(monkeypatch):
    addon = pytest.importorskip("qiskit_addon_cutting")
    options = addon.OptimizationParameters
    default_seeds = iter([0, 1])

    def optimization_parameters(**kwargs):
        # Simulate a different entropy source at each unseeded invocation.
        if kwargs.get("seed") is None:
            kwargs["seed"] = next(default_seeds)
        return options(**kwargs)

    monkeypatch.setattr(addon, "OptimizationParameters", optimization_parameters)
    circuit = QuantumCircuit(6)
    for control, target in [(0, 2), (5, 1), (5, 3), (0, 3), (2, 5), (0, 3), (4, 2)]:
        circuit.cx(control, target)

    _, first = find_cuts_best_effort(circuit, 3)
    _, second = find_cuts_best_effort(circuit, 3)

    assert first["cuts"] == second["cuts"]


@pytest.mark.parametrize(
    ("kind", "overhead", "subexperiments"),
    [("Gate Cut", 9.0, 12), ("Wire Cut", 16.0, 16)],
)
def test_prepare_cutting_uses_explicit_cut_markers_when_the_partitions_fit(
    kind, overhead, subexperiments
):
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit.circuit.library import CXGate
    from qiskit_addon_cutting.instructions import CutWire
    from qiskit_addon_cutting.qpd import TwoQubitQPDGate

    circuit = QuantumCircuit(3, 3)
    circuit.h(0)
    circuit.cx(0, 1)
    if kind == "Gate Cut":
        circuit.append(TwoQubitQPDGate.from_instruction(CXGate()), [1, 2])
    else:
        circuit.append(CutWire(), [1])
        circuit.cx(1, 2)
    circuit.measure([0, 1, 2], [0, 1, 2])

    experiment = prepare_cutting_experiment(
        circuit, 2, max_subexperiments=subexperiments
    )

    assert experiment.metadata["cut_count"] == 1
    assert experiment.metadata["cut_types"] == [kind]
    assert experiment.metadata["sampling_overhead"] == overhead
    assert experiment.metadata["num_subexperiments"] == subexperiments


@pytest.mark.parametrize(
    ("kind", "overhead", "subexperiments"),
    [("Gate Cut", 81.0, 108), ("Wire Cut", 144.0, 144)],
)
def test_automatic_cut_search_respects_existing_partition_boundaries(
    kind, overhead, subexperiments
):
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit.circuit.library import CXGate
    from qiskit_addon_cutting.instructions import CutWire
    from qiskit_addon_cutting.qpd import TwoQubitQPDGate

    circuit = QuantumCircuit(5, 1)
    circuit.x(0)
    circuit.cx(0, 1)
    if kind == "Gate Cut":
        circuit.append(TwoQubitQPDGate.from_instruction(CXGate()), [1, 2])
    else:
        circuit.append(CutWire(), [1])
        circuit.cx(1, 2)
    circuit.cx(2, 3)
    circuit.cx(3, 4)
    circuit.measure(4, 0)

    experiment = prepare_cutting_experiment(
        circuit, 2, max_subexperiments=subexperiments
    )

    assert experiment.metadata["cut_types"] == [kind, "Gate Cut"]
    assert experiment.metadata["sampling_overhead"] == overhead
    assert experiment.metadata["num_subexperiments"] == subexperiments


@pytest.mark.parametrize("renamed", [False, True])
@pytest.mark.parametrize(
    ("kind", "extra", "overhead"),
    [
        ("Gate Cut", False, 9.0),
        ("Wire Cut", False, 16.0),
        ("Gate Cut", True, 81.0),
        ("Wire Cut", True, 144.0),
    ],
)
def test_find_cuts_accounts_for_preexisting_markers(kind, extra, overhead, renamed):
    addon = pytest.importorskip("qiskit_addon_cutting")
    from qiskit.circuit.library import CXGate
    from qiskit_addon_cutting.instructions import CutWire
    from qiskit_addon_cutting.qpd import TwoQubitQPDGate

    circuit = QuantumCircuit(5 if extra else 3)
    circuit.x(0)
    circuit.cx(0, 1)
    gate_cut = kind == "Gate Cut"
    marker = TwoQubitQPDGate.from_instruction(CXGate()) if gate_cut else CutWire()
    marker.label = "explicit"
    if renamed:
        marker.name = "explicit_marker"
    authored_name = marker.name
    circuit.append(marker, [1, 2] if gate_cut else [1])
    if not gate_cut:
        circuit.cx(1, 2)
    if extra:
        circuit.cx(2, 3)
        circuit.cx(3, 4)

    planned, metadata = find_cuts_best_effort(circuit, 2)

    assert planned.qubits == circuit.qubits
    assert [label for label, _ in metadata["cuts"]] == [kind] + ["Gate Cut"] * extra
    assert [index for _, index in metadata["cuts"]] == [
        index
        for index, entry in enumerate(planned.data)
        if isinstance(entry.operation, (CutWire, TwoQubitQPDGate))
    ]
    assert planned.data[metadata["cuts"][0][1]].operation.label == "explicit"
    assert metadata["sampling_overhead"] == overhead
    assert circuit.data[2].operation.name == authored_name
    problem = addon.partition_problem(addon.cut_wires(planned))
    assert all(circuit.num_qubits <= 2 for circuit in problem.subcircuits.values())


@pytest.mark.parametrize("wire_cut", [False, True])
def test_find_cuts_splits_only_barriers_crossing_a_partition(wire_cut):
    addon = pytest.importorskip("qiskit_addon_cutting")
    from qiskit_addon_cutting.instructions import CutWire

    circuit = QuantumCircuit(3)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.barrier(0, 1, label="local")
    circuit.barrier(label="global")
    if wire_cut:
        circuit.append(CutWire(), [1])
    circuit.cx(1, 2)

    planned, metadata = find_cuts_best_effort(circuit, 2)

    barrier_wires = [
        (entry.operation.label, [planned.find_bit(q).index for q in entry.qubits])
        for entry in planned.get_instructions("barrier")
    ]
    assert barrier_wires == [("local", [0, 1]), ("global", [0, 1]), ("global", [2])]
    [(kind, index)] = metadata["cuts"]
    assert kind == ("Wire Cut" if wire_cut else "Gate Cut")
    assert planned.data[index].operation.name == ("cut_wire" if wire_cut else "qpd_2q")
    problem = addon.partition_problem(addon.cut_wires(planned))
    assert sorted(c.num_qubits for c in problem.subcircuits.values()) == (
        [2, 2] if wire_cut else [1, 2]
    )
    assert len(circuit.get_instructions("barrier")) == 2


@pytest.mark.parametrize("kind", ["Gate Cut", "Wire Cut"])
@pytest.mark.parametrize("renamed", [False, True])
def test_cutting_honors_explicit_markers_when_original_width_fits(kind, renamed):
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit.circuit.library import CXGate
    from qiskit_addon_cutting.instructions import CutWire
    from qiskit_addon_cutting.qpd import TwoQubitQPDGate

    gate_cut = kind == "Gate Cut"
    circuit = QuantumCircuit(2 if gate_cut else 1, 1)
    circuit.x(0)
    marker = TwoQubitQPDGate.from_instruction(CXGate()) if gate_cut else CutWire()
    if renamed:
        marker.name = "explicit_marker"
    authored_name = marker.name
    circuit.append(marker, [0, 1] if gate_cut else [0])
    circuit.measure(0, 0)

    experiment = prepare_cutting_experiment(circuit, circuit.num_qubits)

    assert experiment.metadata["cut_types"] == [kind]
    assert experiment.metadata["subcircuit_widths"] == [1, 1]
    assert circuit.data[1].operation.name == authored_name
    assert run_cutting_experiment(
        experiment, experiment.subexperiments, BasicSimulator(), shots=256, seed=2
    ) == pytest.approx(-1.0, abs=0.2)


@pytest.mark.parametrize(("basis_id", "expected"), [(0, 1.0), (1, -1.0)])
def test_cutting_keeps_the_fixed_map_of_an_explicit_gate_cut(basis_id, expected):
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit.circuit.library import XGate
    from qiskit_addon_cutting.qpd import QPDBasis, TwoQubitQPDGate, WeightType

    basis = QPDBasis([((), ()), ((XGate(),), ())], [0.0, 2.0])
    circuit = QuantumCircuit(2)
    circuit.append(TwoQubitQPDGate(basis, basis_id=basis_id), [0, 1])

    planned, metadata = find_cuts_best_effort(circuit, 1)

    assert planned.data[0].operation.basis_id == basis_id
    assert metadata["sampling_overhead"] == 1.0
    circuit.measure_all()
    experiment = prepare_cutting_experiment(circuit, 1, max_subexperiments=2)

    assert experiment.coefficients == [(1.0, WeightType.EXACT)]
    assert experiment.metadata["num_subexperiments"] == 2
    assert experiment.metadata["sampling_overhead"] == 1.0
    assert (
        run_cutting_experiment(
            experiment, experiment.subexperiments, BasicSimulator(), shots=8, seed=0
        )
        == expected
    )


@pytest.mark.parametrize("dtype", [np.float16, np.float64])
def test_cutting_accepts_array_backed_qpd_coefficients(dtype):
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit.circuit.library import XGate
    from qiskit_addon_cutting.qpd import QPDBasis, TwoQubitQPDGate, WeightType

    # Both maps have even parity, so the decomposition preserves the input parity.
    coefficients = np.array([0.75, 0.25], dtype=dtype)
    basis = QPDBasis([((), ()), ((XGate(),), (XGate(),))], coefficients)
    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.append(TwoQubitQPDGate(basis), [0, 1])
    circuit.measure([0, 1], [0, 1])

    experiment = prepare_cutting_experiment(circuit, 1)

    assert experiment.coefficients == [
        (0.75, WeightType.EXACT),
        (0.25, WeightType.EXACT),
    ]
    assert experiment.metadata["num_subexperiments"] == 4
    assert (
        run_cutting_experiment(
            experiment, experiment.subexperiments, BasicSimulator(), shots=8, seed=0
        )
        == -1.0
    )
    assert circuit.data[1].operation.basis.coeffs is coefficients


@pytest.mark.parametrize("prune_zero", [False, True])
def test_cutting_keeps_large_integral_qpd_coefficients_exact(prune_zero):
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit_addon_cutting.qpd import QPDBasis, TwoQubitQPDGate

    large = 2**63 - 1
    weights = [large, -(large - 2), -1]
    coefficients = np.array(weights + ([0] if prune_zero else []), dtype=object)
    basis = QPDBasis([((), ())] * len(coefficients), coefficients)
    circuit = QuantumCircuit(2, 1)
    circuit.x(0)
    circuit.append(TwoQubitQPDGate(basis), [0, 1])
    circuit.measure(0, 0)

    experiment = prepare_cutting_experiment(circuit, 1)

    assert experiment.metadata["num_subexperiments"] == 6
    assert experiment.metadata["sampling_overhead"] == float((2 * large - 1) ** 2)
    # These identical maps have signed coefficients summing to exactly one.
    assert (
        run_cutting_experiment(
            experiment, experiment.subexperiments, BasicSimulator(), shots=4, seed=5
        )
        == -1.0
    )
    assert circuit.data[1].operation.basis.coeffs is coefficients


def test_cutting_rejects_excessive_integral_basis_overhead_after_unboxing():
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit_addon_cutting.qpd import QPDBasis, TwoQubitQPDGate

    large = 10**308
    coefficients = np.array([large, -large, 1], dtype=object)
    basis = QPDBasis([((), ())] * len(coefficients), coefficients)
    circuit = QuantumCircuit(2)
    circuit.append(TwoQubitQPDGate(basis), [0, 1])

    with pytest.raises(ValueError, match="Cut sampling overhead exceeds"):
        prepare_cutting_experiment(circuit, 1)


@pytest.mark.parametrize("count", [1, 2])
def test_cutting_rounds_sampling_overhead_after_combining_exact_weights(count):
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit_addon_cutting.qpd import QPDBasis, TwoQubitQPDGate

    small = 2.0**-53
    basis = QPDBasis([((), ())] * 3, [1.0, small, -small])
    circuit = QuantumCircuit(2)
    circuit.x(0)
    for _ in range(count):
        circuit.append(TwoQubitQPDGate(basis), [0, 1])
    _, planned = find_cuts_best_effort(circuit, 1)
    circuit.measure_all()
    experiment = prepare_cutting_experiment(circuit, 1)

    overhead = float((1 + Fraction(1, 1 << 52)) ** (2 * count))
    assert planned["sampling_overhead"] == overhead
    assert experiment.metadata["sampling_overhead"] == overhead
    assert (
        run_cutting_experiment(
            experiment, experiment.subexperiments, BasicSimulator(), shots=8, seed=0
        )
        == -1.0
    )


@pytest.mark.parametrize(
    "name", ["reset", "qpd_measure", "QpD_Measure", "barrier", "delay", "measure", "rz"]
)
@pytest.mark.parametrize(("basis_id", "expected"), [(None, -0.5), (1, -1.0)])
def test_cutting_preserves_defined_operations_with_reserved_names_in_basis_maps(
    name, basis_id, expected
):
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit_addon_cutting.qpd import QPDBasis, TwoQubitQPDGate

    body = QuantumCircuit(1, name=name)
    body.x(0)
    basis = QPDBasis([((), ()), ((body.to_gate(),), ())], [0.25, 0.75])
    circuit = QuantumCircuit(2, 1)
    circuit.append(TwoQubitQPDGate(basis, basis_id=basis_id), [0, 1])
    circuit.measure(0, 0)

    experiment = prepare_cutting_experiment(circuit, 1)

    assert experiment.metadata["num_subexperiments"] == (4 if basis_id is None else 2)
    assert (
        run_cutting_experiment(
            experiment, experiment.subexperiments, BasicSimulator(), shots=8, seed=0
        )
        == expected
    )
    marker = circuit.data[0].operation
    assert marker.basis.maps[1][0][0].name == name
    assert marker.basis_id == basis_id


@pytest.mark.parametrize("name", ["qpd_measure", "hardware_qpd_measure"])
def test_cutting_uses_a_qpd_measurement_marker_by_type_in_basis_maps(name):
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit.circuit.library import XGate
    from qiskit_addon_cutting.qpd import QPDBasis, TwoQubitQPDGate
    from qiskit_addon_cutting.qpd.instructions import QPDMeasure

    marker = QPDMeasure()
    marker.name = name
    basis = QPDBasis([((XGate(), marker), ())], [1.0])
    circuit = QuantumCircuit(2, 1)
    circuit.append(TwoQubitQPDGate(basis), [0, 1])
    circuit.measure(1, 0)

    experiment = prepare_cutting_experiment(circuit, 1)

    assert (
        run_cutting_experiment(
            experiment, experiment.subexperiments, BasicSimulator(), shots=8, seed=0
        )
        == -1.0
    )
    assert marker.name == name


@pytest.mark.parametrize("width", [1, 3])
@pytest.mark.parametrize("renamed", [False, True])
def test_cutting_finds_explicit_markers_in_nested_instructions(width, renamed):
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit.circuit.library import XGate
    from qiskit_addon_cutting.qpd import QPDBasis, TwoQubitQPDGate

    basis = QPDBasis([((), ()), ((XGate(),), ())], [0.25, 0.75])
    inner = QuantumCircuit(2, name="cut_body", global_phase=0.37)
    marker = TwoQubitQPDGate(basis, basis_id=1)
    if renamed:
        marker.name = "explicit_marker"
    inner.append(marker, [0, 1])
    outer = QuantumCircuit(2, name="cut_wrapper")
    outer.append(inner.to_instruction(), [1, 0])
    circuit = QuantumCircuit(3)
    circuit.append(outer.to_instruction(), [0, 2])
    circuit.x(1)

    planned, metadata = find_cuts_best_effort(circuit, width)

    [(kind, index)] = metadata["cuts"]
    assert kind == "Gate Cut"
    cut = planned.data[index]
    assert tuple(planned.find_bit(q).index for q in cut.qubits) == (2, 0)
    assert cut.operation.basis_id == 1
    assert planned.global_phase == pytest.approx(0.37)
    assert circuit.data[0].operation.name == "cut_wrapper"

    circuit.measure_all()
    experiment = prepare_cutting_experiment(circuit, width)
    assert experiment.metadata["cut_types"] == ["Gate Cut"]
    assert (
        run_cutting_experiment(
            experiment, experiment.subexperiments, BasicSimulator(), shots=8, seed=0
        )
        == 1.0
    )  # The fixed map flips qubit 2, and the outer X flips qubit 1.


@pytest.mark.parametrize("terminal", [False, True])
def test_cutting_respects_measurements_in_nested_instruction_definitions(terminal):
    pytest.importorskip("qiskit_addon_cutting")

    inner = QuantumCircuit(1, 1, name="readout_body")
    inner.x(0)
    inner.measure(0, 0)
    wrapper = QuantumCircuit(2, 2, name="readout_wrapper")
    wrapper.append(inner.to_instruction(), [1], [0])
    circuit = QuantumCircuit(3, 2)
    circuit.append(wrapper.to_instruction(), [1, 2], [1, 0])
    circuit.x(0 if terminal else 2)

    if not terminal:
        with pytest.raises(ValueError, match="only terminal measurements"):
            prepare_cutting_experiment(circuit, 1)
        return

    experiment = prepare_cutting_experiment(circuit, 1)

    assert experiment.measured_qubits == [2]
    assert run_cutting_experiment(
        experiment, experiment.subexperiments, BasicSimulator(), shots=8, seed=0
    ) == pytest.approx(-1.0)


@pytest.mark.parametrize("terminal", [False, True])
def test_cutting_respects_renamed_measurement_in_instruction_definition(terminal):
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit.circuit import Instruction, Measure

    measurement = Measure().to_mutable()
    measurement.name = "hardware_readout"
    readout_body = QuantumCircuit(1, 1)
    readout_body.append(measurement, [0], [0])
    readout = Instruction("wrapped_readout", 1, 1, [])
    readout.definition = readout_body

    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.append(readout, [0], [0])
    if not terminal:
        circuit.x(0)
    circuit.measure(1, 1)

    if not terminal:
        with pytest.raises(ValueError, match="only terminal measurements"):
            prepare_cutting_experiment(circuit, 1)
        return

    experiment = prepare_cutting_experiment(circuit, 1)

    assert experiment.measured_qubits == [0, 1]
    assert (
        run_cutting_experiment(
            experiment, experiment.subexperiments, BasicSimulator(), shots=8, seed=0
        )
        == -1.0
    )


@pytest.mark.parametrize(
    ("measurements", "readout_qubits"),
    [
        ([(0, 0), (0, 1)], [0]),
        ([(0, 0), (1, 0)], [1]),
        ([(0, 0), (0, 0)], [0]),
        ([(0, 0), (0, 1), (2, 2)], [0, 2]),
    ],
)
def test_cutting_matches_final_classical_slots_for_terminal_readout_groups(
    measurements, readout_qubits
):
    pytest.importorskip("qiskit_addon_cutting")
    from qbalance.mitigation.zne import parity_expectation_value

    circuit = QuantumCircuit(3, 1 + max(clbit for _, clbit in measurements))
    circuit.x(0)
    circuit.x(2)
    for qubit, clbit in measurements:
        circuit.measure(qubit, clbit)
    backend = BasicSimulator()
    counts = backend.run(circuit, shots=8).result().get_counts()

    experiment = prepare_cutting_experiment(circuit, 1)

    assert experiment.measured_qubits == readout_qubits
    assert run_cutting_experiment(
        experiment, experiment.subexperiments, backend, shots=8, seed=0
    ) == parity_expectation_value(counts)


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("plan", [find_cuts_best_effort, prepare_cutting_experiment])
def test_cutting_rejects_unrepresentable_sampling_overhead(count, plan):
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit_addon_cutting.qpd import QPDBasis, TwoQubitQPDGate

    # These identity terms cancel to a valid channel, but its sampling cost
    # cannot be represented in the experiment metadata.
    basis = QPDBasis([((), ())] * 3, [1e155, -1e155, 1.0])
    circuit = QuantumCircuit(2)
    for _ in range(count):
        circuit.append(TwoQubitQPDGate(basis), [0, 1])

    with pytest.raises(ValueError, match="Cut sampling overhead exceeds"):
        plan(circuit, 1)


def test_automatic_wire_cut_keeps_measurement_on_the_final_explicit_wire_segment():
    addon = pytest.importorskip("qiskit_addon_cutting")
    from qiskit_addon_cutting.instructions import CutWire

    circuit = QuantumCircuit(4, 1)
    circuit.x(0)
    circuit.cx(0, 3)
    circuit.append(CutWire(), [0])
    for target in (1, 2):
        for _ in range(3):
            circuit.cx(0, target)
    circuit.rz(0.37, 0)
    circuit.measure(0, 0)

    planned, metadata = find_cuts_best_effort(
        circuit.remove_final_measurements(inplace=False), 2
    )
    assert [kind for kind, _ in metadata["cuts"]] == ["Wire Cut", "Wire Cut"]
    assert all(
        planned.find_bit(planned.data[index].qubits[0]).index == 0
        for _, index in metadata["cuts"]
    )
    problem = addon.partition_problem(addon.cut_wires(planned))
    assert all(circuit.num_qubits == 2 for circuit in problem.subcircuits.values())

    experiment = prepare_cutting_experiment(circuit, 2)

    assert experiment.metadata["cut_types"] == ["Wire Cut", "Wire Cut"]
    assert experiment.metadata["subcircuit_widths"] == [2, 2, 2]
    observed = [
        label
        for label, observables in experiment.subobservables.items()
        if "Z" in observables[0].to_label()
    ]
    final_segment = [
        label
        for label, circuits in experiment.subexperiments.items()
        if any(
            entry.operation.name == "rz" and entry.operation.params == [0.37]
            for entry in circuits[0].data
        )
    ]
    assert len(final_segment) == 1
    assert observed == final_segment


def test_cutting_rejects_measurement_before_a_gate_named_like_a_directive():
    pytest.importorskip("qiskit_addon_cutting")
    definition = QuantumCircuit(1, name="delay")
    definition.x(0)
    circuit = QuantumCircuit(2, 1)
    circuit.measure(0, 0)
    circuit.append(definition.to_gate(), [0])

    with pytest.raises(ValueError, match="only terminal measurements"):
        prepare_cutting_experiment(circuit, 1)


def test_cutting_expands_a_reserved_gate_name_inside_an_unrolled_instruction():
    pytest.importorskip("qiskit_addon_cutting")
    definition = QuantumCircuit(1, name="barrier")
    definition.x(0)
    body = QuantumCircuit(3)
    body.append(definition.to_gate(), [2])
    circuit = QuantumCircuit(3, 1)
    circuit.append(body.to_instruction(), circuit.qubits)
    circuit.measure(2, 0)

    experiment = prepare_cutting_experiment(circuit, 1)

    assert run_cutting_experiment(
        experiment, experiment.subexperiments, BasicSimulator(), shots=8, seed=0
    ) == pytest.approx(-1.0)


def test_cutting_does_not_resolve_gate_names_in_an_inactive_branch():
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit.circuit import Gate
    from qiskit.circuit.classical import expr

    circuit = QuantumCircuit(2, 1)
    with circuit.if_test(expr.lift(False)):
        circuit.append(Gate("delay", 1, []), [0])
    circuit.x(0)
    circuit.measure(0, 0)

    experiment = prepare_cutting_experiment(circuit, 1)

    assert run_cutting_experiment(
        experiment, experiment.subexperiments, BasicSimulator(), shots=8, seed=0
    ) == pytest.approx(-1.0)


@pytest.mark.parametrize("mode", ["finder", "experiment"])
@pytest.mark.parametrize(
    ("jump", "nested", "expected"),
    [(None, False, -1.0), ("break_loop", False, 1.0), ("continue_loop", True, -1.0)],
)
def test_cutting_does_not_resolve_gate_names_in_dead_loop_code(
    mode, jump, nested, expected
):
    pytest.importorskip("qiskit_addon_cutting")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit.circuit import Gate

    from qbalance.execution import run_counts
    from qbalance.mitigation.zne import parity_expectation_value

    circuit = QuantumCircuit(2)
    circuit.x(1)

    def append_loop():
        with circuit.for_loop(range(0 if jump is None else 2)):
            circuit.x(0)
            if jump is not None:
                getattr(circuit, jump)()
            circuit.append(Gate("delay", 1, []), [0])

    if nested:
        with circuit.for_loop(range(3)):
            append_loop()
    else:
        append_loop()
    authored = circuit.copy()
    backend = aer.AerSimulator(max_parallel_threads=1)

    if mode == "finder":
        planned, metadata = find_cuts_best_effort(circuit, 1)
        assert metadata["cuts"] == []
        counts = run_counts(
            backend, planned.measure_all(inplace=False), shots=8, seed_simulator=5
        )
        parity = parity_expectation_value(counts)
    else:
        experiment = prepare_cutting_experiment(circuit.measure_all(inplace=False), 1)
        assert experiment.metadata["cut_count"] == 0
        assert max(experiment.metadata["subcircuit_widths"]) == 1
        parity = run_cutting_experiment(
            experiment, experiment.subexperiments, backend, shots=8, seed=5
        )

    assert parity == expected
    assert circuit == authored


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


@pytest.mark.parametrize("width", [1, 2])
def test_exact_cut_keeps_small_nonzero_terms_when_large_coefficients_cancel(width):
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit.circuit.library import XGate
    from qiskit_addon_cutting.qpd import QPDBasis, TwoQubitQPDGate, WeightType

    circuit = QuantumCircuit(width + 1, 1)
    if width == 2:
        circuit.cx(0, 2)
    # The two identity maps cancel. The small relative probability of the
    # X map nevertheless accounts for the entire action of the first cut.
    identity, flip = ((), ()), ((XGate(),), ())
    first = TwoQubitQPDGate(QPDBasis([identity, flip, identity], [1e16, 1.0, -1e16]))
    assert first.definition is not None
    circuit.append(first, [0, 1])
    circuit.append(TwoQubitQPDGate(QPDBasis([flip, identity], [0.25, 0.75])), [0, 1])
    circuit.measure(0, 0)

    experiment = prepare_cutting_experiment(circuit, width, max_subexperiments=12)

    assert experiment.metadata["cut_types"] == ["Gate Cut", "Gate Cut"]
    assert experiment.metadata["num_subexperiments"] == 12
    assert experiment.coefficients == [
        (coefficient, WeightType.EXACT)
        for coefficient in (2.5e15, 7.5e15, 0.25, 0.75, -2.5e15, -7.5e15)
    ]
    assert (
        run_cutting_experiment(
            experiment, experiment.subexperiments, BasicSimulator(), shots=8, seed=2
        )
        == -0.5
    )


def test_exact_cut_uses_signed_coefficients_before_probability_normalization():
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit_addon_cutting.qpd import QPDBasis, TwoQubitQPDGate, WeightType

    # These three identity terms sum to one. Converting through the
    # sampling probabilities rounds one coefficient by a whole unit.
    weights = (
        8_879_731_260_487_730.0,
        4_414_847_056_539_733.0,
        -13_294_578_317_027_462.0,
    )
    basis = QPDBasis([((), ())] * len(weights), weights)
    circuit = QuantumCircuit(2, 1)
    circuit.append(TwoQubitQPDGate(basis), [0, 1])
    circuit.measure(0, 0)

    experiment = prepare_cutting_experiment(circuit, 1)

    assert experiment.coefficients == [
        (weight, WeightType.EXACT) for weight in (weights[2], weights[0], weights[1])
    ]
    assert (
        run_cutting_experiment(
            experiment, experiment.subexperiments, BasicSimulator(), shots=8, seed=2
        )
        == 1.0
    )


def test_exact_cut_keeps_products_of_signed_coefficients_until_reconstruction():
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit_addon_cutting.qpd import QPDBasis, TwoQubitQPDGate

    circuit = QuantumCircuit(2, 1)
    weights = (
        8_879_731_260_487_730.0,
        4_414_847_056_539_733.0,
        -13_294_578_317_027_462.0,
    )
    # Each cut is an identity decomposition with weights that sum to one.
    # Rounding the products separately used to produce a combined value of 2.25.
    for coefficients in (weights, (0.25, 0.75)):
        basis = QPDBasis([((), ())] * len(coefficients), coefficients)
        circuit.append(TwoQubitQPDGate(basis), [0, 1])
    circuit.measure(0, 0)

    experiment = prepare_cutting_experiment(circuit, 1)
    assert len(experiment.coefficients) == 6
    assert all(isinstance(weight, float) for weight, _ in experiment.coefficients)
    experiment = replace(experiment, coefficients=deepcopy(experiment.coefficients))
    assert (
        run_cutting_experiment(
            experiment, experiment.subexperiments, BasicSimulator(), shots=8, seed=2
        )
        == 1.0
    )


@pytest.mark.parametrize(
    ("dtype", "mixed", "cut_count"),
    [(np.float16, False, 2), (np.float16, True, 2), (np.float32, False, 6)],
)
def test_exact_cut_avoids_overflow_in_narrow_basis_products(dtype, mixed, cut_count):
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit_addon_cutting.qpd import QPDBasis, TwoQubitQPDGate

    large = 2 ** np.finfo(dtype).nmant
    coefficients = [dtype(large), dtype(1 - large)]
    if mixed:
        coefficients.extend([np.float64(0.25), np.float64(-0.25)])
    basis = QPDBasis([((), ())] * len(coefficients), coefficients)
    circuit = QuantumCircuit(2, 1)
    circuit.x(0)
    for _ in range(cut_count):
        circuit.append(TwoQubitQPDGate(basis), [0, 1])
    circuit.measure(0, 0)

    experiment = prepare_cutting_experiment(circuit, 1)

    gamma = sum(Fraction(abs(float(weight))) for weight in coefficients)
    assert experiment.metadata["sampling_overhead"] == float(gamma ** (2 * cut_count))
    assert (
        experiment.metadata["num_subexperiments"] == 2 * len(coefficients) ** cut_count
    )
    assert (
        run_cutting_experiment(
            experiment, experiment.subexperiments, BasicSimulator(), shots=4, seed=5
        )
        == -1.0
    )
    assert circuit.data[1].operation.basis.coeffs is coefficients


@pytest.mark.parametrize(
    "coefficients",
    [
        ([2.0**800], [2.0**800], [2.0**-800], [2.0**-800]),
        ([2.0**-800], [2.0**-800], [2.0**800], [2.0**800]),
        ([1.0, 2.0**-800, -(2.0**-800)],) * 2,
    ],
    ids=["product_overflow", "product_underflow", "probability_underflow"],
)
def test_exact_cut_preserves_weights_beyond_intermediate_float_range(coefficients):
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit_addon_cutting.qpd import QPDBasis, TwoQubitQPDGate

    circuit = QuantumCircuit(2, 1)
    circuit.x(0)
    for weights in coefficients:
        basis = QPDBasis([((), ())] * len(weights), weights)
        circuit.append(TwoQubitQPDGate(basis), [0, 1])
    circuit.measure(0, 0)

    with np.errstate(over="raise", under="raise", invalid="raise"):
        errors = np.geterr()
        experiment = prepare_cutting_experiment(circuit, 1)
        assert np.geterr() == errors

    assert experiment.metadata["sampling_overhead"] == 1.0
    assert experiment.metadata["num_subexperiments"] == 2 * prod(map(len, coefficients))
    assert (
        run_cutting_experiment(
            experiment, experiment.subexperiments, BasicSimulator(), shots=4, seed=5
        )
        == -1.0
    )


@pytest.mark.parametrize("correction", [Fraction(1, 3), Decimal("0.125")])
@pytest.mark.parametrize("prune_zero", [False, True])
def test_exact_cut_preserves_object_backed_weights(correction, prune_zero):
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit.circuit.library import XGate
    from qiskit_addon_cutting.qpd import QPDBasis, TwoQubitQPDGate

    large = type(correction)(2**53)
    coefficients = [large + correction, -large, -correction, type(correction)(1)]
    flip, identity = ((XGate(),), ()), ((), ())
    maps = [flip, flip, flip, identity]
    if prune_zero:
        coefficients.append(type(correction)(0))
        maps.append(identity)
    with localcontext():
        basis = QPDBasis(maps, coefficients)
    circuit = QuantumCircuit(2, 1)
    circuit.x(0)
    circuit.append(TwoQubitQPDGate(basis), [0, 1])
    circuit.measure(0, 0)

    with localcontext() as context:
        context.clear_flags()
        context.traps[FloatOperation] = True
        experiment = prepare_cutting_experiment(circuit, 1)
        assert not any(context.flags.values())
        parity = run_cutting_experiment(
            experiment, experiment.subexperiments, BasicSimulator(), shots=4, seed=5
        )
        assert not any(context.flags.values())

    assert experiment.metadata["num_subexperiments"] == 8
    assert experiment.metadata["sampling_overhead"] == float(
        (2 * (Fraction(large) + Fraction(correction)) + 1) ** 2
    )
    # The three X terms cancel exactly. Only the identity term remains.
    assert parity == -1.0
    assert circuit.data[1].operation.basis.coeffs is coefficients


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


def test_cut_evaluation_rejects_a_text_flag_before_compiling(partially_measured_cut):
    def compile_subexperiment(circuit):
        pytest.fail("an invalid execution flag must be rejected before compilation")

    with pytest.raises(ValueError, match="execute must be a boolean"):
        evaluate_cutting_experiment(
            partially_measured_cut,
            BasicSimulator(),
            compile_subexperiment,
            execute="false",
            shots=4,
        )


@pytest.mark.parametrize(
    ("shots", "seed", "option"), [(0, None, "shots"), (4, -1, "seed")]
)
def test_cut_execution_validates_budget_before_using_backend(
    partially_measured_cut, monkeypatch, shots, seed, option
):
    from qbalance.execution import runner

    def unexpected_backend(backend):
        pytest.fail("an invalid execution budget must be rejected before backend setup")

    monkeypatch.setattr(runner, "_ensure_backend", unexpected_backend)
    with pytest.raises(ValueError, match=f"{option} must be"):
        run_cutting_experiment(
            partially_measured_cut,
            partially_measured_cut.subexperiments,
            BasicSimulator(),
            shots=shots,
            seed=seed,
        )


@pytest.mark.parametrize("reverse", [False, True])
def test_cut_uses_the_largest_finite_subexperiment_error(reverse):
    errors = [float("nan"), np.float32(0.25), 0.125, float("inf")]
    if reverse:
        errors.reverse()
    subexperiments = [QuantumCircuit(1) for _ in errors]
    estimates = iter(errors)
    experiment = CuttingExperiment(
        subexperiments={0: subexperiments},
        coefficients=[],
        subobservables={},
        measured_qubits=[],
        metadata={},
    )

    def compile_subexperiment(circuit):
        return [circuit], {
            "depth": 1,
            "size": 1,
            "width": 1,
            "two_qubit_ops": 0,
            "estimated_error": next(estimates),
        }

    result = evaluate_cutting_experiment(
        experiment, BasicSimulator(), compile_subexperiment, execute=False, shots=4
    )

    assert result["estimated_error"] == 0.25


@pytest.mark.parametrize("store_name", ["store", "hardware_store"])
def test_cut_ignores_store_to_an_unmeasured_bit(store_name):
    pytest.importorskip("qiskit_addon_cutting")
    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.x(1)
    circuit.measure(0, 0)
    circuit.store(circuit.clbits[1], True)
    entry = circuit.data[-1]
    entry.operation.name = store_name
    circuit.data[-1] = entry

    experiment = prepare_cutting_experiment(circuit, 1)

    assert experiment.measured_qubits == [0]
    assert run_cutting_experiment(
        experiment, experiment.subexperiments, BasicSimulator(), shots=4, seed=5
    ) == pytest.approx(-1.0)
    assert circuit.data[-1].operation.name == store_name


@pytest.mark.parametrize("storage", ["memory", "variable"])
@pytest.mark.parametrize("after_readout", [False, True])
def test_cutting_ignores_independent_stores_and_barriers_in_static_loops(
    storage, after_readout
):
    pytest.importorskip("qiskit_addon_cutting")
    aer = pytest.importorskip("qiskit_aer")

    circuit = QuantumCircuit(3, 2)
    flag = circuit.clbits[1] if storage == "memory" else circuit.add_var("flag", False)
    circuit.x(0)
    if after_readout:
        circuit.measure(0, 0)
    with circuit.for_loop(range(2)):
        circuit.z(1)
        with circuit.for_loop(range(3)):
            circuit.h(2)
            circuit.barrier()
            circuit.store(flag, True)
    if not after_readout:
        circuit.measure(0, 0)
    authored = circuit.copy()

    experiment = prepare_cutting_experiment(circuit, 1)

    assert experiment.measured_qubits == [0]
    assert experiment.metadata["cut_count"] == 0
    assert experiment.metadata["subcircuit_widths"] == [1, 1, 1]
    assert run_cutting_experiment(
        experiment,
        experiment.subexperiments,
        aer.AerSimulator(max_parallel_threads=1),
        shots=8,
        seed=5,
    ) == pytest.approx(-1.0)
    assert circuit == authored


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("jump", ["break_loop", "continue_loop"])
def test_cutting_preserves_static_loop_jumps_when_dropping_classical_stores(
    jump, nested
):
    pytest.importorskip("qiskit_addon_cutting")
    aer = pytest.importorskip("qiskit_aer")

    from qbalance.execution import run_counts
    from qbalance.mitigation.zne import parity_expectation_value

    circuit = QuantumCircuit(2, 2)
    circuit.x(1)

    def append_loop():
        with circuit.for_loop(range(2)):
            circuit.x(0)
            circuit.store(circuit.clbits[1], True)
            getattr(circuit, jump)()

    if nested:
        with circuit.for_loop(range(3)):
            append_loop()
    else:
        append_loop()
    circuit.measure(0, 0)
    authored = circuit.copy()
    backend = aer.AerSimulator(max_parallel_threads=1)
    counts = run_counts(backend, circuit, shots=8, seed_simulator=5)
    expected = -1.0 if jump == "break_loop" else 1.0
    assert parity_expectation_value(counts, clbits=[0]) == expected

    experiment = prepare_cutting_experiment(circuit, 1)

    assert experiment.measured_qubits == [0]
    assert experiment.metadata["cut_count"] == 0
    assert experiment.metadata["subcircuit_widths"] == [1, 1]
    assert run_cutting_experiment(
        experiment, experiment.subexperiments, backend, shots=8, seed=5
    ) == pytest.approx(expected)
    assert circuit == authored


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("jump", ["break_loop", "continue_loop"])
def test_cutting_ignores_dead_feedback_after_a_static_loop_jump(jump, nested):
    pytest.importorskip("qiskit_addon_cutting")
    aer = pytest.importorskip("qiskit_aer")

    from qbalance.execution import run_counts
    from qbalance.mitigation.zne import parity_expectation_value

    circuit = QuantumCircuit(2, 2)
    circuit.x(1)

    def append_loop():
        with circuit.for_loop(range(1, 4)) as index:
            circuit.rx(index * pi, 0)
            getattr(circuit, jump)()
            with circuit.if_test((circuit.clbits[1], 0)):
                circuit.x(0)

    if nested:
        with circuit.for_loop(range(3)):
            append_loop()
    else:
        append_loop()
    circuit.measure(0, 0)
    authored = circuit.copy()
    backend = aer.AerSimulator(max_parallel_threads=1)
    uncut = run_counts(backend, circuit, shots=8, seed_simulator=5)
    expected = -1.0 if jump == "break_loop" else 1.0
    assert parity_expectation_value(uncut) == expected

    experiment = prepare_cutting_experiment(circuit, 1)

    assert experiment.metadata["subcircuit_widths"] == [1, 1]
    assert experiment.metadata["cut_count"] == 0
    assert (
        run_cutting_experiment(
            experiment, experiment.subexperiments, backend, shots=8, seed=5
        )
        == expected
    )
    assert circuit == authored


@pytest.mark.parametrize("operation", ["gate", "store"])
def test_cutting_rejects_a_static_loop_that_changes_a_readout(operation):
    pytest.importorskip("qiskit_addon_cutting")

    circuit = QuantumCircuit(2, 1)
    circuit.x(0)
    circuit.measure(0, 0)
    with circuit.for_loop(range(2)):
        if operation == "gate":
            circuit.x(0)
        else:
            circuit.store(circuit.clbits[0], False)

    with pytest.raises(ValueError, match="supports only terminal measurements"):
        prepare_cutting_experiment(circuit, 1)


@pytest.mark.parametrize(
    "branch",
    [
        "zero_trip",
        "false_if",
        "false_while",
        "constant_if",
        "constant_while",
        "constant_switch",
    ],
)
def test_cut_ignores_a_classical_write_in_an_inactive_block(branch):
    pytest.importorskip("qiskit_addon_cutting")
    from qiskit.circuit.classical import expr

    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.h(1)
    circuit.h(1)
    circuit.measure([0, 1], [0, 1])

    def write():
        circuit.x(0)
        circuit.store(circuit.clbits[0], False)

    if branch == "constant_switch":
        with circuit.switch(expr.lift(1)) as case:
            with case(0):
                write()
    else:
        predicate = (
            expr.logic_not(expr.lift(True))
            if branch.startswith("constant")
            else expr.lift(False)
        )
        if branch == "zero_trip":
            inactive = circuit.for_loop(range(0))
        elif branch.endswith("_if"):
            inactive = circuit.if_test(predicate)
        else:
            inactive = circuit.while_loop(predicate)
        with inactive:
            write()

    experiment = prepare_cutting_experiment(circuit, 1)
    assert experiment.measured_qubits == [0, 1]
    assert run_cutting_experiment(
        experiment, experiment.subexperiments, BasicSimulator(), shots=4, seed=5
    ) == pytest.approx(-1.0)


@pytest.mark.parametrize("store_name", ["store", "hardware_store"])
def test_cut_rejects_store_overwriting_a_measurement(store_name):
    pytest.importorskip("qiskit_addon_cutting")
    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.measure(0, 0)
    circuit.store(circuit.clbits[0], False)
    entry = circuit.data[-1]
    entry.operation.name = store_name
    circuit.data[-1] = entry

    with pytest.raises(ValueError, match="only terminal measurements"):
        prepare_cutting_experiment(circuit, 1)


@pytest.mark.parametrize("destination", [0, 1])
def test_cut_checks_classical_writes_inside_instruction_definitions(destination):
    pytest.importorskip("qiskit_addon_cutting")
    body = QuantumCircuit(1, 1, name="write_and_flip")
    body.store(body.clbits[0], False)
    body.x(0)
    instruction = body.to_instruction()
    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.measure(0, 0)
    circuit.append(instruction, [1], [destination])

    if destination == 0:
        with pytest.raises(ValueError, match="only terminal measurements"):
            prepare_cutting_experiment(circuit, 1)
        return

    experiment = prepare_cutting_experiment(circuit, 1)

    assert experiment.measured_qubits == [0]
    assert (
        run_cutting_experiment(
            experiment, experiment.subexperiments, BasicSimulator(), shots=8, seed=0
        )
        == -1.0
    )
    assert circuit.data[-1].operation == instruction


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
