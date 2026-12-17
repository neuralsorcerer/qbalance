# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from qbalance.execution import runner
from tests.system_stubs import _Circ, _Job


def test_execution_runner_paths(monkeypatch):

    b = types.SimpleNamespace(run=lambda c, shots, seed_simulator=None: _Job({"0": 2}))
    assert runner.run_counts(b, _Circ(), shots=2) == {"0": 2}

    class NoSeedBackend:
        def run(self, circuit, shots):

            _ = (circuit, shots)
            return _Job({"1": 3})

    assert runner.run_counts(NoSeedBackend(), _Circ(), shots=3) == {"1": 3}

    aer = types.ModuleType("qiskit_aer")
    aer.AerSimulator = type("A", (), {"from_backend": staticmethod(lambda b: b)})
    monkeypatch.setitem(sys.modules, "qiskit_aer", aer)
    assert runner._ensure_backend(object()) is not None


def test_run_counts_validates_inputs():

    b = type(
        "Backend", (), {"run": staticmethod(lambda c, shots, **k: _Job({"0": shots}))}
    )

    with pytest.raises(ValueError, match="positive integer"):
        runner.run_counts(b, _Circ(), shots=0)

    with pytest.raises(ValueError, match="positive integer"):
        runner.run_counts(b, _Circ(), shots=True)

    with pytest.raises(ValueError, match="seed_simulator"):
        runner.run_counts(b, _Circ(), shots=1, seed_simulator=1.5)

    with pytest.raises(ValueError, match="seed_simulator"):
        runner.run_counts(b, _Circ(), shots=1, seed_simulator=False)

    with pytest.raises(ValueError, match="seed_transpiler"):
        runner.run_counts(b, _Circ(), shots=1, seed_transpiler=object())

    with pytest.raises(ValueError, match="seed_transpiler"):
        runner.run_counts(b, _Circ(), shots=1, seed_transpiler=True)


@pytest.mark.parametrize("option", ["shots", "seed_simulator", "seed_transpiler"])
@pytest.mark.parametrize("unit", ["ns", "D"])
def test_run_counts_rejects_numpy_timedeltas_before_submission(option, unit):
    def run(circuit, **options):
        pytest.fail("execution received a time duration for an integer option")

    backend = types.SimpleNamespace(run=run)
    with pytest.raises(ValueError, match=option):
        runner.run_counts(backend, _Circ(), **{option: np.timedelta64(4, unit)})


def test_run_counts_passes_seed_transpiler_and_filters_unsupported_seed_kwargs():

    seen = {}

    class BackendWithSeedTranspiler:
        def run(self, circuit, shots, seed_transpiler=None, seed_simulator=None):

            _ = (circuit, shots, seed_simulator)
            seen["seed_transpiler"] = seed_transpiler
            return _Job({"10": 1})

    out = runner.run_counts(
        BackendWithSeedTranspiler(), _Circ(), shots=1, seed_transpiler=7
    )
    assert out == {"10": 1}
    assert seen["seed_transpiler"] == 7

    class BackendNoSeeds:
        def run(self, circuit, shots):

            _ = (circuit, shots)
            return _Job({"11": 2})

    out2 = runner.run_counts(
        BackendNoSeeds(), _Circ(), shots=2, seed_transpiler=9, seed_simulator=3
    )
    assert out2 == {"11": 2}


def test_run_counts_does_not_pass_a_positional_only_seed_as_a_keyword():
    class Backend:
        options = {"shots": 1024}

        def run(self, circuit, seed_simulator=None, /, **options):
            assert seed_simulator is None
            assert options == {"shots": 3}
            return _Job({"0": options["shots"]})

    assert runner.run_counts(Backend(), _Circ(), shots=3, seed_simulator=7) == {"0": 3}


def test_run_counts_does_not_swallow_backend_type_errors():

    class BackendRaisesTypeError:
        def run(self, circuit, shots):

            _ = (circuit, shots)
            raise TypeError("backend exploded")

    with pytest.raises(TypeError, match="backend exploded"):
        runner.run_counts(BackendRaisesTypeError(), _Circ(), shots=1)


def test_run_counts_accepts_numpy_integral_inputs():

    b = type(
        "Backend",
        (),
        {"run": staticmethod(lambda c, shots, **k: _Job({"0": int(shots)}))},
    )

    out = runner.run_counts(
        b,
        _Circ(),
        shots=np.int64(2),
        seed_simulator=np.int64(3),
        seed_transpiler=np.int64(5),
    )
    assert out == {"0": 2}


def test_prepare_run_kwargs_keeps_kwargs_for_opaque_callables(monkeypatch):

    original_signature = runner.inspect.signature

    def fake_signature(func):

        if func is opaque_run:
            raise ValueError("opaque callable")
        return original_signature(func)

    seen = {}

    def opaque_run(circuit, **kwargs):

        _ = circuit
        seen.update(kwargs)
        return _Job({"0": kwargs["shots"]})

    backend = type("Backend", (), {"run": staticmethod(opaque_run)})
    monkeypatch.setattr(runner.inspect, "signature", fake_signature)

    out = runner.run_counts(backend, _Circ(), shots=4, seed_simulator=3)
    assert out == {"0": 4}
    assert seen["shots"] == 4
    assert seen["seed_simulator"] == 3


def test_measurements_inside_control_flow_count_as_measurements():
    """Regression: only top-level instructions were searched for a measure.

    A dynamic circuit that measures only inside an ``if_else`` or
    ``for_loop`` body was rejected as measuring nothing, although the
    backend returns counts for it.
    """
    from qiskit import QuantumCircuit

    from qbalance.execution.runner import _measures_nothing

    looped = QuantumCircuit(1, 1)
    looped.h(0)
    with looped.for_loop(range(1)):
        looped.measure(0, 0)
    branched = QuantumCircuit(2, 2)
    branched.measure(0, 0)
    with branched.if_test((branched.clbits[0], 1)):
        branched.measure(1, 1)
    unmeasured = QuantumCircuit(1, 1)
    with unmeasured.for_loop(range(1)):
        unmeasured.x(0)

    assert not _measures_nothing(looped)
    assert not _measures_nothing(branched)
    assert _measures_nothing(unmeasured)


def test_run_counts_executes_a_circuit_that_measures_inside_a_loop():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(1, 1)
    qc.x(0)
    with qc.for_loop(range(1)):
        qc.measure(0, 0)

    counts = runner.run_counts(aer.AerSimulator(), qc, shots=50, seed_simulator=1)
    assert counts == {"1": 50}


@pytest.mark.parametrize(
    "state", ["01", 1, [0j, 1 + 0j, 0j, 0j]], ids=["label", "integer", "vector"]
)
@pytest.mark.parametrize(
    ("control", "expected"), [("taken", "110"), ("skipped", "001"), ("loop", "110")]
)
def test_aer_initializes_inside_control_flow_on_ordered_wires(state, control, expected):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(3, 3)
    circuit.x(0)
    if control != "skipped":
        circuit.x(1)
    circuit.measure(1, 1)
    if control == "loop":
        with circuit.for_loop(range(2)):
            circuit.initialize(state, [2, 0])
    else:
        with circuit.if_test((circuit.clbits[1], 1)):
            circuit.initialize(state, [2, 0])
    circuit.measure([0, 2], [0, 2])
    original = circuit.copy()

    assert runner.run_counts(
        aer.AerSimulator(max_parallel_threads=1), circuit, shots=8, seed_simulator=13
    ) == {expected: 8}
    assert circuit == original


@pytest.mark.parametrize("inner_control", ["if", "for", "out_of_range_if"])
def test_aer_loop_parameters_used_only_in_a_nested_global_phase(inner_control):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter

    index = Parameter("index")
    circuit = QuantumCircuit(1, 1, global_phase=0.125)
    body = circuit.copy_empty_like()
    block = body.copy_empty_like()
    block.global_phase = index
    block.x(0)
    if inner_control == "if":
        body.if_else((body.clbits[0], 0), block, None, [0], [0])
    elif inner_control == "out_of_range_if":
        alternative = body.copy_empty_like()
        alternative.x(0)
        body.if_else((body.cregs[0], (1 << 64) + 3), block, alternative, [0], [0])
    else:
        body.for_loop(range(1), None, block, [0], [0])
    circuit.for_loop(range(3), index, body, [0], [0])
    circuit.measure(0, 0)
    original = circuit.copy()
    backend = aer.AerSimulator(max_parallel_threads=1)

    (prepared,) = runner._prepare_aer_circuits(backend, (circuit,))

    assert prepared.num_parameters == 0
    assert prepared.global_phase == 0.125
    assert runner.run_counts(backend, circuit, shots=8, seed_simulator=13) == {"1": 8}
    assert circuit == original


@pytest.mark.parametrize("control", ["if", "while"])
@pytest.mark.parametrize("literal", [3, 19, (1 << 64) + 3])
def test_aer_legacy_register_comparisons_do_not_mask_literals(control, literal):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit import IfElseOp, WhileLoopOp

    selector = ClassicalRegister(4, "selector")
    output = ClassicalRegister(2, "out")
    circuit = QuantumCircuit(QuantumRegister(4), selector, output)
    circuit.x([0, 1])
    circuit.measure([0, 1], selector[:2])
    if control == "if":
        with circuit.if_test((selector, literal)) as otherwise:
            circuit.x(2)
        with otherwise:
            circuit.x(3)
    else:
        with circuit.while_loop((selector, literal)):
            circuit.x(2)
            circuit.break_loop()
    circuit.measure([2, 3], output)
    original = circuit.copy()

    expected = "01" if literal == 3 else ("10" if control == "if" else "00")
    assert runner.run_counts(
        aer.AerSimulator(max_parallel_threads=1), circuit, shots=8, seed_simulator=13
    ) == {f"{expected} 0011": 8}
    condition = next(
        entry.operation.condition
        for entry in circuit.data
        if isinstance(entry.operation, (IfElseOp, WhileLoopOp))
    )
    assert condition == (selector, literal)
    assert circuit == original


@pytest.mark.parametrize("parameter_use", ["unused", "pruned", "zero_trip", "shadowed"])
def test_aer_ignores_unused_loop_parameters_without_changing_iterations(parameter_use):
    from math import pi

    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.circuit.classical import expr

    index = Parameter("index")
    circuit = QuantumCircuit(1, 1)
    with circuit.for_loop(range(3), index):
        if parameter_use == "shadowed":
            # The inner loop binds this Parameter. The outer loop still
            # repeats the entire inner loop three times.
            with circuit.for_loop(range(2), index):
                circuit.rx(pi * index, 0)
        else:
            if parameter_use == "pruned":
                with circuit.if_test(expr.lift(False)):
                    circuit.rx(pi * index, 0)
            if parameter_use == "zero_trip":
                with circuit.for_loop(range(0)):
                    circuit.rx(pi * index, 0)
            circuit.x(0)
    circuit.measure(0, 0)
    original = circuit.copy()

    assert runner.run_counts(
        aer.AerSimulator(max_parallel_threads=1), circuit, shots=8, seed_simulator=0
    ) == {"1": 8}
    assert circuit == original


@pytest.mark.parametrize(
    ("jump", "expected"), [("break_loop", "1"), ("continue_loop", "0")]
)
@pytest.mark.parametrize("unused_binder", [False, True])
def test_aer_repeated_indices_keep_the_scope_of_an_unbound_loop(
    jump, expected, unused_binder
):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter

    circuit = QuantumCircuit(1, 1)
    binder = Parameter("unused") if unused_binder else None
    with circuit.for_loop((2, 2), binder):
        circuit.x(0)
        getattr(circuit, jump)()
    circuit.measure(0, 0)
    original = circuit.copy()

    assert runner.run_counts(
        aer.AerSimulator(max_parallel_threads=1), circuit, shots=8, seed_simulator=0
    ) == {expected: 8}
    assert circuit == original


def test_aer_repeated_indices_keep_parameter_order_and_nested_loop_breaks():
    from math import pi

    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(2, 2)
    with circuit.for_loop((1, 0, 1)) as angle:
        circuit.rx(pi * angle, 0)
        circuit.h(0)
        with circuit.for_loop(range(2)):
            circuit.x(1)
            circuit.break_loop()
        circuit.continue_loop()
        circuit.x(1)
    circuit.h(0)
    circuit.measure([0, 1], [0, 1])
    original = circuit.copy()

    assert runner.run_counts(
        aer.AerSimulator(max_parallel_threads=1), circuit, shots=8, seed_simulator=0
    ) == {"10": 8}
    assert circuit == original


@pytest.mark.parametrize("take_break", [False, True])
@pytest.mark.parametrize(("base", "step"), [(0, 1), (-(2**60), 256)])
def test_aer_repeated_bound_loop_indices_preserve_break_and_continue(
    take_break, base, step
):
    from math import pi

    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(2, 2)
    # Labelled initialization makes Aer copy the submitted circuit before
    # expanding the loops.
    circuit.initialize(str(int(take_break)), [1])
    circuit.measure(1, 1)
    with circuit.for_loop(range(2)) as offset:
        with circuit.for_loop((base + step, base, base + step, base)) as index:
            circuit.rx(pi * ((index - base) / step + offset), 0)
            with circuit.if_test((circuit.clbits[1], 1)) as otherwise:
                circuit.break_loop()
            with otherwise:
                circuit.continue_loop()
            circuit.x(0)
    circuit.measure(0, 0)
    original = circuit.copy()

    assert runner.run_counts(
        aer.AerSimulator(max_parallel_threads=1), circuit, shots=8, seed_simulator=0
    ) == {("11" if take_break else "00"): 8}
    assert circuit == original


def test_aer_repeated_bound_loop_keeps_labels_when_lowering_target_aliases():
    from math import pi

    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Measure, Parameter
    from qiskit.circuit.library import RXGate, XGate
    from qiskit.transpiler import Target
    from qiskit_aer.noise import NoiseModel, pauli_error

    from qbalance.transpile._target_operations import make_target_alias_gate

    target = Target(num_qubits=1)
    for pulse in (XGate(), RXGate(Parameter("angle")), Measure()):
        target.add_instruction(pulse, {(0,): None})
    target.add_instruction(XGate(), {(0,): None}, name="pulse_x")
    noise = NoiseModel(basis_gates=["x", "rx"])
    noise.add_all_qubit_quantum_error(pauli_error([("X", 1.0)]), "pulse_x")
    backend = aer.AerSimulator(target=target, noise_model=noise, max_parallel_threads=1)

    circuit = QuantumCircuit(1, 1)
    with circuit.for_loop((1, 1)) as index:
        circuit.append(make_target_alias_gate("pulse_x", XGate()), [0])
        circuit.rx(pi * index, 0)
        circuit.break_loop()
    circuit.measure(0, 0)

    # The aliased X and its error cancel. The single RX prepares one.
    assert runner.run_counts(backend, circuit, shots=8, seed_simulator=0) == {"1": 8}


@pytest.mark.parametrize(
    "backend_kind, selector_value, expected",
    [
        ("aer", 0, "0 1"),
        ("aer", 1, "1 0"),
        ("qasm", 0, "0 1"),
        ("generic", 0, "0 1"),
        ("ibm", 0, "0 1"),
    ],
)
def test_aer_executes_conditionals_on_otherwise_unused_qubits(
    backend_kind, selector_value, expected
):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

    if backend_kind == "aer":
        backend = aer.AerSimulator()
    elif backend_kind == "qasm":
        constructor = getattr(aer, "QasmSimulator", None)
        if constructor is None:
            pytest.skip("Aer no longer provides QasmSimulator")
        with pytest.warns(
            PendingDeprecationWarning,
            match="`QasmSimulator` backend will be deprecated",
        ):
            backend = constructor()
    elif backend_kind == "generic":
        from qiskit.providers.fake_provider import GenericBackendV2

        backend = GenericBackendV2(
            3, basis_gates=["cx", "x", "z"], control_flow=True, seed=11
        )
    else:
        fake_provider = pytest.importorskip("qiskit_ibm_runtime.fake_provider")
        backend = fake_provider.FakeManilaV2()
    backend.set_options(enable_truncation=True, max_parallel_threads=1)

    readout = ClassicalRegister(1, "out")
    selector = ClassicalRegister(1, "selector")
    circuit = QuantumCircuit(QuantumRegister(3, "q"), readout, selector)
    if selector_value:
        circuit.x(1)
    circuit.measure(1, selector[0])
    with circuit.if_test((selector[0], 0)):
        circuit.x(2)
    with circuit.if_test((selector[0], 1)):
        circuit.z(0)
    circuit.measure(2, readout[0])
    original = circuit.copy()
    counts = runner.run_counts(backend, circuit, shots=8, seed_simulator=13)

    assert counts == {expected: 8}
    assert backend.options.enable_truncation is True
    assert circuit == original


@pytest.mark.parametrize("noise_wire, expected", [(2, "0 1"), (3, "0 0")])
def test_aer_retries_control_flow_without_allocating_idle_trailing_wires(
    monkeypatch, noise_wire, expected
):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit.library import XGate
    from qiskit_aer.jobs import AerJob
    from qiskit_aer.noise import NoiseModel, pauli_error

    readout = ClassicalRegister(1, "out")
    selector = ClassicalRegister(1, "selector")
    circuit = QuantumCircuit(QuantumRegister(22, "physical"), readout, selector)
    circuit.measure(1, selector[0])
    with circuit.if_test((selector[0], 0)):
        circuit.append(XGate(label="calibrated_x"), [3])
    with circuit.if_test((selector[0], 1)):
        circuit.z(0)
    circuit.measure(3, readout[0])
    original = circuit.copy()
    noise = NoiseModel(basis_gates=["x", "z"])
    noise.add_quantum_error(pauli_error([("X", 1.0)]), "calibrated_x", [noise_wire])
    backend = aer.AerSimulator(
        method="statevector", max_memory_mb=1, max_parallel_threads=1, noise_model=noise
    )
    options = backend.options
    get_result = AerJob.result
    successful_metadata = []

    def observe_result(job, *args, **kwargs):
        result = get_result(job, *args, **kwargs)
        if result.success:
            successful_metadata.append(result.results[0].metadata)
        return result

    monkeypatch.setattr(AerJob, "result", observe_result)
    counts = runner.run_counts(backend, circuit, shots=8, seed_simulator=13)

    assert counts == {expected: 8}
    (metadata,) = successful_metadata
    assert metadata["num_qubits"] == 4
    assert sorted(metadata["active_input_qubits"]) == [0, 1, 3]
    assert backend.options is options
    assert options.max_memory_mb == 1 and options.enable_truncation is True
    assert options.noise_model is noise
    assert circuit == original


@pytest.mark.parametrize("store_scope", ["top_level", "conditional"])
def test_aer_trims_idle_wires_when_classical_stores_prevent_execution(store_scope):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(22, 3)
    circuit.measure(1, 1)
    if store_scope == "top_level":
        circuit.store(circuit.clbits[2], True)
    with circuit.if_test((circuit.clbits[1], 0)):
        if store_scope == "conditional":
            circuit.store(circuit.clbits[2], True)
        circuit.x(3)
    with circuit.if_test((circuit.clbits[1], 1)):
        circuit.z(0)
    circuit.measure(3, 0)
    original = circuit.copy()
    backend = aer.AerSimulator(
        method="statevector", max_memory_mb=1, max_parallel_threads=1
    )

    # The full declared width needs 64 MB. Four physical wires suffice,
    # with the store still visible in classical bit 2 of every outcome.
    assert runner.run_counts(backend, circuit, shots=8, seed_simulator=13) == {"101": 8}
    assert backend.options.enable_truncation is True
    assert circuit == original


def test_aer_memory_retry_keeps_a_partially_successful_batch():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    small = QuantumCircuit(1, 1)
    small.measure(0, 0)
    wide = QuantumCircuit(22, 2)
    wide.store(wide.clbits[1], False)
    with wide.if_test((wide.clbits[1], 0)):
        wide.x(3)
    with wide.if_test((wide.clbits[1], 1)):
        wide.z(0)
    wide.measure(3, 0)
    backend = aer.AerSimulator(
        method="statevector", max_memory_mb=1, max_parallel_threads=1
    )
    inputs = [small, wide]
    options = {"shots": 8, "seed_simulator": 13}
    job = backend.run(inputs, **options)
    original = job.result()

    assert not original.success
    assert original.results[0].success and original.results[0].shots == 8
    assert not original.results[1].success and original.results[1].shots == 0
    assert runner._backend_job_result(job, backend.run, inputs, options) is original


@pytest.mark.parametrize("memory", [False, True])
def test_aer_batch_retry_preserves_shots_and_seeded_readout(memory):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

    def make_circuit(name):
        return QuantumCircuit(
            QuantumRegister(5, "q"),
            ClassicalRegister(1, "out"),
            ClassicalRegister(1, "selector"),
            name=name,
        )

    before = make_circuit("before")
    before.h(0)
    before.measure([0, 1], [0, 1])
    dynamic = make_circuit("dynamic")
    dynamic.measure(1, 1)
    with dynamic.if_test((dynamic.clbits[1], 0)):
        dynamic.x(3)
    with dynamic.if_test((dynamic.clbits[1], 1)):
        dynamic.z(0)
    dynamic.h(3)
    dynamic.measure(3, 0)
    after = make_circuit("after")
    after.h(0)
    after.x(1)
    after.measure([0, 1], [0, 1])

    backend = aer.AerSimulator(method="statevector", max_parallel_threads=1)
    circuits = [before, dynamic, after]
    options = {"shots": 301, "seed_simulator": 2**63 - 20, "memory": memory}
    job = runner._submit_backend_job(backend.run, circuits, options)
    result = runner._backend_job_result(job, backend.run, circuits, options)
    reference = backend.run(circuits, enable_truncation=False, **options).result()

    assert result.success
    assert [entry.header["name"] for entry in result.results] == [
        "before",
        "dynamic",
        "after",
    ]
    assert [entry.shots for entry in result.results] == [301] * 3
    assert [entry.data.to_dict() for entry in result.results] == [
        entry.data.to_dict() for entry in reference.results
    ]
    assert backend.options.enable_truncation is True


def test_aer_derived_seeds_do_not_reuse_the_previous_shot_stream():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.measure(0, 0)
    with circuit.if_test((circuit.clbits[0], 1)):
        circuit.x(1)
    circuit.measure(1, 1)

    backend = aer.AerSimulator(max_parallel_threads=1)

    def memory(seed):
        result = backend.run(
            circuit, shots=128, memory=True, seed_simulator=seed
        ).result()
        assert not result.results[0].metadata["measure_sampling"]
        return result.get_memory()

    first = runner._offset_simulator_seed(91, 0)
    second = runner._offset_simulator_seed(91, 1)
    assert first == 91
    first_memory, second_memory = memory(first), memory(second)
    # Adjacent seeds can replay the same measurements shifted by one shot.
    assert first_memory[1:] != second_memory[:-1]
    assert second_memory == memory(second)


@pytest.mark.parametrize("jump", ["break_loop", "continue_loop"])
def test_run_counts_rejects_circuit_with_only_unreachable_measurements(jump):
    from qiskit import QuantumCircuit

    class NoSubmissionBackend:
        def run(self, *args, **kwargs):
            pytest.fail("a circuit without reachable measurements reached the backend")

    circuit = QuantumCircuit(1, 1)
    with circuit.for_loop(range(2)):
        getattr(circuit, jump)()
        circuit.measure(0, 0)

    with pytest.raises(ValueError, match="has no measurements"):
        runner.run_counts(NoSubmissionBackend(), circuit, shots=8)


@pytest.mark.parametrize(("jump", "expected"), [("break", "1"), ("continue", "0")])
def test_aer_skips_unreachable_operations_after_a_renamed_loop_jump(jump, expected):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import BreakLoopOp, ContinueLoopOp, Gate

    operation = BreakLoopOp(1, 0) if jump == "break" else ContinueLoopOp(1, 0)
    operation.name = "renamed_jump"
    body = QuantumCircuit(1)
    body.x(0)
    body.append(operation, [0])
    body.append(Gate("unreachable_gate", 1, []), [0])
    circuit = QuantumCircuit(1, 1)
    circuit.for_loop(range(2), None, body, [0], [])
    circuit.measure(0, 0)

    assert runner.run_counts(
        aer.AerSimulator(max_parallel_threads=1), circuit, shots=8, seed_simulator=3
    ) == {expected: 8}
    assert circuit.data[0].operation.blocks[0].data[1].operation.name == "renamed_jump"


def test_run_counts_recovers_loose_classical_slots():
    from qiskit import QuantumCircuit
    from qiskit.circuit import Clbit
    from qiskit.providers.basic_provider import BasicSimulator

    circuit = QuantumCircuit(1, 1)
    circuit.add_bits([Clbit()])
    circuit.h(0)
    circuit.measure(0, 0)
    counts = runner.run_counts(BasicSimulator(), circuit, shots=50, seed_simulator=1)
    assert set(counts) == {"00", "01"}
    assert sum(counts.values()) == 50


@pytest.mark.parametrize(
    ("reorder", "expected"), [(False, {"01": 7}), (True, {"001": 7})]
)
def test_run_counts_merges_binary_result_aliases_before_register_formatting(
    reorder, expected
):
    from qiskit import ClassicalRegister, QuantumCircuit
    from qiskit.circuit import Clbit
    from qiskit.providers.basic_provider import BasicSimulator

    class BinaryResultBackend(BasicSimulator):
        def run(self, run_input, **options):
            result = super().run(run_input, **options).result()
            result.results[0].data.counts = {"0b1": 2, "0b001": 5}
            return types.SimpleNamespace(result=lambda: result)

    readout = ClassicalRegister(2, "readout")
    circuit = QuantumCircuit(1)
    if reorder:
        circuit.add_bits([readout[1], Clbit(), readout[0]])
    circuit.add_register(readout)
    circuit.x(0)
    circuit.measure(0, 0)

    assert runner.run_counts(BinaryResultBackend(), circuit, shots=7) == expected


@pytest.mark.parametrize("batch_auxiliary_experiment", [False, True])
def test_run_counts_selects_the_submitted_qiskit_experiment(batch_auxiliary_experiment):
    from qiskit import QuantumCircuit
    from qiskit.providers.basic_provider import BasicSimulator

    class ProviderBackend(BasicSimulator):
        def run(self, run_input, **options):
            if batch_auxiliary_experiment:
                auxiliary = QuantumCircuit(1, 1, name="provider_auxiliary")
                auxiliary.measure(0, 0)
                return super().run([auxiliary, run_input], **options)
            return super().run(run_input.copy(name="provider_submission"), **options)

    circuit = QuantumCircuit(1, 1, name="user_circuit")
    circuit.x(0)
    circuit.measure(0, 0)

    assert runner.run_counts(ProviderBackend(), circuit, shots=5) == {"1": 5}


def test_run_counts_rejects_two_matching_qiskit_experiments():
    from qiskit import QuantumCircuit
    from qiskit.providers.basic_provider import BasicSimulator

    class AmbiguousBackend(BasicSimulator):
        def run(self, run_input, **options):
            auxiliary = QuantumCircuit(1, 1, name=run_input.name)
            auxiliary.measure(0, 0)
            return super().run([auxiliary, run_input], **options)

    circuit = QuantumCircuit(1, 1, name="ambiguous")
    circuit.x(0)
    circuit.measure(0, 0)

    with pytest.raises(ValueError, match="multiple experiments named 'ambiguous'"):
        runner.run_counts(AmbiguousBackend(), circuit, shots=5)


def test_run_counts_accepts_partial_shots_but_rejects_a_budget_overrun():
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    backend = types.SimpleNamespace(run=lambda circuit, shots: _Job({"0": 3}))

    assert runner.run_counts(backend, circuit, shots=4) == {"0": 3}
    with pytest.raises(ValueError, match="3 counts.*2 requested shots"):
        runner.run_counts(backend, circuit, shots=2)


def test_run_counts_rejects_histograms_over_qiskit_reported_shots():
    from qiskit import QuantumCircuit
    from qiskit.providers.basic_provider import BasicSimulator

    class InconsistentBackend(BasicSimulator):
        def run(self, run_input, **options):
            result = super().run(run_input, **options).result()
            result.results[0].shots = 2
            return types.SimpleNamespace(result=lambda: result)

    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)

    with pytest.raises(ValueError, match="3 counts.*2 reported shots"):
        runner.run_counts(InconsistentBackend(), circuit, shots=3)


def test_run_counts_formats_hardware_outcomes_and_unwraps_one_experiment():
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

    circuit = QuantumCircuit(
        QuantumRegister(1), ClassicalRegister(2, "left"), ClassicalRegister(1, "right")
    )
    circuit.measure(0, 0)
    histogram = {np.int64(5): 3, "0x5": 2, "1 01": 4, "0b010": 1, "1": 1}
    backend = types.SimpleNamespace(run=lambda circuit, shots: _Job([histogram]))

    assert runner.run_counts(backend, circuit, shots=11) == {
        "1 01": 9,
        "0 10": 1,
        "0 01": 1,
    }


@pytest.mark.parametrize("histogram", [{"0": 1, "00": 2}, {"0x0": 1, "0x00": 2}])
def test_run_counts_aggregates_outcome_aliases_in_qiskit_counts(histogram):
    from qiskit import QuantumCircuit
    from qiskit.result import Counts

    circuit = QuantumCircuit(1, 2)
    circuit.measure(0, 0)
    backend = types.SimpleNamespace(run=lambda circuit, shots: _Job(Counts(histogram)))

    assert runner.run_counts(backend, circuit, shots=3) == {"00": 3}


def test_run_counts_keeps_qiskit_dit_validation():
    from qiskit import QuantumCircuit
    from qiskit.exceptions import QiskitError
    from qiskit.result import Counts

    circuit = QuantumCircuit(1, 2)
    circuit.measure(0, 0)
    backend = types.SimpleNamespace(run=lambda circuit, shots: _Job(Counts({"02": 3})))

    with pytest.raises(QiskitError, match="dit strings"):
        runner.run_counts(backend, circuit, shots=3)


@pytest.mark.parametrize(
    "histogram, message",
    [
        ([{"0": 3}, {"1": 2}], "one counts mapping"),
        ({}, "at least one observed shot"),
        ({"0": 0, "1": 0}, "at least one observed shot"),
        ({"0x4": 3}, "does not fit 2 bits"),
        ({"0b1": -3}, "non-negative integers"),
        ({"0b1": np.timedelta64(3, "ns")}, "non-negative integers"),
        ({np.timedelta64(1, "ns"): 3}, "Invalid backend count key"),
        ({"not-binary": 3}, "Invalid backend count key"),
        ({"+1": 3}, "Invalid backend count key"),
        ({"-0": 3}, "Invalid backend count key"),
        ({"1\t": 3}, "Invalid backend count key"),
    ],
)
def test_run_counts_rejects_invalid_backend_histograms(histogram, message):
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(1, 2)
    circuit.measure(0, 0)
    backend = types.SimpleNamespace(run=lambda circuit, shots: _Job(histogram))

    with pytest.raises(ValueError, match=message):
        runner.run_counts(backend, circuit, shots=4)


def test_run_counts_keeps_errors_from_result_accessor():
    class BrokenResult:
        def get_counts(self, circuit=None):
            if circuit is not None:
                raise TypeError("malformed experiment counts")
            return {"1": 8}

    job = types.SimpleNamespace(result=BrokenResult)
    backend = types.SimpleNamespace(run=lambda circuit, shots: job)
    with pytest.raises(TypeError, match="malformed experiment counts"):
        runner.run_counts(backend, _Circ(), shots=8)


@pytest.mark.parametrize("accepts_positional_metadata", [False, True])
def test_run_counts_selects_experiment_for_keyword_only_result_accessor(
    accepts_positional_metadata,
):
    circuit = _Circ()

    def get_counts(*, experiment=None):
        return {"1": 8} if experiment is circuit else {"0": 8}

    def get_counts_with_metadata(*metadata, experiment=None):
        return get_counts(experiment=experiment)

    accessor = get_counts_with_metadata if accepts_positional_metadata else get_counts
    result = types.SimpleNamespace(get_counts=accessor)
    job = types.SimpleNamespace(result=lambda: result)
    backend = types.SimpleNamespace(run=lambda circuit, shots: job)

    assert runner.run_counts(backend, circuit, shots=8) == {"1": 8}


@pytest.mark.parametrize("backend_kind", ["aer", "generic", "ibm"])
@pytest.mark.parametrize("reader", ["condition", "nested-store", "switch"])
def test_affected_aer_rejects_standalone_reads_before_submitting(
    monkeypatch, backend_kind, reader
):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr
    from qiskit.circuit.classical import types as classical_types

    if backend_kind == "aer":
        backend = aer.AerSimulator()
    elif backend_kind == "generic":
        from qiskit.providers.fake_provider import GenericBackendV2

        backend = GenericBackendV2(2)
    else:
        fake_provider = pytest.importorskip("qiskit_ibm_runtime.fake_provider")
        backend = fake_provider.FakeManilaV2()

    def fail_if_submitted(*args, **kwargs):
        pytest.fail(
            "the circuit must be rejected before its simulator job is submitted"
        )

    monkeypatch.setattr(aer, "__version__", "0.18.4")
    monkeypatch.setattr(backend, "run", fail_if_submitted)
    circuit = QuantumCircuit(1, 2)
    flag = circuit.add_var("flag", expr.lift(1, classical_types.Uint(2)))
    if reader == "condition":
        with circuit.if_test(expr.equal(flag, 1)):
            circuit.x(0)
    elif reader == "nested-store":
        with circuit.for_loop(range(1)):
            circuit.store(circuit.clbits[1], expr.equal(flag, 1))
    else:
        with circuit.switch(flag) as case:
            with case(1):
                circuit.x(0)
    circuit.measure(0, 0)
    with pytest.raises(ValueError, match="Aer 0.18.4.*standalone classical variables"):
        runner.run_counts(backend, circuit, shots=4)


def test_aer_allows_ordinary_classical_stores_and_write_only_standalone_uint():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr
    from qiskit.circuit.classical import types as classical_types

    circuit = QuantumCircuit(1, 2)
    flag = circuit.add_var("flag", expr.lift(1, classical_types.Uint(2)))
    circuit.store(flag, 2)
    circuit.store(circuit.cregs[0], 2)
    circuit.store(circuit.clbits[1], expr.logic_not(circuit.clbits[1]))
    circuit.measure(0, 0)
    assert runner.run_counts(aer.AerSimulator(), circuit, shots=4) == {"00": 4}


@pytest.mark.parametrize("conditional", [False, True])
def test_aer_wide_literal_store_preserves_all_register_bits(conditional):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

    register = ClassicalRegister(66, "wide")
    output = ClassicalRegister(1, "out")
    circuit = QuantumCircuit(QuantumRegister(2), register, output)
    value = (1 << 64) + 5
    circuit.x(0)
    circuit.measure(0, register[65])
    if conditional:
        with circuit.if_test((register[65], 1)):
            circuit.store(register, value)
    else:
        circuit.store(register, value)
    with circuit.if_test((register[64], 1)):
        circuit.x(1)
    circuit.measure(1, output[0])
    original = circuit.copy()

    assert runner.run_counts(
        aer.AerSimulator(max_parallel_threads=1), circuit, shots=4, seed_simulator=8
    ) == {f"1 {value:066b}": 4}
    assert circuit == original


@pytest.mark.parametrize(
    ("control", "comparison", "literal", "expected"),
    [
        ("if", "equal", 2, 0),
        ("if", "unequal", 2, 1),
        ("if", "equal", (1 << 64) + 2, 1),
        ("while", "equal", (1 << 64) + 2, 1),
        ("store", "equal", (1 << 64) + 2, 1),
        ("store", "unequal", (1 << 64) + 2, 0),
    ],
)
def test_aer_compares_wide_unsigned_registers_exactly(
    control, comparison, literal, expected
):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit.classical import expr, types

    register = ClassicalRegister(65, "wide")
    output = ClassicalRegister(1, "out")
    circuit = QuantumCircuit(QuantumRegister(2), register, output)
    circuit.x(0)
    circuit.measure(0, register[1])
    circuit.measure(0, register[64])
    if comparison == "equal":
        predicate = expr.equal(register, literal)
    else:
        predicate = expr.not_equal(expr.Value(literal, types.Uint(65)), register)
    if control == "store":
        circuit.store(output[0], predicate)
    elif control == "if":
        with circuit.if_test(predicate):
            circuit.x(1)
        circuit.measure(1, output[0])
    else:
        with circuit.while_loop(predicate):
            circuit.x(1)
            circuit.break_loop()
        circuit.measure(1, output[0])
    original = circuit.copy()

    assert runner.run_counts(
        aer.AerSimulator(max_parallel_threads=1), circuit, shots=4, seed_simulator=8
    ) == {f"{expected} {(1 << 64) + 2:065b}": 4}
    assert circuit == original


@pytest.mark.parametrize(
    ("comparison", "literal", "literal_first", "expected"),
    [
        ("less", 3, False, 0),
        ("less_equal", (1 << 64) + 2, False, 1),
        ("greater", 2, False, 1),
        ("greater_equal", 2, False, 1),
        ("less", (1 << 64) + 3, True, 0),
        ("greater", (1 << 64) + 3, True, 1),
        ("less_equal", (1 << 65) - 1, False, 1),
        ("greater", (1 << 65) - 1, False, 0),
    ],
)
def test_aer_wide_unsigned_register_order_uses_the_high_bits(
    comparison, literal, literal_first, expected
):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit.classical import expr, types

    register = ClassicalRegister(65, "wide")
    output = ClassicalRegister(1, "out")
    circuit = QuantumCircuit(QuantumRegister(2), register, output)
    circuit.x(0)
    circuit.measure(0, register[1])
    circuit.measure(0, register[64])
    constant = expr.Value(literal, types.Uint(65))
    operands = (constant, register) if literal_first else (register, constant)
    predicate = getattr(expr, comparison)(*operands)
    with circuit.if_test(predicate):
        circuit.x(1)
    circuit.measure(1, output[0])
    original = circuit.copy()

    assert runner.run_counts(
        aer.AerSimulator(max_parallel_threads=1), circuit, shots=4, seed_simulator=8
    ) == {f"{expected} {(1 << 64) + 2:065b}": 4}
    assert circuit == original


@pytest.mark.parametrize("operand", ["store-target", "store-value", "condition"])
def test_affected_aer_rejects_remapped_classical_block_operands(monkeypatch, operand):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(2, 3)
    circuit.h(1)
    circuit.measure(1, 2)
    measured = QuantumCircuit(1, 3)
    measured.measure(0, 1)
    alternate = QuantumCircuit(1, 3)
    if operand == "store-target":
        alternate.store(alternate.clbits[0], True)
    elif operand == "store-value":
        alternate.store(alternate.clbits[2], alternate.clbits[0])
    else:
        with alternate.if_test((alternate.clbits[0], 1)):
            alternate.x(0)
    circuit.if_else((circuit.clbits[2], 1), measured, alternate, [0], [1, 0, 2])

    def fail_if_submitted(*args, **kwargs):
        pytest.fail("a remapped classical expression reached Aer")

    backend = aer.AerSimulator()
    monkeypatch.setattr(aer, "__version__", "0.18.4")
    monkeypatch.setattr(backend, "run", fail_if_submitted)
    with pytest.raises(ValueError, match="bits are remapped by an enclosing block"):
        runner.run_counts(backend, circuit, shots=4)


def test_aer_allows_remapped_measurements_and_ignores_dead_classical_operands():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr

    circuit = QuantumCircuit(1, 3)
    circuit.x(0)
    measured = QuantumCircuit(1, 3)
    measured.measure(0, 1)
    inactive = QuantumCircuit(1, 3)
    inactive.store(inactive.clbits[0], True)
    circuit.if_else(expr.lift(True), measured, inactive, [0], [1, 0, 2])
    circuit.measure(0, 2)

    assert runner.run_counts(aer.AerSimulator(), circuit, shots=4) == {"101": 4}


@pytest.mark.parametrize("value", [0, 2])
@pytest.mark.parametrize("use", ["if", "store", "switch", "while"])
def test_affected_aer_lowers_uint_to_bool_cast(monkeypatch, use, value):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit.classical import expr
    from qiskit.circuit.classical import types as classical_types

    integer = ClassicalRegister(2, "integer")
    output = ClassicalRegister(1, "out")
    circuit = QuantumCircuit(QuantumRegister(1, "q"), integer, output)
    circuit.store(integer, value)
    condition = expr.cast(integer, classical_types.Bool())
    if use == "if":
        with circuit.if_test(condition):
            circuit.x(0)
        circuit.measure(0, output[0])
    elif use == "store":
        circuit.measure(0, output[0])
        with circuit.for_loop(range(1)):
            circuit.store(output[0], expr.logic_not(condition))
    elif use == "switch":
        with circuit.switch(condition) as case:
            with case(1):
                circuit.x(0)
            with case(case.DEFAULT):
                circuit.id(0)
        circuit.measure(0, output[0])
    else:
        with circuit.while_loop(condition):
            circuit.x(0)
            circuit.break_loop()
        circuit.measure(0, output[0])
    original = circuit.copy()
    monkeypatch.setattr(aer, "__version__", "0.18.4")

    bit = int(not value) if use == "store" else int(bool(value))
    assert runner.run_counts(aer.AerSimulator(), circuit, shots=4) == {
        f"{bit} {value:02b}": 4
    }
    assert circuit == original


@pytest.mark.parametrize("selector", [False, True])
def test_affected_aer_lowers_boolean_switch_with_only_a_false_case(selector):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr

    circuit = QuantumCircuit(2, 2)
    if selector:
        circuit.x(0)
    circuit.measure(0, 0)
    with circuit.for_loop(range(1)):
        with circuit.switch(expr.logic_not(circuit.clbits[0])) as case:
            with case(0):
                circuit.x(1)
    circuit.measure(1, 1)
    original = circuit.copy()

    assert runner.run_counts(aer.AerSimulator(), circuit, shots=8) == {
        ("11" if selector else "00"): 8
    }
    assert circuit == original


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0, "10 00"), (1, "01 00"), (2, "11 10"), (3, "01 00")],
)
def test_aer_lowers_computed_uint_switch_cases(value, expected):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit.classical import expr

    selector = ClassicalRegister(2, "selector")
    output = ClassicalRegister(2, "out")
    circuit = QuantumCircuit(QuantumRegister(2), selector, output)
    circuit.store(selector, value)
    with circuit.switch(expr.bit_xor(selector, 1), label="computed") as case:
        with case(0, 2):
            circuit.x(0)
            # The new selector matches a different case. Only the first
            # matching body is allowed to run.
            circuit.store(selector, 0)
        with case(1):
            circuit.x(1)
        with case(case.DEFAULT):
            circuit.x([0, 1])
    circuit.measure([0, 1], output)
    original = circuit.copy()

    assert runner.run_counts(
        aer.AerSimulator(max_parallel_threads=1), circuit, shots=8, seed_simulator=0
    ) == {expected: 8}
    assert circuit == original


@pytest.mark.parametrize("value", [0, 1, 2])
def test_aer_computed_uint_switch_preserves_loop_control(value):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit.classical import expr

    selector = ClassicalRegister(2, "selector")
    output = ClassicalRegister(2, "out")
    circuit = QuantumCircuit(QuantumRegister(2), selector, output)
    circuit.store(selector, value)
    with circuit.for_loop(range(3)):
        with circuit.switch(expr.bit_xor(selector, 1)) as case:
            with case(0):
                circuit.x(0)
                circuit.x(1)
                circuit.continue_loop()
            with case(1):
                circuit.x(0)
                circuit.break_loop()
        circuit.x(1)
    circuit.measure([0, 1], output)

    expected = {0: "01 00", 1: "11 01", 2: "10 10"}
    assert runner.run_counts(
        aer.AerSimulator(max_parallel_threads=1), circuit, shots=8, seed_simulator=0
    ) == {expected[value]: 8}


def test_aer_computed_uint_switch_with_selector_bits_outside_case_wires():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit.classical import expr

    selector = ClassicalRegister(2, "selector")
    circuit = QuantumCircuit(QuantumRegister(1), selector)
    inactive = QuantumCircuit(1)
    flip = QuantumCircuit(1)
    flip.x(0)
    circuit.switch(expr.bit_xor(selector, 1), [(0, inactive), (1, flip)], [0], [])
    circuit.measure(0, selector[0])

    assert runner.run_counts(
        aer.AerSimulator(max_parallel_threads=1), circuit, shots=8, seed_simulator=0
    ) == {"01": 8}


@pytest.mark.parametrize("wide_case", [False, True])
@pytest.mark.parametrize("high_bit", [False, True])
def test_aer_switch_on_a_typed_wide_register_dispatches_exactly(wide_case, high_bit):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit.classical import expr

    selector = ClassicalRegister(65, "wide")
    output = ClassicalRegister(2, "out")
    circuit = QuantumCircuit(QuantumRegister(3), selector, output)
    circuit.x(0)
    circuit.measure(0, selector[0])
    if high_bit:
        circuit.measure(0, selector[64])
    wide_label = (1 << 64) + 1
    with circuit.switch(expr.lift(selector), label="wide_selector") as case:
        with case(1):
            circuit.x(1)
        if wide_case:
            with case(wide_label):
                circuit.x(2)
        with case(case.DEFAULT):
            circuit.x([1, 2])
    circuit.measure([1, 2], output)
    original = circuit.copy()

    expected = ("10" if wide_case else "11") if high_bit else "01"
    register_value = wide_label if high_bit else 1
    assert runner.run_counts(
        aer.AerSimulator(max_parallel_threads=1), circuit, shots=8, seed_simulator=0
    ) == {f"{expected} {register_value:065b}": 8}
    assert circuit == original


@pytest.mark.parametrize("declared", ["unused", "write-only"])
def test_aer_elides_unread_standalone_bool_declarations(declared):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr
    from qiskit.circuit.classical import types as classical_types

    circuit = QuantumCircuit(1, 2, global_phase=0.4, metadata={"source": "original"})
    if declared == "unused":
        circuit.add_uninitialized_var(expr.Var.new("unused", classical_types.Bool()))
    else:
        flag = circuit.add_var("flag", True)
        with circuit.for_loop(range(1)):
            circuit.store(flag, False)
            local = circuit.add_var("local", False)
            circuit.store(local, True)
    circuit.store(circuit.clbits[1], True)
    circuit.x(0)
    circuit.measure(0, 0)
    original = circuit.copy()

    assert runner.run_counts(aer.AerSimulator(), circuit, shots=4) == {"11": 4}
    assert circuit == original
    assert circuit.metadata == {"source": "original"}
    assert circuit.global_phase == pytest.approx(0.4)


@pytest.mark.parametrize("in_loop", [False, True])
def test_aer_preserves_both_arms_of_a_classical_only_conditional(in_loop):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(1, 2)
    circuit.measure(0, 0)

    def add_conditional():
        with circuit.if_test((circuit.clbits[1], 0)) as otherwise:
            circuit.store(circuit.clbits[0], True)
        with otherwise:
            circuit.store(circuit.clbits[0], False)

    if in_loop:
        with circuit.for_loop(range(1)):
            add_conditional()
    else:
        add_conditional()
    original = circuit.copy()

    assert runner.run_counts(aer.AerSimulator(), circuit, shots=4) == {"01": 4}
    assert circuit == original


@pytest.mark.parametrize("control, expected", [("switch", "01"), ("while", "00")])
def test_aer_preserves_classical_only_switch_and_while(control, expected):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(1, 2)
    circuit.measure(0, 0)
    if control == "switch":
        with circuit.switch(circuit.clbits[1]) as case:
            with case(0):
                circuit.store(circuit.clbits[0], True)
            with case(1):
                circuit.store(circuit.clbits[0], False)
    else:
        with circuit.while_loop((circuit.clbits[1], 1)):
            circuit.store(circuit.clbits[0], True)
            circuit.store(circuit.clbits[1], False)
    original = circuit.copy()

    assert runner.run_counts(aer.AerSimulator(), circuit, shots=4) == {expected: 4}
    assert circuit == original


@pytest.mark.parametrize("control", ["if", "switch"])
@pytest.mark.parametrize("branch_taken", [True, False])
def test_aer_respects_classical_only_single_block_condition(control, branch_taken):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(1, 2)
    circuit.measure(0, 0)
    circuit.store(circuit.clbits[1], not branch_taken)
    if control == "if":
        with circuit.if_test((circuit.clbits[1], 0)):
            circuit.store(circuit.clbits[0], True)
    else:
        with circuit.switch(circuit.clbits[1]) as case:
            with case(0):
                circuit.store(circuit.clbits[0], True)
    original = circuit.copy()

    expected = "01" if branch_taken else "10"
    assert runner.run_counts(aer.AerSimulator(), circuit, shots=4) == {expected: 4}
    assert circuit == original


@pytest.mark.parametrize(
    "control, expected", [("if", "11"), ("while", "01"), ("switch", "11")]
)
def test_aer_executes_literal_register_bit_conditions(control, expected):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr

    circuit = QuantumCircuit(1, 2)
    circuit.store(circuit.clbits[1], True)
    test_bit = expr.index(circuit.cregs[0], 1)
    if control == "if":
        with circuit.if_test(test_bit):
            circuit.x(0)
    elif control == "while":
        with circuit.while_loop(test_bit):
            circuit.x(0)
            circuit.store(circuit.clbits[1], False)
    else:
        with circuit.switch(test_bit) as case:
            with case(1):
                circuit.x(0)
            with case(0):
                circuit.reset(0)
    circuit.measure(0, 0)
    original = circuit.copy()

    assert runner.run_counts(aer.AerSimulator(), circuit, shots=4) == {expected: 4}
    assert circuit == original


def test_standalone_variable_guard_is_aer_version_specific(monkeypatch):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr
    from qiskit.circuit.classical import types as classical_types

    circuit = QuantumCircuit(1, 2)
    flag = circuit.add_var("flag", expr.lift(1, classical_types.Uint(2)))
    circuit.store(circuit.clbits[1], expr.equal(flag, 1))
    circuit.measure(0, 0)

    def run_stub(circuit, shots):
        return _Job({"10": shots})

    monkeypatch.setattr(aer, "__version__", "0.18.4")
    assert runner.run_counts(types.SimpleNamespace(run=run_stub), circuit, shots=4) == {
        "10": 4
    }
    backend = aer.AerSimulator()
    monkeypatch.setattr(aer, "__version__", "0.19.0")
    monkeypatch.setattr(backend, "run", run_stub)
    assert runner.run_counts(backend, circuit, shots=4) == {"10": 4}


@pytest.mark.parametrize("adapt_declarations", [False, True])
def test_aer_ignores_unreachable_standalone_reads_in_empty_loops(adapt_declarations):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr
    from qiskit.circuit.classical import types as classical_types

    circuit = QuantumCircuit(1, 2)
    if adapt_declarations:
        circuit.add_uninitialized_var(expr.Var.new("flag", classical_types.Bool()))
    value = circuit.add_var("value", expr.lift(1, classical_types.Uint(2)))
    with circuit.for_loop(range(0)):
        circuit.store(circuit.clbits[1], expr.equal(value, 1))
    circuit.x(0)
    circuit.measure(0, 0)
    original = circuit.copy()

    assert runner.run_counts(aer.AerSimulator(), circuit, shots=4) == {"01": 4}
    assert circuit == original


@pytest.mark.parametrize("control", ["if", "false_if_else", "true_if_else", "while"])
@pytest.mark.parametrize("standalone_read", [True, False])
def test_affected_aer_skips_unsupported_inactive_classical_flow(
    control, standalone_read, monkeypatch
):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Instruction
    from qiskit.circuit.classical import expr

    monkeypatch.setattr(aer, "__version__", "0.18.4")
    circuit = QuantumCircuit(2, 2)
    value = circuit.add_var("flag", True) if standalone_read else None
    circuit.x(1)

    def inactive_body():
        circuit.append(Instruction("unsupported_dead_operation", 1, 0, []), [0])
        if value is not None:
            circuit.store(circuit.clbits[0], value)

    def active_body():
        circuit.measure(1, 0)

    if control in {"if", "while"}:
        branch = circuit.if_test if control == "if" else circuit.while_loop
        with branch(expr.lift(False)):
            inactive_body()
        active_body()
    else:
        true_arm = control == "true_if_else"
        with circuit.if_test(expr.lift(true_arm)) as otherwise:
            (active_body if true_arm else inactive_body)()
        with otherwise:
            (inactive_body if true_arm else active_body)()
    circuit.measure(0, 1)
    original = circuit.copy()

    assert runner.run_counts(aer.AerSimulator(), circuit, shots=4) == {"01": 4}
    assert circuit == original


def test_affected_aer_still_rejects_a_standalone_read_in_a_selected_else(monkeypatch):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr

    monkeypatch.setattr(aer, "__version__", "0.18.4")
    circuit = QuantumCircuit(1, 1)
    value = circuit.add_var("flag", False)
    circuit.measure(0, 0)
    with circuit.if_test(expr.lift(False)) as otherwise:
        circuit.x(0)
    with otherwise:
        circuit.store(circuit.clbits[0], value)
    backend = aer.AerSimulator()

    def run_unexpectedly(*args, **kwargs):
        pytest.fail("a live standalone classical read reached Aer")

    monkeypatch.setattr(backend, "run", run_unexpectedly)
    with pytest.raises(ValueError, match="cannot safely execute reads of standalone"):
        runner.run_counts(backend, circuit, shots=4)


@pytest.mark.parametrize("jump", ["break_loop", "continue_loop"])
@pytest.mark.parametrize("boolean", [False, True])
@pytest.mark.parametrize("conditional", [False, True])
def test_aer_ignores_standalone_reads_after_loop_jumps(jump, boolean, conditional):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr
    from qiskit.circuit.classical import types as classical_types

    circuit = QuantumCircuit(1, 2)
    if boolean:
        value = circuit.add_var("value", True)
    else:
        value = circuit.add_var("value", expr.lift(1, classical_types.Uint(2)))
    with circuit.for_loop(range(2)):
        circuit.x(0)
        if conditional:
            with circuit.if_test((circuit.clbits[0], 0)) as otherwise:
                getattr(circuit, jump)()
            with otherwise:
                if jump == "break_loop":
                    circuit.continue_loop()
                else:
                    circuit.break_loop()
        else:
            getattr(circuit, jump)()
        circuit.store(circuit.clbits[1], value if boolean else expr.equal(value, 1))
    circuit.measure(0, 0)
    original = circuit.copy()

    expected = "01" if jump == "break_loop" else "00"
    assert runner.run_counts(aer.AerSimulator(), circuit, shots=4) == {expected: 4}
    assert circuit == original


@pytest.mark.parametrize(
    "factors, realized, executed",
    [
        ((1.0, 2.0, 3.0), [1.0, 3.0, 3.0], [1, 3, 3]),
        ((1.0, 3.0, 5.0), [1.0, 3.0, 5.0], [1, 3, 5]),
        ((5.0, 1.0, 2.0, 1.0, 3.0), [5.0, 1.0, 3.0, 1.0, 3.0], [1, 5, 3, 3]),
        (
            (2**53 + 3, 2**53 + 5),
            [2**53 + 3, 2**53 + 5],
            [1, 2**53 + 3, 2**53 + 5],
        ),
    ],
)
def test_zne_folded_runs_use_separate_seeds(monkeypatch, factors, realized, executed):
    """Every folded sample gets new seeds, and factor 1 reuses the base counts."""
    from qbalance.execution import ensemble

    seeds = []

    def fake_run_counts(backend, circuit, shots, seed_simulator):
        seeds.append((getattr(circuit, "fold", 1), seed_simulator))
        return {"0": shots}

    def fake_fold(circuit, backend, factor):
        return types.SimpleNamespace(fold=ensemble.realized_fold_factor(factor))

    monkeypatch.setattr(ensemble, "run_counts", fake_run_counts)
    monkeypatch.setattr(ensemble, "fold_global_for_backend", fake_fold)

    def extrapolate(factors, counts, degree):
        assert factors == realized
        assert len(counts) == len(factors)
        unfolded = [count for factor, count in zip(factors, counts) if factor == 1.0]
        assert all(count is unfolded[0] for count in unfolded)
        return {"0": 1.0}

    monkeypatch.setattr(ensemble, "zne_extrapolate_counts", extrapolate)

    instances = [_Circ(), _Circ()]
    metrics = {"measurement_flip_maps": [{}, {}]}
    run = ensemble.run_ensemble(
        object(), instances, metrics, shots=8, seed=10, zne_factors=factors
    )

    assert run.zne_error is None
    assert run.zne_realized_factors == realized
    assert [factor for factor, _ in seeds] == [
        factor for factor in executed for _ in instances
    ]
    assert [seed for _, seed in seeds] == [
        runner._offset_simulator_seed(10, index) for index in range(len(seeds))
    ]
