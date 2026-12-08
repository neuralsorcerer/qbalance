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


@pytest.mark.parametrize(
    "histogram, message",
    [
        ([{"0": 3}, {"1": 2}], "one counts mapping"),
        ({"0x4": 3}, "does not fit 2 bits"),
        ({"0b1": -3}, "non-negative integers"),
        ({"not-binary": 3}, "Invalid backend count key"),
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
    assert [seed for _, seed in seeds] == list(range(10, 10 + len(seeds)))
