# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import sys
import types
from decimal import Decimal
from fractions import Fraction
from math import ulp
from sys import float_info

import pytest

from qbalance.mitigation import mthree as mthree_mod
from qbalance.mitigation import zne
from tests.circuit_comparison import without_final_measurements
from tests.system_stubs import _Circ


def test_mthree_and_zne(monkeypatch):

    mthree = types.ModuleType("mthree")

    class Quasi(dict):
        def nearest_probability_distribution(self):
            return dict(self)

    class Mit:
        def __init__(self, backend):

            _ = backend

        def cals_from_system(self, measured_qubits, calibration_shots, *, async_cal):

            _ = (measured_qubits, calibration_shots)
            assert async_cal is False

        def apply_correction(self, raw_counts, measured_qubits):

            _ = measured_qubits
            s = sum(raw_counts.values())
            return Quasi({k: v / s for k, v in raw_counts.items()})

    mthree.M3Mitigation = Mit
    monkeypatch.setitem(sys.modules, "mthree", mthree)
    probs = mthree_mod.apply_mthree_mitigation(object(), {"00": 2, "11": 2}, [0, 1], 4)
    assert probs["00"] == 0.5

    c = _Circ()
    f = zne.fold_global(c, 3.2)
    assert getattr(f, "name", "").startswith("circuit_fold") or isinstance(f, _Circ)
    assert zne._counts_to_expval_z({"00": 3, "01": 1}) == pytest.approx(0.5)
    out = zne.zne_extrapolate_counts(
        [1.0, 3.0], [{"00": 2, "11": 2}, {"00": 3, "11": 1}]
    )
    assert pytest.approx(sum(out.values())) == 1.0
    parity_adjusted = zne.zne_extrapolate_counts(
        [1.0, 2.0, 3.0], [{"00": 10}, {"00": 10}, {"01": 10}], degree=2
    )
    assert pytest.approx(sum(parity_adjusted.values())) == 1.0
    assert any(bitstr.count("1") % 2 == 1 for bitstr in parity_adjusted)

    even_adjusted = zne.zne_extrapolate_counts(
        [1.0, 2.0, 3.0], [{"1": 10}, {"1": 10}, {"0": 10}], degree=2
    )
    assert pytest.approx(sum(even_adjusted.values())) == 1.0
    assert any(bitstr.count("1") % 2 == 0 for bitstr in even_adjusted)

    spaced = zne.zne_extrapolate_counts(
        [1.0, 2.0, 3.0], [{"00 0": 10}, {"00 0": 10}, {"00 1": 10}], degree=2
    )
    assert "00 1" in spaced
    assert pytest.approx(sum(spaced.values())) == 1.0

    with pytest.raises(ValueError, match="must have same length"):
        zne.zne_extrapolate_counts([1.0], [{"0": 1}, {"1": 1}])
    with pytest.raises(ValueError, match="factors must be finite"):
        zne.zne_extrapolate_counts([1.0, float("nan")], [{"0": 1}, {"0": 1}])
    with pytest.raises(ValueError, match="distinct values"):
        zne.zne_extrapolate_counts([1.0, 1.0], [{"0": 1}, {"0": 1}], degree=1)
    with pytest.raises(ValueError, match="factors must be >= 1.0"):
        zne.zne_extrapolate_counts([0.5, 1.0], [{"0": 1}, {"0": 1}])
    with pytest.raises(ValueError, match="non-negative integer"):
        zne.zne_extrapolate_counts([1.0, 2.0], [{"0": 1}, {"0": 1}], degree=-1)
    with pytest.raises(ValueError, match="non-negative integers"):
        zne.zne_extrapolate_counts([1.0, 2.0], [{"0": -1}, {"0": 1}])
    with pytest.raises(ValueError, match="non-empty mappings"):
        zne.zne_extrapolate_counts([1.0, 2.0], [{}, {"0": 1}])
    with pytest.raises(ValueError, match="non-negative integer"):
        zne.zne_extrapolate_counts([1.0], [{"0": 1}], degree=True)
    with pytest.raises(ValueError, match="at least one shot"):
        zne.zne_extrapolate_counts([1.0, 2.0], [{"0": 0}, {"0": 1}])
    with pytest.raises(ValueError, match="only binary digits"):
        zne.zne_extrapolate_counts([1.0, 2.0], [{"0x0": 1}, {"0": 1}])


def test_fold_global_preserves_terminal_measurements():
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(1, 1, name="measured")
    qc.h(0)
    qc.measure(0, 0)

    folded = zne.fold_global(qc, 3.0)

    assert [inst.operation.name for inst in folded.data] == [
        "h",
        "h",
        "h",
        "measure",
    ]
    assert folded.num_clbits == 1


@pytest.mark.parametrize("name", ["measure", "reset", "store"])
def test_zne_folds_custom_gates_named_like_nonunitary_instructions(name):
    from qiskit import QuantumCircuit
    from qiskit.circuit import Gate
    from qiskit.quantum_info import Operator

    definition = QuantumCircuit(1)
    definition.h(0)
    custom = Gate("custom_h", 1, [])
    custom.definition = definition
    circuit = QuantumCircuit(1)
    circuit.append(custom, [0])
    # Rename an already packed gate so Qiskit retains its actual type even
    # on versions that interpret the reserved name at append time.
    custom.name = name
    circuit.x(0)
    circuit.h(0)

    folded = zne.fold_global(circuit, 3)

    names = [entry.operation.name for entry in folded.data]
    assert len(names) == 9
    assert names.count(name) == 2
    assert names.count(f"{name}_dg") == 1
    assert Operator(folded).equiv(Operator(circuit))


def test_zne_does_not_treat_a_custom_store_gate_as_a_classical_dependency():
    from qiskit import QuantumCircuit
    from qiskit.circuit import Gate, Measure

    definition = QuantumCircuit(1)
    definition.x(0)
    custom = Gate("custom_x", 1, [])
    custom.definition = definition
    circuit = QuantumCircuit(2, 2)
    circuit.measure(1, 1)
    circuit.append(custom, [0])
    custom.name = "store"
    circuit.measure(0, 0)

    folded = zne.fold_global(circuit, 3)

    assert len(folded.data) == 5
    assert [entry.operation.name for entry in folded.data].count("store") == 2
    assert [
        folded.find_bit(entry.clbits[0]).index
        for entry in folded.data
        if isinstance(entry.operation, Measure)
    ] == [1, 0]


@pytest.mark.parametrize("name", ["barrier", "delay"])
def test_zne_does_not_move_a_reset_past_a_custom_gate_named_like_a_directive(name):
    from qiskit import QuantumCircuit
    from qiskit.circuit import Gate
    from qiskit.circuit.exceptions import CircuitError

    definition = QuantumCircuit(1)
    definition.h(0)
    custom = Gate("custom_h", 1, [])
    custom.definition = definition
    circuit = QuantumCircuit(1)
    circuit.append(custom, [0])
    custom.name = name
    circuit.reset(0)
    circuit.x(0)

    with pytest.raises(CircuitError, match="inverse"):
        zne.fold_global(circuit, 3)


def test_fold_global_rejects_invalid_scale_and_nonterminal_measurement():
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(1, 1)
    qc.h(0)

    for bad_scale in (0.5, float("nan"), float("inf"), True, "bad"):
        with pytest.raises(ValueError, match="finite real value"):
            zne.fold_global(qc, bad_scale)  # type: ignore[arg-type]

    measured = QuantumCircuit(1, 1)
    measured.h(0)
    measured.measure(0, 0)
    measured.x(0)

    with pytest.raises(ValueError, match="all measurements are terminal"):
        zne.fold_global(measured, 3.0)


@pytest.mark.parametrize("preparation", ["none", "reset", "initialize"])
def test_fold_global_requires_a_noise_scaling_operation(preparation):
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(1)
    if preparation == "reset":
        circuit.reset(0)
    elif preparation == "initialize":
        circuit.initialize("1", 0)
    circuit.measure_all()  # Includes a barrier, which adds no physical operation.

    assert zne.fold_global(circuit, 1.0) is circuit
    with pytest.raises(ValueError, match="no foldable quantum operations"):
        zne.fold_global(circuit, 3.0)


def test_fold_global_can_scale_idle_duration():
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(1, 1)
    circuit.delay(32, 0, unit="dt")
    circuit.measure(0, 0)

    folded = zne.fold_global(circuit, 3.0)
    assert folded.count_ops() == {"delay": 3, "measure": 1}


@pytest.mark.parametrize("length", [0, 8])
def test_zne_distinguishes_zero_from_positive_duration_literals(length):
    from qiskit import QuantumCircuit
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr

    circuit = QuantumCircuit(1, 1)
    circuit.delay(expr.lift(Duration.dt(length)), 0)
    circuit.measure(0, 0)

    if length == 0:
        with pytest.raises(ValueError, match="no foldable quantum operations"):
            zne.fold_global(circuit, 3)
    else:
        assert zne.fold_global(circuit, 3).count_ops() == {"delay": 3, "measure": 1}


@pytest.mark.parametrize("unit", ["dt", "ns"])
@pytest.mark.parametrize("length", [0, 8])
def test_zne_distinguishes_zero_from_positive_duration_expressions(unit, length):
    from qiskit import QuantumCircuit
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr

    duration = getattr(Duration, unit)
    circuit = QuantumCircuit(1, 1)
    circuit.delay(expr.sub(duration(2 + length), duration(2)), 0)
    circuit.measure(0, 0)

    if length == 0:
        with pytest.raises(ValueError, match="no foldable quantum operations"):
            zne.fold_global(circuit, 3)
    else:
        assert zne.fold_global(circuit, 3).count_ops() == {"delay": 3, "measure": 1}


def test_zne_folds_positive_fractional_ticks_before_scheduling():
    from qiskit import QuantumCircuit
    from qiskit.circuit import Duration
    from qiskit.circuit.classical import expr

    circuit = QuantumCircuit(1, 1)
    circuit.delay(expr.mul(Duration.dt(1), 0.25), 0)
    circuit.measure(0, 0)

    assert zne.fold_global(circuit, 3).count_ops() == {"delay": 3, "measure": 1}


def test_ensemble_rejects_text_mthree_flag_before_running():
    from qiskit import QuantumCircuit

    from qbalance.execution.ensemble import run_ensemble

    class NoSubmissionBackend:
        def run(self, *args, **kwargs):
            pytest.fail("an invalid mitigation flag reached the backend")

    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)

    with pytest.raises(ValueError, match="mthree must be a boolean"):
        run_ensemble(
            NoSubmissionBackend(), [circuit], {}, shots=8, seed=0, mthree="false"
        )


@pytest.mark.parametrize("factors", ["13", b"13", {1: 0, 3: 0}, None])
def test_ensemble_preserves_raw_counts_for_invalid_zne_factor_collections(factors):
    from qiskit import QuantumCircuit
    from qiskit.providers.basic_provider import BasicSimulator

    from qbalance.execution.ensemble import run_ensemble

    class RawOnlySimulator(BasicSimulator):
        def run(self, circuit, **options):
            assert dict(circuit.count_ops()) == {"x": 1, "measure": 1}
            return super().run(circuit, **options)

    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.measure(0, 0)

    result = run_ensemble(
        RawOnlySimulator(), [circuit], {}, shots=8, seed=0, zne_factors=factors
    )

    assert result.counts == {"1": 8}
    assert result.zne_error == "zne_factors must be a sequence of noise scale factors"
    assert result.zne_realized_factors is None
    assert result.zne_probs is None


def test_preparation_only_ensemble_preserves_raw_counts_without_zne():
    pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator

    from qbalance.execution.ensemble import run_ensemble

    circuit = QuantumCircuit(1)
    circuit.reset(0)
    circuit.measure_all()
    run = run_ensemble(
        AerSimulator(), [circuit], {}, shots=16, seed=1, zne_factors=(1.0, 3.0, 5.0)
    )

    assert run.counts == {"0": 16}
    assert run.zne_probs is None
    assert run.zne_realized_factors is None
    assert "no foldable quantum operations" in run.zne_error


def test_fold_global_preserves_terminal_barriers_after_measurements():
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    qc.barrier(0)

    folded = zne.fold_global(qc, 3.0)

    assert [inst.operation.name for inst in folded.data] == [
        "h",
        "h",
        "h",
        "measure",
        "barrier",
    ]


def test_zne_extrapolation_restores_the_target_parity_mass():
    """Regression: an empty parity class must share the target mass, not repeat it.

    Every key of a parity class with no sampled mass used to be assigned the
    full target mass, so a reference distribution carrying two zero-count keys
    of that class produced twice the intended mass and an extrapolated
    observable that no longer matched the fit.
    """
    factors = [1.0, 2.0, 3.0]
    counts_per_factor = [
        {"00": 0, "11": 0, "01": 50, "10": 50},
        {"00": 50, "11": 50},
        {"01": 50, "10": 50},
    ]

    probs = zne.zne_extrapolate_counts(factors, counts_per_factor, degree=1)

    assert pytest.approx(sum(probs.values())) == 1.0
    assert all(value >= 0.0 for value in probs.values())
    even_mass = sum(
        value for bitstr, value in probs.items() if zne._parity(bitstr) == 0
    )
    # The linear fit through (-1, +1, -1) extrapolates to -1/3 at zero noise.
    assert even_mass == pytest.approx((1.0 + (-1.0 / 3.0)) / 2.0)
    assert 2.0 * even_mass - 1.0 == pytest.approx(-1.0 / 3.0)


def test_zne_extrapolation_handles_a_missing_parity_class():
    factors = [1.0, 2.0, 3.0]
    counts_per_factor = [
        {"00": 50, "11": 50},
        {"01": 50, "10": 50},
        {"00": 50, "11": 50},
    ]

    probs = zne.zne_extrapolate_counts(factors, counts_per_factor, degree=1)

    assert pytest.approx(sum(probs.values())) == 1.0
    even_mass = sum(
        value for bitstr, value in probs.items() if zne._parity(bitstr) == 0
    )
    assert even_mass == pytest.approx((1.0 + (1.0 / 3.0)) / 2.0)


@pytest.mark.parametrize("grouped_first", [False, True])
def test_zne_pools_equivalent_outcomes_in_different_register_formats(grouped_first):
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.providers.basic_provider import BasicSimulator

    grouped = QuantumCircuit(
        QuantumRegister(1), ClassicalRegister(1, "low"), ClassicalRegister(1, "high")
    )
    flat = QuantumCircuit(1, 2)
    circuits = [grouped, flat] if grouped_first else [flat, grouped]
    for circuit in circuits:
        circuit.x(0)
        circuit.measure(0, 0)
    raw = (
        BasicSimulator().run(circuits, shots=8, seed_simulator=1).result().get_counts()
    )

    probs = zne.zne_extrapolate_counts([1, 1], raw, degree=0)

    assert probs == {"0 1" if grouped_first else "01": 1.0}


def test_zne_formats_a_missing_parity_class_like_the_reference_scale():
    probs = zne.zne_extrapolate_counts(
        [1, 3, 5, 5], [{"0 0": 8}, {"00": 8}, {"01": 8}, {"0 1": 8}], degree=2
    )

    assert probs == {"0 0": 0.625, "0 1": 0.375}


def test_zne_rejects_different_classical_widths_across_scales():
    from qiskit.result import Counts

    narrow = Counts({"0x0": 8}, memory_slots=1)
    wide = Counts({"0x1": 8}, creg_sizes=[["low", 1], ["high", 1]], memory_slots=2)

    with pytest.raises(ValueError, match="same memory width"):
        zne.zne_extrapolate_counts([1, 3], [narrow, wide], degree=0)


def test_parity_and_zne_reject_mixed_widths_within_one_distribution():
    counts = {"0 0": 8, "1": 8}

    with pytest.raises(ValueError, match="same memory width"):
        zne.parity_expectation_value(counts)
    with pytest.raises(ValueError, match="same memory width"):
        zne.zne_extrapolate_counts([1], [counts], degree=0)


def test_fold_global_accepts_measurement_twirl_frame_changes():
    """Regression: measurement twirling interleaves X gates with the measurements.

    Rejecting any non-measure instruction after the first measurement made
    ``zne=True`` with ``measurement_twirling=True`` fail for every circuit.
    The frame-change X gates are part of the computation, so they are folded
    with the rest of it (``X X^dagger X`` is still one net X) and every
    measurement stays terminal.
    """
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.x(0)
    qc.measure(0, 0)
    qc.x(1)
    qc.measure(1, 1)

    folded = zne.fold_global(qc, 3.0)

    assert [inst.operation.name for inst in folded.data] == [
        # U
        "h",
        "cx",
        "x",
        "x",
        # U^dagger
        "x",
        "x",
        "cx",
        "h",
        # U
        "h",
        "cx",
        "x",
        "x",
        "measure",
        "measure",
    ]


def test_fold_global_folds_gates_listed_after_another_qubits_measurement():
    """Regression: every gate is folded, whatever its position in ``data``.

    ``circuit.data`` is only a topological order, so a qubit that finishes
    early is measured before gates on other qubits are listed.  Splitting the
    circuit at the first measurement replayed those later gates once, so the
    two-qubit gates below were never folded and ZNE extrapolated a noise curve
    in which most of the circuit's noise was not scaled at all.
    """
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.measure(0, 0)
    qc.h(1)
    qc.cx(1, 2)
    qc.measure([1, 2], [1, 2])

    folded = zne.fold_global(qc, 3.0)

    assert folded.count_ops()["cx"] == 3
    assert folded.count_ops()["h"] == 6
    names = [inst.operation.name for inst in folded.data]
    assert names[-3:] == ["measure", "measure", "measure"]
    assert "measure" not in names[:-3]
    # Every measurement still reads the same clbit from the same qubit.
    assert [
        (folded.find_bit(i.qubits[0]).index, folded.find_bit(i.clbits[0]).index)
        for i in folded.data
        if i.operation.name == "measure"
    ] == [(0, 0), (1, 1), (2, 2)]
    unitary = without_final_measurements(qc)
    assert Operator(without_final_measurements(folded)).equiv(Operator(unitary))


def test_fold_global_still_rejects_post_measurement_computation():
    from qiskit import QuantumCircuit

    mid_circuit = QuantumCircuit(1, 1)
    mid_circuit.h(0)
    mid_circuit.measure(0, 0)
    mid_circuit.h(0)
    mid_circuit.measure(0, 0)
    with pytest.raises(ValueError, match="all measurements are terminal"):
        zne.fold_global(mid_circuit, 3.0)

    # A gate listed after a measurement of a *different* qubit is not
    # post-measurement computation: it commutes with that measurement, so it
    # is folded like any other gate.
    unmeasured_qubit = QuantumCircuit(2, 1)
    unmeasured_qubit.h(0)
    unmeasured_qubit.measure(0, 0)
    unmeasured_qubit.x(1)
    folded = zne.fold_global(unmeasured_qubit, 3.0)
    assert [inst.operation.name for inst in folded.data] == [
        "h",
        "x",
        "x",
        "h",
        "h",
        "x",
        "measure",
    ]


@pytest.mark.parametrize(
    "control",
    ["if", "bit-not-if", "bit-and-if", "ordered-if", "shift-if", "while", "switch"],
)
@pytest.mark.parametrize("renamed", [False, True], ids=["native-name", "renamed"])
def test_inactive_control_flow_leaves_measurement_terminal(control, renamed):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr, types

    from qbalance.execution import run_counts
    from qbalance.metrics import extract_circuit_metrics
    from qbalance.transpile.suppression import (
        apply_measurement_twirling,
        apply_measurement_untwirl_counts,
    )
    from qbalance.utils import measurement_mitigation_layout

    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.measure(0, 0)
    reference = circuit.copy()
    if control == "switch":
        with circuit.switch(expr.lift(0, types.Uint(1))) as case:
            with case(1):
                circuit.x(0)
                circuit.store(circuit.clbits[0], False)
    else:
        branch = circuit.while_loop if control == "while" else circuit.if_test
        condition = {
            "bit-not-if": expr.bit_not(True),
            "bit-and-if": expr.bit_and(circuit.clbits[0], False),
            "ordered-if": expr.less(2, 1),
            "shift-if": expr.not_equal(
                expr.shift_right(expr.cast(circuit.cregs[0], types.Uint(3)), 2), 0
            ),
        }.get(control, expr.lift(False))
        with branch(condition):
            circuit.x(0)
            circuit.store(circuit.clbits[0], False)
    if renamed:
        entry = circuit.data[-1]
        operation = entry.operation
        operation.name = "native_conditional"
        circuit.data[-1] = entry.replace(operation=operation)

    assert extract_circuit_metrics(circuit) == extract_circuit_metrics(reference)
    assert measurement_mitigation_layout(circuit) == ([0], [0])

    backend = aer.AerSimulator()
    twirled, flips = apply_measurement_twirling(circuit, seed=0)
    assert flips == {0: 1}
    raw = run_counts(backend, twirled, shots=8, seed_simulator=0)
    assert raw == {"0": 8}
    assert apply_measurement_untwirl_counts(raw, flips) == {"1": 8}

    folded = zne.fold_global_for_backend(circuit, backend, 3)
    assert dict(folded.count_ops()) == {"x": 3, "measure": 1}
    assert run_counts(backend, folded, shots=8, seed_simulator=0) == {"1": 8}


@pytest.mark.parametrize("literal", [False, True], ids=["measured-bit", "literal"])
def test_parity_resolves_bitwise_negation_of_a_boolean_readout(literal):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr

    from qbalance.execution.ensemble import run_ensemble

    circuit = QuantumCircuit(2, 2)
    selector, output = circuit.clbits
    circuit.h(0)
    circuit.x(1)
    circuit.measure(0, selector)
    condition = (selector, 1) if literal else expr.bit_not(selector)
    with circuit.if_test(condition) as otherwise:
        circuit.measure(1, output)
    with otherwise:
        circuit.store(output, expr.bit_not(True if literal else selector))

    backend = aer.AerSimulator(max_parallel_threads=1)
    result = run_ensemble(backend, [circuit], {}, shots=256, seed=4)
    outcome_keys = {"00", "11"} if literal else {"01", "10"}
    assert set(result.counts) == outcome_keys
    assert result.parity_error is None
    assert zne.parity_expectation_value(result.counts, clbits=result.parity_clbits) == (
        1.0 if literal else -1.0
    )


@pytest.mark.parametrize(
    ("operator", "literal", "literal_first"),
    [
        ("bit_and", True, False),
        ("bit_or", False, True),
        ("bit_xor", True, False),
        ("bit_xor", True, True),
    ],
)
def test_parity_resolves_boolean_bitwise_predicates(operator, literal, literal_first):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr

    from qbalance.execution.ensemble import run_ensemble

    circuit = QuantumCircuit(2, 2)
    selector, output = circuit.clbits
    circuit.h(0)
    circuit.x(1)
    circuit.measure(0, selector)
    combine = getattr(expr, operator)
    condition = (
        combine(literal, selector) if literal_first else combine(selector, literal)
    )
    with circuit.if_test(condition) as otherwise:
        circuit.measure(1, output)
    with otherwise:
        circuit.store(output, condition)

    result = run_ensemble(
        aer.AerSimulator(max_parallel_threads=1), [circuit], {}, shots=256, seed=4
    )
    inverted = operator == "bit_xor"
    assert set(result.counts) == ({"01", "10"} if inverted else {"00", "11"})
    assert result.parity_error is None
    expected = -1.0 if inverted else 1.0
    assert (
        zne.parity_expectation_value(result.counts, clbits=result.parity_clbits)
        == expected
    )


@pytest.mark.parametrize(
    ("operator", "literal_first", "less_when_true"),
    [
        ("less", False, True),
        ("less_equal", True, False),
        ("greater", True, True),
        ("greater_equal", False, False),
    ],
)
def test_unsigned_comparison_can_fix_a_register_bit_on_one_readout_path(
    operator, literal_first, less_when_true
):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister, QuantumCircuit
    from qiskit.circuit.classical import expr

    from qbalance.execution.ensemble import run_ensemble

    circuit = QuantumCircuit(3)
    selector = ClassicalRegister(2, "selector")
    output = ClassicalRegister(1, "output")
    circuit.add_register(selector, output)
    circuit.h(0)
    circuit.h(1)
    circuit.x(2)
    circuit.measure([0, 1], selector)

    compare = getattr(expr, operator)
    condition = compare(2, selector) if literal_first else compare(selector, 2)
    with circuit.if_test(condition) as otherwise:
        if less_when_true:
            circuit.store(output[0], selector[1])
        else:
            circuit.measure(2, output[0])
    with otherwise:
        if less_when_true:
            circuit.measure(2, output[0])
        else:
            circuit.store(output[0], selector[1])

    result = run_ensemble(
        aer.AerSimulator(max_parallel_threads=1), [circuit], {}, shots=256, seed=4
    )
    assert set(result.counts) == {"0 00", "0 01", "1 10", "1 11"}
    assert result.parity_error is None
    # The high bit and the conditional output agree, leaving the low bit.
    parity = (
        sum((-1) ** int(key[-1]) * count for key, count in result.counts.items()) / 256
    )
    assert (
        zne.parity_expectation_value(result.counts, clbits=result.parity_clbits)
        == parity
    )


@pytest.mark.parametrize(
    ("operator", "left", "right", "expected"),
    [
        ("bit_and", 6, 3, 2),
        ("bit_or", 4, 1, 5),
        ("bit_xor", 6, 3, 5),
        ("bit_and", None, 0, 0),
        ("bit_or", None, 7, 7),
    ],
    ids=["and", "or", "xor", "register-and-zero", "register-or-all-ones"],
)
def test_known_unsigned_bitwise_condition_leaves_terminal_measurement(
    operator, left, right, expected
):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr

    from qbalance.execution import run_counts
    from qbalance.metrics import extract_circuit_metrics
    from qbalance.utils import measurement_mitigation_layout

    circuit = QuantumCircuit(1, 3)
    circuit.x(0)
    circuit.measure(0, 0)
    operand = circuit.cregs[0] if left is None else left
    condition = expr.not_equal(getattr(expr, operator)(operand, right), expected)
    with circuit.if_test(condition):
        circuit.reset(0)

    backend = aer.AerSimulator(max_parallel_threads=1)
    assert run_counts(backend, circuit, shots=8, seed_simulator=0) == {"001": 8}
    metrics = extract_circuit_metrics(circuit)
    assert metrics["depth"] == metrics["size"] == 2
    assert measurement_mitigation_layout(circuit) == ([0], [0])
    folded = zne.fold_global_for_backend(circuit, backend, 3)
    assert dict(folded.count_ops()) == {"x": 3, "measure": 1}
    assert run_counts(backend, folded, shots=8, seed_simulator=0) == {"001": 8}


def test_shifted_register_switch_resolves_conditional_readout():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister, QuantumCircuit
    from qiskit.circuit.classical import expr

    from qbalance.execution.ensemble import run_ensemble

    circuit = QuantumCircuit(3)
    selector = ClassicalRegister(2, "selector")
    output = ClassicalRegister(1, "output")
    circuit.add_register(selector, output)
    circuit.h(0)
    circuit.h(1)
    circuit.x(2)
    circuit.measure([0, 1], selector)
    with circuit.switch(expr.shift_right(selector, 1)) as case:
        with case(0):
            circuit.store(output[0], selector[1])
        with case(1):
            circuit.measure(2, output[0])

    result = run_ensemble(
        aer.AerSimulator(max_parallel_threads=1), [circuit], {}, shots=256, seed=4
    )
    assert set(result.counts) == {"0 00", "0 01", "1 10", "1 11"}
    assert result.parity_error is None
    # The selected high bit and the conditional readout match in every shot.
    expected = (
        sum((-1) ** int(key[-1]) * count for key, count in result.counts.items()) / 256
    )
    assert (
        zne.parity_expectation_value(result.counts, clbits=result.parity_clbits)
        == expected
    )


@pytest.mark.parametrize("control", ["if", "switch"])
@pytest.mark.parametrize("width", [2, 4], ids=["same-width", "widened"])
def test_unsigned_complement_refines_the_conditional_readout(control, width):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister, QuantumCircuit
    from qiskit.circuit.classical import expr, types

    from qbalance.execution.ensemble import run_ensemble

    circuit = QuantumCircuit(3)
    selector = ClassicalRegister(2, "selector")
    output = ClassicalRegister(1, "output")
    circuit.add_register(selector, output)
    circuit.h(0)
    circuit.h(1)
    circuit.x(2)
    circuit.measure([0, 1], selector)
    operand = (
        selector if width == len(selector) else expr.cast(selector, types.Uint(width))
    )
    complement = expr.bit_not(operand)
    all_ones = (1 << width) - 1
    if control == "if":
        with circuit.if_test(expr.equal(complement, all_ones)) as otherwise:
            circuit.store(output[0], selector[1])
        with otherwise:
            circuit.measure(2, output[0])
    else:
        with circuit.switch(complement) as case:
            with case(all_ones):
                circuit.store(output[0], selector[1])
            with case(case.DEFAULT):
                circuit.measure(2, output[0])

    result = run_ensemble(
        aer.AerSimulator(max_parallel_threads=1), [circuit], {}, shots=256, seed=4
    )

    assert set(result.counts) == {"0 00", "1 01", "1 10", "1 11"}
    assert result.parity_error is None
    assert result.parity_clbits is None
    expected = (256 - 2 * result.counts["1 11"]) / 256
    assert (
        zne.parity_expectation_value(result.counts, clbits=result.parity_clbits)
        == expected
    )


@pytest.mark.parametrize("widened", [False, True], ids=["same-width", "widened"])
def test_left_shift_store_keeps_zero_padding_out_of_conditional_readout(widened):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister, QuantumCircuit
    from qiskit.circuit.classical import expr, types

    from qbalance.execution.ensemble import run_ensemble

    circuit = QuantumCircuit(3)
    source = ClassicalRegister(2, "source")
    output = ClassicalRegister(3 if widened else 2, "output")
    circuit.add_register(source, output)
    circuit.h(0)
    circuit.h(1)
    circuit.x(2)
    circuit.measure([0, 1], source)

    condition = source[0] if widened else source[1]
    measured = output[2] if widened else output[0]
    shifted = expr.shift_left(source, 1)
    stored = expr.cast(shifted, types.Uint(len(output))) if widened else shifted
    with circuit.if_test((condition, 0)) as otherwise:
        circuit.store(output, stored)
    with otherwise:
        circuit.measure(2, measured)

    result = run_ensemble(
        aer.AerSimulator(max_parallel_threads=1), [circuit], {}, shots=256, seed=4
    )
    expected_keys = (
        {"000 00", "000 10", "100 01", "100 11"}
        if widened
        else {"00 00", "10 01", "01 10", "01 11"}
    )
    assert set(result.counts) == expected_keys
    assert result.parity_error is None
    assert result.parity_clbits == (0, 1, circuit.find_bit(measured).index)
    unpaired = -2 if widened else -1
    expected = (
        sum((-1) ** int(key[unpaired]) * count for key, count in result.counts.items())
        / 256
    )
    assert (
        zne.parity_expectation_value(result.counts, clbits=result.parity_clbits)
        == expected
    )


@pytest.mark.parametrize("source_low_bit", [0, 1], ids=["store-one", "store-zero"])
def test_unsigned_complement_store_tracks_branch_known_bit(source_low_bit):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister, QuantumCircuit
    from qiskit.circuit.classical import expr

    from qbalance.execution.ensemble import run_ensemble

    circuit = QuantumCircuit(3)
    source = ClassicalRegister(2, "source")
    output = ClassicalRegister(2, "output")
    circuit.add_register(source, output)
    circuit.h(0)
    circuit.h(1)
    circuit.x(2)
    circuit.measure([0, 1], source)
    with circuit.if_test((source[0], source_low_bit)) as otherwise:
        circuit.store(output, expr.bit_not(source))
    with otherwise:
        circuit.measure(2, output[0])

    result = run_ensemble(
        aer.AerSimulator(max_parallel_threads=1), [circuit], {}, shots=256, seed=4
    )
    if source_low_bit == 0:
        assert set(result.counts) == {"11 00", "01 10", "01 01", "01 11"}
        assert result.parity_clbits is None
        assert result.parity_error is not None
        assert "classical slots [2]" in result.parity_error
    else:
        assert set(result.counts) == {"01 00", "01 10", "00 11", "10 01"}
        assert result.parity_clbits == (0, 1, 2)
        assert result.parity_error is None
        # The low source and output bits always sum to one. The high output
        # bit is never measured, so only the high source bit varies parity.
        expected = (
            sum(
                (-1) ** (1 + int(key[-2])) * count
                for key, count in result.counts.items()
            )
            / 256
        )
        assert (
            zne.parity_expectation_value(result.counts, clbits=result.parity_clbits)
            == expected
        )


@pytest.mark.parametrize(
    ("operator", "mask", "source_low_bit", "expected_keys", "conflict"),
    [
        ("bit_and", 2, 1, {"01 00", "01 10", "10 11", "00 01"}, False),
        ("bit_or", 2, 0, {"10 00", "10 10", "01 11", "01 01"}, False),
        ("bit_xor", 1, 1, {"01 00", "01 10", "10 11", "00 01"}, False),
        ("bit_or", 1, 0, {"01 00", "11 10", "01 11", "01 01"}, True),
    ],
    ids=["and-forces-zero", "or-preserves-zero", "xor-flips-to-zero", "or-forces-one"],
)
def test_masked_register_store_tracks_known_destination_bit(
    operator, mask, source_low_bit, expected_keys, conflict
):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister, QuantumCircuit
    from qiskit.circuit.classical import expr

    from qbalance.execution.ensemble import run_ensemble

    circuit = QuantumCircuit(3)
    source = ClassicalRegister(2, "source")
    output = ClassicalRegister(2, "output")
    circuit.add_register(source, output)
    circuit.h(0)
    circuit.h(1)
    circuit.x(2)
    circuit.measure([0, 1], source)
    with circuit.if_test((source[0], source_low_bit)) as otherwise:
        circuit.store(output, getattr(expr, operator)(source, mask))
    with otherwise:
        circuit.measure(2, output[0])

    result = run_ensemble(
        aer.AerSimulator(max_parallel_threads=1), [circuit], {}, shots=256, seed=4
    )
    assert set(result.counts) == expected_keys
    if conflict:
        assert result.parity_error is not None
        assert "classical slots [2]" in result.parity_error
        return
    assert result.parity_clbits == (0, 1, 2)
    assert result.parity_error is None
    # The two low bits agree if the Store selects zero and differ otherwise.
    expected = (
        sum(
            (-1) ** (source_low_bit + int(key[-2])) * count
            for key, count in result.counts.items()
        )
        / 256
    )
    assert zne.parity_expectation_value(result.counts, clbits=result.parity_clbits) == (
        expected
    )


@pytest.mark.parametrize(
    ("operation", "expected_keys"),
    [
        ("left-shift", {"10 00", "10 10", "00 01", "00 11"}),
        ("right-shift", {"01 00", "01 01", "00 10", "00 11"}),
        ("widen", {"100 00", "100 10", "010 01", "000 11"}),
        ("narrow-and-widen", {"010 00", "010 10", "001 01", "001 11"}),
        ("shifted-one", {"10 00", "10 01", "10 10", "10 11"}),
    ],
)
def test_computed_register_store_keeps_width_and_shift_semantics(
    operation, expected_keys
):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister, QuantumCircuit
    from qiskit.circuit.classical import expr, types

    from qbalance.execution.ensemble import run_ensemble

    circuit = QuantumCircuit(3)
    source = ClassicalRegister(2, "source")
    output = ClassicalRegister(
        3 if operation in ("widen", "narrow-and-widen") else 2, "output"
    )
    circuit.add_register(source, output)
    circuit.h(0)
    circuit.h(1)
    circuit.x(2)
    circuit.measure([0, 1], source)

    selector = 0
    measured = 1
    if operation == "right-shift":
        stored = expr.shift_right(expr.bit_xor(source, 2), 1)
        selector = 1
        measured = 0
    elif operation == "widen":
        stored = expr.cast(expr.bit_not(source), types.Uint(3))
        measured = 2
    elif operation == "narrow-and-widen":
        clipped = expr.cast(expr.bit_or(source, 2), types.Uint(1))
        stored = expr.cast(clipped, types.Uint(3))
    else:
        stored = expr.shift_left(expr.bit_xor(source, 1), 1)

    selector_value = int(operation != "shifted-one")
    with circuit.if_test((source[selector], selector_value)) as otherwise:
        circuit.store(output, stored)
    with otherwise:
        circuit.measure(2, output[measured])

    result = run_ensemble(
        aer.AerSimulator(max_parallel_threads=1), [circuit], {}, shots=256, seed=4
    )
    assert set(result.counts) == expected_keys
    if operation == "shifted-one":
        assert result.parity_clbits is None
        assert result.parity_error is not None
        assert "classical slots [3]" in result.parity_error
        return
    assert result.parity_clbits == (0, 1, circuit.find_bit(output[measured]).index)
    assert result.parity_error is None
    # Exactly one of the selector and conditional readout bits is set.
    unpaired = -2 if selector == 0 else -1
    expected = (
        sum(
            (-1) ** (1 + int(key[unpaired])) * count
            for key, count in result.counts.items()
        )
        / 256
    )
    assert zne.parity_expectation_value(result.counts, clbits=result.parity_clbits) == (
        expected
    )


@pytest.mark.parametrize("shifted", [False, True], ids=["widened", "shifted"])
def test_switch_default_retains_correlation_with_one_visible_bit(shifted):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister, QuantumCircuit
    from qiskit.circuit.classical import expr, types

    from qbalance.execution.ensemble import run_ensemble

    circuit = QuantumCircuit(3)
    selector = ClassicalRegister(2, "selector")
    output = ClassicalRegister(1, "output")
    scratch = ClassicalRegister(1, "scratch")
    circuit.add_register(selector, output, scratch)
    circuit.h(0)
    circuit.h(1)
    circuit.x(2)
    circuit.measure([0, 1], selector)
    if shifted:
        value = expr.shift_right(selector, 1)
        bit = selector[1]
    else:
        value = expr.cast(expr.cast(selector, types.Uint(1)), types.Uint(2))
        bit = selector[0]

    with circuit.switch(value) as case:
        with case(2):
            circuit.store(output[0], True)
        with case(case.DEFAULT):
            with circuit.if_test((bit, 1)):
                circuit.store(scratch[0], True)
            with circuit.if_test((bit, 1)) as otherwise:
                circuit.measure(2, output[0])
            with otherwise:
                circuit.store(output[0], scratch[0])

    result = run_ensemble(
        aer.AerSimulator(max_parallel_threads=1), [circuit], {}, shots=256, seed=4
    )
    expected_keys = (
        {"0 0 00", "0 0 01", "1 1 10", "1 1 11"}
        if shifted
        else {"0 0 00", "0 0 10", "1 1 01", "1 1 11"}
    )
    assert set(result.counts) == expected_keys
    assert result.parity_clbits == (0, 1, 2)
    assert result.parity_error is None
    unpaired = -1 if shifted else -2
    expected = (
        sum((-1) ** int(key[unpaired]) * count for key, count in result.counts.items())
        / 256
    )
    assert (
        zne.parity_expectation_value(result.counts, clbits=result.parity_clbits)
        == expected
    )


@pytest.mark.parametrize("control", ["if", "switch"])
@pytest.mark.parametrize(
    ("operator", "mask", "matching", "outcomes"),
    [
        ("bit_and", 2, 0, {"0 00", "0 01", "1 10", "1 11"}),
        ("bit_or", 1, 1, {"0 00", "0 01", "1 10", "1 11"}),
        ("bit_xor", 1, 1, {"0 00", "1 01", "1 10", "1 11"}),
    ],
    ids=["and", "or", "xor"],
)
def test_register_mask_refines_the_conditional_readout(
    control, operator, mask, matching, outcomes
):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister, QuantumCircuit
    from qiskit.circuit.classical import expr

    from qbalance.execution.ensemble import run_ensemble

    circuit = QuantumCircuit(3)
    selector = ClassicalRegister(2, "selector")
    output = ClassicalRegister(1, "output")
    circuit.add_register(selector, output)
    circuit.h(0)
    circuit.h(1)
    circuit.x(2)
    circuit.measure([0, 1], selector)
    combine = getattr(expr, operator)
    if control == "if":
        with circuit.if_test(
            expr.equal(combine(selector, mask), matching)
        ) as otherwise:
            circuit.store(output[0], selector[1])
        with otherwise:
            circuit.measure(2, output[0])
    else:
        with circuit.switch(combine(mask, selector)) as case:
            with case(matching):
                circuit.store(output[0], selector[1])
            with case(case.DEFAULT):
                circuit.measure(2, output[0])

    result = run_ensemble(
        aer.AerSimulator(max_parallel_threads=1), [circuit], {}, shots=256, seed=4
    )
    assert set(result.counts) == outcomes
    assert result.parity_error is None
    expected = (
        sum((-1) ** key.count("1") * count for key, count in result.counts.items())
        / 256
    )
    assert (
        zne.parity_expectation_value(result.counts, clbits=result.parity_clbits)
        == expected
    )


def test_constant_switch_keeps_the_reachable_default_store():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr, types

    from qbalance.execution import run_counts
    from qbalance.utils import measurement_mitigation_layout

    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.measure(0, 0)
    with circuit.switch(expr.lift(0, types.Uint(1))) as case:
        with case(1):
            circuit.barrier(0)
        with case(case.DEFAULT):
            circuit.id(0)
            circuit.store(circuit.clbits[0], False)

    assert run_counts(aer.AerSimulator(), circuit, shots=8, seed_simulator=0) == {
        "0": 8
    }
    with pytest.raises(ValueError, match="overwrite the last measurement"):
        measurement_mitigation_layout(circuit)


def test_literal_false_condition_does_not_skip_a_live_else_arm():
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr

    from qbalance.transpile.suppression import apply_measurement_twirling

    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.measure(0, 0)
    with circuit.if_test(expr.lift(False)) as otherwise:
        circuit.barrier(0)
    with otherwise:
        circuit.store(circuit.clbits[0], False)

    _, flips = apply_measurement_twirling(circuit, seed=0)
    assert flips == {}
    with pytest.raises(ValueError, match="all measurements are terminal"):
        zne.fold_global(circuit, 3)


def test_zne_skips_inactive_control_flow_inside_a_reversible_loop():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr

    from qbalance.execution import run_counts

    circuit = QuantumCircuit(1, 1)
    with circuit.for_loop(range(3)):
        circuit.x(0)
        with circuit.if_test(expr.lift(False)):
            circuit.reset(0)
    circuit.measure(0, 0)

    backend = aer.AerSimulator()
    folded = zne.fold_global_for_backend(circuit, backend, 3)
    assert [entry.operation.name for entry in folded.data] == [
        "for_loop",
        "for_loop",
        "for_loop",
        "measure",
    ]
    assert all(
        dict(entry.operation.blocks[0].count_ops()) == {"x": 1}
        for entry in folded.data[:-1]
    )
    assert run_counts(backend, folded, shots=8, seed_simulator=0) == {"1": 8}


def test_zne_preserves_renamed_static_loops_in_the_inverse():
    from qiskit import QuantumCircuit
    from qiskit.circuit import ForLoopOp, Parameter

    angle = Parameter("angle")
    body = QuantumCircuit(1, metadata={"source": "pulse loop"})
    body.h(0)
    body.rx(angle, 0)
    indices = (1, 2, 4)
    loop = ForLoopOp(indices, angle, body, label="repeat")
    loop.name = "provider_loop"
    circuit = QuantumCircuit(1)
    circuit.append(loop, [0], copy=False)

    folded = zne.fold_global(circuit, 3)

    loops = [entry.operation for entry in folded.data]
    assert [(entry.name, entry.label) for entry in loops] == [
        ("provider_loop", "repeat")
    ] * 3
    inverse = loops[1]
    assert inverse.params[:2] == [indices[::-1], angle]
    assert inverse.blocks[0].metadata == body.metadata
    assert [entry.operation.name for entry in inverse.blocks[0].data] == ["rx", "h"]
    assert inverse.blocks[0].data[0].operation.params == [-angle]


@pytest.mark.parametrize("double_negation", [False, True])
def test_zne_folds_reversible_loop_with_identity_store(double_negation):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr

    from qbalance.execution import run_counts

    circuit = QuantumCircuit(1, 2)
    output, scratch = circuit.clbits
    with circuit.for_loop(range(3)):
        circuit.x(0)
        value = expr.logic_not(expr.logic_not(scratch)) if double_negation else scratch
        circuit.store(scratch, value)
    circuit.measure(0, output)

    backend = aer.AerSimulator()
    counts = run_counts(backend, circuit, shots=8, seed_simulator=0)
    assert counts == {"01": 8}

    folded = zne.fold_global_for_backend(circuit, backend, 3)
    assert dict(folded.count_ops()) == {"for_loop": 3, "measure": 1}
    assert run_counts(backend, folded, shots=8, seed_simulator=0) == counts


def test_zne_rejects_nonidentity_store_inside_folded_loop():
    from qiskit import QuantumCircuit
    from qiskit.circuit.exceptions import CircuitError

    circuit = QuantumCircuit(1, 1)
    with circuit.for_loop(range(3)):
        circuit.x(0)
        circuit.store(circuit.clbits[0], True)

    with pytest.raises(CircuitError, match="inverse.*not implemented for store"):
        zne.fold_global(circuit, 3)


@pytest.mark.parametrize("nested", [False, True])
def test_zne_folds_reversible_boxes_and_keeps_their_timing(nested):
    from qiskit import QuantumCircuit
    from qiskit.circuit import BoxOp
    from qiskit.quantum_info import Operator

    body = QuantumCircuit(2, global_phase=0.3, metadata={"role": "preparation"})
    body.h(0)
    body.cx(0, 1)
    body.t(1)
    box = BoxOp(body, duration=12, unit="dt", label="pulse")
    if nested:
        outer = QuantumCircuit(2)
        outer.append(box, [1, 0])
        outer.s(1)
        box = BoxOp(outer, duration=28, unit="dt", label="group")
    circuit = QuantumCircuit(2, 2)
    circuit.append(box, [1, 0])
    circuit.measure([0, 1], [0, 1])

    def flatten_boxes(circuit):
        flattened = circuit.copy_empty_like()
        for entry in circuit.data:
            if isinstance(entry.operation, BoxOp):
                flattened.compose(
                    flatten_boxes(entry.operation.body),
                    qubits=entry.qubits,
                    inplace=True,
                )
            else:
                flattened.append(entry)
        return flattened

    folded = zne.fold_global(circuit, 3)
    assert [entry.operation.name for entry in folded.data] == ["box"] * 3 + [
        "measure",
        "measure",
    ]
    for entry in folded.data[:3]:
        operation = entry.operation
        assert isinstance(operation, BoxOp)
        assert (operation.label, operation.duration, operation.unit) == (
            box.label,
            box.duration,
            box.unit,
        )
        assert entry.qubits == (folded.qubits[1], folded.qubits[0])
    inverse = folded.data[1].operation.body
    if nested:
        adjoint, enclosed = inverse.data
        assert adjoint.operation.name == "sdg"
        assert (enclosed.operation.label, enclosed.operation.duration) == ("pulse", 12)
        inverse = enclosed.operation.body
    assert inverse.metadata == body.metadata
    assert [entry.operation.name for entry in inverse.data] == ["tdg", "cx", "h"]
    assert Operator(flatten_boxes(without_final_measurements(folded))) == Operator(
        flatten_boxes(without_final_measurements(circuit))
    )


@pytest.mark.parametrize(
    ("operation", "left", "right", "expected"),
    [("add", 7, 3, 2), ("sub", 1, 3, 6), ("mul", 5, 3, 7), ("div", 7, 3, 2)],
)
def test_zne_inverts_branch_selected_by_unsigned_arithmetic(
    operation, left, right, expected
):
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr, types

    word = types.Uint(3)
    computed = getattr(expr, operation)(expr.lift(left, word), expr.lift(right, word))
    circuit = QuantumCircuit(1, 1)
    with circuit.if_test(expr.equal(computed, expr.lift(expected, word))) as otherwise:
        circuit.s(0)
    with otherwise:
        circuit.reset(0)
    circuit.measure(0, 0)

    folded = zne.fold_global(circuit, 3)

    assert [entry.operation.name for entry in folded.data] == ["if_else"] * 3 + [
        "measure"
    ]
    inverse = folded.data[1].operation
    assert [dict(block.count_ops()) for block in inverse.blocks] == [
        {"sdg": 1},
        {"reset": 1},
    ]


@pytest.mark.parametrize(
    "control", ["if", "else", "case", "default", "renamed_default"]
)
def test_zne_inverts_the_statically_selected_branch(control):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit import IfElseOp, SwitchCaseOp
    from qiskit.circuit.classical import expr, types

    from qbalance.execution import run_counts

    circuit = QuantumCircuit(1, 1)
    circuit.h(0)
    if control == "if":
        with circuit.if_test(expr.lift(True)):
            circuit.s(0)
    elif control == "else":
        with circuit.if_test(expr.lift(False)) as otherwise:
            circuit.reset(0)
        with otherwise:
            circuit.s(0)
    else:
        with circuit.switch(expr.lift(0, types.Uint(1))) as case:
            with case(1):
                circuit.reset(0)
            with case(0 if control == "case" else case.DEFAULT):
                if control == "renamed_default":
                    with circuit.if_test(expr.lift(False)):
                        circuit.reset(0)
                circuit.s(0)

    entry = circuit.data[-1]
    original = entry.operation
    if control == "renamed_default":
        original.name = "native_switch"
    original.label = "selected branch"
    active = 0 if control == "if" else 1
    original.blocks[active].metadata["source"] = "selected"
    circuit.data[-1] = entry.replace(operation=original)
    # The S and Sdg cancel around the selected branch. Reusing S in the
    # inverse instead of Sdg changes the final deterministic bit to zero.
    circuit.sdg(0)
    circuit.h(0)
    circuit.x(0)
    circuit.measure(0, 0)

    backend = aer.AerSimulator(max_parallel_threads=1)
    expected = run_counts(backend, circuit, shots=8, seed_simulator=0)
    assert expected == {"1": 8}
    folded = zne.fold_global_for_backend(circuit, backend, 3)
    controls = [
        item.operation
        for item in folded.data
        if isinstance(item.operation, (IfElseOp, SwitchCaseOp))
    ]
    assert len(controls) == 3
    assert [(item.name, item.label) for item in controls] == [
        (original.name, original.label)
    ] * 3
    middle = controls[1]
    assert middle.blocks[active].metadata == original.blocks[active].metadata
    inverse_names = [dict(block.count_ops()) for block in original.blocks]
    inverse_names[active] = {"sdg": 1}
    assert [dict(block.count_ops()) for block in middle.blocks] == inverse_names
    assert run_counts(backend, folded, shots=8, seed_simulator=0) == expected


@pytest.mark.parametrize("control", ["if", "switch"])
def test_unreachable_sibling_arm_leaves_other_qubit_measurement_terminal(control):
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr, types

    from qbalance.execution import run_counts
    from qbalance.transpile.suppression import (
        apply_measurement_twirling,
        apply_measurement_untwirl_counts,
    )

    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.measure(0, 0)
    if control == "if":
        with circuit.if_test(expr.lift(True)) as otherwise:
            circuit.x(1)
        with otherwise:
            circuit.reset(0)
            circuit.store(circuit.clbits[0], False)
    else:
        with circuit.switch(expr.lift(0, types.Uint(1))) as case:
            with case(0):
                circuit.x(1)
            with case(case.DEFAULT):
                circuit.reset(0)
                circuit.store(circuit.clbits[0], False)
    circuit.measure(1, 1)

    backend = aer.AerSimulator(max_parallel_threads=1)
    original = run_counts(backend, circuit, shots=8, seed_simulator=0)
    assert original == {"11": 8}
    folded = zne.fold_global_for_backend(circuit, backend, 3)
    assert run_counts(backend, folded, shots=8, seed_simulator=0) == original

    twirled, flips = apply_measurement_twirling(circuit, seed=0)
    assert flips == {0: 1, 1: 1}
    raw = run_counts(backend, twirled, shots=8, seed_simulator=0)
    assert apply_measurement_untwirl_counts(raw, flips) == original


@pytest.mark.parametrize("dependency", ["qubit", "store", "condition"])
def test_live_branch_reads_make_the_measurement_nonterminal(dependency):
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr

    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.measure(0, 0)
    condition = (circuit.clbits[0], 1) if dependency == "condition" else expr.lift(True)
    with circuit.if_test(condition):
        if dependency == "qubit":
            circuit.x(0)
        elif dependency == "store":
            circuit.store(circuit.clbits[1], circuit.clbits[0])
        else:
            circuit.x(1)

    with pytest.raises(ValueError, match="all measurements are terminal"):
        zne.fold_global(circuit, 3)


@pytest.mark.parametrize("dynamic", [False, True], ids=["irreversible", "dynamic"])
def test_zne_requires_a_reversible_and_statically_selected_branch(dynamic):
    from qiskit import QuantumCircuit
    from qiskit.circuit.classical import expr
    from qiskit.circuit.exceptions import CircuitError

    circuit = QuantumCircuit(1, 1)
    circuit.h(0)
    condition = (circuit.clbits[0], 0) if dynamic else expr.lift(True)
    with circuit.if_test(condition):
        if dynamic:
            circuit.x(0)
        else:
            circuit.reset(0)
    circuit.measure(0, 0)

    expected = "if_else" if dynamic else "reset"
    with pytest.raises(CircuitError, match=f"inverse.*not implemented for {expected}"):
        zne.fold_global(circuit, 3)


def test_fold_global_preserves_the_circuit_unitary():
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.t(1)
    qc.ry(0.7, 0)

    for scale in (1.0, 2.0, 3.0, 5.0):
        folded = zne.fold_global(qc, scale)
        assert Operator(folded).equiv(Operator(qc))


def test_fold_global_for_backend_returns_a_runnable_circuit():
    """Regression: ``U.inverse()`` introduces gates outside the backend basis."""
    pytest.importorskip("qiskit")
    from qiskit import QuantumCircuit
    from qiskit.providers.fake_provider import GenericBackendV2

    from qbalance.strategies import StrategySpec
    from qbalance.transpile.pipeline import compile_one

    backend = GenericBackendV2(num_qubits=5, seed=5)
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure(range(3), range(3))

    compiled, _ = compile_one(
        qc,
        backend=backend,
        spec=StrategySpec(optimization_level=2, routing_method="sabre"),
        profile=False,
    )
    supported = set(backend.target.operation_names)
    assert set(compiled.count_ops()) <= supported

    folded = zne.fold_global_for_backend(compiled, backend, 3.0)

    assert set(folded.count_ops()) <= supported
    assert folded.num_qubits == compiled.num_qubits
    assert folded.num_clbits == compiled.num_clbits

    def measurement_map(circuit):
        return {
            circuit.find_bit(inst.clbits[0])
            .index: circuit.find_bit(inst.qubits[0])
            .index
            for inst in circuit.data
            if inst.operation.name == "measure"
        }

    assert measurement_map(folded) == measurement_map(compiled)
    # Folding must still scale the two-qubit gate count.
    assert folded.count_ops()["cx"] > compiled.count_ops()["cx"]
    # Scale 1.0 is a no-op and must not be re-transpiled.
    assert zne.fold_global_for_backend(compiled, backend, 1.0) is compiled


def test_fold_global_for_backend_leaves_unknown_backends_untouched():
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)

    folded = zne.fold_global_for_backend(qc, object(), 3.0)

    assert [inst.operation.name for inst in folded.data] == [
        "h",
        "h",
        "h",
        "measure",
    ]


def _simulator_for_target(target):
    from qiskit.providers.basic_provider import BasicSimulator

    class FixedRotationSimulator(BasicSimulator):
        @property
        def target(self):
            return target

    return FixedRotationSimulator()


def _fixed_rx_simulator(angle, name):
    from qiskit.circuit import Measure
    from qiskit.circuit.library import RXGate
    from qiskit.transpiler import Target

    target = Target(num_qubits=1)
    target.add_instruction(RXGate(angle), {(0,): None}, name=name)
    target.add_instruction(Measure(), {(0,): None})
    return _simulator_for_target(target)


@pytest.mark.parametrize("target_width", [2, 3], ids=["preset", "in-place"])
@pytest.mark.parametrize("local_override", [False, True], ids=["global", "mixed"])
def test_zne_rebases_inverses_with_global_target_timings(target_width, local_override):
    from qiskit import QuantumCircuit
    from qiskit.circuit import Measure, Parameter
    from qiskit.circuit.library import RZGate, SXGate
    from qiskit.quantum_info import Operator
    from qiskit.transpiler import InstructionProperties, Target

    class ProviderTarget(Target):
        pass

    target = ProviderTarget(num_qubits=target_width, dt=1e-9)
    target.add_instruction(SXGate(), {None: InstructionProperties(duration=8e-9)})
    rz = {None: InstructionProperties(duration=0.0)}
    if local_override:
        rz[(0,)] = InstructionProperties(duration=2e-9)
    target.add_instruction(RZGate(Parameter("theta")), rz)
    target.add_instruction(Measure(), {None: InstructionProperties(duration=9e-9)})
    backend = _simulator_for_target(target)
    circuit = QuantumCircuit(2, 1, global_phase=0.21)
    circuit.sx(1)
    circuit.sx(1)
    circuit.measure(1, 0)
    authored = circuit.copy()

    folded = zne.fold_global_for_backend(circuit, backend, 3)

    assert circuit == authored
    assert (folded.num_qubits, folded.num_clbits) == (2, 1)
    assert all(
        target.instruction_supported(
            operation_name=entry.operation.name,
            qargs=tuple(folded.find_bit(bit).index for bit in entry.qubits),
            parameters=entry.operation.params,
        )
        for entry in folded.data
    )
    expected = Operator(without_final_measurements(circuit))
    actual = Operator(without_final_measurements(folded))
    assert actual.data == pytest.approx(expected.data, abs=1e-14)
    assert backend.run(folded, shots=8, seed_simulator=3).result().get_counts() == {
        "1": 8
    }


@pytest.mark.parametrize("native_name", ["rx", "rx_full"])
def test_zne_folds_a_fixed_native_pi_rotation_with_supported_parameters(native_name):
    from math import pi

    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    backend = _fixed_rx_simulator(pi, native_name)
    circuit = QuantumCircuit(1, 1, global_phase=0.3)
    circuit.rx(pi, 0)
    circuit.measure(0, 0)

    folded = zne.fold_global_for_backend(circuit, backend, 3)

    assert [entry.operation.name for entry in folded.data] == [native_name] * 3 + [
        "measure"
    ]
    assert all(
        backend.target.instruction_supported(
            operation_name=entry.operation.name,
            qargs=(0,),
            parameters=entry.operation.params,
        )
        for entry in folded.data[:-1]
    )
    expected = Operator(without_final_measurements(circuit))
    actual = Operator(without_final_measurements(folded))
    assert actual.data == pytest.approx(expected.data, abs=1e-14)


@pytest.mark.parametrize("angle_fraction", [0.5, 1.0])
def test_zne_folds_a_named_rx_using_its_registered_inverse(angle_fraction):
    from math import pi

    from qiskit import QuantumCircuit
    from qiskit.circuit import Measure
    from qiskit.circuit.library import RXGate
    from qiskit.quantum_info import Operator
    from qiskit.transpiler import Target

    from qbalance.transpile._target_operations import make_target_alias_gate

    angle = pi * angle_fraction
    target = Target(num_qubits=1)
    target.add_instruction(RXGate(angle), {(0,): None}, name="forward_pulse")
    target.add_instruction(RXGate(-angle), {(0,): None}, name="inverse_pulse")
    target.add_instruction(Measure(), {(0,): None})
    circuit = QuantumCircuit(1, 1, global_phase=0.3)
    circuit.append(make_target_alias_gate("forward_pulse", RXGate(angle)), [0])
    circuit.measure(0, 0)

    folded = zne.fold_global_for_backend(circuit, _simulator_for_target(target), 3)

    assert [entry.operation.name for entry in folded.data] == [
        "forward_pulse",
        "inverse_pulse",
        "forward_pulse",
        "measure",
    ]
    assert [entry.operation.params for entry in folded.data[:-1]] == [
        [angle],
        [-angle],
        [angle],
    ]
    expected = Operator(without_final_measurements(circuit))
    actual = Operator(without_final_measurements(folded))
    assert actual.data == pytest.approx(expected.data, abs=1e-14)


@pytest.mark.parametrize("canonical_x", [False, True])
def test_zne_reuses_the_same_registered_x_pulse_for_its_inverse(canonical_x):
    from qiskit import QuantumCircuit
    from qiskit.circuit import Measure
    from qiskit.circuit.library import XGate
    from qiskit.quantum_info import Operator
    from qiskit.transpiler import InstructionProperties, Target

    from qbalance.transpile._target_operations import make_target_alias_gate

    target = Target(num_qubits=2)
    target.add_instruction(
        XGate(), {(1,): InstructionProperties(error=0.02)}, name="drive_x"
    )
    if canonical_x:
        target.add_instruction(XGate(), {(1,): InstructionProperties(error=0.15)})
    target.add_instruction(Measure(), {(1,): None})
    circuit = QuantumCircuit(2, 1, global_phase=0.3)
    circuit.append(make_target_alias_gate("drive_x", XGate()), [1])
    circuit.measure(1, 0)

    folded = zne.fold_global_for_backend(circuit, _simulator_for_target(target), 3)

    assert [entry.operation.name for entry in folded.data] == ["drive_x"] * 3 + [
        "measure"
    ]
    assert all(folded.find_bit(entry.qubits[0]).index == 1 for entry in folded.data)
    expected = Operator(without_final_measurements(circuit))
    actual = Operator(without_final_measurements(folded))
    assert actual.data == pytest.approx(expected.data, abs=1e-14)


def test_zne_preserves_native_aliases_while_translating_other_inverses():
    from math import pi

    from qiskit import QuantumCircuit
    from qiskit.circuit import Measure, Parameter
    from qiskit.circuit.library import CZGate, RXGate, RZGate, SXGate
    from qiskit.quantum_info import Operator
    from qiskit.transpiler import Target

    target = Target(num_qubits=2)
    target.add_instruction(RXGate(pi), {(0,): None}, name="rx_full")
    target.add_instruction(SXGate(), {(1,): None})
    target.add_instruction(RZGate(Parameter("theta")), {(1,): None})
    target.add_instruction(CZGate(), {(0, 1): None, (1, 0): None})
    target.add_instruction(Measure(), {(0,): None, (1,): None})
    circuit = QuantumCircuit(2, 2)
    circuit.rx(pi, 0)
    circuit.sx(1)
    circuit.measure(range(2), range(2))

    folded = zne.fold_global_for_backend(circuit, _simulator_for_target(target), 3)

    assert folded.count_ops()["rx_full"] == 3
    assert "sxdg" not in folded.count_ops()
    for entry in folded.data:
        qubits = tuple(folded.find_bit(bit).index for bit in entry.qubits)
        assert target.instruction_supported(
            operation_name=entry.operation.name,
            qargs=qubits,
            parameters=entry.operation.params,
        )
    expected = Operator(without_final_measurements(circuit))
    actual = Operator(without_final_measurements(folded))
    assert actual.data == pytest.approx(expected.data, abs=1e-14)


def test_zne_does_not_submit_unsupported_rotations_to_a_fixed_target(monkeypatch):
    from math import pi

    from qiskit import QuantumCircuit

    from qbalance.execution.ensemble import run_ensemble

    backend = _fixed_rx_simulator(pi / 2, "rx")
    execute = backend.run
    submitted = []

    def run(circuit, **kwargs):
        submitted.append(circuit)
        return execute(circuit, **kwargs)

    monkeypatch.setattr(backend, "run", run)
    circuit = QuantumCircuit(1, 1)
    circuit.rx(pi / 2, 0)
    circuit.rx(pi / 2, 0)
    circuit.measure(0, 0)

    result = run_ensemble(
        backend, [circuit], {}, shots=8, seed=1, zne_factors=(1.0, 3.0)
    )

    assert submitted == [circuit]
    assert result.counts == {"1": 8}
    assert result.zne_probs is None
    assert "unsupported 'rx' on (0,)" in result.zne_error


def test_fake_ibm_backends_resolve_from_lowercase_device_names():
    """Regression: a same-named submodule shadowed the backend class.

    ``qiskit_ibm_runtime.fake_provider`` exposes a submodule per device
    (``manila``) next to the class (``FakeManilaV2``).  The resolver found the
    submodule, tried to call it, and raised instead of trying the next candidate
    spelling -- defeating the lowercase device names the candidate list exists
    to accept.
    """
    pytest.importorskip("qiskit_ibm_runtime")

    from qbalance.backends import resolve_backend

    lowercase = resolve_backend("fake:ibm:manila")
    titlecase = resolve_backend("fake:ibm:Manila")
    explicit = resolve_backend("fake:ibm:FakeManilaV2")

    assert type(lowercase) is type(titlecase) is type(explicit)
    assert lowercase.num_qubits == 5

    from qbalance.errors import QBalanceError

    with pytest.raises(QBalanceError, match="Unknown IBM fake backend"):
        resolve_backend("fake:ibm:definitely_not_a_device")


def test_mthree_mitigation_improves_a_readout_noisy_distribution():
    """The wrapper must feed mthree the qubits its count keys actually use.

    ``measured_qubits_by_clbit`` orders physical qubits by classical bit, and
    getting that wrong silently degrades the correction rather than failing, so
    check the mitigated distribution really moves toward the ideal one.
    """
    pytest.importorskip("mthree")
    pytest.importorskip("qiskit_aer")

    from qiskit import QuantumCircuit
    from qiskit.providers.fake_provider import GenericBackendV2
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, ReadoutError

    from qbalance.mitigation.mthree import apply_mthree_mitigation
    from qbalance.strategies import StrategySpec
    from qbalance.transpile.pipeline import compile_one
    from qbalance.utils import measured_qubits_by_clbit

    noise = NoiseModel()
    for qubit in range(5):
        wrong_one = 0.02 + 0.04 * qubit
        wrong_zero = 0.01 + 0.02 * qubit
        noise.add_readout_error(
            ReadoutError([[1 - wrong_one, wrong_one], [wrong_zero, 1 - wrong_zero]]),
            [qubit],
        )
    noisy = AerSimulator(noise_model=noise)

    circuit = QuantumCircuit(3, 3)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.cx(1, 2)
    circuit.measure(range(3), range(3))
    compiled, _ = compile_one(
        circuit,
        backend=GenericBackendV2(num_qubits=5, seed=1),
        spec=StrategySpec(optimization_level=2, routing_method="sabre"),
        profile=False,
    )

    shots = 8000
    raw = noisy.run(compiled, shots=shots, seed_simulator=5).result().get_counts()
    ideal = (
        AerSimulator()
        .run(compiled, shots=shots, seed_simulator=5)
        .result()
        .get_counts()
    )

    def normalized(counts):
        total = sum(counts.values())
        return {key: value / total for key, value in counts.items()}

    def total_variation(first, second):
        return 0.5 * sum(
            abs(first.get(key, 0.0) - second.get(key, 0.0))
            for key in set(first) | set(second)
        )

    measured = measured_qubits_by_clbit(compiled)
    assert len(measured) == compiled.num_clbits

    mitigated = apply_mthree_mitigation(
        noisy, raw, measured_qubits=measured, shots=shots
    )
    assert all(isinstance(value, float) for value in mitigated.values())
    assert sum(mitigated.values()) == pytest.approx(1.0, rel=0, abs=1e-12)

    ideal_probs = normalized(ideal)
    raw_error = total_variation(ideal_probs, normalized(raw))
    mitigated_error = total_variation(ideal_probs, normalized(mitigated))
    assert mitigated_error < raw_error / 2


def test_zne_extrapolation_rejects_non_string_count_keys():
    """Mutation testing found this validation branch unexercised."""
    with pytest.raises(ValueError, match="counts keys must be non-empty bitstrings"):
        zne.zne_extrapolate_counts([1.0, 2.0], [{0: 5}, {"0": 5}])
    with pytest.raises(ValueError, match="counts keys must be non-empty bitstrings"):
        zne.zne_extrapolate_counts([1.0, 2.0], [{"": 5}, {"0": 5}])


def test_realized_fold_factor_matches_what_fold_global_applies():
    """The extrapolation x-values must be the factors folding really ran at."""
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(1)
    qc.h(0)
    qc.t(0)

    for scale in (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.5):
        k = zne.realized_fold_factor(scale)
        assert k % 2 == 1
        assert k >= scale
        folded = zne.fold_global(qc, scale)
        assert len(folded.data) == k * len(qc.data)

    for bad in (0.5, float("nan"), True, "x"):
        with pytest.raises(ValueError, match="finite real value"):
            zne.realized_fold_factor(bad)  # type: ignore[arg-type]


def test_fold_global_for_backend_keeps_the_compiled_layout():
    """Re-basing must not replace the compile's TranspileLayout.

    The folded circuit runs on the same physical qubits with the same net
    routing permutation, so the original layout still describes it; the
    identity layout the re-basing pass manager stamps on would not.
    """
    pytest.importorskip("qiskit")
    from qiskit import QuantumCircuit
    from qiskit.providers.fake_provider import GenericBackendV2

    from qbalance.strategies import StrategySpec
    from qbalance.transpile.pipeline import compile_one

    backend = GenericBackendV2(num_qubits=5, seed=0)
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure(range(3), range(3))
    compiled, _ = compile_one(qc, backend, StrategySpec(optimization_level=2))
    assert compiled.layout is not None

    folded = zne.fold_global_for_backend(compiled, backend, 3.0)

    assert folded.layout is compiled.layout


def test_mthree_calibrates_generic_backends_on_their_aer_equivalent():
    """Regression: M3 always failed on ``fake:generic`` backends.

    mthree reads ``backend.configuration()``, which ``GenericBackendV2`` lacks.
    Its runs use ``NoiseModel.from_backend`` on Aer, so the Aer equivalent
    carries the same readout channel; any other backend passes through.
    """
    pytest.importorskip("qiskit_aer")
    from qiskit.providers.fake_provider import GenericBackendV2
    from qiskit_aer import AerSimulator

    generic = GenericBackendV2(num_qubits=3, seed=0)
    system = mthree_mod._calibration_system(generic)
    assert isinstance(system, AerSimulator)
    assert callable(system.configuration)

    with_configuration = types.SimpleNamespace(configuration=lambda: None)
    assert mthree_mod._calibration_system(with_configuration) is with_configuration
    other = object()
    assert mthree_mod._calibration_system(other) is other


def test_mthree_mitigation_runs_on_a_generic_backend():
    pytest.importorskip("mthree")
    pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit, transpile
    from qiskit.providers.fake_provider import GenericBackendV2

    backend = GenericBackendV2(num_qubits=3, seed=0)
    qc = QuantumCircuit(2, 2)
    qc.x(0)
    qc.x(1)
    qc.measure([0, 1], [0, 1])
    compiled = transpile(qc, backend, optimization_level=0, initial_layout=[0, 1])
    counts = backend.run(compiled, shots=4000, seed_simulator=1).result().get_counts()

    probs = mthree_mod.apply_mthree_mitigation(
        backend, counts, measured_qubits=[0, 1], calibration_shots=4000
    )

    assert pytest.approx(sum(probs.values()), abs=1e-6) == 1.0
    assert probs["11"] >= counts.get("11", 0) / 4000


def _install_fake_mthree(monkeypatch, calls):
    """Install a linear fake M3 whose correction swaps nothing but records calls."""
    mthree = types.ModuleType("mthree")
    classes = types.ModuleType("mthree.classes")

    class Mit:
        def __init__(self, system):

            calls.append(("init", system))

        def cals_from_system(self, qubits, shots, *, async_cal):

            calls.append(("cals", list(qubits), shots))
            assert async_cal is False

        def apply_correction(self, counts, qubits):

            calls.append(("correct", dict(counts)))
            total = sum(counts.values())
            return {key: value / total for key, value in counts.items()}

    class Quasi(dict):
        def __init__(self, data, shots=None):

            super().__init__(data)
            calls.append(("quasi", dict(data), shots))

        def nearest_probability_distribution(self):

            return dict(self)

    mthree.M3Mitigation = Mit
    classes.QuasiDistribution = Quasi
    mthree.classes = classes
    monkeypatch.setitem(sys.modules, "mthree", mthree)
    monkeypatch.setitem(sys.modules, "mthree.classes", classes)


@pytest.mark.parametrize("ensemble", [False, True], ids=["single", "ensemble"])
@pytest.mark.parametrize(
    ("qubits", "calibration_shots", "message"),
    [
        ([-1], 16, "measured qubit must be a non-negative integer"),
        ([True], 16, "measured qubit must be a non-negative integer"),
        ([0], True, "calibration_shots must be a positive integer"),
        ([0], 0, "calibration_shots must be a positive integer"),
    ],
)
def test_mthree_rejects_invalid_calibration_inputs_before_initializing(
    monkeypatch, ensemble, qubits, calibration_shots, message
):
    _install_fake_mthree(monkeypatch, [])

    def forbid_calibration(*_):
        pytest.fail("Invalid calibration inputs must be rejected before M3 initializes")

    monkeypatch.setattr(sys.modules["mthree"], "M3Mitigation", forbid_calibration)
    counts = {"1": 8}

    with pytest.raises(ValueError, match=message):
        if ensemble:
            mthree_mod.mitigate_twirled_counts(
                object(), [counts], [{}], qubits, calibration_shots=calibration_shots
            )
        else:
            mthree_mod.apply_mthree_mitigation(
                object(), counts, qubits, calibration_shots=calibration_shots
            )


def test_mitigate_twirled_counts_corrects_each_instance_before_untwirling(
    monkeypatch,
):
    """Each instance is corrected as measured, then untwirled with its own map."""
    calls: list = []
    _install_fake_mthree(monkeypatch, calls)
    backend = types.SimpleNamespace(configuration=lambda: None)

    probs = mthree_mod.mitigate_twirled_counts(
        backend,
        [{"0": 30, "1": 10}, {"0": 5, "1": 15}],
        [{0: 1}, {}],
        measured_qubits=[4],
        calibration_shots=123,
    )

    # Calibrated once, on the backend itself, for the measured qubit.
    assert [c for c in calls if c[0] in ("init", "cals")] == [
        ("init", backend),
        ("cals", [4], 123),
    ]
    # Both instances were corrected on their raw counts.
    assert [c[1] for c in calls if c[0] == "correct"] == [
        {"0": 30, "1": 10},
        {"0": 5, "1": 15},
    ]
    # Instance 0 (flipped) contributes 0.75 to "1"; instance 1 contributes
    # 0.75 to "1" as well; each weighs 1/2 by shots.
    assert probs == pytest.approx({"1": 0.75, "0": 0.25})

    with pytest.raises(ValueError, match="same length"):
        mthree_mod.mitigate_twirled_counts(backend, [{"0": 1}], [], [0])
    with pytest.raises(ValueError, match="at least one shot"):
        mthree_mod.mitigate_twirled_counts(backend, [{"0": 0}], [{}], [0])


def test_mitigate_twirled_counts_preserves_mass_after_quasi_cancellation(
    monkeypatch,
):
    _install_fake_mthree(monkeypatch, [])
    small = 1e-17
    corrections = iter(
        [
            {"0": 0.5, "1": 0.5},
            {"0": small, "1": 1.0},
            {"0": -0.5, "1": 1.5},
        ]
    )
    monkeypatch.setattr(
        sys.modules["mthree"].M3Mitigation,
        "apply_correction",
        lambda *_: next(corrections),
    )

    probs = mthree_mod.mitigate_twirled_counts(
        object(),
        [{"0": 1}, {"0": 1}, {"0": 1}],
        [{}, {}, {}],
        measured_qubits=[0],
    )

    assert probs["0"] == pytest.approx(small / 3, rel=1e-15, abs=0.0)
    assert probs["1"] == 1.0


def test_single_mthree_preserves_an_outcome_near_the_projection_cutoff(monkeypatch):
    mthree = pytest.importorskip("mthree")
    aer = pytest.importorskip("qiskit_aer")
    from mthree.classes import QuasiDistribution
    from numpy import float32

    negative = float32(-0.1)
    threshold = -float(negative) / 3
    weights = {
        "00": negative,
        "01": float32(threshold),
        "10": float32(0.5),
        "11": float32(0.5666667),
    }
    monkeypatch.setattr(
        mthree.M3Mitigation,
        "apply_correction",
        lambda _, counts, qubits: QuasiDistribution(
            weights, shots=sum(counts.values())
        ),
    )

    backend = aer.AerSimulator(max_parallel_threads=1, seed_simulator=0)
    counts = dict.fromkeys(weights, 4)
    direct = mthree_mod.apply_mthree_mitigation(
        backend, counts, [0, 1], calibration_shots=16
    )
    ensemble = mthree_mod.mitigate_twirled_counts(
        backend, [counts], [{}], [0, 1], calibration_shots=16
    )
    expected = float(weights["01"]) - threshold
    assert expected > 0.0
    assert direct["01"] == pytest.approx(expected, rel=1e-6, abs=0.0)
    assert direct == ensemble


@pytest.mark.parametrize("reverse", [False, True])
def test_mitigate_twirled_counts_cancels_with_exact_shot_shares(monkeypatch, reverse):
    _install_fake_mthree(monkeypatch, [])
    rare = 1e-18
    instances = [
        (1, {"0": 0.75, "1": 0.25}),
        (3, {"0": -0.25, "1": 1.25}),
        (13, {"0": rare, "1": 1.0}),
    ]
    expected = float(Fraction(rare) * 13 / 17)
    if reverse:
        instances.reverse()
    corrections = iter(correction for _, correction in instances)
    monkeypatch.setattr(
        sys.modules["mthree"].M3Mitigation,
        "apply_correction",
        lambda *_: next(corrections),
    )
    probs = mthree_mod.mitigate_twirled_counts(
        object(),
        [{"0": shots} for shots, _ in instances],
        [{}, {}, {}],
        measured_qubits=[0],
    )

    assert probs == {"0": expected, "1": 1.0}


def test_mitigate_twirled_counts_recovers_asymmetric_readout():
    """End to end: twirled instances with 20% 1->0 readout error, true 50/50."""
    pytest.importorskip("mthree")
    pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, ReadoutError

    noise = NoiseModel()
    noise.add_all_qubit_readout_error(ReadoutError([[0.99, 0.01], [0.20, 0.80]]))
    sim = AerSimulator(noise_model=noise)

    raw, flips = [], []
    for flip in (1, 0, 1, 0):
        qc = QuantumCircuit(1, 1)
        qc.h(0)
        if flip:
            qc.x(0)
        qc.measure(0, 0)
        raw.append(sim.run(qc, shots=50_000, seed_simulator=11).result().get_counts())
        flips.append({0: 1} if flip else {})

    probs = mthree_mod.mitigate_twirled_counts(
        sim, raw, flips, measured_qubits=[0], calibration_shots=100_000
    )

    assert sum(probs.values()) == pytest.approx(1.0, rel=0, abs=1e-12)
    assert probs["0"] == pytest.approx(0.5, abs=0.02)
    assert probs["1"] == pytest.approx(0.5, abs=0.02)


def test_mthree_handles_counts_from_several_classical_registers():
    """Regression: M3 rejected every circuit with more than one register.

    Qiskit separates registers with spaces in count keys ("10 1"), which
    mthree read as an extra bit: "Bitstring length (4) does not match number
    of qubits (3)".  Separators are stripped for the correction and restored
    on the result, so mitigated keys match the counts they came from.
    """
    pytest.importorskip("mthree")
    pytest.importorskip("qiskit_aer")
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, ReadoutError

    noise = NoiseModel()
    noise.add_all_qubit_readout_error(ReadoutError([[0.97, 0.03], [0.10, 0.90]]))
    sim = AerSimulator(noise_model=noise)
    qubits = QuantumRegister(3)
    first, second = ClassicalRegister(1, "a"), ClassicalRegister(2, "b")
    qc = QuantumCircuit(qubits, first, second)
    qc.x(0)
    qc.x(2)
    qc.measure(qubits[0], first[0])
    qc.measure(qubits[1], second[0])
    qc.measure(qubits[2], second[1])
    raw = sim.run(qc, shots=20_000, seed_simulator=5).result().get_counts()
    assert all(" " in key for key in raw)

    legacy = mthree_mod.apply_mthree_mitigation(
        sim, raw, [0, 1, 2], calibration_shots=50_000
    )
    twirled = mthree_mod.mitigate_twirled_counts(
        sim, [raw], [{}], measured_qubits=[0, 1, 2], calibration_shots=50_000
    )

    for probs in (legacy, twirled):
        assert all(" " in key for key in probs)
        # Measured x on q0 (register a) and q2 (register b, bit 1).
        assert probs.get("10 1", 0.0) == pytest.approx(1.0, abs=0.02)
        assert raw["10 1"] / 20_000 < 0.85

    assert mthree_mod._with_separators("101", "10 1") == "10 1"
    assert mthree_mod._with_separators("101", None) == "101"
    assert mthree_mod._without_separators({"10 1": 2, "101": 1}) == {"101": 3}


@pytest.mark.parametrize("clbits", [None, [0]])
@pytest.mark.parametrize(
    ("dtype", "frequency"), [("int8", 100), ("int64", 2**62), ("uint64", 2**63 + 1)]
)
def test_mthree_projects_numpy_integer_counts_without_overflow(
    monkeypatch, clbits, dtype, frequency
):
    import numpy as np

    calls: list = []
    _install_fake_mthree(monkeypatch, calls)
    mitigation = sys.modules["mthree"].M3Mitigation
    solve = mitigation.apply_correction

    class CorrectedCounts(dict):
        def nearest_probability_distribution(self):
            return self

    def solve_then_project(self, counts, qubits):
        return CorrectedCounts(solve(self, counts, qubits))

    monkeypatch.setattr(mitigation, "apply_correction", solve_then_project)
    count = np.dtype(dtype).type
    raw = {"1 0": count(frequency), "10": count(frequency), "1 1": count(1)}
    qubits = [0, 1] if clbits is None else [0]
    with np.errstate(over="warn"):
        single = mthree_mod.apply_mthree_mitigation(
            object(), raw, qubits, clbits=clbits
        )
        ensemble = mthree_mod.mitigate_twirled_counts(
            object(), [raw], [{}], qubits, clbits=clbits
        )

    common_key, rare_key = ("10", "11") if clbits is None else ("0", "1")
    expected_counts = {common_key: 2 * frequency, rare_key: 1}
    projected = [call[1] for call in calls if call[0] == "correct"]
    assert projected == [expected_counts, expected_counts]
    assert all(type(value) is int for counts in projected for value in counts.values())
    expected_probs = {
        "1 0": (2 * frequency) / (2 * frequency + 1),
        "1 1": 1 / (2 * frequency + 1),
    }
    assert single == ensemble == expected_probs


def test_mthree_skips_classical_bits_no_measurement_writes():
    """Regression: M3 failed whenever a classical bit was never measured.

    ``QuantumCircuit(3, 3)`` measuring two qubits yields three-bit count keys
    for two measured qubits, which mthree rejects ("Bitstring length (3) does
    not match number of qubits (2)") -- so every M3 candidate on such a
    circuit failed.  Keys are now projected onto the measured bits and
    expanded back, with the unwritten bits restored as ``0``.
    """
    pytest.importorskip("mthree")
    pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, ReadoutError

    from qbalance.utils import measured_clbits, measured_qubits_by_clbit

    noise = NoiseModel()
    noise.add_all_qubit_readout_error(ReadoutError([[0.97, 0.03], [0.10, 0.90]]))
    sim = AerSimulator(noise_model=noise)
    qc = QuantumCircuit(4, 4)
    qc.x(0)
    qc.x(2)
    qc.measure(0, 1)  # clbits 0 and 2 are never written
    qc.measure(2, 3)
    raw = sim.run(qc, shots=20_000, seed_simulator=5).result().get_counts()

    assert measured_qubits_by_clbit(qc) == [0, 2]
    assert measured_clbits(qc) == [1, 3]
    for probs in (
        mthree_mod.apply_mthree_mitigation(
            sim, raw, [0, 2], calibration_shots=50_000, clbits=[1, 3]
        ),
        mthree_mod.mitigate_twirled_counts(
            sim,
            [raw],
            [{}],
            measured_qubits=[0, 2],
            calibration_shots=50_000,
            clbits=[1, 3],
        ),
    ):
        assert probs.get("1010", 0.0) == pytest.approx(1.0, abs=0.02)
        assert all(key[1] == "0" and key[3] == "0" for key in probs)
    assert raw["1010"] / 20_000 < 0.85

    with pytest.raises(ValueError, match="do not fit"):
        mthree_mod.apply_mthree_mitigation(sim, raw, [0, 2], clbits=[1, 4])


def test_mthree_key_layout_projects_and_expands_measured_bits():
    layout = mthree_mod._KeyLayout({"10 01": 1}, clbits=[0, 3])
    # Key bits, classical bit 0 rightmost: c3=1 c2=0 | c1=0 c0=1.
    assert layout.project({"10 01": 5, "10 00": 2}) == {"11": 5, "10": 2}
    assert layout.expand("11") == "10 01"
    assert layout.expand("01") == "00 01"
    unmapped = mthree_mod._KeyLayout({"101": 1}, clbits=None)
    assert unmapped.project({"101": 3}) == {"101": 3}
    assert unmapped.expand("101") == "101"


def test_parity_expectation_value_matches_the_zne_observable():
    assert zne.parity_expectation_value({"00": 3, "11": 1}) == 1.0
    assert zne.parity_expectation_value({"00": 3, "01": 1}) == pytest.approx(0.5)
    assert zne.parity_expectation_value({"0 1": 0.25, "1 1": 0.75}) == pytest.approx(
        0.5
    )
    with pytest.raises(ValueError, match="positive total weight"):
        zne.parity_expectation_value({})


def test_parity_and_zne_recover_memory_slots_omitted_from_qiskit_counts_format():
    from qiskit import QuantumCircuit
    from qiskit.circuit import Clbit
    from qiskit.providers.basic_provider import BasicSimulator

    circuit = QuantumCircuit(1, 1)
    circuit.add_bits([Clbit()])
    circuit.x(0)
    circuit.measure(0, 0)
    raw = BasicSimulator().run(circuit, shots=8, seed_simulator=1).result().get_counts()

    assert raw.int_outcomes() == {1: 8}
    assert zne.parity_expectation_value(raw) == -1.0
    assert zne.parity_expectation_value(raw, clbits=[1]) == 1.0
    assert zne.zne_extrapolate_counts([1], [raw], degree=0) == {"01": 1.0}


@pytest.fixture(params=[False, True], ids=["unformatted", "registers"])
def aliased_native_counts(request):
    from qiskit.result import Counts

    histogram = {"0x0": 5, "0x1": 3, "0x01": 2}
    if request.param:
        raw = Counts(histogram, creg_sizes=[("a", 1), ("b", 1)], memory_slots=2)
        return raw, {"0 0": 0.5, "0 1": 0.5}, [0, 1]
    return Counts(histogram), {"0": 0.5, "1": 0.5}, [0]


def test_parity_and_zne_recover_the_frequencies_of_native_aliases(
    aliased_native_counts,
):
    raw, expected, _ = aliased_native_counts

    assert zne.parity_expectation_value(raw) == 0.0
    assert zne.zne_extrapolate_counts([1], [raw], degree=0) == expected


def test_mthree_recovers_the_frequencies_of_native_aliases(aliased_native_counts):
    aer = pytest.importorskip("qiskit_aer")
    pytest.importorskip("mthree")
    raw, expected, qubits = aliased_native_counts
    simulator = aer.AerSimulator(max_parallel_threads=1)

    assert mthree_mod.apply_mthree_mitigation(
        simulator, raw, qubits, calibration_shots=16
    ) == pytest.approx(expected)
    assert mthree_mod.mitigate_twirled_counts(
        simulator, [raw], [{}], qubits, calibration_shots=16, seed=11
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "weights, expected",
    [({"00": 1e308, "11": 1e308}, 1.0), ({"00": 1e308, "01": 1e308}, 0.0)],
)
def test_parity_expectation_uses_finite_ratio_when_weight_sum_overflows(
    weights, expected
):
    assert zne.parity_expectation_value(weights) == expected


@pytest.mark.parametrize(
    "weights, expected",
    [
        ({"0": 2**53 + 1, "1": 2**53}, 1 / (2**54 + 1)),
        ({"0": 2**53 + 1, "1": float(2**53)}, 1 / (2**54 + 1)),
        ({"0": 10**400, "1": 3 * 10**400}, -0.5),
    ],
)
def test_parity_expectation_preserves_large_integer_weights(weights, expected):
    assert zne.parity_expectation_value(weights) == expected


@pytest.mark.parametrize("dtype", ["int64", "uint64", "object"])
def test_parity_preserves_boxed_large_integer_weights(dtype):
    import numpy as np

    even, odd = 2**53 + 1, 2**53
    weights = {"0": np.array(even, dtype=dtype), "1": np.array(odd, dtype=dtype)}
    assert zne.parity_expectation_value(weights) == (even - odd) / (even + odd)


@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        ({"0": Fraction(2**55 + 1, 2**56), "1": Fraction(2**55 - 1, 2**56)}, 2**-55),
        (
            {
                "0": Decimal("0.50000000000000000001"),
                "1": Decimal("0.49999999999999999999"),
            },
            2e-20,
        ),
    ],
)
def test_parity_preserves_a_difference_in_precise_weights(weights, expected):
    assert zne.parity_expectation_value(weights) == expected


def test_parity_and_zne_keep_long_decimal_coefficients_on_the_pure_backend(monkeypatch):
    from _pydecimal import Decimal as PythonDecimal

    monkeypatch.setattr(zne, "Decimal", PythonDecimal)
    scale = 10**4501
    above_one = PythonDecimal((0, (1,) + (0,) * 4500 + (1,), -4501))
    below_one = PythonDecimal((0, (9,) * 4501, -4501))

    expected = float(Fraction(1 - scale, 1 + 3 * scale))
    assert zne.parity_expectation_value({"0": above_one, "1": 2}) == expected
    assert zne.realized_fold_factor(above_one) == 3
    with pytest.raises(ValueError, match=">= 1"):
        zne.realized_fold_factor(below_one)

    # The odd frequency is 1/2 at scale 1 and rises by 1/(2 * scale) at
    # scale 1 + 1/scale. The line's intercept is exactly zero.
    counts = [{"0": 1, "1": 1}, {"0": scale - 1, "1": scale + 1}]
    assert zne.zne_extrapolate_counts([1, above_one], counts) == {"0": 1.0, "1": 0.0}


@pytest.mark.parametrize("boxed", [False, True])
def test_parity_preserves_numpy_longdouble_weights(boxed):
    import numpy as np

    half = np.longdouble("0.5")
    upper = np.nextafter(half, np.longdouble("1"))
    exact = Fraction(*upper.as_integer_ratio())
    midpoint = Fraction(1, 2)
    expected = float((exact - midpoint) / (exact + midpoint))
    weights = (
        {"0": np.array(upper), "1": np.array(half)}
        if boxed
        else {"0": upper, "1": half}
    )

    assert zne.parity_expectation_value(weights) == expected


@pytest.mark.parametrize("large", [1e300, 1e308])
def test_parity_rejects_an_unrepresentable_normalized_quasiprobability(large):
    weights = {"00": large, "01": -large, "10": ulp(0.0)}

    with pytest.raises(
        ValueError, match="parity expectation exceeds floating-point range"
    ):
        zne.parity_expectation_value(weights)


def test_parity_uses_exact_sums_when_rounded_weights_overflow_the_ratio():
    largest = float_info.max
    adjustment = 3 * ulp(largest) / 16
    weights = {
        "000": largest / 2,
        "001": -largest / 2,
        "011": -adjustment,
        "010": adjustment,
        "101": 1.0 - 2**-53,
        "110": 2**-55,
    }

    assert zne.parity_expectation_value(weights) == largest


def test_parity_preserves_the_order_of_nearby_floating_point_expectations():
    even_base, odd_base = 0.4579885544749499, 0.06927950553404139
    unit = 2.0**-56
    expected, measured = [], []
    for extra_even, extra_odd in ((6, 29), (8, 28)):
        weights = {
            "00": even_base,
            "11": extra_even * unit,
            "01": odd_base,
            "10": extra_odd * unit,
        }
        even = Fraction(weights["00"]) + Fraction(weights["11"])
        odd = Fraction(weights["01"]) + Fraction(weights["10"])
        expected.append(float((even - odd) / (even + odd)))
        measured.append(zne.parity_expectation_value(weights))

    assert expected[0] < expected[1]
    assert measured == expected


@pytest.mark.parametrize(("rare", "common", "sign"), [("1", "0", 1), ("0", "1", -1)])
def test_zne_preserves_a_rare_parity_class_near_the_physical_boundary(
    rare, common, sign
):
    counts = {common: 2**54 - 1, rare: 1}

    extrapolated = zne.zne_extrapolate_counts([1.0], [counts], degree=0)

    assert extrapolated[rare] == 2.0**-54
    assert zne.parity_expectation_value(extrapolated) == sign * (1.0 - 2.0**-53)


def test_zne_rounds_each_subnormal_outcome_from_exact_probability():
    counts = {"00": 15 << 1072, "01": 2, "10": 3}

    assert zne.zne_extrapolate_counts([1], [counts], degree=0) == {
        "00": 1.0,
        "01": ulp(0.0),
        "10": ulp(0.0),
    }


def test_zne_rounds_normalized_outcomes_and_preserves_the_fitted_parity():
    counts = [{"00": 4, "01": 49, "11": 24}, {"00": 5, "01": 6}]

    extrapolated = zne.zne_extrapolate_counts([1, 3], counts)

    # The fitted odd mass is (3 * 7/11 - 6/11) / 2 = 15/22.
    # The reference even counts divide the remaining mass in a 1:6 ratio.
    assert extrapolated == {
        "00": float(Fraction(1, 22)),
        "01": float(Fraction(15, 22)),
        "11": float(Fraction(6, 22)),
    }
    assert zne.parity_expectation_value(extrapolated) == float(Fraction(-4, 11))


@pytest.mark.parametrize(("rare", "common"), [("1 1", "1 0"), ("1 0", "1 1")])
@pytest.mark.parametrize("degree", [0, 1])
def test_zne_preserves_constant_parity_mass_smaller_than_float_epsilon(
    rare, common, degree
):
    total = 2**60
    counts = {common: total - 1, rare: 1}

    extrapolated = zne.zne_extrapolate_counts(
        [1.0, 3.0], [counts, counts], degree=degree, clbits=[0]
    )

    assert extrapolated == {common: 1.0, rare: 1 / total}


@pytest.mark.parametrize(("rare", "common"), [("1 1", "1 0"), ("1 0", "1 1")])
def test_zne_extrapolates_varying_parity_masses_smaller_than_float_epsilon(
    rare, common
):
    total = 2**60

    extrapolated = zne.zne_extrapolate_counts(
        [1.0, 3.0],
        [{common: total - 2, rare: 2}, {common: total - 4, rare: 4}],
        clbits=[0],
    )

    assert extrapolated == {
        common: 1.0,
        rare: pytest.approx(1 / total, rel=1e-12, abs=0),
    }


@pytest.mark.parametrize("key", ["", " ", "oops", "01a", "0x1", "01\t", 1])
@pytest.mark.parametrize("clbits", [None, [0]])
def test_parity_and_zne_reject_malformed_bitstrings(key, clbits):
    counts = {key: 1}

    with pytest.raises(ValueError, match="keys must"):
        zne.parity_expectation_value(counts, clbits=clbits)
    with pytest.raises(ValueError, match="keys must"):
        zne.zne_extrapolate_counts([1.0], [counts], degree=0, clbits=clbits)


@pytest.mark.parametrize("unit", ["ns", "ms"])
def test_parity_and_zne_reject_numpy_durations_as_weights(unit):
    import numpy as np

    counts = {"0": np.timedelta64(2, unit)}
    with pytest.raises(ValueError, match="weights must be finite"):
        zne.parity_expectation_value(counts)
    with pytest.raises(ValueError, match="counts values must be non-negative integers"):
        zne.zne_extrapolate_counts([1.0], [counts], degree=0)


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_parity_expectation_rejects_nonfinite_weights(value):
    with pytest.raises(ValueError, match="weights must be finite"):
        zne.parity_expectation_value({"0": value})


@pytest.mark.parametrize("boxed", [False, True])
def test_parity_rejects_nonzero_decimal_weights_that_narrow_to_zero(boxed):
    import numpy as np

    weight = Decimal("1e-324")
    with pytest.raises(ValueError, match="Decimal weight is too small"):
        zne.parity_expectation_value(
            {"0": ulp(0.0), "1": np.array(weight) if boxed else weight}
        )


def test_parity_and_zne_reject_counts_that_are_not_mappings():
    counts = [("0", 1)]
    with pytest.raises(ValueError, match="distribution must be a mapping"):
        zne.parity_expectation_value(counts)
    with pytest.raises(ValueError, match="counts entries must be non-empty mappings"):
        zne.zne_extrapolate_counts([1.0], [counts], degree=0)


def test_mthree_on_a_generic_backend_is_reproducible_for_a_seed():
    """The calibration simulator qbalance creates takes the run's seed."""
    pytest.importorskip("mthree")
    pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit, transpile
    from qiskit.providers.fake_provider import GenericBackendV2

    backend = GenericBackendV2(num_qubits=3, seed=0)
    assert mthree_mod._calibration_system(backend, seed=5).options.seed_simulator == 5
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    compiled = transpile(qc, backend, optimization_level=0, initial_layout=[0, 1])
    counts = backend.run(compiled, shots=2000, seed_simulator=1).result().get_counts()

    def mitigate():

        return mthree_mod.mitigate_twirled_counts(
            backend, [counts], [{}], [0, 1], calibration_shots=2000, seed=5
        )

    assert mitigate() == mitigate()


class _RecordingSimulator:
    """A backend stub with mthree's view of a simulator, recording run options."""

    name = "recording_simulator"
    version = 2

    def __init__(self, simulator=True, name=None):
        self._simulator = simulator
        if name is not None:
            self.name = name
        self.options_seen = []

    def configuration(self):
        return types.SimpleNamespace(simulator=self._simulator)

    def run(self, run_input, **options):
        self.options_seen.append(options)
        return run_input


def test_mthree_seeds_the_calibration_of_every_local_simulator():
    """Regression: only ``fake:generic`` calibrations were seeded.

    mthree runs its calibration circuits through ``backend.run`` without a
    seed, so on an Aer simulator or a ``fake:ibm`` snapshot the mitigated
    result changed from one identical run to the next.  Those are calibrated
    on themselves with every job seeded; the backend object itself is never
    modified, and hardware is passed through untouched.
    """
    from qbalance.execution.runner import _offset_simulator_seed

    simulator = _RecordingSimulator()
    system = mthree_mod._calibration_system(simulator, seed=11)
    assert system is not simulator
    # mthree reads these off the system it is given.
    assert system.name == "recording_simulator"
    assert system.version == 2
    assert system.configuration().simulator is True
    system.run(["circuit"], shots=10)
    system.run(["other circuit"], shots=10)
    assert simulator.options_seen == [
        {"shots": 10, "seed_simulator": 11},
        {"shots": 10, "seed_simulator": _offset_simulator_seed(11, -1)},
    ]

    # Device snapshots report the device's configuration but run on Aer.
    snapshot = _RecordingSimulator(simulator=False, name="fake_manila")
    mthree_mod._calibration_system(snapshot, seed=3).run(["circuit"])
    assert snapshot.options_seen == [{"seed_simulator": 3}]

    # Unseeded calls, hardware, and runs without a seed keyword pass through.
    assert mthree_mod._calibration_system(simulator) is simulator
    hardware = _RecordingSimulator(simulator=False, name="ibm_device")
    assert mthree_mod._calibration_system(hardware, seed=3) is hardware
    no_seed = types.SimpleNamespace(
        configuration=lambda: types.SimpleNamespace(simulator=True),
        run=lambda run_input, shots=None: run_input,
    )
    assert mthree_mod._calibration_system(no_seed, seed=3) is no_seed


@pytest.mark.parametrize("ensemble", [False, True])
def test_mthree_calibration_get_counts_failure_reaches_the_caller(ensemble):
    pytest.importorskip("mthree")
    aer = pytest.importorskip("qiskit_aer")

    def counts():
        raise ValueError("invalid calibration counts")

    class FailsCalibration(aer.AerSimulator):
        def run(self, run_input, **options):
            return types.SimpleNamespace(
                result=lambda: types.SimpleNamespace(get_counts=counts)
            )

    backend = FailsCalibration()
    with pytest.raises(ValueError, match="invalid calibration counts"):
        if ensemble:
            mthree_mod.mitigate_twirled_counts(backend, [{"0": 8}], [{}], [0])
        else:
            mthree_mod.apply_mthree_mitigation(backend, {"0": 8}, [0])


@pytest.mark.parametrize("spec", ["aer:from_backend:fake:generic:3", "fake:ibm:manila"])
def test_mthree_is_reproducible_for_a_seed_on_any_simulator(spec):
    """The same seed gives the same mitigated distribution on every simulator."""
    pytest.importorskip("mthree")
    pytest.importorskip("qiskit_aer")
    if spec.startswith("fake:ibm"):
        pytest.importorskip("qiskit_ibm_runtime")
    from qiskit import QuantumCircuit, transpile

    from qbalance.backends import resolve_backend

    backend = resolve_backend(spec)
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    compiled = transpile(qc, backend, optimization_level=0, initial_layout=[0, 1])
    counts = backend.run(compiled, shots=2000, seed_simulator=1).result().get_counts()

    def mitigate():

        return mthree_mod.mitigate_twirled_counts(
            backend, [counts], [{}], [0, 1], calibration_shots=2000, seed=5
        )

    assert mitigate() == mitigate()


def test_mthree_uses_aer_readout_for_a_backend_without_run():
    pytest.importorskip("mthree")
    pytest.importorskip("qiskit_aer")
    fake_provider = pytest.importorskip("qiskit_ibm_runtime.fake_provider")
    from qiskit import QuantumCircuit

    from qbalance.backends import resolve_backend
    from qbalance.execution.ensemble import run_ensemble

    class TargetOnlyBackend(fake_provider.FakeManilaV2):
        run = None

    circuit = QuantumCircuit(5, 1)
    circuit.x(3)
    circuit.measure(3, 0)
    target_only = TargetOnlyBackend()
    simulator = resolve_backend("aer:from_backend:fake:ibm:manila")
    actual = run_ensemble(target_only, [circuit], {}, shots=128, seed=3, mthree=True)
    expected = run_ensemble(simulator, [circuit], {}, shots=128, seed=3, mthree=True)

    assert actual.counts == expected.counts
    assert actual.mthree_error is None
    assert actual.mthree_probs == expected.mthree_probs
    assert actual.mthree_probs and sum(actual.mthree_probs.values()) == pytest.approx(1)


@pytest.mark.parametrize("ensemble", [False, True])
def test_mthree_ignores_explicit_zero_count_bins(ensemble):
    pytest.importorskip("mthree")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit_aer.noise import NoiseModel, ReadoutError

    noise = NoiseModel()
    noise.add_readout_error(ReadoutError([[0.92, 0.08], [0.25, 0.75]]), [0])
    noise.add_readout_error(ReadoutError([[0.94, 0.06], [0.28, 0.72]]), [1])
    backend = aer.AerSimulator(
        noise_model=noise, max_parallel_threads=1, seed_simulator=4
    )

    def mitigate(counts):
        if ensemble:
            return mthree_mod.mitigate_twirled_counts(
                backend, [counts], [{}], [0, 1], calibration_shots=4000, seed=4
            )
        return mthree_mod.apply_mthree_mitigation(
            backend, counts, [0, 1], calibration_shots=4000
        )

    compact = {"00": 9, "10": 3}
    padded = {"01": 0, "11": 0, **compact}
    assert mitigate(padded) == mitigate(compact)
    assert padded["01"] == padded["11"] == 0


def test_mthree_rejects_an_unobserved_histogram_before_calibration(monkeypatch):
    mthree = pytest.importorskip("mthree")

    def fail_calibration(*args, **kwargs):
        pytest.fail("A histogram without observations should not calibrate")

    monkeypatch.setattr(mthree, "M3Mitigation", fail_calibration)
    with pytest.raises(ValueError, match="at least one shot"):
        mthree_mod.apply_mthree_mitigation(object(), {"0": 0, "1": 0}, [0])


@pytest.mark.parametrize("ensemble", [False, True], ids=["single", "ensemble"])
@pytest.mark.parametrize(
    ("outcome", "message"), [("2", "binary"), ("00", "same width")]
)
def test_mthree_checks_observed_basis_before_calibration(
    monkeypatch, ensemble, outcome, message
):
    mthree = pytest.importorskip("mthree")
    from qiskit.result import Counts

    def fail_calibration(*args, **kwargs):
        pytest.fail("An invalid readout basis should not calibrate")

    monkeypatch.setattr(mthree, "M3Mitigation", fail_calibration)
    counts = Counts({"0": 3, outcome: 5})
    with pytest.raises(ValueError, match=message):
        if ensemble:
            mthree_mod.mitigate_twirled_counts(object(), [counts], [{}], [0])
        else:
            mthree_mod.apply_mthree_mitigation(object(), counts, [0])


def test_mthree_ensemble_rejects_incompatible_observed_memory_widths():
    pytest.importorskip("mthree")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    from qbalance.execution import run_counts

    backend = aer.AerSimulator(max_parallel_threads=1)
    counts = []
    for width in (1, 2):
        circuit = QuantumCircuit(1, width)
        circuit.x(0)
        circuit.measure(0, 0)
        counts.append(run_counts(backend, circuit, shots=8, seed_simulator=0))
    assert counts == [{"1": 8}, {"01": 8}]

    with pytest.raises(ValueError, match="same memory width"):
        mthree_mod.mitigate_twirled_counts(backend, counts, [{}, {}], [0], clbits=[0])

    result = mthree_mod.mitigate_twirled_counts(
        backend, [{"00": 0}, counts[0]], [{}, {}], [0], clbits=[0], calibration_shots=16
    )
    assert result == {"1": 1.0}


@pytest.mark.parametrize("ensemble", [False, True], ids=["single", "ensemble"])
@pytest.mark.parametrize("clbits", [None, [0, 1]], ids=["implicit", "explicit"])
def test_mthree_rejects_a_mismatched_readout_map_before_calibration(
    monkeypatch, ensemble, clbits
):
    mthree = pytest.importorskip("mthree")

    def fail_calibration(*args, **kwargs):
        pytest.fail("A mismatched readout map should not calibrate")

    monkeypatch.setattr(mthree, "M3Mitigation", fail_calibration)
    counts = {"00": 3, "01": 5}
    with pytest.raises(
        ValueError, match="one physical qubit per projected readout bit"
    ):
        if ensemble:
            mthree_mod.mitigate_twirled_counts(
                object(), [counts], [{}], [0], clbits=clbits
            )
        else:
            mthree_mod.apply_mthree_mitigation(object(), counts, [0], clbits=clbits)


def test_mthree_validates_every_projection_before_calibrating(monkeypatch):
    pytest.importorskip("mthree")
    aer = pytest.importorskip("qiskit_aer")

    backend = aer.AerSimulator(max_parallel_threads=1)
    submissions = []
    run = backend.run

    def record_submission(circuits, **options):
        submissions.append(circuits)
        return run(circuits, **options)

    monkeypatch.setattr(backend, "run", record_submission)
    with pytest.raises(ValueError, match="outside the measurement map vary"):
        mthree_mod.mitigate_twirled_counts(
            backend,
            [{"00": 8}, {"00": 4, "10": 4}],
            [{}, {}],
            [0],
            calibration_shots=8,
            clbits=[0],
        )
    assert submissions == []


@pytest.mark.parametrize("method", ["statevector", "stabilizer"])
def test_mthree_calibrates_with_an_aer_basis_that_cannot_synthesize_x(method):
    pytest.importorskip("mthree")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit_aer.noise import NoiseModel, ReadoutError

    from qbalance.execution import run_counts

    noise = NoiseModel(basis_gates=["h"])
    noise.add_readout_error(ReadoutError([[0.8, 0.2], [0.35, 0.65]]), [1])
    backend = aer.AerSimulator(
        method=method, basis_gates=["h"], noise_model=noise, max_parallel_threads=1
    )
    basis = backend.configuration().basis_gates
    assert "x" not in basis and "x" not in backend.target.operation_names
    circuit = QuantumCircuit(2, 1)
    circuit.h(1)
    circuit.h(1)
    circuit.measure(1, 0)
    raw = run_counts(backend, circuit, shots=6000, seed_simulator=13)

    probabilities = mthree_mod.mitigate_twirled_counts(
        backend, [raw], [{}], [1], calibration_shots=6000, seed=5
    )

    assert raw["0"] / 6000 == pytest.approx(0.8, abs=0.03)
    assert probabilities["0"] > 0.96
    assert backend.configuration().basis_gates == basis
    assert backend.options.noise_model is noise


def test_fold_global_runs_leading_resets_once_ahead_of_the_folded_unitary():
    """Regression: a reset preamble made every circuit using it unfoldable.

    Qiskit keeps a circuit's initial resets at every optimization level, and
    ``reset`` has no inverse, so ZNE failed outright on the common
    ``reset(range(n))`` preamble.  A reset before anything else acts on its
    qubit only re-prepares ``|0>``; it runs once, ahead of the folded unitary,
    just as terminal measurements run once after it.
    """
    pytest.importorskip("qiskit")
    from qiskit import QuantumCircuit
    from qiskit.circuit.exceptions import CircuitError
    from qiskit.quantum_info import DensityMatrix

    qc = QuantumCircuit(2, 2, global_phase=0.3)
    qc.reset([0, 1])
    qc.barrier()
    qc.h(0)
    qc.cx(0, 1)
    qc.ry(0.4, 1)
    qc.measure([0, 1], [0, 1])

    folded = zne.fold_global(qc, 3)

    names = [instruction.operation.name for instruction in folded.data]
    assert names[:2] == ["reset", "reset"]
    assert names.count("reset") == 2
    assert names[-2:] == ["measure", "measure"]
    assert folded.count_ops()["cx"] == 3
    assert folded.global_phase == pytest.approx(qc.global_phase)

    def probabilities(circuit):
        unmeasured = without_final_measurements(circuit)
        return DensityMatrix.from_instruction(unmeasured).probabilities_dict()

    expected, actual = probabilities(qc), probabilities(folded)
    for key in set(expected) | set(actual):
        assert actual.get(key, 0.0) == pytest.approx(expected.get(key, 0.0), abs=1e-9)

    # A reset after another operation on its qubit is part of the computation
    # and still cannot be folded.
    mid = QuantumCircuit(1, 1)
    mid.h(0)
    mid.reset(0)
    mid.x(0)
    mid.measure(0, 0)
    with pytest.raises(CircuitError, match="reset"):
        zne.fold_global(mid, 3)


def test_zne_runs_on_compiled_circuits_with_a_reset_preamble():
    pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.providers.fake_provider import GenericBackendV2

    from qbalance.execution.ensemble import run_ensemble
    from qbalance.strategies import StrategySpec
    from qbalance.transpile.pipeline import compile_ensemble

    backend = GenericBackendV2(num_qubits=3, seed=0)
    qc = QuantumCircuit(2, 2)
    qc.reset([0, 1])
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    spec = StrategySpec(zne=True)
    instances, metrics = compile_ensemble(qc, backend, spec)
    assert instances[0].count_ops()["reset"] == 2

    run = run_ensemble(
        backend, instances, metrics, shots=500, seed=1, zne_factors=spec.zne_factors
    )

    assert run.zne_error is None
    assert run.zne_realized_factors == [1.0, 3.0, 5.0]
    assert run.zne_probs


def test_measurement_maps_refuse_measurements_inside_control_flow():
    """Regression: M3 silently forced conditionally written bits to ``0``.

    The per-bit map only sees top-level measurements, so a bit written by a
    measurement inside an ``if_else`` block looked unmeasured: mitigation
    projected it out and restored it as ``0``, turning counts ``00``/``11``
    into ``00``/``01``.  Such a bit is no readout of any one qubit on the
    shots that skip the branch, so the maps refuse the circuit instead.
    """
    pytest.importorskip("qiskit")
    from qiskit import QuantumCircuit

    from qbalance.utils import measured_clbits, measured_qubits_by_clbit

    dynamic = QuantumCircuit(2, 2)
    dynamic.h(0)
    dynamic.measure(0, 0)
    with dynamic.if_test((dynamic.clbits[0], 1)):
        dynamic.measure(1, 1)
    for helper in (measured_qubits_by_clbit, measured_clbits):
        with pytest.raises(ValueError, match="control-flow block"):
            helper(dynamic)

    # Control flow that does not measure keeps a faithful map.
    feedforward = QuantumCircuit(2, 2)
    feedforward.h(0)
    feedforward.measure(0, 0)
    with feedforward.if_test((feedforward.clbits[0], 1)):
        feedforward.x(1)
    feedforward.measure(1, 1)
    assert measured_qubits_by_clbit(feedforward) == [0, 1]
    assert measured_clbits(feedforward) == [0, 1]


@pytest.mark.parametrize("placement", ["direct", "live-branch", "dead-branch"])
def test_mthree_rejects_reachable_readouts_hidden_in_definitions(placement):
    from qiskit import QuantumCircuit
    from qiskit.circuit import Instruction
    from qiskit.circuit.classical import expr

    from qbalance.utils import measurement_mitigation_layout

    definition = QuantumCircuit(1, 1)
    definition.measure(0, 0)
    readout = Instruction("provider_readout", 1, 1, [])
    readout.definition = definition
    circuit = QuantumCircuit(2, 2)
    circuit.measure(1, 0)
    if placement == "direct":
        circuit.append(readout, [0], [1])
    else:
        with circuit.if_test(expr.lift(placement == "live-branch")):
            circuit.append(readout, [0], [1])

    if placement == "dead-branch":
        assert measurement_mitigation_layout(circuit) == ([1], [0])
    else:
        with pytest.raises(ValueError, match="instruction definition"):
            measurement_mitigation_layout(circuit)


@pytest.mark.parametrize("feedback", [False, True], ids=["overwrite", "feedback"])
def test_mthree_detects_stores_hidden_in_instruction_definitions(feedback):
    from qiskit import QuantumCircuit
    from qiskit.circuit import Instruction

    from qbalance.utils import measurement_mitigation_layout

    definition = QuantumCircuit(1, 2)
    source, destination = definition.clbits
    if feedback:
        definition.store(destination, source)
        message = "measurement feedback"
    else:
        definition.store(source, True)
        message = "overwrite the last measurement"
    store = Instruction("provider_store", 1, 2, [])
    store.definition = definition
    circuit = QuantumCircuit(1, 2)
    circuit.measure(0, 1)
    circuit.append(store, [0], [1, 0])

    with pytest.raises(ValueError, match=message):
        measurement_mitigation_layout(circuit)


def test_mthree_records_an_error_for_a_circuit_measuring_in_control_flow():
    pytest.importorskip("mthree")
    pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator

    from qbalance.execution.ensemble import run_ensemble

    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.x(1)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.measure(1, 1)

    run = run_ensemble(
        AerSimulator(),
        [qc],
        {"measurement_flip_map": {}},
        shots=400,
        seed=1,
        mthree=True,
    )

    assert set(run.counts) == {"00", "11"}
    assert run.mthree_probs is None
    assert "control-flow block" in run.mthree_error


def test_zne_folds_run_on_an_unconstrained_aer_simulator():
    """Regression: folding added gates Aer cannot run, and nothing translated them.

    ``AerSimulator()`` runs ``csx`` but not its inverse ``csxdg``, and an
    unconstrained simulator keeps a circuit's own width, which the re-basing
    used to skip ("not sized for this backend").  Every ZNE candidate with a
    ``csx`` then failed with "unknown instruction: csxdg".
    """
    pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    from qiskit_aer import AerSimulator

    from qbalance.execution.ensemble import run_ensemble

    backend = AerSimulator()
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.csx(0, 1)
    qc.measure([0, 1], [0, 1])

    folded = zne.fold_global_for_backend(qc, backend, 3)
    assert folded.num_qubits == 2
    assert set(folded.count_ops()) <= set(backend.target.operation_names)

    def probabilities(circuit):
        unmeasured = without_final_measurements(circuit)
        return Statevector.from_instruction(unmeasured).probabilities_dict()

    expected, actual = probabilities(qc), probabilities(folded)
    for key in set(expected) | set(actual):
        assert actual.get(key, 0.0) == pytest.approx(expected.get(key, 0.0), abs=1e-9)

    run = run_ensemble(
        backend,
        [qc],
        {"measurement_flip_map": {}},
        shots=200,
        seed=1,
        zne_factors=(1.0, 3.0, 5.0),
    )
    assert run.zne_error is None
    assert run.zne_realized_factors == [1.0, 3.0, 5.0]
