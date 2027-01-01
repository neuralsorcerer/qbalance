# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Gate, Instruction
from qiskit.circuit.classical import expr, types

from qbalance._readout_provenance import measurement_parity_slots
from qbalance.utils import measured_output_clbits


@pytest.mark.parametrize(
    "condition", [None, True, False], ids=["direct", "live", "dead"]
)
def test_parity_tracks_reachable_readouts_in_authored_definitions(condition):
    definition = QuantumCircuit(1, 2)
    definition.measure(0, 0)
    definition.store(definition.clbits[1], True)
    readout = Instruction("provider_readout", 1, 2, [])
    readout.definition = definition
    wrapper = QuantumCircuit(1, 2)
    wrapper.append(readout, [0], [1, 0])
    program = Instruction("provider_program", 1, 2, [])
    program.definition = wrapper

    circuit = QuantumCircuit(2, 3)
    circuit.measure(1, 0)
    circuit.measure(1, 1)
    if condition is None:
        circuit.append(program, [0], [0, 2])
    else:
        with circuit.if_test(expr.lift(condition)):
            circuit.append(program, [0], [0, 2])

    expected = (0, 1) if condition is False else (1, 2)
    assert measurement_parity_slots(circuit) == (expected, ())
    assert measured_output_clbits(circuit) == expected


@pytest.mark.parametrize("destination", ["bit", "index", "register"])
def test_ensemble_keeps_a_measurement_rewritten_to_its_branch_value(destination):
    aer = pytest.importorskip("qiskit_aer")
    from qbalance.execution.ensemble import run_ensemble
    from qbalance.mitigation.zne import parity_expectation_value

    circuit = QuantumCircuit(1, 2)
    output, scratch = circuit.clbits
    register = circuit.cregs[0]
    if destination == "index":
        target = expr.index(register, 0)
    elif destination == "register":
        target = register
    else:
        target = output
    circuit.x(0)
    circuit.measure(0, output)
    with circuit.if_test((output, 1)) as other:
        circuit.store(target, 1 if destination == "register" else True)
    with other:
        circuit.store(target, 0 if destination == "register" else False)
    circuit.store(scratch, True)
    result = run_ensemble(
        aer.AerSimulator(max_parallel_threads=1), [circuit], {}, shots=8, seed=0
    )

    assert result.counts == {"11": 8}
    assert result.parity_error is None
    assert result.parity_clbits == (0,)
    assert measured_output_clbits(circuit) == (0,)
    assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == -1.0


@pytest.mark.parametrize(
    ("operation", "value", "amount", "expected"),
    [("shift_left", 5, 2, 4), ("shift_right", 6, 2, 1), ("bit_not", 2, None, 5)],
)
def test_ensemble_uses_constant_unsigned_readout_conditions(
    operation, value, amount, expected
):
    aer = pytest.importorskip("qiskit_aer")
    from qbalance.execution.ensemble import run_ensemble
    from qbalance.mitigation.zne import parity_expectation_value

    word = expr.lift(value, types.Uint(3))
    arguments = (word,) if amount is None else (word, amount)
    computed = getattr(expr, operation)(*arguments)
    circuit = QuantumCircuit(1, 2)
    untouched, output = circuit.clbits
    circuit.x(0)
    with circuit.if_test(expr.equal(computed, expr.lift(expected, word.type))) as other:
        circuit.measure(0, output)
    with other:
        circuit.store(output, True)
    circuit.store(untouched, True)

    result = run_ensemble(
        aer.AerSimulator(max_parallel_threads=1), [circuit], {}, shots=8, seed=0
    )

    assert result.counts == {"11": 8}
    assert result.parity_error is None
    assert result.parity_clbits == (1,)
    assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == -1.0


@pytest.mark.parametrize("alternate", [None, False, True])
def test_skipped_conditional_readout_can_contribute_zero(alternate):
    circuit = QuantumCircuit(2, 2)
    output, selector = circuit.clbits
    circuit.h(1)
    circuit.measure(1, selector)
    with circuit.if_test((selector, 1)) as otherwise:
        circuit.measure(0, output)
    if alternate is not None:
        with otherwise:
            circuit.store(output, alternate)
    circuit.store(selector, False)

    assert measured_output_clbits(circuit) == (0,)
    assert measurement_parity_slots(circuit) == ((0,), (0,) if alternate else ())


def test_register_assignment_taints_only_its_nonzero_slots():
    output = ClassicalRegister(2, "out")
    selector = ClassicalRegister(1, "selector")
    circuit = QuantumCircuit(QuantumRegister(3, "q"), output, selector)
    circuit.measure(2, selector[0])
    with circuit.if_test((selector[0], 1)) as otherwise:
        circuit.measure([0, 1], output)
    with otherwise:
        circuit.store(output, 2)
    circuit.store(selector[0], False)

    assert measurement_parity_slots(circuit) == ((0, 1), (1,))


@pytest.mark.parametrize("width", [2, 70])
@pytest.mark.parametrize("measure_low_bit", [False, True], ids=["padding", "low-bit"])
def test_ensemble_tracks_zero_padding_of_a_widened_boolean(width, measure_low_bit):
    aer = pytest.importorskip("qiskit_aer")
    from qbalance.execution.ensemble import run_ensemble
    from qbalance.mitigation.zne import parity_expectation_value

    selector = ClassicalRegister(1, "selector")
    signal = ClassicalRegister(1, "signal")
    output = ClassicalRegister(width, "output")
    circuit = QuantumCircuit(QuantumRegister(3, "q"), selector, signal, output)
    circuit.h(0)
    circuit.measure(0, selector[0])
    circuit.h(1)
    circuit.measure(1, signal[0])
    measured = 0 if measure_low_bit else width - 1
    with circuit.if_test((selector[0], 1)) as otherwise:
        circuit.x(2)
        circuit.measure(2, output[measured])
    with otherwise:
        circuit.store(output, expr.cast(expr.logic_not(signal[0]), types.Uint(width)))
    circuit.store(selector[0], False)
    circuit.store(signal[0], False)

    shots = 128
    result = run_ensemble(
        aer.AerSimulator(max_parallel_threads=1), [circuit], {}, shots=shots, seed=13
    )

    measured_outcome = f"{1 << measured:0{width}b} 0 0"
    assert sum(result.counts.values()) == shots
    assert set(result.counts) == {
        f"{0:0{width}b} 0 0",
        f"{1:0{width}b} 0 0",
        measured_outcome,
    }
    slot = circuit.find_bit(output[measured]).index
    if measure_low_bit:
        assert result.parity_clbits is None
        assert (
            result.parity_error and f"classical slots [{slot}]" in result.parity_error
        )
    else:
        assert result.parity_error is None
        assert result.parity_clbits == (slot,)
        expected = (shots - 2 * result.counts[measured_outcome]) / shots
        assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == (
            expected
        )


@pytest.mark.parametrize("kind", ["equal", "not_equal", "negated", "widened"])
def test_boolean_comparisons_refine_the_slot_read_by_the_selected_arm(kind):
    circuit = QuantumCircuit(2, 2)
    output, selector = circuit.clbits
    circuit.measure(1, selector)
    conditions = {
        "equal": expr.equal(selector, False),
        "not_equal": expr.not_equal(True, selector),
        "negated": expr.logic_not(expr.equal(selector, True)),
        "widened": expr.equal(expr.cast(selector, types.Uint(2)), 0),
    }
    with circuit.if_test(conditions[kind]) as otherwise:
        circuit.store(output, selector)
    with otherwise:
        circuit.measure(0, output)
    circuit.store(selector, False)

    assert measurement_parity_slots(circuit) == ((0,), ())


def test_comparison_does_not_treat_a_nonzero_classical_arm_as_neutral():
    circuit = QuantumCircuit(2, 2)
    output, selector = circuit.clbits
    circuit.measure(1, selector)
    with circuit.if_test(expr.not_equal(False, selector)) as otherwise:
        circuit.store(output, selector)
    with otherwise:
        circuit.measure(0, output)
    circuit.store(selector, False)

    assert measurement_parity_slots(circuit) == ((0,), (0,))


@pytest.mark.parametrize(
    ("comparison", "measured_selector_bits", "value", "ambiguous", "has_zero"),
    [
        ("equal", 2, 0, False, True),
        ("not_equal", 1, 1, False, True),
        ("equal", 1, 2, False, False),
        ("equal", 2, 2, True, False),
        ("not_equal", 2, 1, True, True),
    ],
    ids=[
        "equality",
        "one-unequal-bit",
        "impossible",
        "nonzero",
        "several-unequal-bits",
    ],
)
def test_ensemble_recovers_parity_under_register_conditions(
    comparison, measured_selector_bits, value, ambiguous, has_zero
):
    aer = pytest.importorskip("qiskit_aer")
    from qbalance.execution.ensemble import run_ensemble
    from qbalance.mitigation.zne import parity_expectation_value

    output = ClassicalRegister(1, "output")
    selector = ClassicalRegister(2, "selector")
    circuit = QuantumCircuit(QuantumRegister(3, "q"), output, selector)
    circuit.x(2)
    for bit in range(measured_selector_bits):
        circuit.h(bit)
        circuit.measure(bit, selector[bit])
    condition = (
        (selector, value) if comparison == "equal" else expr.not_equal(selector, value)
    )
    with circuit.if_test(condition) as otherwise:
        circuit.store(output[0], selector[measured_selector_bits - 1])
    with otherwise:
        circuit.measure(2, output[0])
    for bit in selector:
        circuit.store(bit, False)

    shots = 128
    result = run_ensemble(
        aer.AerSimulator(max_parallel_threads=1), [circuit], {}, shots=shots, seed=73
    )

    assert sum(result.counts.values()) == shots
    assert set(result.counts) == ({"00 0", "00 1"} if has_zero else {"00 1"})
    if ambiguous:
        assert result.parity_clbits is None
        assert result.parity_error and "classical slots [0]" in result.parity_error
    else:
        assert result.parity_error is None
        assert result.parity_clbits == (0,)
        expected = (result.counts.get("00 0", 0) - result.counts["00 1"]) / shots
        assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == (
            expected
        )


@pytest.mark.parametrize(
    ("control", "nonzero"),
    [("if", False), ("if", True), ("switch", False), ("while", True)],
)
def test_uint_truthiness_refines_measurement_provenance_on_aer(control, nonzero):
    aer = pytest.importorskip("qiskit_aer")
    from qbalance.execution.ensemble import run_ensemble
    from qbalance.mitigation.zne import parity_expectation_value

    output = ClassicalRegister(1, "output")
    selector = ClassicalRegister(2, "selector")
    circuit = QuantumCircuit(QuantumRegister(2), output, selector)
    circuit.h(0)
    circuit.measure(0, selector[0])
    circuit.x(1)
    if nonzero:
        circuit.store(selector[1], True)
    condition = expr.cast(selector, types.Bool())
    if control == "while":
        circuit.store(output[0], True)
        with circuit.while_loop(condition):
            circuit.measure(1, output[0])
            circuit.break_loop()
    elif control == "switch":
        with circuit.switch(condition) as case:
            with case(0):
                circuit.store(output[0], selector[0])
            with case(case.DEFAULT):
                circuit.measure(1, output[0])
    else:
        with circuit.if_test(condition) as otherwise:
            circuit.measure(1, output[0])
        with otherwise:
            circuit.store(output[0], True if nonzero else selector[0])
    circuit.store(selector, 0)

    shots = 64
    result = run_ensemble(
        aer.AerSimulator(max_parallel_threads=1), [circuit], {}, shots=shots, seed=19
    )

    assert set(result.counts) == ({"00 1"} if nonzero else {"00 0", "00 1"})
    assert result.parity_error is None
    assert result.parity_clbits == (0,)
    expected = (result.counts.get("00 0", 0) - result.counts["00 1"]) / shots
    assert (
        parity_expectation_value(result.counts, clbits=result.parity_clbits) == expected
    )


@pytest.mark.parametrize(("value", "select"), [(2, False), (3, True), (-1, True)])
def test_legacy_clbit_condition_keeps_aers_masked_measurement_path(value, select):
    aer = pytest.importorskip("qiskit_aer")
    from qbalance.execution.ensemble import run_ensemble
    from qbalance.mitigation.zne import parity_expectation_value

    circuit = QuantumCircuit(2, 2)
    selector, output = circuit.clbits
    if select:
        circuit.x(0)
    circuit.measure(0, selector)
    circuit.x(1)
    with circuit.if_test((selector, value)):
        circuit.measure(1, output)
    circuit.store(selector, False)

    result = run_ensemble(
        aer.AerSimulator(max_parallel_threads=1), [circuit], {}, shots=8, seed=0
    )

    assert result.counts == {"10": 8}
    assert result.parity_error is None
    assert result.parity_clbits == (1,)
    assert parity_expectation_value(result.counts, clbits=result.parity_clbits) == -1.0


@pytest.mark.parametrize(
    ("predicate", "conflicts"),
    [("widened", ()), ("narrowed", (0,)), ("oversized", (0,))],
)
def test_register_refinement_respects_cast_and_legacy_condition_width(
    predicate, conflicts
):
    output = ClassicalRegister(1, "output")
    selector = ClassicalRegister(2, "selector")
    circuit = QuantumCircuit(QuantumRegister(3, "q"), output, selector)
    if predicate == "oversized":
        circuit.store(selector, 3)
        condition = (selector, 7)
    else:
        circuit.measure([0, 1], selector)
        width = 3 if predicate == "widened" else 1
        condition = expr.equal(expr.cast(selector, types.Uint(width)), 0)
    with circuit.if_test(condition) as otherwise:
        circuit.store(output[0], selector[1])
    with otherwise:
        circuit.measure(2, output[0])
    for bit in selector:
        circuit.store(bit, False)

    assert measurement_parity_slots(circuit) == ((0,), conflicts)


def test_boolean_switch_target_refines_the_default_arm():
    circuit = QuantumCircuit(2, 2)
    output, selector = circuit.clbits
    circuit.measure(1, selector)
    with circuit.switch(expr.not_equal(False, selector)) as case:
        with case(1):
            circuit.measure(0, output)
        with case(case.DEFAULT):
            circuit.store(output, selector)
    circuit.store(selector, False)

    assert measurement_parity_slots(circuit) == ((0,), ())


def test_boolean_switch_default_preserves_correlated_bits():
    circuit = QuantumCircuit(2, 3)
    output, selector, flag = circuit.clbits
    circuit.measure(1, selector)
    with circuit.switch(selector) as case:
        with case(case.DEFAULT):
            with circuit.if_test((selector, 1)):
                circuit.store(flag, True)
            with circuit.if_test((flag, 1)) as otherwise:
                circuit.measure(0, output)
            with otherwise:
                circuit.store(output, selector)
    circuit.store(selector, False)
    circuit.store(flag, False)

    assert measurement_parity_slots(circuit) == ((0,), ())


@pytest.mark.parametrize("default", [False, True])
def test_register_switch_skips_cases_excluded_by_a_known_bit(default):
    output = ClassicalRegister(1, "out")
    selector = ClassicalRegister(2, "selector")
    circuit = QuantumCircuit(QuantumRegister(2), output, selector)
    circuit.measure(1, selector[0])
    with circuit.switch(selector) as case:
        with case(0, 1):
            circuit.measure(0, output[0])
        with case(*((case.DEFAULT,) if default else (2, 3))):
            circuit.store(output[0], True)
    circuit.store(selector, 0)

    assert measurement_parity_slots(circuit) == ((0,), ())


@pytest.mark.parametrize("value", [False, True])
def test_unknown_index_preserves_both_possible_original_readouts(value):
    output = ClassicalRegister(2, "out")
    selector = ClassicalRegister(1, "selector")
    circuit = QuantumCircuit(QuantumRegister(3, "q"), output, selector)
    circuit.measure([0, 1], output)
    circuit.measure(2, selector[0])
    index = expr.cast(selector[0], types.Uint(1))
    circuit.store(expr.index(output, index), value)
    circuit.store(selector[0], False)

    assert measurement_parity_slots(circuit) == ((0, 1), (0, 1) if value else ())


@pytest.mark.parametrize(
    ("measured", "overlaps"),
    [(1, False), (2, True), (4, False)],
    ids=["below-range", "reachable", "above-range"],
)
@pytest.mark.parametrize("selector_width", [3, 70])
def test_ensemble_tracks_only_reachable_destinations_of_a_masked_index(
    measured, overlaps, selector_width
):
    aer = pytest.importorskip("qiskit_aer")
    from qbalance.execution.ensemble import run_ensemble
    from qbalance.mitigation.zne import parity_expectation_value

    selector = ClassicalRegister(selector_width, "selector")
    output = ClassicalRegister(5, "output")
    circuit = QuantumCircuit(QuantumRegister(3, "q"), selector, output)
    circuit.h([0, 1])
    circuit.measure([0, 1], [selector[0], selector[-1]])
    circuit.x(2)
    circuit.measure(2, output[measured])
    index = expr.bit_or(expr.bit_and(selector, 1), 2)
    circuit.store(expr.index(output, index), True)
    circuit.store(selector, 0)

    shots = 128
    result = run_ensemble(
        aer.AerSimulator(max_parallel_threads=1), [circuit], {}, shots=shots, seed=13
    )

    expected_counts = {
        f"{(1 << measured) | (1 << address):05b} {'0' * selector_width}"
        for address in (2, 3)
    }
    assert set(result.counts) == expected_counts
    assert sum(result.counts.values()) == shots
    slot = circuit.find_bit(output[measured]).index
    if overlaps:
        assert result.parity_clbits is None
        assert (
            result.parity_error and f"classical slots [{slot}]" in result.parity_error
        )
    else:
        assert result.parity_error is None
        assert result.parity_clbits == (slot,)
        assert (
            parity_expectation_value(result.counts, clbits=result.parity_clbits) == -1
        )


def test_known_index_overwrites_only_the_selected_readout():
    output = ClassicalRegister(2, "out")
    selector = ClassicalRegister(1, "selector")
    circuit = QuantumCircuit(QuantumRegister(2, "q"), output, selector)
    circuit.measure([0, 1], output)
    index = expr.cast(selector[0], types.Uint(1))
    circuit.store(expr.index(output, index), True)

    assert measurement_parity_slots(circuit) == ((1,), ())


@pytest.mark.parametrize("width", [3, 4])
@pytest.mark.parametrize("measured", [0, 2], ids=["outside", "inside"])
def test_ensemble_tracks_reachable_destinations_of_correlated_index(width, measured):
    aer = pytest.importorskip("qiskit_aer")
    from qbalance.execution.ensemble import run_ensemble
    from qbalance.mitigation.zne import parity_expectation_value

    output = ClassicalRegister(width, "output")
    selector = ClassicalRegister(1, "selector")
    circuit = QuantumCircuit(QuantumRegister(2), output, selector)
    circuit.x(0)
    circuit.measure(0, output[measured])
    circuit.h(1)
    circuit.measure(1, selector[0])
    low = expr.cast(expr.logic_not(selector[0]), types.Uint(2))
    high = expr.shift_left(expr.cast(selector[0], types.Uint(2)), 1)
    circuit.store(expr.index(output, expr.bit_or(low, high)), True)
    circuit.store(selector, 0)

    result = run_ensemble(
        aer.AerSimulator(max_parallel_threads=1), [circuit], {}, shots=64, seed=13
    )

    assert sum(result.counts.values()) == 64
    assert set(result.counts) == {
        f"0 {(1 << measured) | (1 << address):0{width}b}" for address in (1, 2)
    }
    slot = circuit.find_bit(output[measured]).index
    if measured == 0:
        assert result.parity_error is None
        assert result.parity_clbits == (slot,)
        assert parity_expectation_value(result.counts, clbits=(slot,)) == -1
    else:
        assert (
            result.parity_error and f"classical slots [{slot}]" in result.parity_error
        )


def test_provably_skipped_measurement_has_empty_parity_projection():
    circuit = QuantumCircuit(1, 2)
    with circuit.if_test((circuit.clbits[0], 1)):
        circuit.measure(0, 0)
    circuit.store(circuit.clbits[1], True)

    assert measured_output_clbits(circuit) == (0,)
    assert measurement_parity_slots(circuit) == ((), ())


@pytest.mark.parametrize("alternate", [False, True])
def test_provenance_survives_continue_then_break(alternate):
    circuit = QuantumCircuit(2, 3)
    output, selector, exit_loop = circuit.clbits
    circuit.measure(1, selector)
    with circuit.while_loop(expr.lift(True)):
        with circuit.if_test((exit_loop, 1)):
            circuit.break_loop()
        with circuit.if_test((selector, 1)) as otherwise:
            circuit.measure(0, output)
        with otherwise:
            circuit.store(output, alternate)
        circuit.store(exit_loop, True)
        circuit.continue_loop()
    circuit.store(selector, False)

    assert measurement_parity_slots(circuit) == ((0,), (0,) if alternate else ())


@pytest.mark.parametrize(
    "measure_last", [False, True], ids=["store-last", "measure-last"]
)
def test_ensemble_tracks_the_final_iteration_of_a_deterministic_while_loop(
    measure_last,
):
    aer = pytest.importorskip("qiskit_aer")
    from qbalance.execution.ensemble import run_ensemble
    from qbalance.mitigation.zne import parity_expectation_value

    output = ClassicalRegister(1, "output")
    counter = ClassicalRegister(2, "counter")
    circuit = QuantumCircuit(QuantumRegister(1), output, counter)
    circuit.x(0)
    with circuit.while_loop(expr.not_equal(counter, 3)):
        with circuit.switch(counter) as case:
            for index in range(3):
                with case(index):
                    if measure_last == (index == 2):
                        circuit.measure(0, output[0])
                    else:
                        circuit.store(output[0], True)
                    circuit.store(counter, index + 1)
    circuit.store(counter, 0)

    result = run_ensemble(
        aer.AerSimulator(max_parallel_threads=1), [circuit], {}, shots=8, seed=13
    )

    expected_slots = (0,) if measure_last else ()
    assert result.counts == {"00 1": 8}
    assert result.parity_error is None
    assert result.parity_clbits == expected_slots
    assert parity_expectation_value(result.counts, clbits=expected_slots) == (
        -1.0 if measure_last else 1.0
    )


@pytest.mark.parametrize("periods", [2, 5000])
@pytest.mark.parametrize("extra_iteration", [0, 1])
def test_static_loop_uses_the_readout_from_its_last_iteration(periods, extra_iteration):
    circuit = QuantumCircuit(1, 2)
    output, selector = circuit.clbits
    with circuit.for_loop(range(2 * periods + extra_iteration)):
        with circuit.if_test((selector, 1)) as otherwise:
            circuit.measure(0, output)
        with otherwise:
            circuit.store(output, True)
        circuit.store(selector, expr.logic_not(selector))

    expected = () if extra_iteration else (0,)
    assert measurement_parity_slots(circuit) == (expected, ())


def test_measurement_overwrites_unsafe_classical_history():
    circuit = QuantumCircuit(1, 1)
    output = circuit.clbits[0]
    circuit.store(output, True)
    circuit.measure(0, output)

    assert measurement_parity_slots(circuit) == (None, ())


def test_ordinary_gates_named_like_classical_operations_preserve_measurements():
    circuit = QuantumCircuit(1, 2)
    gate = Gate("user_gate", 1, [])
    circuit.append(gate, [0])
    # Current Qiskit reserves the spelling at append time, but a mutable
    # ordinary gate already packed into a circuit can still acquire it.
    gate.name = "store"
    assert circuit.data[0].operation.name == "store"
    circuit.append(Gate("break_loop", 1, []), [0])
    circuit.measure(0, 1)

    assert measurement_parity_slots(circuit) == ((1,), ())
