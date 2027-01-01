# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import pickle
from copy import copy, deepcopy
from dataclasses import dataclass
from decimal import Decimal, FloatOperation, localcontext
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Barrier, Delay, Gate
from qiskit.circuit.classical import expr

from qbalance.diagnostics.distribution import cvm_1d, emd_1d, ks_1d, weighted_cdf
from qbalance.metrics import extract_circuit_metrics
from qbalance.objectives import Objective
from qbalance.search.bandit import BanditSearcher
from qbalance.search.pareto import pareto_front
from qbalance.strategies import StrategySpec
from qbalance.transpile.noise_aware_layout import (
    _logical_interactions,
    estimate_circuit_error,
)
from qbalance.utils import instruction_parts, is_terminal_measurement


@pytest.mark.parametrize("branches", ["if_else", "nested_if", "switch", "default"])
def test_exhaustive_break_branches_only_execute_one_loop_iteration(branches):
    circuit = QuantumCircuit(2, 2)
    with circuit.for_loop(range(3)):
        circuit.cx(0, 1)
        if branches in ("if_else", "nested_if"):
            with circuit.if_test((circuit.clbits[0], 0)) as otherwise:
                if branches == "nested_if":
                    with circuit.if_test((circuit.clbits[1], 0)):
                        circuit.break_loop()
                circuit.break_loop()
            with otherwise:
                circuit.break_loop()
        else:
            with circuit.switch(circuit.clbits[0]) as case:
                with case(0):
                    circuit.break_loop()
                with case(1 if branches == "switch" else case.DEFAULT):
                    circuit.break_loop()
        circuit.cx(1, 0)

    single = QuantumCircuit(2, 2)
    single.cx(0, 1)
    backend = SimpleNamespace(target=None)

    assert extract_circuit_metrics(circuit) == extract_circuit_metrics(single)
    assert estimate_circuit_error(backend, circuit) == estimate_circuit_error(
        backend, single
    )
    assert _logical_interactions(circuit, 2)[1] == {(0, 1): 1.0}


def test_unreachable_continue_does_not_prevent_a_guaranteed_break():
    circuit = QuantumCircuit(2, 1)
    with circuit.for_loop(range(3)):
        circuit.cx(0, 1)
        with circuit.if_test((circuit.clbits[0], 0)):
            circuit.break_loop()
            circuit.continue_loop()
        circuit.break_loop()

    assert extract_circuit_metrics(circuit)["two_qubit_ops"] == 1


@pytest.mark.parametrize("barrier", [False, True])
def test_loop_depth_synchronizes_only_reachable_wires(barrier):
    circuit = QuantumCircuit(2, 1)
    for _ in range(3):
        circuit.x(0)
    with circuit.for_loop(range(3)):
        if barrier:
            circuit.barrier(0, 1)
        with circuit.if_test((circuit.clbits[0], 0)) as otherwise:
            circuit.break_loop()
        with otherwise:
            circuit.break_loop()
        circuit.cx(0, 1)
    circuit.x(1)

    assert extract_circuit_metrics(circuit)["depth"] == (4 if barrier else 3)


@pytest.mark.parametrize("operand", ["destination", "source"])
def test_indexed_classical_stores_only_synchronize_the_bits_they_use(operand):
    circuit = QuantumCircuit(2, 3)
    for _ in range(3):
        circuit.x(0)
    circuit.measure(0, 0)
    direct = circuit.copy()

    if operand == "destination":
        circuit.store(expr.index(circuit.cregs[0], 1), False)
        direct.store(direct.clbits[1], False)
    else:
        circuit.store(circuit.clbits[1], expr.index(circuit.cregs[0], 2))
        direct.store(direct.clbits[1], direct.clbits[2])
    circuit.measure(1, 1)
    direct.measure(1, 1)

    assert extract_circuit_metrics(circuit) == extract_circuit_metrics(direct)
    assert extract_circuit_metrics(circuit)["depth"] == 4


@pytest.mark.parametrize("name", ["barrier", "delay"])
def test_custom_gate_named_like_a_scheduling_directive_retains_its_cost(name):
    definition = QuantumCircuit(2)
    definition.cx(0, 1)
    gate = Gate(name, 2, [])
    gate.definition = definition

    circuit = QuantumCircuit(2, 1)
    circuit.measure(0, 0)
    circuit.delay(4, 0)
    circuit.barrier(0, 1)
    scheduled_readout = list(map(instruction_parts, circuit.data))
    assert is_terminal_measurement(scheduled_readout, 0)

    circuit.append(gate, [0, 1])
    metrics = extract_circuit_metrics(circuit)
    assert metrics["depth"] == metrics["size"] == 2
    assert metrics["two_qubit_ops"] == 1
    assert not is_terminal_measurement(list(map(instruction_parts, circuit.data)), 0)


@pytest.mark.parametrize("directive", [Barrier(1), Delay(4)])
def test_renamed_scheduling_directives_preserve_terminal_measurements(directive):
    operation = directive.copy(name="backend_directive")
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    reference = circuit.copy()
    circuit.append(operation, [0])

    assert extract_circuit_metrics(circuit) == extract_circuit_metrics(reference)
    assert is_terminal_measurement(list(map(instruction_parts, circuit.data)), 0)


@pytest.mark.parametrize("jump", ["break_loop", "continue_loop"])
@pytest.mark.parametrize("guarded", [False, True], ids=["direct", "constant-branch"])
@pytest.mark.parametrize("live_use", [False, True], ids=["unreachable-use", "live-use"])
def test_measurement_twirling_respects_reachable_loop_uses(jump, guarded, live_use):
    from qbalance.transpile.suppression import apply_measurement_twirling

    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.measure(0, 0)
    with circuit.for_loop(range(3)):
        if live_use:
            circuit.store(circuit.clbits[1], circuit.clbits[0])
        circuit.x(1)
        if guarded:
            with circuit.if_test(expr.lift(True)):
                getattr(circuit, jump)()
        else:
            getattr(circuit, jump)()
        circuit.x(0)
        circuit.store(circuit.clbits[0], False)
    circuit.measure(1, 1)

    parts = list(map(instruction_parts, circuit.data))
    assert is_terminal_measurement(parts, 1) is not live_use
    twirled, flips = apply_measurement_twirling(circuit, seed=0)
    assert flips == ({1: 1} if live_use else {0: 1, 1: 1})
    assert len(twirled.data) == len(circuit.data) + len(flips)


def test_nested_measurements_can_share_a_terminal_readout_group():
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    with circuit.for_loop(range(1)):
        circuit.measure(0, 0)

    parts = list(map(instruction_parts, circuit.data))
    assert not is_terminal_measurement(parts, 0)
    assert is_terminal_measurement(parts, 0, within_readout_group=True)


@pytest.mark.parametrize(
    ("native", "seed", "flip"),
    [
        pytest.param(True, 0, True, id="renamed-flipped"),
        pytest.param(True, 1, False, id="renamed-unflipped"),
        pytest.param(False, 0, False, id="name-collision"),
    ],
)
def test_measurement_twirling_recognizes_operation_type(native, seed, flip):
    from qiskit.circuit import Instruction, Measure

    from qbalance.transpile.suppression import apply_measurement_twirling

    operation = Measure().to_mutable() if native else Instruction("measure", 1, 1, [])
    if native:
        operation.name = "backend_readout"
    circuit = QuantumCircuit(1, 1)
    circuit.append(operation, [0], [0], copy=False)
    circuit._op_start_times = [0]
    circuit._duration, circuit._unit = 20, "dt"
    assert circuit.data[0].operation.name == operation.name

    twirled, flips = apply_measurement_twirling(circuit, seed=seed)

    assert flips == ({0: 1} if flip else {})
    assert [entry.operation.name for entry in twirled.data] == (
        ["x", operation.name] if flip else [operation.name]
    )
    assert twirled._op_start_times == (None if flip else [0])
    assert twirled._duration == (None if flip else 20)
    assert circuit.data[0].operation.name == operation.name


@pytest.mark.parametrize(
    "name", ["for_loop", "break_loop", "continue_loop", "switch_case"]
)
def test_custom_gate_named_like_control_flow_does_not_change_metric_paths(name):
    definition = QuantumCircuit(2)
    definition.cx(0, 1)
    gate = Gate(name, 2, [])
    gate.definition = definition

    circuit = QuantumCircuit(2, 1)
    circuit.x(0)
    circuit.append(gate, [0, 1])
    circuit.measure(0, 0)
    reference = circuit.decompose()
    assert extract_circuit_metrics(circuit) == extract_circuit_metrics(reference)


def test_custom_gate_names_do_not_add_measurements_or_t_gates():
    circuit = QuantumCircuit(1)
    definition = QuantumCircuit(1)
    definition.x(0)
    for name in ("t", "tdg", "measure"):
        gate = Gate(name, 1, [])
        gate.definition = definition
        circuit.append(gate, [0])

    assert extract_circuit_metrics(circuit) == extract_circuit_metrics(
        circuit.decompose()
    )


def test_renamed_measurement_and_t_gates_keep_their_type_specific_counts():
    from qiskit.circuit import Measure
    from qiskit.circuit.library import TdgGate, TGate

    circuit = QuantumCircuit(1, 1)
    for operation, name in ((TGate(), "backend_t"), (TdgGate(), "backend_tdg")):
        gate = operation.to_mutable()
        gate.name = name
        circuit.append(gate, [0])
    measure = Measure().to_mutable()
    measure.name = "backend_readout"
    circuit.append(measure, [0], [0])

    reference = QuantumCircuit(1, 1)
    reference.t(0)
    reference.tdg(0)
    reference.measure(0, 0)
    assert extract_circuit_metrics(circuit) == extract_circuit_metrics(reference)


@pytest.mark.parametrize("variant", ["renamed", "name_collision"])
def test_readout_layout_uses_measurement_type(variant):
    from qiskit.circuit import Instruction, Measure

    from qbalance.utils import (
        measured_clbits,
        measured_output_clbits,
        measured_qubits_by_clbit,
        measurement_mitigation_layout,
    )

    circuit = QuantumCircuit(3, 3)
    if variant == "renamed":
        measurement = Measure().to_mutable()
        measurement.name = "backend_readout"
        circuit.append(measurement, [2], [1])
    else:
        circuit.measure(2, 1)
        circuit.append(Instruction("measure", 1, 1, []), [0], [2])

    assert extract_circuit_metrics(circuit)["measures"] == 1
    assert measured_output_clbits(circuit) == (1,)
    assert measured_clbits(circuit) == [1]
    assert measured_qubits_by_clbit(circuit) == [2]
    assert measurement_mitigation_layout(circuit) == ([2], [1])


@pytest.mark.parametrize("renamed", [False, True], ids=["custom-name", "renamed-store"])
def test_readout_analysis_uses_store_type(renamed):
    from qiskit.circuit import Store

    from qbalance._readout_provenance import measurement_parity_slots
    from qbalance.utils import measured_output_clbits, measurement_mitigation_layout

    circuit = QuantumCircuit(2, 2)
    circuit.measure(0, 0)
    if renamed:
        operation = Store(expr.lift(circuit.clbits[0]), expr.lift(False))
        operation.name = "backend_write"
        circuit.append(operation)
        with pytest.raises(ValueError, match="overwrite the last measurement"):
            measurement_mitigation_layout(circuit)
    else:
        operation = Gate("custom_x", 1, [])
        definition = QuantumCircuit(1)
        definition.x(0)
        operation.definition = definition
        circuit.append(operation, [1])
        operation.name = "store"
        assert measurement_mitigation_layout(circuit) == ([0], [0])

    slots = () if renamed else (0,)
    assert measured_output_clbits(circuit) == slots
    assert measurement_parity_slots(circuit) == (slots, ())
    assert (
        is_terminal_measurement(list(map(instruction_parts, circuit.data)), 0)
        != renamed
    )


@pytest.mark.parametrize("name", ["break_loop", "continue_loop"])
def test_readout_analysis_ignores_custom_loop_jump_names(name):
    from qbalance.utils import measured_output_clbits

    circuit = QuantumCircuit(2, 3)
    circuit.measure(0, 0)
    operation = Gate("custom_x", 1, [])
    definition = QuantumCircuit(1)
    definition.x(0)
    operation.definition = definition
    circuit.append(operation, [1])
    operation.name = name
    circuit.measure(1, 1)

    assert measured_output_clbits(circuit) == (0, 1)


@pytest.mark.parametrize("iterations", [1, 3], ids=["break", "continue"])
def test_renamed_loop_jump_preserves_metrics_and_readouts(iterations):
    from qiskit.circuit import BreakLoopOp, ContinueLoopOp

    from qbalance._readout_provenance import measurement_parity_slots
    from qbalance.utils import measured_output_clbits

    body = QuantumCircuit(2, 2)
    body.x(0)
    body.measure(0, 0)
    jump = BreakLoopOp(2, 2) if iterations == 1 else ContinueLoopOp(2, 2)
    jump.name = "backend_jump"
    body.append(jump, [0, 1], [0, 1])
    body.x(1)
    body.measure(1, 1)
    circuit = QuantumCircuit(2, 2)
    circuit.for_loop(range(3), None, body, [0, 1], [0, 1])

    metrics = extract_circuit_metrics(circuit)
    assert metrics["depth"] == metrics["size"] == 2 * iterations
    assert metrics["measures"] == iterations
    assert metrics["two_qubit_ops"] == 0
    assert measured_output_clbits(circuit) == (0,)
    assert measurement_parity_slots(circuit) == ((0,), ())


@pytest.mark.parametrize("iterations", [0, 3])
@pytest.mark.parametrize("nested", [False, True], ids=["direct", "nested"])
def test_renamed_static_loop_metrics_match_expanded_execution(iterations, nested):
    from qiskit.circuit import BreakLoopOp, ContinueLoopOp, ForLoopOp

    body = QuantumCircuit(2)
    body.x(0)
    body.t(0)
    body.cx(0, 1)
    expanded = QuantumCircuit(2, 2)
    for _ in range(iterations):
        expanded.compose(body, [0, 1], inplace=True)
    expanded.measure([0, 1], [0, 1])

    if nested:
        body.append(ContinueLoopOp(2, 0), [0, 1])
    loop = ForLoopOp(range(iterations), None, body)
    loop.name = "native_static_loop"
    circuit = QuantumCircuit(2, 2)
    if nested:
        outer = QuantumCircuit(2)
        outer.append(loop, [0, 1])
        outer.append(BreakLoopOp(2, 0), [0, 1])
        circuit.for_loop(range(4), None, outer, [0, 1], [])
    else:
        circuit.append(loop, [0, 1])
    circuit.measure([0, 1], [0, 1])

    assert extract_circuit_metrics(circuit) == extract_circuit_metrics(expanded)


def test_renamed_static_loop_does_not_keep_a_definitely_overwritten_readout():
    from qbalance.utils import measured_output_clbits

    circuit = QuantumCircuit(1, 2)
    circuit.x(0)
    circuit.measure(0, 0)
    with circuit.for_loop(range(3)):
        circuit.id(0)
        circuit.store(circuit.clbits[0], False)
    entry = circuit.data[-1]
    loop = entry.operation
    loop.name = "native_static_loop"
    circuit.data[-1] = entry.replace(operation=loop)
    circuit.measure(0, 1)

    assert measured_output_clbits(circuit) == (1,)


@pytest.mark.parametrize("iterations", [3, 2**53 + 1])
def test_static_loop_depth_allows_layers_to_overlap_between_iterations(iterations):
    body = QuantumCircuit(2)
    body.h(0)
    body.cx(0, 1)
    body.h(1)

    circuit = QuantumCircuit(2)
    circuit.for_loop(range(iterations), None, body, [0, 1], [])

    # The final H on qubit 1 shares a layer with the following H on qubit 0.
    assert extract_circuit_metrics(circuit)["depth"] == 2 * iterations + 1
    if iterations == 3:
        expanded = QuantumCircuit(2)
        for _ in range(iterations):
            expanded.compose(body, inplace=True)
        assert extract_circuit_metrics(circuit) == extract_circuit_metrics(expanded)


def test_static_loop_depth_matches_expansion_with_classical_feedback():
    body = QuantumCircuit(2, 1)
    body.h(0)
    body.measure(0, 0)
    with body.if_test((body.clbits[0], 1)):
        body.x(1)

    loop = QuantumCircuit(3, 2)
    loop.h(2)
    expanded = loop.copy()
    loop.for_loop(range(4), None, body, [2, 0], [1])
    for _ in range(4):
        expanded.compose(body, qubits=[2, 0], clbits=[1], inplace=True)
    loop.h(0)
    expanded.h(0)

    assert extract_circuit_metrics(loop) == extract_circuit_metrics(expanded)


@pytest.mark.parametrize("captured", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_loop_depth_preserves_classical_variable_scope(captured, nested):
    def build(use_loop):
        circuit = QuantumCircuit(2, 1)
        circuit.h(0)
        circuit.measure(0, 0)
        readout = circuit.clbits[0]
        external = circuit.add_var("external", False) if captured else None

        def body(name):
            if external is None:
                scratch = circuit.add_var(name, readout)
            else:
                scratch = external
                circuit.store(scratch, readout)
            with circuit.if_test(scratch):
                circuit.x(0)
            with circuit.if_test(scratch):
                circuit.y(1)

        if use_loop:
            with circuit.for_loop(range(4)):
                if nested:
                    with circuit.if_test(expr.lift(True)):
                        body("scratch")
                else:
                    body("scratch")
        else:
            for index in range(4):
                body(f"scratch_{index}")
        return circuit

    metrics = extract_circuit_metrics(build(True))
    assert metrics == extract_circuit_metrics(build(False))
    assert metrics["depth"] == (10 if captured else 7)


@pytest.mark.parametrize("branch", ["if", "else", "switch", "default"])
def test_literal_branch_depth_preserves_the_selected_block_dependencies(branch):
    from qiskit.circuit.classical import types
    from qiskit.circuit.controlflow import CASE_DEFAULT

    selected = QuantumCircuit(2, 1)
    selected.x(0)
    selected.y(1)
    selected.measure(1, 0)
    skipped = QuantumCircuit(2, 1)
    skipped.cx(0, 1)

    circuit = QuantumCircuit(3, 2)
    for _ in range(3):
        circuit.h(2)
    expanded = circuit.copy()
    qubits, clbits = [2, 0], [1]
    if branch == "if":
        circuit.if_else(expr.lift(True), selected, skipped, qubits, clbits)
    elif branch == "else":
        circuit.if_else(expr.lift(False), skipped, selected, qubits, clbits)
    else:
        target = expr.lift(2, types.Uint(2))
        cases = (
            [(2, selected), (CASE_DEFAULT, skipped)]
            if branch == "switch"
            else [(1, skipped), (CASE_DEFAULT, selected)]
        )
        circuit.switch(target, cases, qubits, clbits)
    expanded.compose(selected, qubits=qubits, clbits=clbits, inplace=True)

    for _ in range(4):
        circuit.z(0)
        expanded.z(0)
    metrics = extract_circuit_metrics(circuit)
    assert metrics["depth"] == 6
    assert metrics == extract_circuit_metrics(expanded)


def test_reused_literal_branch_has_fresh_local_variables():
    body = QuantumCircuit(1)
    local = body.add_var("scratch", True)
    with body.if_test(local):
        body.x(0)

    circuit = QuantumCircuit(2)
    circuit.if_test(expr.lift(True), body, [0], [])
    circuit.if_test(expr.lift(True), body, [1], [])

    metrics = extract_circuit_metrics(circuit)
    assert metrics["depth"] == 1
    assert metrics["size"] == 2


@pytest.mark.parametrize("logical_op", ["and", "or"])
def test_decisive_boolean_operand_removes_unreachable_metric_cost(logical_op):
    circuit = QuantumCircuit(2, 1)
    circuit.h(0)
    circuit.measure(0, 0)
    expanded = circuit.copy()
    bit = circuit.clbits[0]

    if logical_op == "and":
        with circuit.while_loop(expr.logic_and(bit, False)):
            circuit.cx(0, 1)
    else:
        with circuit.if_test(expr.logic_or(True, bit)) as otherwise:
            circuit.x(1)
        with otherwise:
            circuit.cx(0, 1)
        expanded.x(1)

    assert extract_circuit_metrics(circuit) == extract_circuit_metrics(expanded)


@pytest.mark.parametrize("name", ["box", "native_box"])
def test_box_depth_synchronizes_its_idle_qubits(name):
    from qiskit.circuit.controlflow import BoxOp

    circuit = QuantumCircuit(2)
    for _ in range(3):
        circuit.x(0)
    expanded = circuit.copy()

    body = QuantumCircuit(2)
    body.h(1)
    operation = BoxOp(body)
    operation.name = name
    circuit.append(operation, [0, 1])
    expanded.barrier()
    expanded.h(1)
    expanded.barrier()
    circuit.z(1)
    expanded.z(1)

    assert extract_circuit_metrics(circuit) == extract_circuit_metrics(expanded)


@pytest.mark.parametrize(
    ("iterations", "nesting", "count_type"),
    [(3, 1, float), (2**53 + 1, 1, int), (10**18, 18, int)],
)
def test_static_loop_metrics_preserve_exact_counts(iterations, nesting, count_type):
    circuit = QuantumCircuit(2, 1)
    circuit.cx(0, 1)
    circuit.t(1)
    circuit.measure(1, 0)
    for _ in range(nesting):
        wrapped = QuantumCircuit(2, 1)
        wrapped.for_loop(range(iterations), None, circuit, [0, 1], [0])
        circuit = wrapped

    metrics = extract_circuit_metrics(circuit)
    count = iterations**nesting
    assert metrics["depth"] == metrics["size"] == 3 * count
    assert (
        metrics["two_qubit_ops"] == metrics["measures"] == metrics["t_count"] == count
    )
    assert type(metrics["depth"]) is type(metrics["two_qubit_ops"]) is count_type
    assert type(metrics["width"]) is float


@pytest.mark.parametrize(
    ("indices", "count"),
    [
        (range(-(2**63), 2**63 - 1), 2**64 - 1),
        (range(2**63 - 1, -(2**63), -2), 2**63),
    ],
)
def test_range_larger_than_platform_length_has_exact_metrics_and_readout(
    indices, count
):
    from qbalance._readout_provenance import measurement_parity_slots

    body = QuantumCircuit(2, 1)
    body.cx(0, 1)
    body.t(1)
    body.measure(1, 0)
    circuit = QuantumCircuit(2, 2)
    circuit.for_loop(indices, None, body, [0, 1], [1])

    metrics = extract_circuit_metrics(circuit)
    assert metrics["depth"] == metrics["size"] == 3 * count
    assert (
        metrics["two_qubit_ops"] == metrics["measures"] == metrics["t_count"] == count
    )
    assert measurement_parity_slots(circuit) == ((1,), ())


def test_finite_distances_can_span_more_than_float_max():
    limit = float(np.finfo(float).max)
    sample = [-limit, limit]
    assert emd_1d(sample, [limit]) == limit
    assert cvm_1d(sample, [limit]) == limit / 2.0
    with pytest.raises(ValueError, match="not finite"):
        emd_1d([-limit], [limit])


def test_representable_distance_when_rounded_cdf_overflows():
    limit = float(np.finfo(float).max)
    # The left and right masses are exactly equal. Rounding the already
    # normalized left masses can inflate their sum above 0.5.
    assert emd_1d([-limit, -limit, -limit, limit], [limit], [1, 6, 23, 30]) == limit


def test_emd_adds_subnormal_interval_contributions_before_rounding():
    step = float(np.finfo(float).smallest_subnormal)
    # The CDF difference is 1/4 on each of four intervals. Each contribution
    # rounds to zero alone, but their total is a representable float.
    assert (
        emd_1d([0, step, 2 * step, 3 * step], [step, 2 * step, 3 * step, 4 * step])
        == step
    )


def test_cvm_adds_subnormal_interval_contributions_before_rounding():
    step = float(np.finfo(float).smallest_subnormal)
    grid = [index * step for index in range(5)]
    # Zero-weight coordinates split the interval without changing the CDF
    # difference of 1/2. The sum of four squared-height areas is one step.
    assert cvm_1d(grid, grid, [1, 0, 0, 0, 1], [0, 0, 0, 0, 1]) == step


def test_wide_intervals_keep_small_cvm_contributions():
    # Two distributions differ by 1e-200 across an interval of width 1e308.
    distance = cvm_1d([0.0, 1e308], [1e308], w1=[1e-200, 1.0])
    assert distance == pytest.approx(1e-92, rel=1e-12, abs=0.0)


def test_zero_weight_tail_cannot_change_or_reverse_the_cdf():
    _, cdf = weighted_cdf(range(10), [1.0] * 9 + [0.0])
    assert np.all(np.diff(cdf) >= 0.0)
    assert cdf[-2] == cdf[-1] == 1.0


@pytest.mark.parametrize(
    "sample", [np.array([1 + 2j]), (v for v in [np.complex128(2j)]), [10**400]]
)
def test_non_real_or_unrepresentable_samples_raise_value_error(sample):
    with pytest.raises(ValueError, match="finite real numbers"):
        weighted_cdf(sample)


def test_advertised_objective_weights_agree_with_scoring():
    objective = Objective({"depth": 2.0})
    with pytest.raises(TypeError):
        objective.weights["depth"] = 9.0
    restored = pickle.loads(pickle.dumps(objective))
    assert restored.weights == objective.weights
    assert restored.score({"depth": 3.0}) == objective.score({"depth": 3.0}) == 6.0


@dataclass(frozen=True, slots=True)
class _OffsetObjective(Objective):
    offset: float = 1.0

    def score(self, metrics):
        return Objective.score(self, metrics) + self.offset


def test_objective_copies_and_pickle_preserve_custom_scoring_fields():
    objective = _OffsetObjective({"depth": 2.0}, offset=10.0)
    for restored in (
        copy(objective),
        deepcopy(objective),
        pickle.loads(pickle.dumps(objective)),
    ):
        assert restored == objective
        assert restored.score({"depth": 3.0}) == 16.0
        with pytest.raises(TypeError):
            restored.weights["depth"] = 9.0


@pytest.mark.parametrize("weight, expected", [(2.0, 6.0), (float("nan"), 0.0)])
def test_objective_snapshots_scalar_array_weights(weight, expected):
    source = np.array(weight)
    objective = Objective({"depth": source})
    source[...] = 7

    assert isinstance(objective.weights["depth"], float)
    assert objective.score({"depth": 3}) == expected
    restored = pickle.loads(pickle.dumps(objective))
    assert restored.score({"depth": 3}) == expected


@pytest.mark.parametrize("keys", [("depth",), ("depth", "error")])
def test_pareto_compares_finite_values_beyond_float_range(keys):
    large = 10**400
    items = [
        ("integer", {"depth": large, "error": 1}),
        ("fraction", {"depth": Fraction(large * 3 - 1, 3), "error": 1}),
        ("decimal", {"depth": np.asarray(Decimal(large - 1)), "error": 1}),
        ("infinite", {"depth": float("inf"), "error": 1}),
        ("missing", {"error": 1}),
    ]
    with localcontext() as context:
        context.traps[FloatOperation] = True
        assert pareto_front(items, keys) == [2]
        assert not context.flags[FloatOperation]


@pytest.mark.parametrize("keys", [("count",), ("count", "error")])
def test_pareto_distinguishes_adjacent_large_integer_metrics(keys):
    base = 2**53
    items = [
        ("higher", {"count": base + 1, "error": 0.1}),
        ("numpy higher", {"count": np.int64(base + 1), "error": 0.1}),
        ("numpy scalar array higher", {"count": np.array(base + 1), "error": 0.1}),
        ("lower", {"count": base, "error": 0.1}),
        ("lower float", {"count": float(base), "error": 0.1}),
    ]
    assert pareto_front(items, keys) == [3, 4]


@pytest.mark.parametrize("keys", [("cost",), ("cost", "depth")])
@pytest.mark.parametrize(
    ("higher", "lower"),
    [
        ("9007199254740993", "9007199254740992"),
        ("0.50000000000000000001", "0.5"),
        ("1e400", "9e399"),
        ("2e-400", "1e-400"),
    ],
)
def test_pareto_preserves_the_precision_of_numeric_text(keys, higher, lower):
    items = [
        ("higher", {"cost": higher, "depth": 1}),
        ("lower", {"cost": lower, "depth": 1}),
        ("decimal", {"cost": Decimal(lower), "depth": 1}),
        ("array", {"cost": np.array(lower), "depth": 1}),
        ("invalid", {"cost": "bad metric", "depth": 1}),
        ("nonfinite", {"cost": "-Infinity", "depth": 1}),
    ]

    with localcontext() as context:
        context.clear_flags()
        context.traps[FloatOperation] = True
        assert pareto_front(items, keys) == [1, 2, 3]
        assert not any(context.flags.values())


@pytest.mark.parametrize("encoding", [bytes, bytearray])
def test_pareto_preserves_the_precision_of_numeric_bytes(encoding):
    lower = encoding(b"9007199254740992")
    boxed = np.empty((), dtype=object)
    boxed[()] = lower
    items = [
        ("higher", {"cost": encoding(b"9007199254740993"), "depth": 1}),
        ("lower", {"cost": lower, "depth": 1}),
        ("boxed", {"cost": boxed, "depth": 1}),
        ("invalid", {"cost": encoding(b"\xff"), "depth": 1}),
    ]

    with localcontext() as context:
        context.clear_flags()
        context.traps[FloatOperation] = True
        for keys in (("cost",), ("cost", "depth")):
            assert pareto_front(items, keys) == [1, 2]
        assert not any(context.flags.values())


@pytest.mark.parametrize(
    "metric", [Decimal("0.5000000000000000001"), Fraction(1, 2) + Fraction(1, 2**60)]
)
def test_pareto_distinguishes_precise_rational_metrics(metric):
    items = [("higher", {"error": metric}), ("lower", {"error": 0.5})]
    assert pareto_front(items, ["error"]) == [1]


@pytest.mark.parametrize("keys", [("error",), ("error", "depth")])
def test_pareto_distinguishes_decimals_below_float_range(keys):
    tiny_negative = Decimal("-1e-1000000000")
    items = [
        ("tiny positive", {"error": Decimal("1e-400"), "depth": 1}),
        ("zero", {"error": 0.0, "depth": 1}),
        ("tiny negative", {"error": tiny_negative, "depth": 1}),
        ("array", {"error": np.array(tiny_negative), "depth": 1}),
        ("fraction", {"error": Fraction(1, 3), "depth": 1}),
        ("missing", {"depth": 1}),
    ]

    with localcontext() as context:
        context.traps[FloatOperation] = True
        assert pareto_front(items, keys) == [2, 3]
        assert not context.flags[FloatOperation]


@pytest.mark.parametrize("keys", [("depth",), ("depth", "error")])
def test_pareto_orders_long_pure_decimal_metrics(keys, monkeypatch):
    from _pydecimal import Decimal as PureDecimal

    import qbalance.search.pareto as pareto

    monkeypatch.setattr(pareto, "Decimal", PureDecimal)
    digits = (1,) + (0,) * 4500 + (1,)
    larger = PureDecimal((0, digits, 1 - len(digits)))
    distant = PureDecimal((0, digits, 10**9))
    values = [larger, 1, Fraction(1), PureDecimal("1"), 1.0, distant, None]
    items = [
        (index, {"depth": value, "error": 1}) for index, value in enumerate(values)
    ]

    assert pareto_front(items, keys) == [1, 2, 3, 4]


def test_pareto_distinguishes_extended_numpy_float_metrics():
    if np.finfo(np.longdouble).nmant == np.finfo(float).nmant:
        pytest.skip("longdouble has the same precision as float")
    greater = np.nextafter(np.longdouble("0.5"), np.longdouble("1"))
    items = [
        ("higher", {"error": greater, "depth": 1}),
        ("array", {"error": np.array(greater), "depth": 1}),
        ("lower", {"error": 0.5, "depth": 1}),
    ]
    assert pareto_front(items, ["error", "depth"]) == [2]


def test_pareto_compares_finite_extended_numpy_values_beyond_float_range():
    if np.finfo(np.longdouble).maxexp == np.finfo(float).maxexp:
        pytest.skip("longdouble has the same exponent range as float")
    large = np.longdouble("1e400")
    items = [
        ("extended", {"error": -large}),
        ("finite", {"error": -1.0}),
        ("infinite", {"error": np.longdouble("-inf")}),
    ]
    assert pareto_front(items, ["error"]) == [0]


def test_every_valid_strategy_has_serializable_fold_factors():
    with pytest.raises(ValueError, match="finite"):
        StrategySpec(zne=False, zne_factors=(float("nan"),))
    with pytest.raises(ValueError, match="boolean"):
        StrategySpec(num_twirls=np.bool_(True))


def test_bandit_posterior_with_finite_extreme_observations():
    # Each observation uses just the constant feature. With fixed or constant
    # adaptive noise the intercept is (2 / (sigma2 + 2)) * observation.
    large = 1e308
    constant = StrategySpec(optimization_level=0)
    for variance, expected_noise in [(1.0, 1.0), (None, 1e-6)]:
        model = BanditSearcher(sigma2=variance)
        model.observe(constant, large)
        model.observe(constant, large)
        mean, _ = model._posterior()
        assert mean[0] == pytest.approx(large * (2.0 / (expected_noise + 2.0)))
    # A sample variance beyond the float range still supplies finite
    # precision and mean, without overflow while computing the variance.
    model = BanditSearcher(sigma2=None)
    model.observe(constant, -large)
    model.observe(StrategySpec(optimization_level=1), large)
    mean, precision = model._posterior()
    assert mean[0] == 0.0
    assert mean[1] == pytest.approx(5e-309, rel=1e-12, abs=0.0)
    assert np.all(np.isfinite(precision))


@pytest.mark.parametrize("variance", [1.0, 2.0, 1e-24])
@pytest.mark.parametrize("direction", [-1, 1])
def test_bandit_keeps_deviations_from_equal_large_means(variance, direction):
    both = StrategySpec(optimization_level=0, mthree=True, zne=True)
    mthree = StrategySpec(optimization_level=0, mthree=True)
    zne = StrategySpec(optimization_level=0, zne=True)
    searcher = BanditSearcher(sigma2=variance)
    searcher.observe(both, 1e17)

    class FixedDraw:
        def standard_normal(self, size):
            draw = np.zeros(size)
            draw[9] = direction  # M3 feature
            return draw

    # Both weights have the same posterior mean. The sign of the drawn
    # difference must therefore decide the proposal, regardless of pool order.
    expected = mthree if direction < 0 else zne
    with np.errstate(all="raise"):
        for candidates in ((mthree, zne), (zne, mthree)):
            assert searcher.propose(candidates, rng=FixedDraw()) is expected


@pytest.mark.parametrize(
    "distance, expected", [(emd_1d, 1.0), (ks_1d, 1e-16), (cvm_1d, 1e-16)]
)
def test_tiny_probability_in_either_tail_contributes_to_distance(distance, expected):
    for endpoint in (-1e16, 1e16):
        observed = distance([0, endpoint], [0], w1=[1.0, 1e-16])
        assert observed == pytest.approx(expected, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("complex_value", [np.complex64(2 + 1j), np.complex128(2 + 1j)])
def test_complex_metrics_and_weights_cannot_silently_contribute(complex_value):
    obj = Objective({"depth": 1.0, "invalid_weight": complex_value})
    assert obj.score({"depth": complex_value, "invalid_weight": 3}) == 0.0
    assert pareto_front(
        [(0, {"depth": complex_value}), (1, {"depth": 3})], ["depth"]
    ) == [1]
    with pytest.raises(ValueError, match="score must be finite"):
        BanditSearcher().observe(StrategySpec(), complex_value)
    with pytest.raises(ValueError, match="alpha"):
        BanditSearcher(alpha=complex_value)


@pytest.mark.parametrize(
    "temporal",
    [np.timedelta64(1, "ns"), np.array(np.datetime64(1, "ns"))],
)
def test_temporal_scalars_cannot_be_used_as_real_objective_metrics(temporal):
    assert Objective({"depth": 1.0}).score({"depth": temporal}) == 0.0
    assert Objective({"depth": temporal}).score({"depth": 2}) == 0.0
    assert pareto_front([(0, {"depth": temporal}), (1, {"depth": 3})], ["depth"]) == [1]


def test_masked_scalar_cannot_be_used_as_measured_objective_data():
    masked = np.ma.array(7, mask=True)
    objective = Objective({"depth": masked})

    assert Objective({"depth": 1}).score({"depth": masked}) == 0.0
    assert pareto_front([(0, {"depth": masked}), (1, {"depth": 10})], ["depth"]) == [1]

    masked.mask = False
    assert objective.score({"depth": 2}) == 0.0
    restored = pickle.loads(pickle.dumps(objective))
    assert restored.score({"depth": 2}) == 0.0


@pytest.mark.parametrize(
    "metric, expected", [(ks_1d, 2.5e-17), (emd_1d, 0.5), (cvm_1d, 1.25e-17)]
)
def test_interior_weight_changes_nearly_identical_cdfs(metric, expected):
    # A small additional mass at the midpoint changes both halves of the CDF,
    # even though both distributions round to probability 0.5 on each side.
    result = metric(
        iter([0.0, 2e16]),
        iter([0.0, 1e16, 2e16]),
        iter([1.0, 1.0]),
        iter([1.0, 1e-16, 1.0]),
    )
    assert result == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_representable_distance_when_normalized_weight_underflows():
    result = emd_1d([-1e300, 0.0], [0.0], w1=[1e-200, 1e200])
    assert result == pytest.approx(1e-100, rel=1e-12, abs=0.0)
