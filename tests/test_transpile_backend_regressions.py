import sys
from concurrent.futures import ThreadPoolExecutor
from math import pi
from types import SimpleNamespace

import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Delay, Instruction, Measure, Parameter, Reset
from qiskit.circuit.library import (
    CCXGate,
    CXGate,
    HGate,
    RXGate,
    SXGate,
    XGate,
    YGate,
    ZGate,
)
from qiskit.providers import BackendV2, Options
from qiskit.providers.basic_provider import BasicSimulator
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Operator, Statevector
from qiskit.transpiler import CouplingMap, InstructionProperties, PassManager, Target
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDelay, SetIOLatency

from qbalance.backends import aer, fake
from qbalance.errors import QBalanceError
from qbalance.metrics import extract_circuit_metrics
from qbalance.strategies import StrategySpec
from qbalance.transpile import pipeline
from qbalance.transpile.noise_aware_layout import (
    _hop_distances,
    _logical_interactions,
    estimate_circuit_error,
    noise_aware_initial_layout,
    target_without_broken_couplers,
)
from qbalance.transpile.suppression import (
    apply_measurement_twirling,
    apply_measurement_untwirl_counts,
    apply_pauli_twirling,
    build_dd_pass_manager,
    build_timing_pass_manager,
)


@pytest.mark.parametrize("target_only", [False, True])
@pytest.mark.parametrize("single_qubit_gate", ["u", "sx"])
def test_measurement_flip_compiles_in_physical_basis(target_only, single_qubit_gate):
    device = GenericBackendV2(2, basis_gates=[single_qubit_gate, "cx"], seed=0)
    backend = SimpleNamespace(target=device.target) if target_only else device
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    compiled, metrics = pipeline.compile_one(
        qc, backend, StrategySpec(measurement_twirling=True, seed_suppression=0)
    )

    assert metrics["measurement_flip_map"] == {0: 1}
    assert compiled.layout is not None
    if single_qubit_gate == "sx":
        assert compiled.count_ops()["sx"] == 2
    for entry in compiled.data:
        assert device.target.instruction_supported(
            operation_name=entry.operation.name,
            qargs=tuple(compiled.find_bit(q).index for q in entry.qubits),
        )
    measured = next(e for e in compiled.data if e.operation.name == "measure")
    physical = compiled.find_bit(measured.qubits[0]).index
    state = Statevector.from_instruction(
        compiled.remove_final_measurements(inplace=False)
    )
    assert state.probabilities([physical])[1] == pytest.approx(1.0)


def _measurement_target_without_native_x(z_qubit):
    target = Target(num_qubits=2)
    calibrated = InstructionProperties(error=0.01)
    target.add_instruction(HGate(), {(q,): calibrated for q in range(2)})
    target.add_instruction(ZGate(), {(z_qubit,): calibrated})
    target.add_instruction(CXGate(), {(0, 1): calibrated, (1, 0): calibrated})
    target.add_instruction(Measure(), {(q,): calibrated for q in range(2)})
    return target


def test_measurement_twirl_synthesizes_x_from_a_sparse_native_basis():
    target = _measurement_target_without_native_x(z_qubit=0)
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    compiled, metrics = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, measurement_twirling=True),
    )

    assert metrics["measurement_flip_map"] == {0: 1}
    assert compiled.layout is not None
    assert [entry.operation.name for entry in compiled.data] == [
        "h",
        "z",
        "h",
        "measure",
    ]
    for entry in compiled.data:
        qubits = tuple(compiled.find_bit(bit).index for bit in entry.qubits)
        assert target.instruction_supported(
            operation_name=entry.operation.name, qargs=qubits
        )
    observed = BasicSimulator().run(compiled, shots=8).result().get_counts()
    assert observed == {"1": 8}
    assert apply_measurement_untwirl_counts(
        observed, metrics["measurement_flip_map"]
    ) == {"0": 8}


def test_measurement_twirl_rejects_a_basis_unavailable_at_the_selected_qubit():
    target = _measurement_target_without_native_x(z_qubit=1)
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    with pytest.raises(QBalanceError, match="Could not translate measurement twirl"):
        pipeline.compile_one(
            circuit,
            SimpleNamespace(target=target),
            StrategySpec(optimization_level=0, measurement_twirling=True),
        )


def _fixed_rx_measurement_target(native_name, physical, angle):
    target = Target(num_qubits=2)
    calibrated = InstructionProperties(error=0.01)
    target.add_instruction(RXGate(angle), {(physical,): calibrated}, name=native_name)
    target.add_instruction(CXGate(), {(0, 1): calibrated, (1, 0): calibrated})
    target.add_instruction(Measure(), {(q,): calibrated for q in range(2)})
    return target


@pytest.mark.parametrize(
    "native_name, angle, other_rx, pulse_count",
    [
        ("rx", pi / 2, False, 2),
        ("rx_half", pi / 2, False, 2),
        ("rx_half", pi / 2, True, 2),
        ("rx", pi, False, 1),
        ("rx_full", pi, False, 1),
        ("rx_full", pi, True, 1),
    ],
)
def test_measurement_twirl_preserves_x_phase_on_a_fixed_angle_rx_target(
    native_name, angle, other_rx, pulse_count
):
    target = _fixed_rx_measurement_target(native_name, physical=0, angle=angle)
    if other_rx:
        target.add_instruction(RXGate(pi), {(1,): InstructionProperties(error=0.01)})
    circuit = QuantumCircuit(1, 1, global_phase=0.3)
    circuit.measure(0, 0)

    compiled, metrics = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, measurement_twirling=True),
    )

    assert compiled.layout is not None
    assert metrics["measurement_flip_map"] == {0: 1}
    assert [entry.operation.name for entry in compiled.data] == ["rx"] * pulse_count + [
        "measure"
    ]
    for entry in compiled.data[:pulse_count]:
        assert entry.operation.params == [angle]
        assert target.instruction_supported(
            operation_name=native_name,
            qargs=tuple(compiled.find_bit(bit).index for bit in entry.qubits),
            parameters=entry.operation.params,
        )
    ideal = QuantumCircuit(compiled.num_qubits, global_phase=circuit.global_phase)
    measured = compiled.find_bit(compiled.data[-1].qubits[0]).index
    ideal.x(measured)
    actual = Operator(compiled.remove_final_measurements(inplace=False))
    assert actual.data == pytest.approx(Operator(ideal).data, abs=1e-14)
    counts = BasicSimulator().run(compiled, shots=8).result().get_counts()
    assert counts == {"1": 8}
    assert apply_measurement_untwirl_counts(
        counts, metrics["measurement_flip_map"]
    ) == {"0": 8}


@pytest.mark.parametrize("native_name, angle", [("rx", pi / 2), ("rx_full", pi)])
def test_measurement_twirl_does_not_use_a_fixed_angle_from_another_qubit(
    native_name, angle
):
    target = _fixed_rx_measurement_target(native_name, physical=1, angle=angle)
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)

    with pytest.raises(QBalanceError, match="measurement twirl"):
        pipeline.compile_one(
            circuit,
            SimpleNamespace(target=target),
            StrategySpec(optimization_level=0, measurement_twirling=True),
        )


@pytest.mark.parametrize("angle, pulse_count", [(pi / 2, 2), (pi, 1)])
def test_measurement_twirl_combines_aliased_rx_and_translated_sx(angle, pulse_count):
    target = _fixed_rx_measurement_target("rx_fixed", physical=0, angle=angle)
    target.add_instruction(SXGate(), {(1,): InstructionProperties(error=0.01)})
    circuit = QuantumCircuit(2, 2, global_phase=0.3)
    circuit.measure(range(2), range(2))

    compiled, metrics = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, measurement_twirling=True),
    )

    assert compiled.layout is not None
    assert metrics["measurement_flip_map"] == {0: 1, 1: 1}
    assert compiled.count_ops()["rx"] == pulse_count
    assert compiled.count_ops()["sx"] == 2
    for entry in compiled.data:
        operation = entry.operation
        qargs = tuple(compiled.find_bit(qubit).index for qubit in entry.qubits)
        name = "rx_fixed" if operation.name == "rx" else operation.name
        assert target.instruction_supported(
            operation_name=name, qargs=qargs, parameters=operation.params
        )
    ideal = QuantumCircuit(2, global_phase=circuit.global_phase)
    ideal.x(range(2))
    actual = Operator(compiled.remove_final_measurements(inplace=False))
    assert actual.data == pytest.approx(Operator(ideal).data, abs=1e-14)
    counts = BasicSimulator().run(compiled, shots=8).result().get_counts()
    assert apply_measurement_untwirl_counts(
        counts, metrics["measurement_flip_map"]
    ) == {"00": 8}


@pytest.mark.parametrize("consumer", ["if", "switch", "store_read", "store_write"])
def test_measurement_flip_respects_implicit_classical_operands(consumer):
    qc = QuantumCircuit(2, 2)
    qc.measure(0, 0)
    first, second = qc.clbits
    branch = QuantumCircuit(1)
    branch.x(0)
    if consumer == "if":
        qc.if_else((qc.cregs[0], 0), branch, None, [1], [])
    elif consumer == "switch":
        qc.switch(first, [(False, branch)], [1], [])
    elif consumer == "store_read":
        qc.store(second, first)
    else:
        qc.store(first, second)

    assert not qc.data[-1].clbits
    twirled, flips = apply_measurement_twirling(qc, seed=0)
    assert twirled == qc
    assert flips == {}


def test_global_target_calibration_prices_every_qubit():
    target = Target(num_qubits=2)
    target.add_instruction(XGate(), {None: InstructionProperties(error=0.3)})
    qc = QuantumCircuit(2)
    qc.x(0)
    qc.x(1)
    assert estimate_circuit_error(SimpleNamespace(target=target), qc) == pytest.approx(
        1 - 0.7**2
    )


def test_estimated_error_uses_calibration_for_native_wide_gates():
    target = Target(num_qubits=3)
    target.add_instruction(CCXGate(), {(0, 1, 2): InstructionProperties(error=0.4)})
    circuit = QuantumCircuit(3)
    circuit.ccx(0, 1, 2)
    assert estimate_circuit_error(
        SimpleNamespace(target=target), circuit
    ) == pytest.approx(0.4)


def test_estimated_error_preserves_small_calibrated_errors():
    target = Target(num_qubits=1)
    target.add_instruction(XGate(), {(0,): InstructionProperties(error=1e-20)})
    circuit = QuantumCircuit(1)
    circuit.x(0)
    circuit.x(0)
    assert estimate_circuit_error(
        SimpleNamespace(target=target), circuit
    ) == pytest.approx(2e-20, abs=0)


@pytest.mark.parametrize("pair, expected", [((0, 1), 0.01), ((1, 0), 0.5)])
def test_estimated_error_uses_the_calibrated_gate_direction(pair, expected):
    target = Target(num_qubits=2)
    target.add_instruction(
        CXGate(), {(0, 1): None, (1, 0): InstructionProperties(error=0.5)}
    )
    circuit = QuantumCircuit(2)
    circuit.cx(*pair)

    assert estimate_circuit_error(
        SimpleNamespace(target=target), circuit
    ) == pytest.approx(expected)


@pytest.mark.parametrize("angle, expected", [(pi / 2, 0.2), (pi / 3, 0.7)])
def test_estimated_error_matches_fixed_angle_target_registrations(angle, expected):
    target = Target(num_qubits=1)
    target.add_instruction(
        RXGate(Parameter("angle")), {(0,): InstructionProperties(error=0.7)}
    )
    target.add_instruction(
        RXGate(pi / 2), {(0,): InstructionProperties(error=0.2)}, name="rx_pi_2"
    )
    circuit = QuantumCircuit(1)
    circuit.rx(angle, 0)

    assert estimate_circuit_error(
        SimpleNamespace(target=target), circuit
    ) == pytest.approx(expected)


@pytest.mark.parametrize("iterations, expected", [(0, 0.0), (1, 1.0)])
def test_estimated_certain_error_respects_empty_control_flow(iterations, expected):
    target = Target(num_qubits=1)
    target.add_instruction(XGate(), {(0,): InstructionProperties(error=1.0)})
    circuit = QuantumCircuit(1)
    with circuit.for_loop(range(iterations)):
        circuit.x(0)
    assert estimate_circuit_error(SimpleNamespace(target=target), circuit) == expected


def test_empty_for_loop_does_not_synchronize_its_wires():
    circuit = QuantumCircuit(2)
    circuit.x(0)
    circuit.x(0)
    plain = circuit.copy()
    with circuit.for_loop(range(0)):
        circuit.cx(0, 1)
    circuit.x(1)
    plain.x(1)

    assert extract_circuit_metrics(circuit) == extract_circuit_metrics(plain)


@pytest.mark.parametrize("jump, repetitions", [("break_loop", 1), ("continue_loop", 3)])
def test_direct_loop_jumps_count_only_executed_circuit_ops(jump, repetitions):
    circuit = QuantumCircuit(2)
    with circuit.for_loop(range(3)):
        circuit.cx(0, 1)
        getattr(circuit, jump)()
        circuit.cx(1, 0)
    control = QuantumCircuit(2)
    for _ in range(repetitions):
        control.cx(0, 1)

    backend = SimpleNamespace(target=None)
    assert extract_circuit_metrics(circuit) == extract_circuit_metrics(control)
    assert estimate_circuit_error(backend, circuit) == estimate_circuit_error(
        backend, control
    )
    _, interactions = _logical_interactions(circuit, 2)
    assert interactions == {(0, 1): float(repetitions)}


def test_nested_break_does_not_end_the_outer_loop():
    circuit = QuantumCircuit(2)
    with circuit.for_loop(range(2)):
        with circuit.for_loop(range(3)):
            circuit.cx(0, 1)
            circuit.break_loop()
            circuit.cx(0, 1)
        circuit.cx(0, 1)
    assert extract_circuit_metrics(circuit)["two_qubit_ops"] == 4


def test_conditional_continue_can_bypass_a_later_break():
    circuit = QuantumCircuit(2, 1)
    with circuit.for_loop(range(3)):
        circuit.cx(0, 1)
        with circuit.if_test((circuit.clbits[0], 0)):
            circuit.continue_loop()
        circuit.break_loop()

    assert extract_circuit_metrics(circuit)["two_qubit_ops"] == 3


def test_compile_time_covers_layout_and_suppression(monkeypatch):
    device = GenericBackendV2(2, seed=0)
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    now = 0.0
    layout = pipeline.noise_aware_initial_layout
    twirl = pipeline.apply_measurement_twirling

    def timed_layout(*args, **kwargs):
        nonlocal now
        now += 2.0
        return layout(*args, **kwargs)

    def timed_twirl(*args, **kwargs):
        nonlocal now
        now += 3.0
        return twirl(*args, **kwargs)

    monkeypatch.setattr(pipeline, "time", SimpleNamespace(perf_counter=lambda: now))
    monkeypatch.setattr(pipeline, "noise_aware_initial_layout", timed_layout)
    monkeypatch.setattr(pipeline, "apply_measurement_twirling", timed_twirl)
    _, metrics = pipeline.compile_ensemble(
        circuit,
        device,
        StrategySpec(
            measurement_twirling=True,
            num_twirls=2,
            layout_method=pipeline.NOISE_AWARE_LAYOUT,
        ),
    )
    assert metrics["compile_time_s"] == 8.0


@pytest.mark.parametrize(
    "resolver,spec",
    [
        (aer.resolve, "aer:simulator:unexpected"),
        (aer.resolve, "wrong:simulator"),
        (fake.resolve, "wrong:generic:5"),
    ],
)
def test_backend_resolvers_reject_invalid_specs(resolver, spec):
    with pytest.raises(QBalanceError, match="Invalid"):
        resolver(spec)


@pytest.mark.parametrize(
    "spec, message",
    [
        ("aer:from_backend", "requires a nested backend spec"),
        ("aer:unknown", "Unknown aer backend mode"),
    ],
)
def test_aer_validates_the_spec_without_the_optional_package(
    monkeypatch, spec, message
):
    monkeypatch.setitem(sys.modules, "qiskit_aer", None)
    with pytest.raises(QBalanceError, match=message):
        aer.resolve(spec)


def test_aer_explains_incompatible_nested_backend(monkeypatch):
    class AerSimulator:
        @staticmethod
        def from_backend(backend):
            raise TypeError("unsupported backend")

    monkeypatch.setitem(
        sys.modules, "qiskit_aer", SimpleNamespace(AerSimulator=AerSimulator)
    )
    monkeypatch.setattr(aer, "resolve_backend", lambda spec: object())
    with pytest.raises(QBalanceError, match="fake:generic:2.*unsupported backend"):
        aer.resolve("aer:from_backend:fake:generic:2")


def test_ibm_backend_discovery_skips_non_backend_classes(monkeypatch):
    class FakeProviderForBackendV2:
        def __init__(self):
            pytest.fail("the provider container must not be instantiated")

    monkeypatch.setitem(
        sys.modules,
        "qiskit_ibm_runtime.fake_provider",
        SimpleNamespace(FakeProviderForBackendV2=FakeProviderForBackendV2),
    )
    with pytest.raises(QBalanceError, match="Unknown IBM fake backend"):
        fake.resolve("fake:ibm:FakeProviderForBackendV2")


def test_control_flow_depth_waits_for_ordered_classical_expressions():
    qc = QuantumCircuit(2, 2)
    qc.x(0)
    qc.measure(0, 0)
    qc.store(qc.clbits[1], qc.clbits[0])
    branch = QuantumCircuit(1)
    branch.x(0)
    qc.if_else((qc.clbits[1], 0), branch, None, [1], [])

    assert extract_circuit_metrics(qc)["depth"] == 3.0


def test_layout_for_single_qubit_circuit_can_choose_an_isolated_qubit():
    target = Target(num_qubits=26)
    target.add_instruction(
        CXGate(), {(q, q + 1): InstructionProperties(error=0.001) for q in range(24)}
    )
    target.add_instruction(
        Measure(),
        {(q,): InstructionProperties(error=0.0 if q == 25 else 0.1) for q in range(26)},
    )
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    layout = noise_aware_initial_layout(SimpleNamespace(target=target), circuit)
    assert layout[circuit.qubits[0]] == 25


@pytest.mark.parametrize("interaction", [False, True])
def test_noise_aware_layout_places_measurements_on_readout_capable_qubits(interaction):
    target = Target(num_qubits=2)
    properties = InstructionProperties(error=0.05)
    target.add_instruction(XGate(), {(0,): properties, (1,): properties})
    target.add_instruction(CXGate(), {(0, 1): properties, (1, 0): properties})
    target.add_instruction(Measure(), {(1,): properties})
    circuit = QuantumCircuit(2 if interaction else 1, 1)
    circuit.x(0)
    if interaction:
        circuit.cx(0, 1)
    circuit.measure(0, 0)

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(layout_method=pipeline.NOISE_AWARE_LAYOUT),
    )
    measured = next(
        entry for entry in compiled.data if entry.operation.name == "measure"
    )
    assert compiled.find_bit(measured.qubits[0]).index == 1


@pytest.mark.parametrize("instruction", ["measure", "reset"])
def test_noise_aware_layout_resolves_native_requirements_inside_blocks(instruction):
    target = Target(num_qubits=2)
    operation = Measure() if instruction == "measure" else Reset()
    target.add_instruction(operation, {(0,): InstructionProperties(error=0.05)})
    circuit = QuantumCircuit(2, 1)
    with circuit.for_loop(range(1)):
        if instruction == "measure":
            circuit.measure(1, 0)
        else:
            circuit.reset(1)

    layout = noise_aware_initial_layout(SimpleNamespace(target=target), circuit)
    assert layout[circuit.qubits[1]] == 0
    assert layout[circuit.qubits[0]] == 1


@pytest.mark.parametrize("interaction", [False, True])
def test_noise_aware_layout_selects_a_physical_qubit_with_native_reset(interaction):
    target = Target(num_qubits=2)
    calibrated = InstructionProperties(error=0.01)
    target.add_instruction(XGate(), {(q,): calibrated for q in range(2)})
    target.add_instruction(
        Measure(), {(0,): calibrated, (1,): InstructionProperties(error=0.2)}
    )
    target.add_instruction(Reset(), {(1,): calibrated})
    if interaction:
        target.add_instruction(CXGate(), {(0, 1): calibrated, (1, 0): calibrated})
    circuit = QuantumCircuit(2 if interaction else 1, 1)
    circuit.x(0)
    circuit.reset(0)
    if interaction:
        circuit.cx(0, 1)
    circuit.measure(0, 0)

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, layout_method=pipeline.NOISE_AWARE_LAYOUT),
    )

    reset = next(entry for entry in compiled.data if entry.operation.name == "reset")
    assert compiled.find_bit(reset.qubits[0]).index == 1
    assert BasicSimulator().run(compiled, shots=8).result().get_counts() == {"0": 8}


def test_noise_aware_layout_reserves_a_reset_qubit_while_placing_readout():
    target = Target(num_qubits=3)
    calibrated = InstructionProperties(error=0.01)
    target.add_instruction(XGate(), {(q,): calibrated for q in range(3)})
    target.add_instruction(CXGate(), {(0, 1): calibrated, (1, 0): calibrated})
    target.add_instruction(
        Measure(), {(0,): calibrated, (1,): InstructionProperties(error=0.2)}
    )
    target.add_instruction(Reset(), {(0,): calibrated})
    circuit = QuantumCircuit(2, 1)
    circuit.x(1)
    circuit.reset(1)
    circuit.cx(0, 1)
    circuit.measure(0, 0)

    layout = noise_aware_initial_layout(SimpleNamespace(target=target), circuit)

    assert [layout[qubit] for qubit in circuit.qubits] == [1, 0]


def test_noise_aware_layout_reserves_the_remaining_readout_qubits():
    target = Target(num_qubits=4)
    target.add_instruction(
        CXGate(),
        {
            pair: InstructionProperties(error=0.9 if min(pair) == 2 else 0.01)
            for pair in ((0, 2), (2, 0), (0, 3), (3, 0), (2, 3), (3, 2))
        },
    )
    target.add_instruction(
        Measure(), {(q,): InstructionProperties(error=0.05) for q in (0, 1)}
    )
    circuit = QuantumCircuit(4, 2)
    circuit.cx(0, 1)
    circuit.measure([2, 3], [0, 1])

    layout = noise_aware_initial_layout(SimpleNamespace(target=target), circuit)

    physical = [layout[qubit] for qubit in circuit.qubits]
    assert set(physical[:2]) == {2, 3}
    assert set(physical[2:]) == {0, 1}


def test_noise_aware_layout_reserves_overlapping_native_support():
    target = Target(num_qubits=4)
    calibrated = InstructionProperties(error=0.01)
    couplers = CouplingMap.from_full(4).get_edges()
    target.add_instruction(CXGate(), {pair: calibrated for pair in couplers})
    target.add_instruction(Measure(), {(q,): calibrated for q in (0, 1)})
    target.add_instruction(Reset(), {(q,): calibrated for q in (1, 2)})
    circuit = QuantumCircuit(4, 1)
    circuit.cx(0, [1, 2, 3])
    circuit.measure(1, 0)
    circuit.reset([2, 3])

    layout = noise_aware_initial_layout(SimpleNamespace(target=target), circuit)

    assert layout[circuit.qubits[0]] == 3
    assert layout[circuit.qubits[1]] == 0
    assert {layout[qubit] for qubit in circuit.qubits[2:]} == {1, 2}


def test_control_flow_depth_tracks_measurements_through_standalone_variables():
    circuit = QuantumCircuit(2, 1)
    condition = circuit.add_var("condition", False)
    circuit.x(0)
    circuit.measure(0, 0)
    circuit.store(condition, circuit.clbits[0])
    with circuit.if_test(condition):
        circuit.x(1)
    assert extract_circuit_metrics(circuit)["depth"] == 3.0


def test_hop_cache_evicts_concurrent_compiles_safely():
    graphs = [
        [{other for other in (q - 1, q + 1) if 0 <= other < size} for q in range(size)]
        for size in range(2, 30)
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        distances = list(pool.map(_hop_distances, graphs))

    assert [matrix[0, -1] for matrix in distances] == list(range(1, 29))
    assert all(not matrix.flags.writeable for matrix in distances)
    assert _hop_distances(graphs[-1]) is _hop_distances(graphs[-1])


def _measured_cx_chain():
    circuit = QuantumCircuit(4, 4)
    for q in range(3):
        circuit.cx(q, q + 1)
    circuit.measure(range(4), range(4))
    return circuit


def test_noise_aware_layout_finds_a_component_beyond_the_highest_ranked_starts():
    # The 24 low-error qubits can only host two-qubit circuits. The chain
    # must fit on the four remaining qubits despite their higher readout errors.
    pairs = [(q, q + 1) for q in range(0, 24, 2)]
    chain = [(q, q + 1) for q in range(24, 27)]
    backend = GenericBackendV2(28, coupling_map=CouplingMap(pairs + chain), seed=0)
    for q in range(28):
        backend.target.update_instruction_properties(
            "measure", (q,), InstructionProperties(error=0.01 if q < 24 else 0.4)
        )
    circuit = _measured_cx_chain()
    compiled, metrics = pipeline.compile_one(
        circuit,
        backend,
        StrategySpec(layout_method=pipeline.NOISE_AWARE_LAYOUT, routing_method="sabre"),
    )
    assert set(compiled.layout.final_index_layout()) == {24, 25, 26, 27}
    assert metrics["two_qubit_ops"] == 3


@pytest.mark.parametrize("forward_error", [1.0, None])
def test_noise_aware_layout_uses_the_lower_error_native_gate_direction(forward_error):
    target = Target(num_qubits=2)
    target.add_instruction(
        HGate(), {(q,): InstructionProperties(error=0.0) for q in range(2)}
    )
    errors = {(1, 0): InstructionProperties(error=0.01)}
    if forward_error is not None:
        errors[(0, 1)] = InstructionProperties(error=forward_error)
    target.add_instruction(CXGate(), errors)
    circuit = QuantumCircuit(2)
    circuit.cx(0, 1)

    compiled, metrics = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, layout_method=pipeline.NOISE_AWARE_LAYOUT),
    )

    assert metrics["estimated_error"] == pytest.approx(0.01)
    assert metrics["two_qubit_ops"] == 1
    assert Operator.from_circuit(compiled).equiv(Operator(circuit))


def test_noise_aware_layout_defers_when_no_connected_calibrated_placement_fits():
    backend = GenericBackendV2(
        4, coupling_map=CouplingMap.from_line(4, bidirectional=True), seed=0
    )
    for pair in ((1, 2), (2, 1)):
        backend.target.update_instruction_properties(
            "cx", pair, InstructionProperties(error=1.0)
        )
    circuit = _measured_cx_chain()

    assert noise_aware_initial_layout(backend, circuit) is None
    _, metrics = pipeline.compile_one(
        circuit, backend, StrategySpec(layout_method=pipeline.NOISE_AWARE_LAYOUT)
    )
    assert metrics["two_qubit_ops"] == 3
    assert metrics["estimated_error"] == 1.0


def test_noise_aware_compile_retries_a_target_rejected_placement():
    target = Target(num_qubits=3)
    low_error = InstructionProperties(error=0.01)
    high_error = InstructionProperties(error=0.3)
    target.add_instruction(HGate(), {(2,): low_error})
    target.add_instruction(
        CXGate(),
        {(0, 1): low_error, (1, 0): low_error, (1, 2): high_error, (2, 1): high_error},
    )
    target.add_instruction(
        Measure(), {(0,): low_error, (1,): low_error, (2,): high_error}
    )
    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    backend = SimpleNamespace(target=target)
    initial = noise_aware_initial_layout(backend, circuit)
    assert initial[circuit.qubits[0]] != 2

    compiled, metrics = pipeline.compile_one(
        circuit,
        backend,
        StrategySpec(optimization_level=0, layout_method=pipeline.NOISE_AWARE_LAYOUT),
        profile=True,
    )

    assert metrics["layout_fallback"] == "sabre"
    assert metrics["pass_profile"]["passes"]
    for entry in compiled.data:
        assert target.instruction_supported(
            operation_name=entry.operation.name,
            qargs=tuple(compiled.find_bit(qubit).index for qubit in entry.qubits),
        )
    state = Statevector.from_instruction(
        compiled.remove_final_measurements(inplace=False)
    )
    assert state.probabilities(compiled.layout.final_index_layout()) == pytest.approx(
        [0.5, 0.0, 0.0, 0.5]
    )


@pytest.mark.skipif(
    not hasattr(Target, "has_angle_bounds"), reason="Qiskit has no angle bounds"
)
def test_noise_aware_routing_preserves_hardware_angle_constraints():
    target = Target(num_qubits=3)
    good = InstructionProperties(error=0.01)
    broken = InstructionProperties(error=1.0)
    target.add_instruction(
        RXGate(Parameter("theta")),
        {(q,): good for q in range(3)},
        angle_bounds=[(-pi / 2, pi / 2)],
    )
    target.add_instruction(
        CXGate(),
        {
            (0, 1): good,
            (1, 0): good,
            (1, 2): good,
            (2, 1): good,
            (0, 2): broken,
            (2, 0): broken,
        },
    )

    filtered = target_without_broken_couplers(SimpleNamespace(target=target))

    compiler_target = target if filtered is None else filtered
    assert compiler_target.instruction_supported("rx", (0,), parameters=[pi / 4])
    assert not compiler_target.instruction_supported("rx", (0,), parameters=[pi])


@pytest.mark.parametrize("target_only", [False, True])
def test_noise_aware_routing_avoids_a_broken_shortcut(target_only):
    device = GenericBackendV2(
        3, basis_gates=["x", "cx"], coupling_map=CouplingMap.from_full(3), seed=0
    )
    target = device.target
    broken = {(0, 2), (2, 0)}
    for pair in broken:
        target.update_instruction_properties(
            "cx", pair, InstructionProperties(error=1.0)
        )
    circuit = QuantumCircuit(3)
    circuit.cx(0, 1)
    circuit.cx(1, 2)
    circuit.cx(2, 0)

    backend = SimpleNamespace(target=target) if target_only else device
    compiled, metrics = pipeline.compile_one(
        circuit,
        backend,
        StrategySpec(
            optimization_level=0,
            layout_method=pipeline.NOISE_AWARE_LAYOUT,
            routing_method="sabre",
        ),
    )

    used = {
        tuple(compiled.find_bit(qubit).index for qubit in entry.qubits)
        for entry in compiled.data
        if entry.operation.name == "cx"
    }
    assert used
    assert not used.intersection(broken)
    assert metrics["estimated_error"] < 1.0
    assert Operator.from_circuit(compiled).equiv(Operator(circuit))
    assert all(target["cx"][pair].error == 1.0 for pair in broken)


def test_simulator_directives_do_not_add_error_or_layout_interactions():
    class RecordState(Instruction):
        _directive = True

    circuit = QuantumCircuit(3)
    circuit.cx(0, 1)
    circuit.append(RecordState("record_state", 3, 0, []), circuit.qubits)

    backend = SimpleNamespace(target=None)
    assert estimate_circuit_error(backend, circuit) == pytest.approx(0.01)
    _, interactions = _logical_interactions(circuit, circuit.num_qubits)
    assert interactions == {(0, 1): 1.0}


@pytest.mark.parametrize("idle_duration, expected_pulses", [(100, 2), (0, 0)])
def test_dd_uses_a_sequence_supported_on_one_qubit(idle_duration, expected_pulses):
    target = Target(num_qubits=2, dt=1e-9)
    pulse = InstructionProperties(duration=1e-9)
    target.add_instruction(XGate(), {(0,): pulse})
    target.add_instruction(YGate(), {(1,): pulse})
    target.add_instruction(CXGate(), {(0, 1): pulse})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None, (1,): None})
    target.add_instruction(Measure(), {(0,): pulse, (1,): pulse})
    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    if idle_duration:
        circuit.delay(idle_duration, 0)
    circuit.measure(range(2), range(2))

    compiled, metrics = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(
            optimization_level=0, dynamical_decoupling=True, dd_sequence="XY4"
        ),
    )

    assert compiled.count_ops()["x"] == 1 + expected_pulses
    assert metrics["dd_applied"] is bool(expected_pulses)
    assert metrics.get("dd_sequence_applied") == ("XX" if expected_pulses else None)


def test_dd_skips_an_unrelated_qubit_without_pulse_durations():
    target = Target(num_qubits=2, dt=1e-9)
    pulse = InstructionProperties(duration=1e-9)
    target.add_instruction(
        XGate(), {(0,): pulse, (1,): InstructionProperties(error=0.01)}
    )
    target.add_instruction(CXGate(), {(0, 1): pulse})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None, (1,): None})
    target.add_instruction(Measure(), {(0,): pulse, (1,): pulse})
    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.delay(100, 0)
    circuit.measure(range(2), range(2))

    compiled, metrics = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, dynamical_decoupling=True, dd_sequence="XX"),
    )

    assert compiled.count_ops()["x"] == 3
    assert metrics["dd_applied"] is True
    assert metrics["dd_sequence_applied"] == "XX"


def test_dd_preserves_native_wide_gates():
    target = Target(num_qubits=3, dt=1e-9)
    pulse = InstructionProperties(duration=1e-9)
    target.add_instruction(XGate(), {(q,): pulse for q in range(3)})
    target.add_instruction(CCXGate(), {(0, 1, 2): pulse})
    target.add_instruction(Delay(Parameter("duration")), {(q,): None for q in range(3)})
    target.add_instruction(Measure(), {(q,): pulse for q in range(3)})
    circuit = QuantumCircuit(3, 3)
    circuit.x(0)
    circuit.delay(100, 0)
    circuit.ccx(0, 1, 2)
    circuit.measure(range(3), range(3))

    padded = build_dd_pass_manager(SimpleNamespace(target=target), "XX").run(circuit)

    assert padded.count_ops()["ccx"] == 1
    assert padded.count_ops()["x"] == 3


def test_dd_aligns_an_idle_window_to_target_timing_constraints():
    target = Target(num_qubits=2, dt=1e-9, pulse_alignment=16, acquire_alignment=16)
    pulse = InstructionProperties(duration=16e-9)
    target.add_instruction(XGate(), {(q,): pulse for q in range(2)})
    target.add_instruction(CXGate(), {(0, 1): pulse})
    target.add_instruction(Delay(Parameter("duration")), {(q,): None for q in range(2)})
    target.add_instruction(Measure(), {(q,): pulse for q in range(2)})
    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.delay(100, 0)
    circuit.measure(range(2), range(2))

    padded = build_dd_pass_manager(SimpleNamespace(target=target), "XX").run(circuit)

    assert padded.count_ops()["x"] == 3
    for start, entry in zip(padded.op_start_times, padded.data, strict=True):
        if entry.operation.name in {"x", "measure"}:
            assert start % 16 == 0
        if entry.operation.name == "measure":
            assert start >= 116


def _target_with_short_z_gate():
    target = Target(num_qubits=2, dt=1e-9, pulse_alignment=16, acquire_alignment=16)
    pulse = InstructionProperties(duration=16e-9)
    target.add_instruction(XGate(), {(0,): pulse})
    target.add_instruction(ZGate(), {(1,): InstructionProperties(duration=8e-9)})
    target.add_instruction(CXGate(), {(0, 1): pulse})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None, (1,): None})
    target.add_instruction(Measure(), {(0,): pulse, (1,): pulse})
    return target


class _AlapScheduledBackend(BackendV2):
    def __init__(self, target):
        super().__init__(name="aligned")
        self._target = target

    @classmethod
    def _default_options(cls):
        return Options()

    @property
    def target(self):
        return self._target

    @property
    def max_circuits(self):
        return None

    def run(self, *args, **kwargs):
        raise NotImplementedError

    def get_scheduling_stage_plugin(self):
        return "alap"


def _circuit_with_short_z_gate(delays, *, wait_after_z=False):
    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    for duration in delays:
        circuit.delay(duration, 0)
    circuit.z(1)
    if wait_after_z:
        circuit.delay(8, 1)
    circuit.measure(range(2), range(2))
    return circuit


def _z_and_measurement_starts(circuit):
    return {
        (entry.operation.name, circuit.find_bit(entry.qubits[0]).index): start
        for entry, start in zip(circuit.data, circuit.op_start_times, strict=True)
        if entry.operation.name in {"z", "measure"}
    }


@pytest.mark.parametrize("delays", [(112,), (100, 12)])
def test_compile_repairs_invalid_backend_preset_schedules(delays):
    backend = _AlapScheduledBackend(_target_with_short_z_gate())
    circuit = _circuit_with_short_z_gate(delays)

    compiled, _ = pipeline.compile_one(
        circuit, backend, StrategySpec(optimization_level=0)
    )

    starts = _z_and_measurement_starts(compiled)
    assert all(start % 16 == 0 for start in starts.values())
    assert starts["measure", 1] >= starts["z", 1] + 8
    assert BasicSimulator().run(compiled, shots=8).result().get_counts() == {"01": 8}


def test_compile_keeps_valid_backend_preset_schedules(monkeypatch):
    backend = _AlapScheduledBackend(_target_with_short_z_gate())
    circuit = _circuit_with_short_z_gate((112,), wait_after_z=True)

    def unexpected_rebuild(*args, **kwargs):
        pytest.fail("a valid preset schedule was rebuilt")

    monkeypatch.setattr(pipeline, "build_timing_pass_manager", unexpected_rebuild)
    compiled, _ = pipeline.compile_one(
        circuit, backend, StrategySpec(optimization_level=0)
    )

    assert _z_and_measurement_starts(compiled) == {
        ("z", 1): 112,
        ("measure", 0): 128,
        ("measure", 1): 128,
    }


def _target_for_classical_writes(num_qubits, alignment, measurement_duration):
    target = Target(
        num_qubits=num_qubits,
        dt=1e-9,
        pulse_alignment=alignment,
        acquire_alignment=alignment,
    )
    pulse = InstructionProperties(duration=16e-9)
    result = InstructionProperties(duration=measurement_duration * 1e-9)
    target.add_instruction(XGate(), {(q,): pulse for q in range(num_qubits)})
    target.add_instruction(
        Delay(Parameter("duration")), {(q,): None for q in range(num_qubits)}
    )
    target.add_instruction(Measure(), {(q,): result for q in range(num_qubits)})
    return target


def test_compile_preserves_measurement_write_order_on_a_shared_classical_bit():
    target = _target_for_classical_writes(3, alignment=16, measurement_duration=8)
    circuit = QuantumCircuit(3, 1)
    circuit.x(0)
    circuit.x(2)
    circuit.delay(24, 2)
    circuit.measure(0, 0)
    circuit.measure(1, 0)

    compiled, _ = pipeline.compile_one(
        circuit, _AlapScheduledBackend(target), StrategySpec(optimization_level=0)
    )

    starts = [
        start
        for entry, start in zip(compiled.data, compiled.op_start_times, strict=True)
        if entry.operation.name == "measure"
    ]
    assert len(starts) == 2
    assert starts[1] >= starts[0] + 8
    assert all(start % 16 == 0 for start in starts)
    assert BasicSimulator().run(compiled, shots=8).result().get_counts() == {"0": 8}


def test_compile_keeps_valid_schedules_with_classical_write_latency(monkeypatch):
    target = _target_for_classical_writes(2, alignment=8, measurement_duration=16)
    circuit = QuantumCircuit(2, 1)
    circuit.x(0)
    circuit.measure(0, 0)
    circuit.measure(1, 0)
    generate = pipeline._generate_pm

    def scheduled(backend, spec, initial_layout=None, **kwargs):
        preset = generate(backend, spec, initial_layout=initial_layout, **kwargs)
        preset.scheduling = PassManager(
            [
                SetIOLatency(clbit_write_latency=8),
                ALAPScheduleAnalysis(target=target),
                PadDelay(target=target),
            ]
        )
        return preset

    def unexpected_rebuild(*args, **kwargs):
        pytest.fail("a valid schedule with classical write latency was rebuilt")

    monkeypatch.setattr(pipeline, "_generate_pm", scheduled)
    monkeypatch.setattr(pipeline, "build_timing_pass_manager", unexpected_rebuild)
    compiled, _ = pipeline.compile_one(
        circuit, _AlapScheduledBackend(target), StrategySpec(optimization_level=0)
    )

    starts = [
        start
        for entry, start in zip(compiled.data, compiled.op_start_times, strict=True)
        if entry.operation.name == "measure"
    ]
    assert starts == [16, 24]
    assert BasicSimulator().run(compiled, shots=8).result().get_counts() == {"0": 8}


def test_dd_keeps_off_grid_idle_windows_as_plain_delays():
    target = _target_with_short_z_gate()
    circuit = _circuit_with_short_z_gate((112,), wait_after_z=True)

    compiled, metrics = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, dynamical_decoupling=True, dd_sequence="XX"),
    )

    assert metrics["dd_applied"] is True
    assert metrics["dd_sequence_applied"] == "XX"
    assert compiled.count_ops()["x"] == 3
    found_short_delay = False
    measurement_starts = []
    for entry, start in zip(compiled.data, compiled.op_start_times, strict=True):
        if entry.operation.name == "delay" and entry.operation.duration == 8:
            found_short_delay = True
            assert compiled.find_bit(entry.qubits[0]).index == 1
        elif entry.operation.name != "delay":
            assert start % 16 == 0
            if entry.operation.name == "measure":
                measurement_starts.append(start)
    assert found_short_delay
    assert measurement_starts == [128, 128]
    assert BasicSimulator().run(compiled, shots=8).result().get_counts() == {"01": 8}


@pytest.mark.parametrize("dd", [False, True])
def test_alignment_propagates_a_shifted_gate_end_to_its_measurement(dd):
    target = _target_with_short_z_gate()
    circuit = _circuit_with_short_z_gate((112,))

    if dd:
        compiled, metrics = pipeline.compile_one(
            circuit,
            SimpleNamespace(target=target),
            StrategySpec(
                optimization_level=0, dynamical_decoupling=True, dd_sequence="XX"
            ),
        )
        assert metrics["dd_applied"] is True
    else:
        compiled = build_timing_pass_manager(target).run(circuit)

    starts = _z_and_measurement_starts(compiled)
    assert starts == {("z", 1): 128, ("measure", 1): 144, ("measure", 0): 128}


def test_compile_handles_explicit_delays_on_a_target_with_timing_constraints():
    target = Target(num_qubits=1, dt=1e-9, pulse_alignment=16, acquire_alignment=16)
    pulse = InstructionProperties(duration=16e-9)
    target.add_instruction(XGate(), {(0,): pulse})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    target.add_instruction(Measure(), {(0,): pulse})
    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.delay(100, 0)
    circuit.measure(0, 0)

    compiled, metrics = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0),
        profile=True,
    )

    assert metrics["pass_profile"]["passes"]
    start_times = getattr(compiled, "op_start_times", None)
    if start_times is None:
        # Older Qiskit versions keep the explicit delay without requesting
        # rescheduling at the default compilation stage.
        assert [
            entry.operation.duration
            for entry in compiled.data
            if entry.operation.name == "delay"
        ] == [100]
        return
    measurement_index = next(
        index
        for index, entry in enumerate(compiled.data)
        if entry.operation.name == "measure"
    )
    measurement_start = start_times[measurement_index]
    assert measurement_start >= 116
    assert measurement_start % 16 == 0


@pytest.mark.parametrize("y_duration, alignment", [(5e-9, 16), (5.2e-9, 1)])
def test_dd_falls_back_when_a_pulse_duration_cannot_keep_the_schedule_aligned(
    y_duration, alignment
):
    target = Target(
        num_qubits=2, dt=1e-9, pulse_alignment=alignment, acquire_alignment=alignment
    )
    pulse = InstructionProperties(duration=16e-9)
    target.add_instruction(XGate(), {(q,): pulse for q in range(2)})
    target.add_instruction(
        YGate(), {(q,): InstructionProperties(duration=y_duration) for q in range(2)}
    )
    target.add_instruction(CXGate(), {(0, 1): pulse})
    target.add_instruction(Delay(Parameter("duration")), {(q,): None for q in range(2)})
    target.add_instruction(Measure(), {(q,): pulse for q in range(2)})
    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.delay(100, 0)
    circuit.measure(range(2), range(2))

    compiled, metrics = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(
            optimization_level=0, dynamical_decoupling=True, dd_sequence="XY4"
        ),
    )

    assert metrics["dd_applied"] is True
    assert metrics["dd_sequence_applied"] == "XX"
    assert compiled.count_ops()["x"] == 3
    assert "y" not in compiled.count_ops()
    for start, entry in zip(compiled.op_start_times, compiled.data, strict=True):
        if entry.operation.name in {"x", "measure"}:
            assert start % alignment == 0


def _target_with_distinct_pulse_and_acquisition_alignments():
    target = Target(num_qubits=2, dt=1e-9, pulse_alignment=16, acquire_alignment=32)
    pulse = InstructionProperties(duration=16e-9)
    target.add_instruction(XGate(), {(q,): pulse for q in range(2)})
    target.add_instruction(CXGate(), {(0, 1): pulse})
    target.add_instruction(Delay(Parameter("duration")), {(q,): None for q in range(2)})
    target.add_instruction(Measure(), {(q,): pulse for q in range(2)})
    return target


def test_measurement_twirl_drops_stale_operation_start_times():
    target = _target_with_distinct_pulse_and_acquisition_alignments()
    circuit = QuantumCircuit(2, 1)
    circuit.x(0)
    circuit.delay(112, 0)
    circuit.measure(0, 0)
    scheduled = build_timing_pass_manager(target).run(circuit)
    original_starts = scheduled.op_start_times.copy()

    twirled, flips = apply_measurement_twirling(scheduled, seed=0)

    assert flips == {0: 1}
    assert len(twirled.data) == len(original_starts) + 1
    assert getattr(twirled, "op_start_times", None) is None
    assert scheduled.op_start_times == original_starts


def test_measurement_twirl_preserves_schedule_when_no_flip_is_drawn():
    target = _target_with_distinct_pulse_and_acquisition_alignments()
    circuit = QuantumCircuit(2, 1)
    circuit.x(0)
    circuit.measure(0, 0)
    scheduled = build_timing_pass_manager(target).run(circuit)

    twirled, flips = apply_measurement_twirling(scheduled, seed=1)

    assert flips == {}
    assert twirled is not scheduled
    assert twirled == scheduled
    assert twirled.op_start_times == scheduled.op_start_times
    assert twirled._duration == scheduled._duration
    assert twirled._unit == scheduled._unit


@pytest.mark.parametrize("dd", [False, True])
def test_scheduled_measurement_twirls_respect_acquisition_alignment(monkeypatch, dd):
    target = _target_with_distinct_pulse_and_acquisition_alignments()
    circuit = QuantumCircuit(2, 1)
    circuit.x(0)
    circuit.delay(112, 0)
    circuit.measure(0, 0)

    # Explicitly start with a valid schedule on every supported Qiskit version.
    generate = pipeline._generate_pm

    def scheduled(backend, spec, initial_layout=None, **kwargs):
        return generate(backend, spec, initial_layout, scheduling_method="alap")

    monkeypatch.setattr(pipeline, "_generate_pm", scheduled)
    compiled, metrics = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(
            optimization_level=0,
            measurement_twirling=True,
            seed_suppression=0,
            dynamical_decoupling=dd,
        ),
    )

    assert metrics["measurement_flip_map"] == {0: 1}
    assert metrics["dd_applied"] is dd
    assert compiled.layout is not None
    for entry, start in zip(compiled.data, compiled.op_start_times, strict=True):
        if entry.operation.name == "measure":
            assert start >= 144
            assert start % 32 == 0
        elif entry.operation.name == "x":
            assert start % 16 == 0


@pytest.mark.parametrize("dd", [False, True])
def test_scheduled_measurement_twirls_use_aliased_rx_duration(dd):
    target = Target(num_qubits=2, dt=1e-9, pulse_alignment=16, acquire_alignment=32)
    pulse = InstructionProperties(duration=16e-9)
    rotation = InstructionProperties(duration=48e-9)
    target.add_instruction(RXGate(pi), {(0,): rotation}, name="rx_full")
    target.add_instruction(XGate(), {(1,): pulse})
    target.add_instruction(CXGate(), {(0, 1): pulse})
    target.add_instruction(Delay(Parameter("duration")), {(q,): None for q in range(2)})
    target.add_instruction(Measure(), {(q,): pulse for q in range(2)})
    circuit = QuantumCircuit(2, 2)
    circuit.x(1)
    circuit.delay(96, 1)
    circuit.measure(range(2), range(2))

    compiled, metrics = pipeline.compile_one(
        circuit,
        _AlapScheduledBackend(target),
        StrategySpec(
            optimization_level=0,
            measurement_twirling=True,
            dynamical_decoupling=dd,
            dd_sequence="XX",
        ),
    )

    assert compiled.layout is not None
    assert metrics["measurement_flip_map"] == {0: 1, 1: 1}
    assert metrics["dd_applied"] is dd
    starts = {}
    for entry, start in zip(compiled.data, compiled.op_start_times, strict=True):
        name = entry.operation.name
        qubit = compiled.find_bit(entry.qubits[0]).index
        if name == "measure":
            assert start % 32 == 0
        elif name != "delay":
            assert start % 16 == 0
        starts[name, qubit] = start
        if name == "rx":
            assert qubit == 0
            assert entry.operation.params == [pi]
    assert starts["measure", 0] >= starts["rx", 0] + 48
    counts = BasicSimulator().run(compiled, shots=8).result().get_counts()
    assert apply_measurement_untwirl_counts(
        counts, metrics["measurement_flip_map"]
    ) == {"10": 8}


@pytest.mark.parametrize("level", [0, 3])
def test_preset_compiles_an_input_gate_under_a_native_target_alias(level):
    target = Target(num_qubits=2, dt=1e-9, pulse_alignment=16, acquire_alignment=32)
    pulse = InstructionProperties(duration=16e-9)
    target.add_instruction(RXGate(pi), {(0,): pulse}, name="rx_full")
    target.add_instruction(CXGate(), {(0, 1): pulse})
    target.add_instruction(Delay(Parameter("duration")), {(q,): None for q in range(2)})
    target.add_instruction(Measure(), {(q,): pulse for q in range(2)})
    circuit = QuantumCircuit(1, 1)
    rotation = RXGate(pi, label="preparation")
    circuit.append(rotation, [0])
    circuit.measure(0, 0)

    compiled, _ = pipeline.compile_one(
        circuit,
        _AlapScheduledBackend(target),
        StrategySpec(optimization_level=level, layout_method="trivial"),
    )

    assert compiled.layout.final_index_layout() == [0]
    starts = {}
    for entry, start in zip(compiled.data, compiled.op_start_times, strict=True):
        starts[entry.operation.name] = start
        if entry.operation.name == "rx":
            assert compiled.find_bit(entry.qubits[0]).index == 0
            assert entry.operation == rotation
            assert entry.operation.label == rotation.label
    assert starts["measure"] % 32 == 0
    assert starts["measure"] >= starts["rx"] + 16
    assert BasicSimulator().run(compiled, shots=8).result().get_counts() == {"1": 8}


def test_preset_rejects_an_input_angle_outside_a_fixed_target_registration():
    target = _fixed_rx_measurement_target("rx", physical=0, angle=pi / 2)
    circuit = QuantumCircuit(1, 1)
    circuit.rx(pi / 4, 0)
    circuit.measure(0, 0)

    with pytest.raises(TranspilerError, match=r"unsupported 'rx' on \(0,\)"):
        pipeline.compile_one(
            circuit,
            SimpleNamespace(target=target),
            StrategySpec(optimization_level=0),
        )


def _target_with_sparse_pauli_basis(h_qubits):
    target = Target(num_qubits=2)
    native = InstructionProperties(error=0.01)
    target.add_instruction(XGate(), {(q,): native for q in range(2)})
    if h_qubits:
        target.add_instruction(HGate(), {(q,): native for q in h_qubits})
    target.add_instruction(CXGate(), {(0, 1): native, (1, 0): native})
    target.add_instruction(Measure(), {(q,): native for q in range(2)})
    return target


def test_pauli_twirl_translates_unsupported_gates_when_the_target_can_realize_them():
    target = _target_with_sparse_pauli_basis([0, 1])
    circuit = QuantumCircuit(2)
    circuit.cx(0, 1)
    spec = StrategySpec(
        optimization_level=0, pauli_twirling=True, num_twirls=8, seed_suppression=0
    )

    instances, metrics = pipeline.compile_ensemble(
        circuit, SimpleNamespace(target=target), spec
    )

    assert metrics["twirl_instances"] == len(instances) == 8
    assert any(instance.count_ops().get("h", 0) for instance in instances)
    for instance in instances:
        for entry in instance.data:
            assert target.instruction_supported(
                operation_name=entry.operation.name,
                qargs=tuple(instance.find_bit(qubit).index for qubit in entry.qubits),
            )
        assert instance.layout is not None
        assert Operator.from_circuit(instance).equiv(Operator(circuit))


@pytest.mark.parametrize("h_qubits", [[], [1]])
def test_pauli_twirl_rejects_gates_unavailable_on_the_physical_qubit(h_qubits):
    target = _target_with_sparse_pauli_basis(h_qubits)
    circuit = QuantumCircuit(2)
    circuit.cx(0, 1)
    spec = StrategySpec(
        optimization_level=0, pauli_twirling=True, num_twirls=8, seed_suppression=0
    )

    with pytest.raises(QBalanceError, match="Pauli twirling failed"):
        pipeline.compile_ensemble(circuit, SimpleNamespace(target=target), spec)


@pytest.mark.parametrize("bad", [0, -1, True])
def test_public_pauli_twirling_rejects_invalid_ensemble_sizes(bad):
    with pytest.raises(ValueError, match="num_twirls must be a positive integer"):
        apply_pauli_twirling(QuantumCircuit(1), num_twirls=bad)


def test_public_pauli_twirling_validates_qiskits_seed_range():
    circuit = QuantumCircuit(2)
    circuit.cx(0, 1)
    with pytest.raises(ValueError, match="seed must be at most"):
        apply_pauli_twirling(circuit, seed=2**64)
    assert len(apply_pauli_twirling(circuit, seed=2**64 - 1)) == 1
