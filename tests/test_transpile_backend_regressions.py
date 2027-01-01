import sys
from concurrent.futures import ThreadPoolExecutor
from math import atan2, cos, inf, isnan, nan, nextafter, pi, sin, tau, ulp
from types import MethodType, SimpleNamespace

import pytest
from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.circuit import (
    AnnotatedOperation,
    Barrier,
    Clbit,
    ControlledGate,
    ControlModifier,
    Delay,
    Gate,
    IfElseOp,
    Instruction,
    Measure,
    Parameter,
    Reset,
)
from qiskit.circuit.library import (
    CCXGate,
    CCZGate,
    CPhaseGate,
    CSdgGate,
    CSGate,
    CXGate,
    CZGate,
    DiagonalGate,
    HamiltonianGate,
    HGate,
    LinearFunction,
    PermutationGate,
    RXGate,
    RXXGate,
    RYGate,
    RYYGate,
    RZGate,
    RZZGate,
    SXGate,
    UCRXGate,
    UCRYGate,
    UCRZGate,
    UGate,
    UnitaryGate,
    XGate,
    XXMinusYYGate,
    XXPlusYYGate,
    YGate,
    ZGate,
    iSwapGate,
)
from qiskit.providers import BackendV2, Options, QubitProperties
from qiskit.providers.basic_provider import BasicSimulator
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Operator, Statevector
from qiskit.transpiler import (
    CouplingMap,
    InstructionDurations,
    InstructionProperties,
    PassManager,
    Target,
)
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes import (
    ALAPScheduleAnalysis,
    ASAPScheduleAnalysis,
    PadDelay,
    PadDynamicalDecoupling,
    SetIOLatency,
)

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
from tests.circuit_comparison import without_final_measurements


@pytest.mark.parametrize("layout_method", [None, "qbalance_noise_aware"])
def test_compile_stock_aer_builds_one_target_per_call(monkeypatch, layout_method):
    aer_simulator = pytest.importorskip("qiskit_aer").AerSimulator
    backend = aer_simulator()
    backend.set_max_qubits(2)
    configuration = aer_simulator.configuration
    builds = 0

    def count_configuration(simulator):
        nonlocal builds
        builds += 1
        return configuration(simulator)

    monkeypatch.setattr(aer_simulator, "configuration", count_configuration)
    circuit = QuantumCircuit(2, global_phase=0.37)
    circuit.h(0)
    circuit.cx(0, 1)
    spec = StrategySpec(optimization_level=0, layout_method=layout_method)

    first, _ = pipeline.compile_one(circuit, backend, spec)

    assert builds == 1
    assert first.count_ops()["h"] == 1
    backend.set_options(method="statevector", basis_gates=["u", "cx"])
    backend.set_max_qubits(2)
    before_second = builds

    second, _ = pipeline.compile_one(circuit, backend, spec)

    assert builds == before_second + 1
    assert second.count_ops()["u"] == 1
    expected = Operator(circuit).data
    for compiled in (first, second):
        assert compiled.num_qubits == circuit.num_qubits
        assert Operator.from_circuit(compiled).data == pytest.approx(
            expected, abs=1e-14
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
    state = Statevector.from_instruction(without_final_measurements(compiled))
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


@pytest.mark.parametrize("mode", ["measurement", "pauli"])
def test_compile_profile_includes_twirl_basis_translation(mode):
    measurement = mode == "measurement"
    if measurement:
        target = _measurement_target_without_native_x(z_qubit=0)
        circuit = QuantumCircuit(1, 1)
        circuit.measure(0, 0)
    else:
        target = _target_with_sparse_pauli_basis([0, 1])
        circuit = QuantumCircuit(2)
        circuit.cx(0, 1)

    backend = SimpleNamespace(target=target)
    spec = StrategySpec(optimization_level=0, seed_suppression=0)
    _, baseline = pipeline.compile_ensemble(circuit, backend, spec, profile=True)
    instances, metrics = pipeline.compile_ensemble(
        circuit,
        backend,
        spec.model_copy(
            update={
                "measurement_twirling": measurement,
                "pauli_twirling": not measurement,
                "num_twirls": 1 if measurement else 8,
            }
        ),
        profile=True,
    )

    assert any(instance.count_ops().get("h", 0) for instance in instances)
    before = [entry["name"] for entry in baseline["pass_profile"]["passes"]]
    after = [entry["name"] for entry in metrics["pass_profile"]["passes"]]
    assert after.count("BasisTranslator") > before.count("BasisTranslator")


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


def _counts_from_target_registrations(compiled, target):
    """Dispatch submitted names on their physical wires before simulating."""
    dispatched = compiled.copy_empty_like()
    for entry in compiled.data:
        name = entry.operation.name
        qargs = tuple(compiled.find_bit(bit).index for bit in entry.qubits)
        assert target.instruction_supported(operation_name=name, qargs=qargs)
        assert target.instruction_supported(
            operation_name=name,
            qargs=qargs,
            parameters=entry.operation.params,
        )
        registered = target.operation_from_name(name)
        operation = registered if registered.name != name else entry.operation
        dispatched.append(operation, entry.qubits, entry.clbits)
    return BasicSimulator().run(dispatched, shots=8).result().get_counts()


@pytest.mark.parametrize("scheduled", [False, True], ids=["unscheduled", "scheduled"])
def test_measurement_twirl_keeps_x_alias_on_its_registered_physical_wire(scheduled):
    if scheduled:
        target = Target(num_qubits=2, dt=1e-9, pulse_alignment=16, acquire_alignment=32)
        target.add_instruction(Delay(Parameter("duration")), {(0,): None, (1,): None})
        backend = _AlapScheduledBackend(target)
    else:
        target = Target(num_qubits=2)
        backend = SimpleNamespace(target=target)
    target.add_instruction(
        XGate(), {(1,): InstructionProperties(duration=48e-9)}, name="drive_x"
    )
    readout = InstructionProperties(duration=16e-9)
    target.add_instruction(Measure(), {(0,): readout, (1,): readout})
    circuit = QuantumCircuit(2, 1, global_phase=0.3)
    circuit.measure(1, 0)

    instances, metrics = pipeline.compile_ensemble(
        circuit,
        backend,
        StrategySpec(
            optimization_level=0,
            layout_method="trivial",
            measurement_twirling=True,
            num_twirls=2,
            seed_suppression=0,
        ),
    )

    assert metrics["twirl_instances"] == 2
    flip_maps = metrics["measurement_flip_maps"]
    assert flip_maps == [{0: 1}, {}]
    assert not target.instruction_supported(operation_name="x", qargs=(1,))
    for compiled, flips in zip(instances, flip_maps, strict=True):
        observed = _counts_from_target_registrations(compiled, target)
        assert observed == ({"1": 8} if flips else {"0": 8})
        assert apply_measurement_untwirl_counts(observed, flips) == {"0": 8}
        assert compiled.layout.final_index_layout() == [0, 1]
        active = [
            (index, entry)
            for index, entry in enumerate(compiled.data)
            if entry.operation.name != "delay"
        ]
        assert [entry.operation.name for _, entry in active] == (
            ["drive_x", "measure"] if flips else ["measure"]
        )
        assert all(compiled.find_bit(entry.qubits[0]).index == 1 for _, entry in active)
        ideal = QuantumCircuit(2, global_phase=circuit.global_phase)
        if flips:
            ideal.x(1)
        actual = Operator.from_circuit(without_final_measurements(compiled))
        assert actual.data == pytest.approx(Operator(ideal).data, abs=1e-14)
        if scheduled:
            acquire = compiled.op_start_times[active[-1][0]]
            assert acquire % 32 == 0
            if flips:
                pulse = compiled.op_start_times[active[0][0]]
                assert pulse % 16 == 0
                assert acquire >= pulse + 48


def _fixed_rx_measurement_target(native_name, physical, angle):
    target = Target(num_qubits=2)
    calibrated = InstructionProperties(error=0.01)
    target.add_instruction(RXGate(angle), {(physical,): calibrated}, name=native_name)
    target.add_instruction(CXGate(), {(0, 1): calibrated, (1, 0): calibrated})
    target.add_instruction(Measure(), {(q,): calibrated for q in range(2)})
    return target


@pytest.mark.parametrize(
    ("native_name", "angle", "level", "scheduled"),
    [
        pytest.param("drive_rx", pi, 0, False, id="alias-full"),
        pytest.param("drive_rx", pi / 2, 3, False, id="alias-half"),
        pytest.param("drive_rx", pi / 2, 0, True, id="alias-scheduled-half"),
        pytest.param("drive_rx", -pi, 0, True, id="alias-scheduled-negative-full"),
        pytest.param("drive_rx", -pi / 2, 3, False, id="alias-negative-half"),
        pytest.param("rx", pi, 0, False, id="canonical-full"),
        pytest.param("rx", pi / 2, 0, True, id="canonical-scheduled-half"),
        pytest.param("rx", -pi, 3, True, id="canonical-scheduled-negative-full"),
        pytest.param("rx", -pi / 2, 3, False, id="canonical-negative-half"),
    ],
)
def test_preset_synthesizes_x_with_exact_fixed_rx_registrations(
    native_name, angle, level, scheduled
):
    if scheduled:
        target = Target(num_qubits=2, dt=1e-9, pulse_alignment=16, acquire_alignment=32)
        target.add_instruction(Delay(Parameter("duration")), {(0,): None, (1,): None})
        backend = _AlapScheduledBackend(target)
    else:
        target = Target(num_qubits=2)
        backend = SimpleNamespace(target=target)
    target.add_instruction(
        RXGate(angle), {(1,): InstructionProperties(duration=48e-9)}, name=native_name
    )
    short = InstructionProperties(duration=16e-9)
    target.add_instruction(CXGate(), {(0, 1): short, (1, 0): short})
    target.add_instruction(Measure(), {(0,): short, (1,): short})
    circuit = QuantumCircuit(2, 1, global_phase=0.3)
    circuit.append(XGate(label="preparation"), [1])
    circuit.measure(1, 0)

    (compiled,), metrics = pipeline.compile_ensemble(
        circuit,
        backend,
        StrategySpec(optimization_level=level, layout_method="trivial"),
    )

    assert _counts_from_target_registrations(compiled, target) == {"1": 8}
    assert compiled.layout.final_index_layout() == [0, 1]
    assert metrics["measurement_flip_maps"] == [{}]
    pulse_count = 1 if abs(angle) == pi else 2
    active = [
        (index, entry)
        for index, entry in enumerate(compiled.data)
        if entry.operation.name != "delay"
    ]
    assert [entry.operation.name for _, entry in active] == [
        native_name
    ] * pulse_count + ["measure"]
    assert all(entry.operation.params == [angle] for _, entry in active[:-1])
    labels = [None] * (pulse_count - 1) + ["preparation"]
    assert [entry.operation.label for _, entry in active[:-1]] == labels
    assert all(compiled.find_bit(entry.qubits[0]).index == 1 for _, entry in active)
    actual = Operator.from_circuit(without_final_measurements(compiled))
    ideal = Operator(without_final_measurements(circuit))
    assert actual.data == pytest.approx(ideal.data, abs=1e-14)
    if scheduled:
        starts = [compiled.op_start_times[index] for index, _ in active]
        assert all(start % 16 == 0 for start in starts[:-1])
        assert starts[-1] % 32 == 0
        assert all(right >= left + 48 for left, right in zip(starts, starts[1:]))


@pytest.mark.parametrize(
    ("native_name", "angle", "level"),
    [
        pytest.param("rx_half", pi / 2, 0, id="alias"),
        pytest.param("rx", -pi / 2, 3, id="canonical-negative-half"),
        pytest.param("rx", pi, 0, id="canonical-full"),
    ],
)
def test_preset_synthesizes_loop_x_using_the_outer_wires_fixed_rx_registration(
    native_name, angle, level
):
    from qiskit.circuit import ForLoopOp

    target = _fixed_rx_measurement_target(native_name, physical=1, angle=angle)
    target.add_instruction(ForLoopOp, name="for_loop")
    body = QuantumCircuit(1, global_phase=0.17)
    body.append(XGate(label="loop_pulse"), [0])
    circuit = QuantumCircuit(2, global_phase=0.3)
    circuit.for_loop(range(3), None, body, [1], [])

    (compiled,), _ = pipeline.compile_ensemble(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=level, layout_method="trivial"),
    )

    (loop,) = compiled.data
    assert compiled.find_bit(loop.qubits[0]).index == 1
    (physical_body,) = loop.operation.blocks
    pulse_count = 1 if abs(angle) == pi else 2
    assert [entry.operation.name for entry in physical_body.data] == [
        native_name
    ] * pulse_count
    assert [entry.operation.params for entry in physical_body.data] == [
        [angle]
    ] * pulse_count
    labels = [None] * (pulse_count - 1) + ["loop_pulse"]
    assert [entry.operation.label for entry in physical_body.data] == labels
    assert target.instruction_supported(operation_name=native_name, qargs=(1,))
    assert target.instruction_supported(
        operation_name=native_name, qargs=(1,), parameters=[angle]
    )
    assert Operator(physical_body).data == pytest.approx(Operator(body).data, abs=1e-14)
    assert compiled.global_phase == pytest.approx(circuit.global_phase)


def test_default_layout_retries_x_on_a_wire_with_a_canonical_fixed_rx():
    target = _fixed_rx_measurement_target("rx", physical=1, angle=pi / 2)
    circuit = QuantumCircuit(1, 1, global_phase=0.3)
    circuit.x(0)
    circuit.measure(0, 0)

    (compiled,), _ = pipeline.compile_ensemble(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=3, seed_transpiler=0),
    )

    assert compiled.layout.final_index_layout() == [1]
    assert compiled.count_ops().get("rx") == 2
    assert _counts_from_target_registrations(compiled, target) == {"1": 8}
    actual = Operator.from_circuit(without_final_measurements(compiled))
    ideal = QuantumCircuit(2, global_phase=circuit.global_phase)
    ideal.x(0)
    assert actual.data == pytest.approx(Operator(ideal).data, abs=1e-14)


def test_preset_keeps_the_native_u_synthesis_when_fixed_rx_is_available():
    target = Target(num_qubits=1)
    target.add_instruction(RXGate(pi / 2), {(0,): InstructionProperties(error=0.30)})
    target.add_instruction(
        UGate(Parameter("theta"), Parameter("phi"), Parameter("lambda")),
        {(0,): InstructionProperties(error=0.01)},
    )
    circuit = QuantumCircuit(1, global_phase=0.3)
    circuit.x(0)

    compiled, metrics = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=3),
    )

    assert [entry.operation.name for entry in compiled.data] == ["u"]
    assert metrics["estimated_error"] == pytest.approx(0.01)
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(circuit).data, abs=1e-14
    )


@pytest.mark.parametrize(
    ("half_angle", "scheduled", "native_pair", "source_angle"),
    [
        pytest.param(pi / 2, False, False, None, id="positive-half"),
        pytest.param(-pi / 2, True, False, None, id="scheduled-negative-half"),
        pytest.param(pi / 2, False, True, None, id="native-u-pair"),
        pytest.param(pi / 2, False, False, -pi, id="negative-source-full"),
    ],
)
def test_preset_preserves_fixed_rx_pulses_while_translating_another_wire(
    half_angle, scheduled, native_pair, source_angle
):
    if scheduled:
        target = Target(num_qubits=2, dt=1e-9, pulse_alignment=16, acquire_alignment=32)
        target.add_instruction(Delay(Parameter("duration")), {(0,): None, (1,): None})
        backend = _AlapScheduledBackend(target)
    else:
        target = Target(num_qubits=2)
        backend = SimpleNamespace(target=target)
    pulse = InstructionProperties(duration=48e-9, error=0.3)
    short = InstructionProperties(duration=16e-9)
    target.add_instruction(RXGate(half_angle), {(0,): pulse, (1,): pulse})
    target.add_instruction(
        UGate(Parameter("theta"), Parameter("phi"), Parameter("lambda")),
        {(1,): InstructionProperties(duration=16e-9, error=0.01)},
    )
    target.add_instruction(CXGate(), {(0, 1): short, (1, 0): short})
    target.add_instruction(Measure(), {(0,): short, (1,): short})
    circuit = QuantumCircuit(2, 1, global_phase=0.3)
    source_gate = (
        XGate(label="prepare")
        if source_angle is None
        else RXGate(source_angle, label="prepare")
    )
    circuit.append(source_gate, [0])
    if native_pair:
        circuit.u(0.2, -pi / 2, pi / 2, 1)
        circuit.u(0.2, -pi / 2, pi / 2, 1)
    else:
        circuit.rx(0.4, 1)
    circuit.measure(0, 0)

    compiled, _ = pipeline.compile_one(
        circuit,
        backend,
        StrategySpec(optimization_level=3, layout_method="trivial"),
    )

    assert _counts_from_target_registrations(compiled, target) == {"1": 8}
    assert compiled.layout.final_index_layout() == [0, 1]
    rx_wire = [
        (index, entry.operation)
        for index, entry in enumerate(compiled.data)
        if entry.operation.name != "delay" and entry.qubits == (compiled.qubits[0],)
    ]
    assert [operation.name for _, operation in rx_wire] == ["rx", "rx", "measure"]
    assert [operation.params for _, operation in rx_wire[:2]] == [[half_angle]] * 2
    assert [operation.label for _, operation in rx_wire[:2]] == [None, "prepare"]
    assert [
        entry.operation.name
        for entry in compiled.data
        if entry.operation.name != "delay" and entry.qubits == (compiled.qubits[1],)
    ] == ["u"]
    actual = Operator.from_circuit(without_final_measurements(compiled))
    ideal = Operator(without_final_measurements(circuit))
    assert actual.data == pytest.approx(ideal.data, abs=1e-14)
    if scheduled:
        first, second, acquire = (
            compiled.op_start_times[index] for index, _ in rx_wire
        )
        assert first % 16 == second % 16 == acquire % 32 == 0
        assert second >= first + 48
        assert acquire >= second + 48


@pytest.mark.parametrize("level", [0, 3])
@pytest.mark.parametrize("mixed", [False, True], ids=["arbitrary-rx", "x-and-rx"])
def test_preset_translates_bound_rx_to_a_physical_u_without_error_metadata(
    level, mixed
):
    target = Target(num_qubits=2)
    pulse = InstructionProperties(duration=48e-9)
    short = InstructionProperties(duration=16e-9)
    native_angle = pi / 2 if mixed else 0.3
    target.add_instruction(RXGate(native_angle), {(0,): pulse, (1,): pulse})
    target.add_instruction(
        UGate(Parameter("theta"), Parameter("phi"), Parameter("lambda")), {(1,): short}
    )
    target.add_instruction(CXGate(), {(0, 1): short, (1, 0): short})
    target.add_instruction(Measure(), {(0,): short})
    circuit = QuantumCircuit(2, 1, global_phase=0.3)
    if mixed:
        circuit.append(XGate(label="prepare"), [0])
    label = "bound_rotation" if level == 0 else None
    circuit.append(RXGate(-0.4, label=label), [1])
    circuit.measure(0, 0)

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=level, layout_method="trivial"),
    )

    assert compiled.layout.final_index_layout() == [0, 1]
    assert _counts_from_target_registrations(compiled, target) == (
        {"1": 8} if mixed else {"0": 8}
    )
    (u_gate,) = [
        entry.operation
        for entry in compiled.data
        if entry.qubits == (compiled.qubits[1],)
    ]
    assert u_gate.name == "u"
    assert u_gate.label == label
    if level == 0:
        assert u_gate.params == [-0.4, -pi / 2, pi / 2]
    if mixed:
        pulses = [
            entry.operation
            for entry in compiled.data
            if entry.qubits == (compiled.qubits[0],)
            and entry.operation.name != "measure"
        ]
        assert [pulse.name for pulse in pulses] == ["rx", "rx"]
        assert [pulse.params for pulse in pulses] == [[pi / 2], [pi / 2]]
        assert [pulse.label for pulse in pulses] == [None, "prepare"]
    actual = Operator.from_circuit(without_final_measurements(compiled))
    ideal = Operator(without_final_measurements(circuit))
    assert actual.data == pytest.approx(ideal.data, abs=1e-14)


@pytest.mark.parametrize(
    ("bounds", "u_wire", "supported"),
    [
        pytest.param(None, 1, True, id="fixed-u"),
        pytest.param(None, 0, False, id="fixed-u-on-wrong-wire"),
        pytest.param(
            [(0, pi), None, None],
            1,
            True,
            marks=pytest.mark.skipif(
                not hasattr(Target, "has_angle_bounds"),
                reason="Qiskit has no angle bounds",
            ),
            id="nonnegative-theta",
        ),
        pytest.param(
            [(0, pi), (-pi, 0), (0, pi)],
            1,
            False,
            marks=pytest.mark.skipif(
                not hasattr(Target, "has_angle_bounds"),
                reason="Qiskit has no angle bounds",
            ),
            id="reflected-phases-outside-bounds",
        ),
    ],
)
def test_preset_reflects_negative_rx_only_when_the_physical_u_accepts_it(
    bounds, u_wire, supported
):
    target = _fixed_rx_measurement_target("rx", physical=1, angle=0.3)
    reflected = [0.4, pi / 2, -pi / 2]
    if bounds is None:
        target.add_instruction(UGate(*reflected), {(u_wire,): None})
    else:
        target.add_instruction(
            UGate(Parameter("theta"), Parameter("phi"), Parameter("lambda")),
            {(u_wire,): None},
            angle_bounds=bounds,
        )
    circuit = QuantumCircuit(2, 1, global_phase=0.3)
    circuit.append(RXGate(-0.4, label="reflected_rotation"), [1])
    circuit.measure(1, 0)
    backend = SimpleNamespace(target=target)
    spec = StrategySpec(optimization_level=0, layout_method="trivial")

    if not supported:
        with pytest.raises(TranspilerError, match=r"unsupported 'rx' on \(1,\)"):
            pipeline.compile_one(circuit, backend, spec)
        return

    compiled, _ = pipeline.compile_one(circuit, backend, spec)

    assert compiled.layout.final_index_layout() == [0, 1]
    pulse, readout = compiled.data
    assert pulse.qubits == readout.qubits == (compiled.qubits[1],)
    assert pulse.operation.name == "u"
    assert pulse.operation.params == reflected
    assert pulse.operation.label == "reflected_rotation"
    assert readout.operation.name == "measure"
    assert sum(_counts_from_target_registrations(compiled, target).values()) == 8
    actual = Operator.from_circuit(without_final_measurements(compiled))
    ideal = Operator(without_final_measurements(circuit))
    assert actual.data == pytest.approx(ideal.data, abs=1e-14)


@pytest.mark.parametrize(
    ("angle", "parameters", "extra_phase"),
    [
        pytest.param(0.4, [0.4, 3 * pi / 2, pi / 2], 0, id="positive-rx"),
        pytest.param(-0.4, [0.4, pi / 2, 3 * pi / 2], 0, id="negative-rx"),
        pytest.param(
            3 * pi / 2, [pi / 2, pi / 2, 3 * pi / 2], pi, id="folded-odd-turn"
        ),
    ],
)
@pytest.mark.parametrize(
    "bounded",
    [
        pytest.param(False, id="fixed-u"),
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                not hasattr(Target, "has_angle_bounds"),
                reason="Qiskit has no angle bounds",
            ),
            id="nonnegative-u",
        ),
    ],
)
def test_preset_wraps_rx_u_phase_slots_for_a_physical_registration(
    angle, parameters, extra_phase, bounded
):
    target = _fixed_rx_measurement_target("rx", physical=1, angle=0.3)
    if bounded:
        target.add_instruction(
            UGate(Parameter("theta"), Parameter("phi"), Parameter("lambda")),
            {(1,): None},
            angle_bounds=[(0, pi), (0, tau), (0, tau)],
        )
    else:
        target.add_instruction(UGate(*parameters), {(1,): None})
    circuit = QuantumCircuit(2, global_phase=0.37)
    circuit.append(RXGate(angle, label="periodic_u_phase"), [1])

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, layout_method="trivial"),
    )

    (pulse,) = compiled.data
    assert compiled.layout.final_index_layout() == [0, 1]
    assert pulse.qubits == (compiled.qubits[1],)
    assert pulse.operation.name == "u"
    assert pulse.operation.params == parameters
    assert pulse.operation.label == "periodic_u_phase"
    assert target.instruction_supported(
        operation_name="u", qargs=(1,), parameters=pulse.operation.params
    )
    assert compiled.global_phase == pytest.approx(circuit.global_phase + extra_phase)
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(circuit).data, abs=1e-14
    )


@pytest.mark.skipif(
    not hasattr(Target, "has_angle_bounds"), reason="Qiskit has no angle bounds"
)
def test_preset_prefers_a_supported_signed_u_to_wrapping_a_phase_slot():
    target = _fixed_rx_measurement_target("rx", physical=1, angle=0.3)
    target.add_instruction(
        UGate(Parameter("theta"), Parameter("phi"), Parameter("lambda")),
        {(1,): None},
        angle_bounds=[(-pi, pi), (0, 3 * pi / 2), (-pi / 2, pi / 2)],
    )
    assert target.instruction_supported(
        operation_name="u", qargs=(1,), parameters=[0.4, 3 * pi / 2, pi / 2]
    )
    circuit = QuantumCircuit(2, global_phase=0.37)
    circuit.append(RXGate(0.4, label="signed_u"), [1])

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, layout_method="trivial"),
    )

    (pulse,) = compiled.data
    assert pulse.qubits == (compiled.qubits[1],)
    assert pulse.operation.name == "u"
    assert pulse.operation.params == [-0.4, pi / 2, -pi / 2]
    assert pulse.operation.label == "signed_u"
    assert compiled.global_phase == pytest.approx(circuit.global_phase)
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(circuit).data, abs=1e-14
    )


@pytest.mark.parametrize(
    "bounded",
    [
        pytest.param(False, id="nearby-fixed-phase"),
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                not hasattr(Target, "has_angle_bounds"),
                reason="Qiskit has no angle bounds",
            ),
            id="incompatible-phase-bounds",
        ),
    ],
)
def test_preset_rejects_rx_when_no_exact_u_phase_tuple_is_supported(bounded):
    target = _fixed_rx_measurement_target("rx", physical=1, angle=0.3)
    if bounded:
        target.add_instruction(
            UGate(Parameter("theta"), Parameter("phi"), Parameter("lambda")),
            {(1,): None},
            angle_bounds=[(0, pi), (0, pi), (0, pi)],
        )
    else:
        target.add_instruction(
            UGate(0.4, nextafter(3 * pi / 2, inf), pi / 2), {(1,): None}
        )
    circuit = QuantumCircuit(2, global_phase=0.37)
    circuit.rx(0.4, 1)

    with pytest.raises(TranspilerError, match=r"unsupported 'rx' on \(1,\)"):
        pipeline.compile_one(
            circuit,
            SimpleNamespace(target=target),
            StrategySpec(optimization_level=0, layout_method="trivial"),
        )


@pytest.mark.parametrize(
    ("level", "piece_count", "nearby"),
    [
        pytest.param(None, 1, False, id="default"),
        pytest.param(1, 1, False, id="o1"),
        pytest.param(2, 1, False, id="o2"),
        pytest.param(3, 1, False, id="o3"),
        pytest.param(3, 2, False, id="fused-rx-o3-without-native-rx"),
        pytest.param(3, 1, True, id="nearby-fixed-phase"),
    ],
)
def test_preset_keeps_optimization_with_exact_fixed_u_phase_calibration(
    level, piece_count, nearby
):
    target = Target(num_qubits=2)
    if piece_count == 1:
        target.add_instruction(RXGate(0.3), {(1,): InstructionProperties(error=0.3)})
    phi = nextafter(3 * pi / 2, inf) if nearby else 3 * pi / 2
    parameters = [0.4, phi, pi / 2]
    calibrated = InstructionProperties(error=0.01)
    target.add_instruction(UGate(*parameters), {(1,): calibrated})
    target.add_instruction(HGate(), {(0,): calibrated})
    target.add_instruction(CXGate(), {(0, 1): calibrated, (1, 0): calibrated})
    circuit = QuantumCircuit(2, global_phase=0.37)
    circuit.h(0)
    circuit.h(0)
    for _ in range(piece_count):
        circuit.rx(0.4 / piece_count, 1)
    backend = SimpleNamespace(target=target)
    spec = (
        StrategySpec()
        if level is None
        else StrategySpec(optimization_level=level, layout_method="trivial")
    )

    if nearby:
        with pytest.raises(TranspilerError, match=r"unsupported '(?:rx|u)' on \(1,\)"):
            pipeline.compile_one(circuit, backend, spec)
        return

    compiled, metrics = pipeline.compile_one(circuit, backend, spec)

    (pulse,) = compiled.data
    assert compiled.layout.final_index_layout() == [0, 1]
    assert pulse.qubits == (compiled.qubits[1],)
    assert pulse.operation.name == "u"
    assert pulse.operation.params == parameters
    assert target.instruction_supported(
        operation_name="u", qargs=(1,), parameters=pulse.operation.params
    )
    assert compiled.global_phase == pytest.approx(circuit.global_phase)
    assert metrics["estimated_error"] == pytest.approx(0.01)
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(circuit).data, abs=1e-14
    )


@pytest.mark.parametrize("adjacent", [False, True], ids=["exact", "adjacent"])
def test_preset_shifts_only_a_reversible_phase_for_a_fixed_u(adjacent):
    target = _fixed_rx_measurement_target("rx", physical=1, angle=0.3)
    parameters = [0.4, 3 * pi / 2, pi / 2]
    target.add_instruction(UGate(*parameters), {(1,): None})
    phi = nextafter(-pi / 2, inf) if adjacent else -pi / 2
    assert phi + tau == parameters[1]
    circuit = QuantumCircuit(2, global_phase=0.37)
    circuit.append(UGate(0.4, phi, pi / 2, label="signed_u"), [1])
    backend = SimpleNamespace(target=target)
    spec = StrategySpec(optimization_level=0, layout_method="trivial")

    if adjacent:
        assert parameters[1] - tau != phi
        with pytest.raises(TranspilerError, match=r"unsupported 'u' on \(1,\)"):
            pipeline.compile_one(circuit, backend, spec)
        return

    compiled, _ = pipeline.compile_one(circuit, backend, spec)

    (pulse,) = compiled.data
    assert pulse.qubits == (compiled.qubits[1],)
    assert pulse.operation.name == "u"
    assert pulse.operation.params == parameters
    assert pulse.operation.label == "signed_u"
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(circuit).data, abs=1e-14
    )


@pytest.mark.parametrize(
    ("level", "calibration", "adjacent"),
    [
        pytest.param(3, "fixed-phases", False, id="scheduled-native-pair"),
        pytest.param(
            3,
            "bounded-theta",
            False,
            marks=pytest.mark.skipif(
                not hasattr(Target, "has_angle_bounds"),
                reason="Qiskit has no angle bounds",
            ),
            id="scheduled-native-pair-with-theta-bound",
        ),
        pytest.param(3, "fixed-theta", False, id="scheduled-native-pair-fixed-theta"),
        pytest.param(1, "all-fixed", True, id="adjacent-fixed-tuple-o1"),
        pytest.param(3, "all-fixed", True, id="adjacent-fixed-tuple-o3"),
    ],
)
def test_preset_keeps_a_supported_u_sequence_when_optimization_changes_fixed_parameters(
    level, calibration, adjacent
):
    target = Target(num_qubits=2, dt=1e-9, pulse_alignment=16, acquire_alignment=32)
    pulse_properties = InstructionProperties(duration=48e-9, error=0.03)
    short = InstructionProperties(duration=16e-9, error=0.01)
    theta = 0.2 if calibration in ("fixed-theta", "all-fixed") else Parameter("theta")
    phi = Parameter("phi") if calibration == "fixed-theta" else 3 * pi / 2
    lam = Parameter("lambda") if calibration == "fixed-theta" else pi / 2
    u_options = (
        {"angle_bounds": [(0, 0.25), None, None]}
        if calibration == "bounded-theta"
        else {}
    )
    target.add_instruction(
        UGate(theta, phi, lam), {(1,): pulse_properties}, **u_options
    )
    target.add_instruction(HGate(), {(0,): short})
    target.add_instruction(CXGate(), {(0, 1): short, (1, 0): short})
    target.add_instruction(Measure(), {(1,): short})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None, (1,): None})
    parameters = [0.2, 3 * pi / 2, pi / 2]
    first = [0.2, nextafter(3 * pi / 2, inf), pi / 2] if adjacent else parameters
    assert target.instruction_supported(
        operation_name="u", qargs=(1,), parameters=first
    ) is (not adjacent)
    circuit = QuantumCircuit(2, 1, global_phase=0.37)
    circuit.h(1)
    circuit.h(1)
    circuit.append(UGate(*first, label="first"), [0])
    circuit.append(UGate(*parameters, label="second"), [0])
    circuit.measure(0, 0)
    backend = _AlapScheduledBackend(target)
    spec = StrategySpec(
        optimization_level=level, layout_method=pipeline.NOISE_AWARE_LAYOUT
    )

    if adjacent:
        with pytest.raises(TranspilerError, match=r"unsupported 'u' on \(1,\)"):
            pipeline.compile_one(circuit, backend, spec)
        return

    compiled, _ = pipeline.compile_one(circuit, backend, spec)

    layout = compiled.layout.final_index_layout()
    assert layout == [1, 0]
    pulses = [
        (index, entry.operation)
        for index, entry in enumerate(compiled.data)
        if entry.operation.name == "u"
    ]
    if calibration in ("bounded-theta", "fixed-theta"):
        assert len(pulses) == 2
    if len(pulses) == 2:
        assert [operation.params for _, operation in pulses] == [parameters, parameters]
        assert [operation.label for _, operation in pulses] == ["first", "second"]
    else:
        ((_, fused),) = pulses
        assert fused.params == [0.4, 3 * pi / 2, pi / 2]
    (readout,) = [
        index
        for index, entry in enumerate(compiled.data)
        if entry.operation.name == "measure"
    ]
    physical_wire = (compiled.qubits[1],)
    assert compiled.data[readout].qubits == physical_wire
    assert all(compiled.data[index].qubits == physical_wire for index, _ in pulses)
    assert sum(_counts_from_target_registrations(compiled, target).values()) == 8
    starts = compiled.op_start_times
    assert [starts[index] for index, _ in pulses] == list(
        range(0, 48 * len(pulses), 48)
    )
    end = 48 * len(pulses)
    assert starts[readout] == end + (-end % 32)

    implementation = QuantumCircuit(2, global_phase=compiled.global_phase)
    for entry in compiled.data:
        if entry.operation.name not in {"delay", "measure"}:
            logical_wires = [
                layout.index(compiled.find_bit(bit).index) for bit in entry.qubits
            ]
            implementation.append(entry.operation, logical_wires)
    ideal = Operator(without_final_measurements(circuit))
    assert Operator(implementation).data == pytest.approx(ideal.data, abs=1e-14)


@pytest.mark.skipif(
    not hasattr(Target, "has_angle_bounds"), reason="Qiskit has no angle bounds"
)
@pytest.mark.parametrize(
    ("thetas", "phases", "pulse_count"),
    [
        pytest.param((0.2, 0.2), (0.0, 0.0), 2, id="ry-form-exceeds-bound"),
        pytest.param((0.2, 0.2), (3 * pi / 2, pi / 2), 2, id="rx-form-exceeds-bound"),
        pytest.param((0.12, 0.12), (0.0, 0.0), 1, id="legal-optimized-pulse"),
        pytest.param(
            (0.2, nextafter(0.25, inf)), (0.0, 0.0), 0, id="unsupported-input-pulse"
        ),
    ],
)
def test_preset_preserves_native_u_when_optimization_exceeds_free_theta_bound(
    thetas, phases, pulse_count
):
    target = Target(num_qubits=2, dt=1e-9, pulse_alignment=16, acquire_alignment=32)
    target.add_instruction(
        UGate(Parameter("theta"), Parameter("phi"), Parameter("lambda")),
        {(1,): InstructionProperties(duration=48e-9, error=0.03)},
        angle_bounds=[(0, 0.25), None, None],
    )
    short = InstructionProperties(duration=16e-9, error=0.01)
    target.add_instruction(HGate(), {(0,): short})
    target.add_instruction(CXGate(), {(0, 1): short, (1, 0): short})
    target.add_instruction(Measure(), {(1,): short})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None, (1,): None})
    circuit = QuantumCircuit(2, 1, global_phase=0.37)
    circuit.h(1)
    circuit.h(1)
    labels = ["first", "second"]
    for theta, label in zip(thetas, labels, strict=True):
        assert target.instruction_supported(
            operation_name="u", qargs=(1,), parameters=[theta, *phases]
        ) is (theta <= 0.25)
        circuit.append(UGate(theta, *phases, label=label), [0])
    circuit.measure(0, 0)
    backend = _AlapScheduledBackend(target)
    spec = StrategySpec(optimization_level=3, layout_method=pipeline.NOISE_AWARE_LAYOUT)

    if pulse_count == 0:
        with pytest.raises(TranspilerError, match=r"unsupported 'u' on \(1,\)"):
            pipeline.compile_one(circuit, backend, spec)
        return

    compiled, _ = pipeline.compile_one(circuit, backend, spec)

    layout = compiled.layout.final_index_layout()
    assert layout == [1, 0]
    pulses = [
        (index, entry.operation)
        for index, entry in enumerate(compiled.data)
        if entry.operation.name == "u"
    ]
    assert len(pulses) == pulse_count
    if pulse_count == 2:
        assert [operation.params for _, operation in pulses] == [
            [theta, *phases] for theta in thetas
        ]
        assert [operation.label for _, operation in pulses] == labels
    else:
        assert pulses[0][1].params == pytest.approx([sum(thetas), *phases])
        assert compiled.count_ops().get("h", 0) == 0
    (readout,) = [
        index
        for index, entry in enumerate(compiled.data)
        if entry.operation.name == "measure"
    ]
    physical_wire = (compiled.qubits[1],)
    assert compiled.data[readout].qubits == physical_wire
    assert all(compiled.data[index].qubits == physical_wire for index, _ in pulses)
    assert sum(_counts_from_target_registrations(compiled, target).values()) == 8
    starts = compiled.op_start_times
    assert [starts[index] for index, _ in pulses] == list(
        range(0, 48 * pulse_count, 48)
    )
    assert starts[readout] == (96 if pulse_count == 2 else 64)

    implementation = QuantumCircuit(2, global_phase=compiled.global_phase)
    for entry in compiled.data:
        if entry.operation.name not in {"delay", "measure"}:
            logical_wires = [
                layout.index(compiled.find_bit(bit).index) for bit in entry.qubits
            ]
            implementation.append(entry.operation, logical_wires)
    ideal = Operator(without_final_measurements(circuit))
    assert Operator(implementation).data == pytest.approx(ideal.data, abs=1e-14)


@pytest.mark.skipif(
    not hasattr(Target, "has_angle_bounds"), reason="Qiskit has no angle bounds"
)
@pytest.mark.parametrize("adjacent", [False, True], ids=["exact", "adjacent"])
def test_preset_requires_a_reversible_fixed_u_phase_when_lambda_is_bounded(adjacent):
    target = _fixed_rx_measurement_target("rx", physical=1, angle=0.3)
    target.add_instruction(
        UGate(Parameter("theta"), 3 * pi / 2, Parameter("lambda")),
        {(1,): None},
        angle_bounds=[(0, pi), None, (0, tau)],
    )
    phi = nextafter(-pi / 2, -inf) if adjacent else -pi / 2
    assert phi + tau == 3 * pi / 2
    circuit = QuantumCircuit(2, global_phase=0.37)
    circuit.append(UGate(0.4, phi, -pi / 2, label="mixed_u_phase"), [1])
    backend = SimpleNamespace(target=target)
    spec = StrategySpec(optimization_level=0, layout_method="trivial")

    if adjacent:
        assert 3 * pi / 2 - tau != phi
        with pytest.raises(TranspilerError, match=r"unsupported 'u' on \(1,\)"):
            pipeline.compile_one(circuit, backend, spec)
        return

    compiled, _ = pipeline.compile_one(circuit, backend, spec)

    (pulse,) = compiled.data
    assert pulse.qubits == (compiled.qubits[1],)
    assert pulse.operation.name == "u"
    assert pulse.operation.params == [0.4, 3 * pi / 2, 3 * pi / 2]
    assert pulse.operation.label == "mixed_u_phase"
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(circuit).data, abs=1e-14
    )


@pytest.mark.skipif(
    not hasattr(Target, "has_angle_bounds"), reason="Qiskit has no angle bounds"
)
@pytest.mark.parametrize(
    ("level", "phase_upper", "source"),
    [
        pytest.param(None, tau, "rx", id="default"),
        pytest.param(1, tau, "rx", id="o1"),
        pytest.param(2, tau, "rx", id="o2"),
        pytest.param(3, tau, "rx", id="o3"),
        pytest.param(3, pi, "rx", id="incompatible-phase-bounds"),
        pytest.param(0, tau, "signed-u", id="signed-u-o0"),
        pytest.param(3, tau, "native-pair", id="native-u-pair-o3"),
    ],
)
def test_preset_legalizes_bounded_u_without_disabling_optimization(
    level, phase_upper, source
):
    target = Target(num_qubits=2)
    target.add_instruction(RXGate(0.3), {(1,): InstructionProperties(error=0.3)})
    target.add_instruction(
        UGate(Parameter("theta"), Parameter("phi"), Parameter("lambda")),
        {(1,): InstructionProperties(error=0.01)},
        angle_bounds=[(0, pi), (0, phase_upper), (0, phase_upper)],
    )
    target.add_instruction(HGate(), {(0,): None})
    target.add_instruction(CXGate(), {(0, 1): None, (1, 0): None})
    circuit = QuantumCircuit(2, global_phase=0.37)
    circuit.h(0)
    circuit.h(0)
    if source == "signed-u":
        circuit.append(UGate(0.41, -0.76, 0.23, label="signed_u"), [1])
    elif source == "native-pair":
        circuit.u(0.4, 4.2, 0.31, 1)
        circuit.u(0.7, 0.1, 0.14, 1)
    else:
        circuit.rx(0.2, 1)
        circuit.rx(0.2, 1)
    backend = SimpleNamespace(target=target)
    spec = (
        StrategySpec()
        if level is None
        else StrategySpec(optimization_level=level, layout_method="trivial")
    )

    if phase_upper < tau:
        with pytest.raises(TranspilerError):
            pipeline.compile_one(circuit, backend, spec)
        return

    compiled, _ = pipeline.compile_one(circuit, backend, spec)

    assert compiled.layout.final_index_layout() == [0, 1]
    assert compiled.count_ops() == ({"h": 2, "u": 1} if level == 0 else {"u": 1})
    (pulse,) = [entry for entry in compiled.data if entry.operation.name == "u"]
    assert pulse.qubits == (compiled.qubits[1],)
    assert target.instruction_supported(
        operation_name="u", qargs=(1,), parameters=pulse.operation.params
    )
    if source == "signed-u":
        assert pulse.operation.params == [0.41, tau - 0.76, 0.23]
        assert pulse.operation.label == "signed_u"
    if source == "native-pair":
        _, phi, lam = pulse.operation.params
        assert phi > pi and lam > pi
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(circuit).data, abs=1e-14
    )


@pytest.mark.skipif(
    not hasattr(Target, "has_angle_bounds"), reason="Qiskit has no angle bounds"
)
@pytest.mark.parametrize("u_fails_first", [True, False], ids=["u-first", "rz-first"])
def test_preset_attributes_the_first_missing_angle_wrapper(u_fails_first):
    target = Target(num_qubits=1)
    phase_upper = tau if u_fails_first else pi
    target.add_instruction(
        UGate(Parameter("theta"), Parameter("phi"), Parameter("lambda")),
        {(0,): None},
        angle_bounds=[(0, pi), (0, phase_upper), (0, phase_upper)],
    )
    target.add_instruction(
        RZGate(Parameter("angle")), {(0,): None}, angle_bounds=[(0, pi)]
    )
    circuit = QuantumCircuit(1, global_phase=0.37)
    circuit.rz(0.4 if u_fails_first else -0.4, 0)
    circuit.append(UGate(0.4, -pi / 2, pi / 2, label="signed_u"), [0])
    backend = SimpleNamespace(target=target)
    spec = StrategySpec(optimization_level=0, layout_method="trivial")

    if not u_fails_first:
        with pytest.raises(KeyError) as error:
            pipeline.compile_one(circuit, backend, spec)
        assert error.value.args in (
            ("Name: {} not in registry",),
            ("Name 'rz' not in WrapAngleRegistry",),
        )
        return

    compiled, _ = pipeline.compile_one(circuit, backend, spec)

    rz, u = compiled.data
    assert rz.operation.name == "rz"
    assert rz.operation.params == [0.4]
    assert u.operation.name == "u"
    assert u.operation.params == [0.4, 3 * pi / 2, pi / 2]
    assert u.operation.label == "signed_u"
    assert rz.qubits == u.qubits == (compiled.qubits[0],)
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(circuit).data, abs=1e-14
    )


@pytest.mark.skipif(
    not hasattr(Target, "has_angle_bounds"), reason="Qiskit has no angle bounds"
)
def test_preset_retries_u_with_an_existing_wrapper_for_another_bounded_gate(
    monkeypatch,
):
    from qiskit.converters import circuit_to_dag
    from qiskit.transpiler import WrapAngleRegistry
    from qiskit.transpiler.passes import WrapAngles
    from qiskit.transpiler.passes.utils import wrap_angles

    def wrap_rz(angles, qubits):
        assert tuple(qubits) == (0,)
        replacement = QuantumCircuit(1, global_phase=pi)
        replacement.append(RZGate(angles[0] + tau, label="registered_rz"), [0])
        return circuit_to_dag(replacement)

    registry = WrapAngleRegistry()
    registry.add_wrapper("rz", wrap_rz)
    monkeypatch.setattr(wrap_angles, "WRAP_ANGLE_REGISTRY", registry)
    if hasattr(WrapAngles, "DEFAULT_REGISTRY"):
        monkeypatch.setattr(WrapAngles, "DEFAULT_REGISTRY", registry)
    target = Target(num_qubits=1)
    target.add_instruction(
        UGate(Parameter("theta"), Parameter("phi"), Parameter("lambda")),
        {(0,): None},
        angle_bounds=[(0, pi), (0, tau), (0, tau)],
    )
    target.add_instruction(
        RZGate(Parameter("angle")), {(0,): None}, angle_bounds=[(0, tau)]
    )
    circuit = QuantumCircuit(1, global_phase=0.37)
    circuit.append(UGate(0.4, -pi / 2, pi / 2, label="signed_u"), [0])
    circuit.rz(-0.4, 0)

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, layout_method="trivial"),
    )

    u, rz = compiled.data
    assert u.operation.name == "u"
    assert u.operation.params == [0.4, 3 * pi / 2, pi / 2]
    assert u.operation.label == "signed_u"
    assert rz.operation.name == "rz"
    assert rz.operation.params == [tau - 0.4]
    assert rz.operation.label == "registered_rz"
    assert u.qubits == rz.qubits == (compiled.qubits[0],)
    assert compiled.global_phase == pytest.approx(circuit.global_phase + pi)
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(circuit).data, abs=1e-14
    )


@pytest.mark.skipif(
    not hasattr(Target, "has_angle_bounds"), reason="Qiskit has no angle bounds"
)
def test_preset_preserves_a_provider_angle_wrapper_error_from_a_bound_method(
    monkeypatch,
):
    from qiskit.transpiler import WrapAngleRegistry
    from qiskit.transpiler.passes import WrapAngles
    from qiskit.transpiler.passes.utils import wrap_angles

    target = Target(num_qubits=1)
    target.add_instruction(
        UGate(Parameter("theta"), Parameter("phi"), Parameter("lambda")),
        {(0,): None},
        angle_bounds=[(0, pi), (0, tau), (0, tau)],
    )
    provider_error = KeyError("Name 'u' not in WrapAngleRegistry")

    def provider_wrap(self, angles, qubits):
        raise provider_error

    registry = WrapAngleRegistry()
    provider_pass = WrapAngles(target, registry)
    registry.add_wrapper("u", MethodType(provider_wrap, provider_pass))
    monkeypatch.setattr(wrap_angles, "WRAP_ANGLE_REGISTRY", registry)
    if hasattr(WrapAngles, "DEFAULT_REGISTRY"):
        monkeypatch.setattr(WrapAngles, "DEFAULT_REGISTRY", registry)
    circuit = QuantumCircuit(1, global_phase=0.37)
    circuit.u(0.4, -pi / 2, pi / 2, 0)

    with pytest.raises(KeyError) as raised:
        pipeline.compile_one(
            circuit,
            SimpleNamespace(target=target),
            StrategySpec(optimization_level=0, layout_method="trivial"),
        )
    assert raised.value is provider_error


@pytest.mark.parametrize(
    ("angle", "phi", "extra_phase"),
    [
        pytest.param(-3 * pi / 2, -pi / 2, pi, id="negative-odd-turn"),
        pytest.param(3 * pi / 2, pi / 2, pi, id="positive-odd-turn"),
        pytest.param(9 * pi / 2, -pi / 2, 0, id="even-turns"),
    ],
)
@pytest.mark.parametrize(
    "bounded",
    [
        pytest.param(False, id="fixed-u"),
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                not hasattr(Target, "has_angle_bounds"),
                reason="Qiskit has no angle bounds",
            ),
            id="nonnegative-theta",
        ),
    ],
)
def test_preset_wraps_rx_for_the_physical_u_with_the_exact_turn_phase(
    angle, phi, extra_phase, bounded
):
    target = _fixed_rx_measurement_target("rx", physical=1, angle=0.3)
    parameters = [pi / 2, phi, -phi]
    if bounded:
        target.add_instruction(
            UGate(Parameter("theta"), Parameter("phi"), Parameter("lambda")),
            {(1,): None},
            angle_bounds=[(0, pi), None, None],
        )
    else:
        target.add_instruction(UGate(*parameters), {(1,): None})
    circuit = QuantumCircuit(2, 1, global_phase=0.37)
    circuit.append(RXGate(angle, label="wrapped_rotation"), [1])
    circuit.measure(1, 0)

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, layout_method="trivial"),
    )

    assert compiled.layout.final_index_layout() == [0, 1]
    pulse, readout = compiled.data
    assert pulse.qubits == readout.qubits == (compiled.qubits[1],)
    assert pulse.operation.name == "u"
    assert pulse.operation.params == parameters
    assert pulse.operation.label == "wrapped_rotation"
    assert readout.operation.name == "measure"
    assert sum(_counts_from_target_registrations(compiled, target).values()) == 8
    assert compiled.global_phase == pytest.approx(circuit.global_phase + extra_phase)
    actual = Operator.from_circuit(without_final_measurements(compiled))
    ideal = Operator(without_final_measurements(circuit))
    assert actual.data == pytest.approx(ideal.data, abs=1e-14)


def test_preset_uses_the_supported_pi_endpoint_when_wrapping_rx():
    target = _fixed_rx_measurement_target("rx", physical=1, angle=0.3)
    parameters = [pi, -pi / 2, pi / 2]
    target.add_instruction(UGate(*parameters), {(1,): None})
    circuit = QuantumCircuit(2, global_phase=0.37)
    circuit.append(RXGate(3 * pi, label="endpoint_rotation"), [1])

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, layout_method="trivial"),
    )

    (pulse,) = compiled.data
    assert pulse.qubits == (compiled.qubits[1],)
    assert pulse.operation.name == "u"
    assert pulse.operation.params == parameters
    assert pulse.operation.label == "endpoint_rotation"
    assert compiled.global_phase == pytest.approx(circuit.global_phase + pi)
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(circuit).data, abs=1e-14
    )


@pytest.mark.skipif(
    not hasattr(Target, "has_angle_bounds"), reason="Qiskit has no angle bounds"
)
@pytest.mark.parametrize(
    ("angle", "upper_bound", "supported"),
    [
        pytest.param(tau + 0.5, 0.5, True, id="preferred-angle"),
        pytest.param(tau + 0.5, nextafter(0.5, 0), True, id="reconstructed-angle"),
        pytest.param(tau + 0.5, 0.49, False, id="neither-angle-supported"),
        pytest.param(7 * pi, nextafter(pi, 0), True, id="reconstructed-phase"),
    ],
)
def test_preset_reconstructs_a_wrapped_rx_when_the_preferred_u_angle_exceeds_bounds(
    angle, upper_bound, supported
):
    target = _fixed_rx_measurement_target("rx", physical=1, angle=0.3)
    target.add_instruction(
        UGate(Parameter("theta"), Parameter("phi"), Parameter("lambda")),
        {(1,): None},
        angle_bounds=[(0, upper_bound), None, None],
    )
    source = RXGate(angle, label="bounded_rotation")
    circuit = QuantumCircuit(2, global_phase=0.37)
    circuit.append(source, [1])
    backend = SimpleNamespace(target=target)
    spec = StrategySpec(optimization_level=0, layout_method="trivial")

    if not supported:
        with pytest.raises(TranspilerError, match=r"unsupported 'rx' on \(1,\)"):
            pipeline.compile_one(circuit, backend, spec)
        return

    compiled, _ = pipeline.compile_one(circuit, backend, spec)

    (pulse,) = compiled.data
    assert pulse.qubits == (compiled.qubits[1],)
    assert pulse.operation.name == "u"
    assert pulse.operation.label == source.label
    assert target.instruction_supported(
        operation_name="u", qargs=(1,), parameters=pulse.operation.params
    )
    theta, phi, lam = pulse.operation.params
    assert (phi, lam) == (-pi / 2, pi / 2)
    if upper_bound == 0.5:
        assert theta == 0.5
    else:
        source_matrix = Operator(source).data
        reconstructed = 2 * atan2(source_matrix[1, 0].imag, -source_matrix[0, 0].real)
        assert theta == pytest.approx(reconstructed, rel=0, abs=ulp(reconstructed))
    assert compiled.global_phase == pytest.approx(circuit.global_phase + pi)
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(circuit).data, abs=1e-14
    )


@pytest.mark.skipif(
    not hasattr(Target, "has_angle_bounds"), reason="Qiskit has no angle bounds"
)
def test_preset_does_not_reconstruct_a_fixed_u_theta_with_bounded_phi():
    target = _fixed_rx_measurement_target("rx", physical=1, angle=0.3)
    angle = tau + 0.5
    theta = 2 * atan2(-sin(angle / 2), -cos(angle / 2))
    target.add_instruction(
        UGate(theta, Parameter("phi"), Parameter("lambda")),
        {(1,): None},
        angle_bounds=[None, (-pi, pi), None],
    )
    assert target.instruction_supported(
        operation_name="u", qargs=(1,), parameters=[theta, -pi / 2, pi / 2]
    )
    circuit = QuantumCircuit(2, global_phase=0.37)
    circuit.rx(angle, 1)

    with pytest.raises(TranspilerError, match=r"unsupported 'rx' on \(1,\)"):
        pipeline.compile_one(
            circuit,
            SimpleNamespace(target=target),
            StrategySpec(optimization_level=0, layout_method="trivial"),
        )


@pytest.mark.skipif(
    not hasattr(Target, "has_angle_bounds"), reason="Qiskit has no angle bounds"
)
def test_preset_uses_the_supported_pi_endpoint_of_a_reconstructed_rx():
    angle = nextafter(pi, inf)
    if 2 * atan2(-sin(angle / 2), -cos(angle / 2)) != -pi:
        pytest.skip(
            "Platform trigonometry does not round this angle to the −π endpoint"
        )
    target = _fixed_rx_measurement_target("rx", physical=1, angle=0.3)
    target.add_instruction(
        UGate(Parameter("theta"), -pi / 2, pi / 2),
        {(1,): None},
        angle_bounds=[(0, pi), None, None],
    )
    circuit = QuantumCircuit(2, global_phase=0.37)
    circuit.append(RXGate(angle, label="reconstructed_endpoint"), [1])

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, layout_method="trivial"),
    )

    (pulse,) = compiled.data
    assert pulse.qubits == (compiled.qubits[1],)
    assert pulse.operation.name == "u"
    assert pulse.operation.label == "reconstructed_endpoint"
    assert pulse.operation.params == [pi, -pi / 2, pi / 2]
    assert target.instruction_supported(
        operation_name="u", qargs=(1,), parameters=pulse.operation.params
    )
    assert compiled.global_phase == pytest.approx(circuit.global_phase)
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(circuit).data, abs=1e-14
    )


def test_preset_does_not_snap_a_wrapped_rx_to_a_nearby_fixed_u():
    target = _fixed_rx_measurement_target("rx", physical=1, angle=0.3)
    target.add_instruction(UGate(pi / 2, pi / 2, -pi / 2), {(1,): None})
    circuit = QuantumCircuit(2, global_phase=0.37)
    circuit.rx(nextafter(3 * pi / 2, inf), 1)

    with pytest.raises(TranspilerError, match=r"unsupported 'rx' on \(1,\)"):
        pipeline.compile_one(
            circuit,
            SimpleNamespace(target=target),
            StrategySpec(optimization_level=0, layout_method="trivial"),
        )


@pytest.mark.skipif(
    not hasattr(Target, "has_angle_bounds"), reason="Qiskit has no angle bounds"
)
def test_preset_preserves_the_rotation_of_a_large_rx_on_a_bounded_u():
    target = _fixed_rx_measurement_target("rx", physical=1, angle=0.3)
    target.add_instruction(
        UGate(Parameter("theta"), Parameter("phi"), Parameter("lambda")),
        {(1,): None},
        angle_bounds=[(0, pi), None, None],
    )
    circuit = QuantumCircuit(2, global_phase=0.37)
    circuit.append(RXGate(1e20, label="large_rotation"), [1])

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, layout_method="trivial"),
    )

    (pulse,) = compiled.data
    assert compiled.layout.final_index_layout() == [0, 1]
    assert pulse.qubits == (compiled.qubits[1],)
    assert pulse.operation.name == "u"
    assert pulse.operation.label == "large_rotation"
    assert target.instruction_supported(
        operation_name="u", qargs=(1,), parameters=pulse.operation.params
    )
    assert compiled.global_phase == pytest.approx(circuit.global_phase + pi)
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(circuit).data, abs=1e-14
    )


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

    (compiled,), metrics = pipeline.compile_ensemble(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, measurement_twirling=True),
    )

    assert compiled.layout is not None
    assert metrics["measurement_flip_map"] == {0: 1}
    assert metrics["measurement_flip_maps"] == [{0: 1}]
    assert [entry.operation.name for entry in compiled.data] == [
        native_name
    ] * pulse_count + ["measure"]
    for entry in compiled.data[:pulse_count]:
        assert entry.operation.params == [angle]
        assert tuple(compiled.find_bit(bit).index for bit in entry.qubits) == (0,)
    ideal = QuantumCircuit(compiled.num_qubits, global_phase=circuit.global_phase)
    assert compiled.find_bit(compiled.data[-1].qubits[0]).index == 0
    ideal.x(0)
    actual = Operator(without_final_measurements(compiled))
    assert actual.data == pytest.approx(Operator(ideal).data, abs=1e-14)

    counts = _counts_from_target_registrations(compiled, target)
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
def test_measurement_twirl_uses_native_rx_when_an_alias_conflicts(angle, pulse_count):
    target = _fixed_rx_measurement_target("rx", physical=0, angle=angle)
    if angle == pi:
        target.add_instruction(RXGate(pi / 2), {(0,): None}, name="x")
        target.add_instruction(XGate(), {(0,): None}, name="sx")
    else:
        target.add_instruction(RXGate(pi), {(0,): None}, name="sx")
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)

    compiled, metrics = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, measurement_twirling=True),
    )

    assert metrics["measurement_flip_map"] == {0: 1}
    assert [entry.operation.name for entry in compiled.data] == ["rx"] * pulse_count + [
        "measure"
    ]
    assert all(entry.operation.params == [angle] for entry in compiled.data[:-1])
    ideal = QuantumCircuit(2)
    ideal.x(0)
    unitary = Operator(without_final_measurements(compiled))
    assert unitary.data == pytest.approx(Operator(ideal).data, abs=1e-14)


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
    assert compiled.count_ops()["rx_fixed"] == pulse_count
    assert compiled.count_ops()["sx"] == 2
    for entry in compiled.data:
        operation = entry.operation
        qargs = tuple(compiled.find_bit(qubit).index for qubit in entry.qubits)
        assert target.instruction_supported(operation_name=operation.name, qargs=qargs)
        assert target.instruction_supported(
            operation_name=operation.name, qargs=qargs, parameters=operation.params
        )
    ideal = QuantumCircuit(2, global_phase=circuit.global_phase)
    ideal.x(range(2))
    actual = Operator(without_final_measurements(compiled))
    assert actual.data == pytest.approx(Operator(ideal).data, abs=1e-14)
    simulated = compiled.decompose(gates_to_decompose="rx_fixed")
    counts = BasicSimulator().run(simulated, shots=8).result().get_counts()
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


def test_measurement_twirling_ignores_a_custom_operation_named_measure():
    definition = QuantumCircuit(1, 1)
    definition.x(0)
    custom = Instruction("measure", 1, 1, [])
    custom.definition = definition
    circuit = QuantumCircuit(2, 2)
    circuit.append(custom, [0], [0])
    circuit.measure(1, 1)

    twirled, flips = apply_measurement_twirling(circuit, seed=0)

    assert twirled.data[0].operation == custom
    assert flips == {1: 1}
    simulator = BasicSimulator()
    expected = (
        simulator.run(circuit.decompose(gates_to_decompose="measure"), shots=8)
        .result()
        .get_counts()
    )
    raw = (
        simulator.run(twirled.decompose(gates_to_decompose="measure"), shots=8)
        .result()
        .get_counts()
    )
    assert apply_measurement_untwirl_counts(raw, flips) == expected == {"00": 8}


@pytest.mark.parametrize(("seed", "flips"), [(0, {0: 1}), (1, {})])
def test_measurement_twirling_preserves_native_aliases_inside_and_outside_a_loop(
    seed, flips
):
    from qiskit.circuit import ForLoopOp

    circuit = QuantumCircuit(2, 1)
    body = QuantumCircuit(1, 1)
    body.append(Reset(label="prepare").copy("loop_reset"), [0])
    body.append(Measure(label="sample").copy("loop_readout"), [0], [0])
    circuit.append(
        ForLoopOp(range(2), None, body, label="readout loop"), [1], [0], copy=False
    )
    circuit.append(Reset(label="clear").copy("terminal_reset"), [1])
    circuit.append(Measure(label="finish").copy("terminal_readout"), [1], [0])
    assert [
        entry.operation.name for entry in circuit.data[0].operation.blocks[0].data
    ] == ["loop_reset", "loop_readout"]

    twirled, actual_flips = apply_measurement_twirling(circuit, seed=seed)

    assert actual_flips == flips
    # The named operations also need to retain their names on subsequent copies.
    twirled = twirled.copy()
    loop = twirled.data[0]
    assert loop.operation.label == "readout loop"
    assert loop.qubits == (twirled.qubits[1],)
    assert loop.clbits == (twirled.clbits[0],)
    (body,) = loop.operation.blocks
    assert [(entry.operation.name, entry.operation.label) for entry in body.data] == [
        ("loop_reset", "prepare"),
        ("loop_readout", "sample"),
    ]
    assert [entry.operation.name for entry in twirled.data[1:]] == (
        ["terminal_reset", "x", "terminal_readout"]
        if flips
        else ["terminal_reset", "terminal_readout"]
    )
    assert twirled.data[-1].clbits == (twirled.clbits[0],)


def test_noop_measurement_twirl_preserves_timing_of_authored_native_aliases():
    circuit = QuantumCircuit(1, 1)
    circuit.append(Reset().to_mutable().copy("vendor_reset"), [0])
    circuit.append(Measure().to_mutable().copy("vendor_readout"), [0], [0])
    circuit._op_start_times = [0, 4]
    circuit._duration = 12
    circuit._unit = "dt"
    circuit._clbit_write_latency = 2

    twirled, flips = apply_measurement_twirling(circuit, seed=1)

    assert flips == {}
    assert [entry.operation.name for entry in twirled.data] == [
        "vendor_reset",
        "vendor_readout",
    ]
    assert twirled.op_start_times == [0, 4]
    assert twirled._duration == 12
    assert twirled._unit == "dt"
    assert twirled._clbit_write_latency == 2


def test_global_target_calibration_prices_every_qubit():
    target = Target(num_qubits=2)
    target.add_instruction(XGate(), {None: InstructionProperties(error=0.3)})
    qc = QuantumCircuit(2)
    qc.x(0)
    qc.x(1)
    assert estimate_circuit_error(SimpleNamespace(target=target), qc) == pytest.approx(
        1 - 0.7**2
    )


def test_compiled_error_prices_a_custom_gate_named_measure_as_a_gate():
    definition = QuantumCircuit(1, name="measure")
    definition.x(0)
    gate = definition.to_gate()
    target = Target(num_qubits=1)
    target.add_instruction(gate, {(0,): None})
    backend = SimpleNamespace(target=target)
    circuit = QuantumCircuit(1)
    circuit.append(gate, [0])

    compiled, metrics = pipeline.compile_one(
        circuit, backend, StrategySpec(optimization_level=0)
    )

    assert Operator.from_circuit(compiled).equiv(Operator(definition))
    assert estimate_circuit_error(backend, circuit) == pytest.approx(0.001)
    assert metrics["estimated_error"] == pytest.approx(0.001)


def test_readout_requires_a_measure_registration_with_measurement_semantics():
    definition = QuantumCircuit(1, name="measure")
    definition.x(0)
    target = Target(num_qubits=1)
    target.add_instruction(
        definition.to_gate(), {(0,): InstructionProperties(error=0.33)}
    )
    backend = SimpleNamespace(target=target)
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)

    assert estimate_circuit_error(backend, circuit) == pytest.approx(0.02)
    assert noise_aware_initial_layout(backend, circuit) is None


@pytest.mark.parametrize(
    ("calibrated", "legacy_gate", "legacy_readout", "expected"),
    [
        (0.27, 0.11, 0.15, 0.27),
        (None, 0.11, 0.15, 0.11),
        (None, None, 0.15, 0.15),
        (None, None, None, 0.02),
    ],
)
def test_renamed_measurement_uses_readout_error_fallbacks(
    calibrated, legacy_gate, legacy_readout, expected
):
    target = Target(num_qubits=2)
    target.add_instruction(Measure(), {(1,): InstructionProperties(error=0.5)})
    pulse = Measure().to_mutable().copy("native_measure")
    target.add_instruction(pulse, {(1,): InstructionProperties(error=calibrated)})
    properties = SimpleNamespace(
        gate_error=lambda gate, qubits: legacy_gate,
        qubits=[[], [SimpleNamespace(name="readout_error", value=legacy_readout)]],
    )
    backend = SimpleNamespace(target=target, properties=lambda: properties)
    circuit = QuantumCircuit(2, 1)
    circuit.append(pulse, [1], [0])

    assert estimate_circuit_error(backend, circuit) == pytest.approx(expected)


@pytest.mark.parametrize("has_canonical", [False, True])
def test_noise_aware_layout_prices_the_selected_named_readout(has_canonical):
    target = Target(num_qubits=2)
    target.add_instruction(
        Measure(),
        {(0,): InstructionProperties(error=0.35)},
        name="measure" if has_canonical else "vendor_a",
    )
    # The compiler would select the canonical or earlier alias on wire 0.
    target.add_instruction(
        Measure(), {(0,): InstructionProperties(error=0.001)}, name="vendor_z"
    )
    target.add_instruction(
        Measure(), {(1,): InstructionProperties(error=0.02)}, name="vendor_b"
    )
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)

    compiled, metrics = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, layout_method=pipeline.NOISE_AWARE_LAYOUT),
    )

    (readout,) = compiled.data
    assert compiled.layout.final_index_layout() == [1]
    assert readout.operation.name == "vendor_b"
    assert readout.clbits == (compiled.clbits[0],)
    assert metrics["estimated_error"] == pytest.approx(0.02)


@pytest.mark.parametrize("name", ["measure", "reset"])
def test_noise_aware_layout_places_nonmeasurement_gates_by_their_implementation(name):
    definition = QuantumCircuit(1, name=name)
    definition.x(0)
    target = Target(
        num_qubits=2,
        qubit_properties=[QubitProperties(t1=40e-6), QubitProperties(t1=80e-6)],
    )
    target.add_instruction(XGate(), {(0,): None, (1,): None})
    target.add_instruction(Measure() if name == "measure" else Reset(), {(0,): None})
    circuit = QuantumCircuit(1)
    circuit.append(definition.to_gate(), [0])

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, layout_method=pipeline.NOISE_AWARE_LAYOUT),
    )

    assert compiled.layout.final_index_layout() == [1]
    (entry,) = compiled.data
    assert isinstance(entry.operation, XGate)
    assert entry.qubits == (compiled.qubits[1],)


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


@pytest.mark.parametrize(
    ("matrix_phase", "qubits", "expected"),
    [(1, (1, 0), 0.27), (1j, (1, 0), 0.01), (1, (0, 1), 0.01)],
    ids=["exact", "different-global-phase", "reversed-operands"],
)
def test_estimated_error_matches_the_exact_fixed_unitary_matrix(
    matrix_phase, qubits, expected
):
    target = Target(num_qubits=2)
    target.add_instruction(
        UnitaryGate(CXGate()), {(1, 0): InstructionProperties(error=0.27)}
    )
    circuit = QuantumCircuit(2)
    circuit.append(UnitaryGate(matrix_phase * CXGate().to_matrix()), qubits)

    assert estimate_circuit_error(
        SimpleNamespace(target=target), circuit
    ) == pytest.approx(expected)


@pytest.mark.parametrize("level", [0, 3])
@pytest.mark.parametrize("registration", ["unitary", "vendor_unitary"])
def test_native_unitary_compiles_and_uses_its_calibration(level, registration):
    target = Target(num_qubits=2)
    target.add_instruction(
        UnitaryGate(RXGate(0.37)).copy(registration),
        {(1,): InstructionProperties(error=0.23)},
    )
    circuit = QuantumCircuit(2)
    circuit.append(UnitaryGate(RXGate(0.37)).copy(registration), [1])

    compiled, metrics = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=level, layout_method="trivial"),
    )

    (entry,) = compiled.data
    assert isinstance(entry.operation, UnitaryGate)
    assert entry.operation.name == registration
    assert entry.qubits == (compiled.qubits[1],)
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(circuit).data, abs=1e-14
    )
    assert metrics["estimated_error"] == pytest.approx(0.23)


@pytest.mark.parametrize("level", [0, 3])
@pytest.mark.parametrize("scheduled", [False, True])
@pytest.mark.parametrize("untimed_name", [None, "unitary", "another_matrix_pulse"])
def test_native_unitary_alias_preserves_the_timed_physical_pulse(
    level, scheduled, untimed_name
):
    target = Target(num_qubits=2, dt=1e-9)
    target.add_instruction(
        UnitaryGate(RXGate(0.37), label="target"),
        {(1,): InstructionProperties(duration=16e-9, error=0.23)},
        name="matrix_pulse",
    )
    if untimed_name is not None:
        target.add_instruction(
            UnitaryGate(RXGate(0.37)), {(1,): None}, name=untimed_name
        )
    target.add_instruction(
        Measure(), {(1,): InstructionProperties(duration=7e-9, error=0)}
    )
    target.add_instruction(Delay(Parameter("duration")), {(0,): None, (1,): None})
    backend = (
        _AlapScheduledBackend(target) if scheduled else SimpleNamespace(target=target)
    )
    circuit = QuantumCircuit(2, 1, global_phase=0.42)
    circuit.append(UnitaryGate(RXGate(0.37), label="caller"), [1])
    circuit.measure(1, 0)

    compiled, metrics = pipeline.compile_one(
        circuit,
        backend,
        StrategySpec(optimization_level=level, layout_method="trivial"),
    )

    pulse, readout = [
        entry for entry in compiled.data if not isinstance(entry.operation, Delay)
    ]
    expected_name = untimed_name if untimed_name and not scheduled else "matrix_pulse"
    assert type(pulse.operation) is UnitaryGate
    assert pulse.operation.name == expected_name
    assert pulse.operation.label == "caller"
    assert pulse.qubits == readout.qubits == (compiled.qubits[1],)
    assert readout.clbits == (compiled.clbits[0],)
    assert compiled.global_phase == pytest.approx(circuit.global_phase)
    assert Operator(pulse.operation).data == pytest.approx(RXGate(0.37).to_matrix())
    assert metrics["estimated_error"] == pytest.approx(
        0.23 if expected_name == "matrix_pulse" else 0.001
    )
    if scheduled:
        starts = [
            start
            for entry, start in zip(compiled.data, compiled.op_start_times, strict=True)
            if not isinstance(entry.operation, Delay)
        ]
        assert starts == [0, 16]
        assert compiled._duration == 23


@pytest.mark.parametrize(
    "gate_kind", ["linear", "permutation", "isometry", "hamiltonian", "controlled"]
)
@pytest.mark.parametrize(
    ("scheduled", "untimed"),
    [
        (False, None),
        (True, None),
        (True, "canonical"),
        (True, "alias"),
        (False, "conflict"),
    ],
)
def test_native_array_alias_preserves_the_typed_physical_pulse(
    gate_kind, scheduled, untimed
):
    from qiskit.circuit.library import Isometry

    make_gate = {
        "linear": lambda: LinearFunction([[1, 0], [1, 1]]),
        "permutation": lambda: PermutationGate([1, 0]),
        "isometry": lambda: Isometry([0, 1], 1, 0),
        "hamiltonian": lambda: HamiltonianGate(XGate().to_matrix(), 0.25),
        "controlled": lambda: UnitaryGate(RYGate(0.37)).control(1, annotated=False),
    }[gate_kind]
    gate = make_gate()
    wires = tuple(range(gate.num_qubits, 0, -1))
    target = Target(num_qubits=gate.num_qubits + 1, dt=1e-9)
    target.add_instruction(
        gate,
        {wires: InstructionProperties(duration=16e-9, error=0.23)},
        name="matrix_pulse",
    )
    if untimed == "conflict":
        other_gate = ZGate() if gate.num_qubits == 1 else CZGate()
        target.add_instruction(other_gate, {wires: None}, name=gate.name)
    elif untimed is not None:
        name = gate.name if untimed == "canonical" else "another_matrix_pulse"
        target.add_instruction(make_gate(), {wires: None}, name=name)
    target.add_instruction(
        Measure(),
        {(wire,): InstructionProperties(duration=7e-9, error=0) for wire in wires},
    )
    target.add_instruction(Delay(Parameter("duration")))
    backend = (
        _AlapScheduledBackend(target) if scheduled else SimpleNamespace(target=target)
    )
    circuit = QuantumCircuit(target.num_qubits, gate.num_qubits, global_phase=0.42)
    source = make_gate()
    source.label = "caller"
    circuit.append(source, wires)
    circuit.measure(wires, range(gate.num_qubits))

    compiled, metrics = pipeline.compile_one(
        circuit, backend, StrategySpec(optimization_level=0, layout_method="trivial")
    )

    (pulse,) = [
        entry
        for entry in compiled.data
        if not isinstance(entry.operation, (Delay, Measure))
    ]
    assert type(pulse.operation) is type(gate)
    assert pulse.operation.name == "matrix_pulse"
    assert pulse.operation.label == "caller"
    assert pulse.qubits == tuple(compiled.qubits[wire] for wire in wires)
    assert Operator(pulse.operation).data == pytest.approx(
        Operator(source).data, abs=1e-14
    )
    assert compiled.global_phase == pytest.approx(circuit.global_phase)
    assert metrics["estimated_error"] == pytest.approx(0.23)
    if scheduled:
        starts = [
            start
            for entry, start in zip(compiled.data, compiled.op_start_times, strict=True)
            if not isinstance(entry.operation, Delay)
        ]
        assert starts == [0, *([16] * gate.num_qubits)]
        assert compiled._duration == 23


@pytest.mark.parametrize("level", [0, 3])
@pytest.mark.parametrize("control_state", [0, 1])
def test_native_controlled_unitary_compiles_and_uses_its_calibration(
    level, control_state
):
    target = Target(num_qubits=2)
    target.add_instruction(
        UnitaryGate(RYGate(0.37)).control(1, ctrl_state=control_state, annotated=False),
        {(0, 1): InstructionProperties(error=0.23)},
    )
    circuit = QuantumCircuit(2)
    circuit.append(
        UnitaryGate(RYGate(0.37)).control(1, ctrl_state=control_state, annotated=False),
        [0, 1],
    )

    compiled, metrics = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=level, layout_method="trivial"),
    )

    (entry,) = compiled.data
    assert type(entry.operation) is ControlledGate
    assert entry.operation.ctrl_state == control_state
    assert entry.qubits == tuple(compiled.qubits)
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(circuit).data, abs=1e-14
    )
    assert metrics["estimated_error"] == pytest.approx(0.23)


@pytest.mark.parametrize(
    "mismatch", ["control-state", "base-matrix", "definition", "operands"]
)
def test_native_controlled_unitary_rejects_mismatched_calibrations(mismatch):
    target = Target(num_qubits=2)
    target.add_instruction(
        UnitaryGate(RYGate(0.37)).control(1, annotated=False),
        {(0, 1): InstructionProperties(error=0.23)},
    )
    angle = 0.38 if mismatch == "base-matrix" else 0.37
    control_state = 0 if mismatch == "control-state" else 1
    gate = UnitaryGate(RYGate(angle)).control(
        1, ctrl_state=control_state, annotated=False
    )
    if mismatch == "definition":
        definition = QuantumCircuit(2)
        definition.x(1)
        gate.definition = definition
    circuit = QuantumCircuit(2)
    circuit.append(gate, [1, 0] if mismatch == "operands" else [0, 1])

    assert estimate_circuit_error(
        SimpleNamespace(target=target), circuit
    ) == pytest.approx(0.01)


@pytest.mark.parametrize("gate_class", [LinearFunction, PermutationGate])
@pytest.mark.parametrize(
    ("registration", "level"),
    [(None, 0), ("vendor_reversible", 0), ("vendor_reversible", 3)],
)
def test_native_linear_and_permutation_gates_compile(gate_class, registration, level):
    if gate_class is LinearFunction:
        registered = LinearFunction([[1, 0], [1, 1]])
        definition = QuantumCircuit(2)
        definition.cx(0, 1)
        source = LinearFunction(definition)
    else:
        registered = PermutationGate([1, 0])
        source = PermutationGate([1, 0])
    name = registration or registered.name
    target = Target(num_qubits=2)
    target.add_instruction(
        registered.copy(name), {(0, 1): InstructionProperties(error=0.23)}
    )
    circuit = QuantumCircuit(2)
    circuit.append(source.copy(name), [0, 1])

    compiled, metrics = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=level, layout_method="trivial"),
    )

    (entry,) = compiled.data
    assert type(entry.operation) is gate_class
    assert entry.operation.name == name
    assert entry.qubits == tuple(compiled.qubits)
    assert Operator.from_circuit(compiled).data == pytest.approx(Operator(circuit).data)
    assert metrics["estimated_error"] == pytest.approx(0.23)


def test_native_permutation_rejects_calibration_for_different_pattern():
    target = Target(num_qubits=2)
    target.add_instruction(
        PermutationGate([1, 0]), {(0, 1): InstructionProperties(error=0.23)}
    )
    circuit = QuantumCircuit(2)
    circuit.append(PermutationGate([0, 1]), [0, 1])

    assert estimate_circuit_error(
        SimpleNamespace(target=target), circuit
    ) == pytest.approx(0.01)


@pytest.mark.parametrize("level", [0, 3])
@pytest.mark.parametrize("registration", ["isometry", "vendor_iso"])
def test_native_isometry_compiles_and_uses_its_calibration(level, registration):
    from qiskit.circuit.library import Isometry

    target = Target(num_qubits=2)
    target.add_instruction(
        Isometry([0, 1], 1, 0).copy(registration),
        {(1, 0): InstructionProperties(error=0.23)},
    )
    backend = SimpleNamespace(target=target)
    circuit = QuantumCircuit(2)
    circuit.append(Isometry([0, 1], 1, 0).copy(registration), [1, 0])

    compiled, metrics = pipeline.compile_one(
        circuit,
        backend,
        StrategySpec(optimization_level=level, layout_method="trivial"),
    )

    (entry,) = compiled.data
    assert isinstance(entry.operation, Isometry)
    assert entry.operation.name == registration
    assert entry.qubits == (compiled.qubits[1], compiled.qubits[0])
    assert entry.operation.num_ancillas_zero == 1
    assert entry.operation.num_ancillas_dirty == 0
    assert entry.operation.params[0] == pytest.approx(
        circuit.data[0].operation.params[0]
    )
    assert metrics["estimated_error"] == pytest.approx(0.23)


@pytest.mark.parametrize("mismatch", ["matrix", "ancillas", "wires"])
def test_isometry_calibration_requires_a_matching_matrix_ancillas_and_wires(mismatch):
    from qiskit.circuit.library import Isometry

    target = Target(num_qubits=2)
    target.add_instruction(
        Isometry([0, 1], 1, 0), {(1, 0): InstructionProperties(error=0.23)}
    )
    circuit = QuantumCircuit(2)
    matrix = [1, 0] if mismatch == "matrix" else [0, 1]
    ancillas = (0, 1) if mismatch == "ancillas" else (1, 0)
    wires = [0, 1] if mismatch == "wires" else [1, 0]
    circuit.append(Isometry(matrix, *ancillas), wires)

    assert estimate_circuit_error(SimpleNamespace(target=target), circuit) == (
        pytest.approx(0.01)
    )


@pytest.mark.parametrize(
    "registered_time", [0.37, Parameter("time")], ids=["fixed", "parameterized"]
)
@pytest.mark.parametrize("level", [0, 3])
@pytest.mark.parametrize("registration", ["hamiltonian", "vendor_evolve"])
def test_native_hamiltonian_compiles_and_uses_its_calibration(
    registered_time, level, registration
):
    target = Target(num_qubits=2)
    target.add_instruction(
        HamiltonianGate(XGate(), registered_time).copy(registration),
        {(1,): InstructionProperties(error=0.23)},
    )
    backend = SimpleNamespace(target=target)
    circuit = QuantumCircuit(2, global_phase=0.27)
    operation = HamiltonianGate(XGate(), 0.37, label="native evolution").copy(
        registration
    )
    circuit.append(operation, [1])

    compiled, metrics = pipeline.compile_one(
        circuit,
        backend,
        StrategySpec(optimization_level=level, layout_method="trivial"),
    )

    (entry,) = compiled.data
    assert isinstance(entry.operation, HamiltonianGate)
    assert entry.operation.name == registration
    assert entry.operation.label == operation.label
    assert entry.qubits == (compiled.qubits[1],)
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(circuit).data, abs=1e-14
    )
    assert estimate_circuit_error(backend, circuit) == pytest.approx(0.23)
    assert metrics["estimated_error"] == pytest.approx(0.23)


@pytest.mark.parametrize(
    ("generator", "time", "wire"),
    [(ZGate(), 0.37, 1), (XGate(), 0.41, 1), (XGate(), 0.37, 0)],
    ids=["matrix", "time", "wire"],
)
def test_hamiltonian_calibration_requires_a_matching_matrix_time_and_wire(
    generator, time, wire
):
    target = Target(num_qubits=2)
    target.add_instruction(
        HamiltonianGate(XGate(), 0.37),
        {(1,): InstructionProperties(error=0.23)},
    )
    circuit = QuantumCircuit(2)
    circuit.append(HamiltonianGate(generator, time), [wire])

    assert estimate_circuit_error(SimpleNamespace(target=target), circuit) == (
        pytest.approx(0.001)
    )


@pytest.mark.skipif(
    not hasattr(Target, "gate_has_angle_bounds"), reason="Target has no angle bounds"
)
@pytest.mark.parametrize("level", [0, 3])
@pytest.mark.parametrize("registration", ["hamiltonian", "vendor_evolve"])
def test_hamiltonian_calibration_respects_a_bound_on_evolution_time(
    level, registration
):
    target = Target(num_qubits=1)
    target.add_instruction(
        HamiltonianGate(XGate(), Parameter("time")).copy(registration),
        {(0,): InstructionProperties(error=0.23)},
        angle_bounds=[None, (0.0, 0.5)],
    )
    backend = SimpleNamespace(target=target)
    within = QuantumCircuit(1)
    within.append(HamiltonianGate(XGate(), 0.37).copy(registration), [0])
    outside = QuantumCircuit(1)
    outside.append(HamiltonianGate(XGate(), 0.7).copy(registration), [0])

    assert estimate_circuit_error(backend, within) == pytest.approx(0.23)
    assert estimate_circuit_error(backend, outside) == pytest.approx(0.001)
    spec = StrategySpec(optimization_level=level, layout_method="trivial")
    compiled, metrics = pipeline.compile_one(within, backend, spec)
    assert isinstance(compiled.data[0].operation, HamiltonianGate)
    assert compiled.data[0].operation.name == registration
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(within).data, abs=1e-14
    )
    assert metrics["estimated_error"] == pytest.approx(0.23)
    with pytest.raises(TranspilerError, match=f"unsupported '{registration}'"):
        pipeline.compile_one(outside, backend, spec)


@pytest.mark.skipif(
    not hasattr(Target, "gate_has_angle_bounds"), reason="Target has no angle bounds"
)
def test_bounded_hamiltonian_preserves_wrapping_other_gate_angles(monkeypatch):
    from qiskit.circuit import Qubit
    from qiskit.dagcircuit import DAGCircuit
    from qiskit.transpiler import WrapAngleRegistry
    from qiskit.transpiler.passes import WrapAngles

    test_registry = WrapAngleRegistry()

    def wrap_rz(angles, _qubits):
        result = DAGCircuit()
        result.add_qubits([Qubit()])
        result.apply_operation_back(RZGate(angles[0] - tau), result.qubits)
        result.global_phase = pi
        return result

    test_registry.add_wrapper("rz", wrap_rz)
    initialize = WrapAngles.__init__

    def with_registry(task, target, registry=None):
        initialize(task, target, test_registry if registry is None else registry)

    monkeypatch.setattr(WrapAngles, "__init__", with_registry)
    target = Target(num_qubits=1)
    target.add_instruction(
        HamiltonianGate(XGate(), Parameter("time")),
        {(0,): None},
        angle_bounds=[None, (0.0, 0.5)],
    )
    target.add_instruction(
        RZGate(Parameter("angle")), {(0,): None}, angle_bounds=[(-pi, pi)]
    )
    circuit = QuantumCircuit(1, global_phase=0.23)
    circuit.append(HamiltonianGate(XGate(), 0.37, label="native evolution"), [0])
    circuit.rz(tau + 0.25, 0)

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, layout_method="trivial"),
    )

    native, rotation = [entry.operation for entry in compiled.data]
    assert isinstance(native, HamiltonianGate)
    assert native.label == "native evolution"
    assert rotation.params == pytest.approx([0.25])
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(circuit).data, abs=1e-14
    )


@pytest.mark.parametrize(
    ("factory", "parameters"),
    [
        pytest.param(DiagonalGate, [1, 1j, -1, -1j], id="diagonal"),
        pytest.param(UCRXGate, [0.2, 0.43], id="ucrx"),
        pytest.param(UCRYGate, [0.2, 0.43], id="ucry"),
        pytest.param(UCRZGate, [0.2, 0.43], id="ucrz"),
    ],
)
@pytest.mark.parametrize(
    ("level", "materialized"), [(0, False), (3, True)], ids=["fresh", "cached"]
)
def test_preset_preserves_a_native_gate_with_an_anonymous_definition(
    factory, parameters, level, materialized
):
    registered = factory(parameters)
    operation = factory(parameters)
    operation.label = "native calibrated rotation"
    if materialized:
        assert registered.definition is not None
        assert operation.definition is not None
    target = Target(num_qubits=2)
    target.add_instruction(registered, {(1, 0): InstructionProperties(error=0.23)})
    backend = SimpleNamespace(target=target)
    circuit = QuantumCircuit(2, global_phase=0.27)
    circuit.append(operation, [1, 0])

    compiled, metrics = pipeline.compile_one(
        circuit,
        backend,
        StrategySpec(optimization_level=level, layout_method="trivial"),
    )

    (entry,) = compiled.data
    assert type(entry.operation) is factory
    assert entry.operation.label == operation.label
    assert entry.qubits == tuple(reversed(compiled.qubits))
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(circuit).data, abs=1e-14
    )
    assert estimate_circuit_error(backend, circuit) == pytest.approx(0.23)
    assert metrics["estimated_error"] == pytest.approx(0.23)


def test_preset_does_not_dispatch_a_diagonal_gate_with_a_replaced_definition():
    values = [1, 1j, -1, -1j]
    target = Target(num_qubits=2)
    target.add_instruction(
        DiagonalGate(values), {(0, 1): InstructionProperties(error=0.23)}
    )
    target.add_instruction(XGate(), {(1,): InstructionProperties(error=0.04)})
    backend = SimpleNamespace(target=target)
    operation = DiagonalGate(values)
    definition = QuantumCircuit(2)
    definition.x(1)
    operation.definition = definition
    circuit = QuantumCircuit(2, global_phase=0.27)
    circuit.append(operation, [0, 1])

    compiled, metrics = pipeline.compile_one(
        circuit, backend, StrategySpec(optimization_level=0, layout_method="trivial")
    )

    (entry,) = compiled.data
    assert isinstance(entry.operation, XGate)
    assert entry.qubits == (compiled.qubits[1],)
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(circuit).data, abs=1e-14
    )
    assert estimate_circuit_error(backend, circuit) == pytest.approx(0.01)
    assert metrics["estimated_error"] == pytest.approx(0.04)


@pytest.mark.parametrize("gate_type", [RXGate, RZGate])
@pytest.mark.parametrize("nested", [False, True])
def test_estimated_error_prices_the_emitted_registration(gate_type, nested):
    from qiskit.circuit import ForLoopOp

    gate = gate_type(0.23)
    target = Target(num_qubits=1)
    target.add_instruction(
        gate_type(Parameter("angle")), {(0,): InstructionProperties(error=0.42)}
    )
    target.add_instruction(
        gate, {(0,): InstructionProperties(error=0.017)}, name="calibrated"
    )
    circuit = QuantumCircuit(1)
    if nested:
        target.add_instruction(ForLoopOp, name="for_loop")
        with circuit.for_loop(range(2)):
            circuit.append(gate, [0])
    else:
        circuit.append(gate, [0])
    backend = SimpleNamespace(target=target)

    compiled, metrics = pipeline.compile_one(
        circuit, backend, StrategySpec(optimization_level=0)
    )

    block = compiled.data[0].operation.blocks[0] if nested else compiled
    assert block.data[0].operation.name == gate.name
    expected = 1 - (1 - 0.42) ** (2 if nested else 1)
    assert metrics["estimated_error"] == pytest.approx(expected)
    assert estimate_circuit_error(backend, compiled) == pytest.approx(expected)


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


@pytest.mark.parametrize(
    ("kind", "runs_x"),
    [
        ("if_false", False),
        ("if_true", True),
        ("else", True),
        ("while_false", False),
        ("switch_case", True),
        ("switch_default", True),
        ("switch_unmatched", False),
    ],
)
def test_compile_metrics_price_only_the_chosen_literal_control_flow(kind, runs_x):
    from qiskit.circuit import SwitchCaseOp, WhileLoopOp
    from qiskit.circuit.classical import expr, types
    from qiskit.circuit.controlflow import CASE_DEFAULT

    target = Target(num_qubits=2)
    target.add_instruction(
        XGate(), {(0,): None, (1,): InstructionProperties(error=0.1)}
    )
    target.add_instruction(CXGate(), {(0, 1): InstructionProperties(error=0.8)})
    target.add_instruction(IfElseOp, name="if_else")
    target.add_instruction(WhileLoopOp, name="while_loop")
    target.add_instruction(SwitchCaseOp, name="switch_case")
    backend = SimpleNamespace(target=target)
    circuit = QuantumCircuit(2)
    circuit.x(0)
    circuit.x(0)
    expected = circuit.copy()

    expensive = QuantumCircuit(2)
    expensive.cx(0, 1)
    cheap = QuantumCircuit(2)
    cheap.x(1)
    if kind == "if_false":
        circuit.if_test(expr.lift(False), expensive, circuit.qubits, [])
    elif kind == "if_true":
        circuit.if_else(expr.lift(True), cheap, expensive, circuit.qubits, [])
    elif kind == "else":
        circuit.if_else(expr.lift(False), expensive, cheap, circuit.qubits, [])
    elif kind == "while_false":
        circuit.while_loop(expr.lift(False), expensive, circuit.qubits, [])
    else:
        cases = [(0, expensive)]
        if kind != "switch_unmatched":
            cases.append((CASE_DEFAULT if kind == "switch_default" else 1, cheap))
        circuit.append(SwitchCaseOp(expr.lift(1, types.Uint(2)), cases), circuit.qubits)

    if runs_x:
        expected.x(1)
    circuit.x(1)
    expected.x(1)
    compiled, metrics = pipeline.compile_one(
        circuit, backend, StrategySpec(optimization_level=0, layout_method="trivial")
    )

    assert any(getattr(entry.operation, "blocks", ()) for entry in compiled.data)
    expected_metrics = extract_circuit_metrics(expected)
    assert extract_circuit_metrics(compiled) == expected_metrics
    for key in ("depth", "size", "two_qubit_ops"):
        assert metrics[key] == expected_metrics[key]
    assert metrics["estimated_error"] == pytest.approx(
        estimate_circuit_error(backend, expected)
    )
    assert _logical_interactions(circuit, 2)[1] == {}


@pytest.mark.parametrize("condition", [True, False])
def test_literal_branch_jumps_only_change_loop_count_when_reachable(condition):
    from qiskit.circuit.classical import expr

    circuit = QuantumCircuit(2)
    with circuit.for_loop(range(3)):
        circuit.cx(0, 1)
        with circuit.if_test(expr.lift(condition)):
            circuit.break_loop()
    count = 1 if condition else 3

    assert extract_circuit_metrics(circuit)["two_qubit_ops"] == count
    assert _logical_interactions(circuit, 2)[1] == {(0, 1): float(count)}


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


@pytest.mark.parametrize(
    ("unit", "legacy_t1", "legacy_t2"),
    [("us", 30, 25), ("μs", 30, 25), ("ns", 30_000, 25_000)],
)
def test_noise_aware_compile_compares_target_and_legacy_coherence_units(
    unit, legacy_t1, legacy_t2
):
    from qiskit.providers import QubitProperties

    target = Target(
        num_qubits=2,
        qubit_properties=[
            QubitProperties(t1=120e-6, t2=100e-6),
            QubitProperties(),
        ],
    )
    readout = InstructionProperties(error=0.02)
    target.add_instruction(Measure(), {(0,): readout, (1,): readout})
    calibration = SimpleNamespace(
        qubits=[
            [],
            [
                SimpleNamespace(name="T1", value=legacy_t1, unit=unit),
                SimpleNamespace(name="T2", value=legacy_t2, unit=unit),
            ],
        ],
    )
    backend = SimpleNamespace(target=target, properties=lambda: calibration)
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)

    compiled, _ = pipeline.compile_one(
        circuit,
        backend,
        StrategySpec(optimization_level=0, layout_method=pipeline.NOISE_AWARE_LAYOUT),
    )

    assert compiled.layout.final_index_layout() == [0]
    assert compiled.data[0].qubits == (compiled.qubits[0],)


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


def test_noise_aware_layout_prices_the_repeated_directed_gate_in_a_remapped_loop():
    from qiskit.circuit import ForLoopOp

    target = Target(num_qubits=2)
    target.add_instruction(
        CXGate(),
        {
            (0, 1): InstructionProperties(error=0.2),
            (1, 0): InstructionProperties(error=0.01),
        },
    )
    target.add_instruction(ForLoopOp, name="for_loop")
    body = QuantumCircuit(2)
    body.cx(1, 0)
    circuit = QuantumCircuit(2)
    circuit.for_loop(range(3), None, body, [1, 0], [])
    circuit.cx(1, 0)

    compiled, metrics = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, layout_method=pipeline.NOISE_AWARE_LAYOUT),
    )

    assert compiled.layout.initial_index_layout() == [1, 0]
    loop, direct = compiled.data
    child = loop.operation.blocks[0]
    outer = tuple(compiled.find_bit(bit).index for bit in loop.qubits)
    assert tuple(outer[child.find_bit(bit).index] for bit in child.data[0].qubits) == (
        1,
        0,
    )
    assert tuple(compiled.find_bit(bit).index for bit in direct.qubits) == (0, 1)
    assert metrics["two_qubit_ops"] == 4
    assert metrics["estimated_error"] == pytest.approx(1 - 0.8 * 0.99**3)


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
    state = Statevector.from_instruction(without_final_measurements(compiled))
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


@pytest.mark.parametrize(
    "calibration",
    [None, InstructionProperties(duration=32e-9)],
    ids=["uncharacterized", "duration-only"],
)
def test_noise_aware_routing_keeps_an_uncalibrated_native_pulse(calibration):
    target = Target(num_qubits=3, dt=1e-9)
    healthy = InstructionProperties(error=0.01)
    broken = InstructionProperties(error=1.0)
    target.add_instruction(CXGate(), {(0, 1): healthy, (0, 2): broken, (2, 0): broken})
    target.add_instruction(iSwapGate(), {(0, 2): calibration})
    backend = SimpleNamespace(target=target)
    circuit = QuantumCircuit(2, global_phase=0.37)
    circuit.iswap(0, 1)

    filtered = target_without_broken_couplers(backend)
    assert filtered["cx"] == {(0, 1): healthy}
    assert filtered["iswap"] == {(0, 2): calibration}
    assert target["cx"] == {(0, 1): healthy, (0, 2): broken, (2, 0): broken}

    compiled, metrics = pipeline.compile_one(
        circuit,
        backend,
        StrategySpec(
            optimization_level=0,
            layout_method=pipeline.NOISE_AWARE_LAYOUT,
            routing_method="none",
            seed_transpiler=7,
        ),
    )

    (pulse,) = compiled.data
    assert pulse.operation.name == "iswap"
    assert tuple(compiled.find_bit(bit).index for bit in pulse.qubits) == (0, 2)
    ideal = QuantumCircuit(3, global_phase=circuit.global_phase)
    ideal.iswap(0, 1)
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(ideal).data, abs=1e-14
    )
    assert metrics["estimated_error"] == pytest.approx(0.01)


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


@pytest.mark.parametrize("layout_method", ["trivial", pipeline.NOISE_AWARE_LAYOUT])
@pytest.mark.parametrize("scheduled", [False, True])
def test_compile_uses_named_only_reset_and_measure_calibrations(
    layout_method, scheduled
):
    target = Target(num_qubits=3, dt=1e-9)
    target.add_instruction(
        XGate(), {(2,): InstructionProperties(duration=4e-9, error=0)}
    )
    target.add_instruction(
        Reset().to_mutable().copy("vendor_reset"),
        {(2,): InstructionProperties(duration=8e-9, error=0.11)},
    )
    target.add_instruction(
        Measure(),
        {(2,): InstructionProperties(duration=7e-9, error=0.19)},
        name="vendor_readout",
    )
    target.add_instruction(Delay(Parameter("duration")))
    backend = (
        _AlapScheduledBackend(target) if scheduled else SimpleNamespace(target=target)
    )
    physical_input = layout_method == "trivial"
    circuit = QuantumCircuit(3 if physical_input else 1, 1)
    wire = 2 if physical_input else 0
    circuit.x(wire)
    circuit.append(Reset(label="prepare"), [wire])
    circuit.append(Measure(label="sample"), [wire], [0])

    compiled, metrics = pipeline.compile_one(
        circuit,
        backend,
        StrategySpec(optimization_level=0, layout_method=layout_method),
    )

    _, reset, measurement = [
        entry for entry in compiled.data if not isinstance(entry.operation, Delay)
    ]
    assert isinstance(reset.operation, Reset)
    assert reset.operation.name == "vendor_reset"
    assert reset.operation.label == "prepare"
    assert isinstance(measurement.operation, Measure)
    assert measurement.operation.name == "vendor_readout"
    assert measurement.operation.label == "sample"
    assert reset.qubits == measurement.qubits == (compiled.qubits[2],)
    assert measurement.clbits == (compiled.clbits[0],)
    assert [entry.operation.name for entry in compiled.copy().data] == [
        entry.operation.name for entry in compiled.data
    ]
    assert metrics["estimated_error"] == pytest.approx(1 - 0.89 * 0.81)
    if scheduled:
        assert [
            (entry.operation.name, start)
            for entry, start in zip(compiled.data, compiled.op_start_times, strict=True)
            if not isinstance(entry.operation, Delay)
        ] == [("x", 0), ("vendor_reset", 4), ("vendor_readout", 12)]
        assert compiled._duration == 19


@pytest.mark.parametrize("scheduler", [ALAPScheduleAnalysis, ASAPScheduleAnalysis])
def test_named_measurements_respect_classical_write_latency(monkeypatch, scheduler):
    from qiskit.transpiler.preset_passmanagers.builtin_plugins import (
        AlapSchedulingPassManager,
    )

    target = Target(num_qubits=2, dt=1e-9)
    target.add_instruction(
        Measure(),
        {(q,): InstructionProperties(duration=8e-9) for q in range(2)},
        name="vendor_readout",
    )
    target.add_instruction(Delay(Parameter("duration")))

    def scheduling(plugin, config, optimization_level=None):
        return PassManager(
            [
                SetIOLatency(clbit_write_latency=4),
                scheduler(target=target),
                PadDelay(target=target),
            ]
        )

    monkeypatch.setattr(AlapSchedulingPassManager, "pass_manager", scheduling)
    circuit = QuantumCircuit(2, 2)
    circuit.measure(1, 0)
    circuit.measure(0, 0)

    compiled, _ = pipeline.compile_one(
        circuit,
        _AlapScheduledBackend(target),
        StrategySpec(optimization_level=0, layout_method="trivial"),
    )

    events = [
        (
            entry.operation.name,
            compiled.find_bit(entry.qubits[0]).index,
            entry.clbits,
            start,
        )
        for entry, start in zip(compiled.data, compiled.op_start_times, strict=True)
        if isinstance(entry.operation, Measure)
    ]
    assert events == [
        ("vendor_readout", 1, (compiled.clbits[0],), 0),
        ("vendor_readout", 0, (compiled.clbits[0],), 4),
    ]
    assert compiled._duration == 12


def test_authored_measurement_alias_cannot_be_retargeted_to_another_wire():
    target = Target(num_qubits=2)
    target.add_instruction(Measure(), {(0,): None})
    target.add_instruction(Measure(), {(1,): None}, name="vendor_readout")
    circuit = QuantumCircuit(2, 1)
    circuit.append(Measure().to_mutable().copy("vendor_readout"), [0], [0])

    with pytest.raises(TranspilerError):
        pipeline.compile_one(
            circuit,
            SimpleNamespace(target=target),
            StrategySpec(optimization_level=0, layout_method="trivial"),
        )


def test_sparse_loop_keeps_named_readout_and_reset_on_outer_wires():
    from qiskit.circuit import ForLoopOp

    target = Target(num_qubits=3)
    target.add_instruction(ForLoopOp, name="for_loop")
    target.add_instruction(Reset(), {(2,): None}, name="vendor_reset")
    target.add_instruction(Measure(), {(2,): None}, name="vendor_readout")
    circuit = QuantumCircuit(3, 2)
    with circuit.for_loop(range(2), label="trial"):
        circuit.reset(2)
        circuit.measure(2, 1)

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=3, layout_method="trivial"),
    )

    (loop,) = compiled.data
    assert loop.operation.label == "trial"
    assert loop.qubits == (compiled.qubits[2],)
    assert loop.clbits == (compiled.clbits[1],)
    (body,) = loop.operation.blocks
    reset, measurement = body.data
    assert isinstance(reset.operation, Reset)
    assert reset.operation.name == "vendor_reset"
    assert isinstance(measurement.operation, Measure)
    assert measurement.operation.name == "vendor_readout"
    assert measurement.clbits == tuple(body.clbits)


@pytest.mark.parametrize(
    "generic", [False, True], ids=["exact-only", "generic-fallback"]
)
@pytest.mark.parametrize("mode", ["preset", "twirl", "preset-dd", "dd-only"])
def test_compile_times_bound_gate_parameters_using_their_calibrated_rows(generic, mode):
    dt = 1e-9
    rows = [
        ("rx", (0,), 8, [0.5], "dt"),
        ("rx", (0,), 16, [0.75], "dt"),
        ("x", (0,), 4, "dt"),
        ("measure", (0,), 12, "dt"),
    ]
    if generic:
        rows.append(("rx", (0,), 4, "dt"))
    durations = InstructionDurations(rows, dt=dt)

    class ProviderTarget(Target):
        def durations(self):
            return durations

    target = ProviderTarget(num_qubits=1, dt=dt, pulse_alignment=4, acquire_alignment=4)
    target.add_instruction(RXGate(Parameter("theta")), {(0,): None})
    target.add_instruction(XGate(), {(0,): None})
    target.add_instruction(Measure(), {(0,): None})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    backend = (
        SimpleNamespace(target=target)
        if mode == "dd-only"
        else _AlapScheduledBackend(target)
    )
    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.rx(0.5, 0)
    circuit.delay(64, 0)
    circuit.rx(0.75, 0)
    if generic:
        circuit.rx(1.0, 0)
    circuit.measure(0, 0)
    dd = mode in ("preset-dd", "dd-only")
    twirl = mode == "twirl"

    compiled, metrics = pipeline.compile_one(
        circuit,
        backend,
        StrategySpec(
            optimization_level=0,
            measurement_twirling=twirl,
            dynamical_decoupling=dd,
            dd_sequence="XX",
            seed_suppression=0,
        ),
    )

    starts = [
        (entry.operation.name, start)
        for entry, start in zip(compiled.data, compiled.op_start_times, strict=True)
    ]
    assert [start for name, start in starts if name == "rx"] == [4, 76] + (
        [92] if generic else []
    )
    measure_start = 92 + 4 * generic + 4 * twirl
    assert starts[-1] == ("measure", measure_start)
    assert compiled._duration == measure_start + 12
    assert metrics["dd_applied"] is dd
    assert metrics["measurement_flip_map"] == ({0: 1} if twirl else {})
    assert durations.get("rx", 0, parameters=[0.5]) == 8
    assert durations.get("rx", 0, parameters=[0.75]) == 16


@pytest.mark.parametrize("device_clock", [None, 1e-9], ids=["seconds", "mixed-units"])
def test_schedule_unit_includes_parameter_duration_rows(device_clock):
    second_duration, second_unit = (16, "dt") if device_clock else (16e-9, "s")
    durations = InstructionDurations(
        [
            ("rx", (0,), 8e-9, [0.5], "s"),
            ("rx", (0,), second_duration, [0.75], second_unit),
        ]
    )

    class ProviderTarget(Target):
        def durations(self):
            return durations

    target = ProviderTarget(num_qubits=1, dt=device_clock)
    target.add_instruction(RXGate(Parameter("theta")), {(0,): None})
    circuit = QuantumCircuit(1)
    circuit.rx(0.5, 0)
    circuit.rx(0.75, 0)

    compiled, _ = pipeline.compile_one(
        circuit, _AlapScheduledBackend(target), StrategySpec(optimization_level=0)
    )

    assert compiled.op_start_times == pytest.approx(
        [0, 8] if device_clock else [0, 8e-9], abs=1e-18
    )
    assert compiled._duration == pytest.approx(24 if device_clock else 24e-9, abs=1e-18)
    assert compiled._unit == ("dt" if device_clock else "s")
    assert durations.dt is None


@pytest.mark.parametrize("mode", ["dd", "timing-rebuild"])
def test_compile_profile_includes_post_preset_scheduling_passes(mode):
    target = Target(num_qubits=1, dt=1e-9)
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=4e-9)})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    target.add_instruction(Measure(), {(0,): InstructionProperties(duration=8e-9)})
    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.delay(64, 0)
    circuit.measure(0, 0)

    dd = mode == "dd"
    backend = SimpleNamespace(target=target) if dd else _AlapScheduledBackend(target)
    instances, metrics = pipeline.compile_ensemble(
        circuit,
        backend,
        StrategySpec(
            optimization_level=0,
            dynamical_decoupling=dd,
            dd_sequence="XX",
            measurement_twirling=not dd,
            num_twirls=1 if dd else 4,
            seed_suppression=0,
        ),
        profile=True,
    )

    report = metrics["pass_profile"]
    names = [entry["name"] for entry in report["passes"]]
    assert metrics["dd_applied"] is dd
    if dd:
        assert instances[0].count_ops()["x"] == 3
        assert names.count("ALAPScheduleAnalysis") == 1
        assert names.count("PadDynamicalDecoupling") == 1
    else:
        rebuilt = sum(bool(flips) for flips in metrics["measurement_flip_maps"])
        assert rebuilt == 3
        assert names.count("ALAPScheduleAnalysis") == 1 + rebuilt
        assert names.count("PadDelay") == 1 + rebuilt
    assert [entry["index"] for entry in report["passes"]] == list(range(len(names)))
    assert report["total_time_s"] == pytest.approx(
        sum(entry["time_s"] for entry in report["passes"])
    )


@pytest.mark.parametrize(
    ("preset_scheduling", "native_delay", "authored_custom_delay"),
    [
        pytest.param(False, False, False, id="dd-custom-registration"),
        pytest.param(False, True, False, id="dd-native-delay"),
        pytest.param(True, False, False, id="preset-custom-registration"),
        pytest.param(True, True, False, id="preset-native-delay"),
        pytest.param(True, False, True, id="preset-custom-gate"),
    ],
)
def test_compile_padding_requires_native_delay_semantics(
    preset_scheduling, native_delay, authored_custom_delay
):
    target = Target(num_qubits=2, dt=1e-9)
    target.add_instruction(
        XGate(),
        {
            (0,): InstructionProperties(duration=4e-9),
            (1,): InstructionProperties(duration=100e-9),
        },
    )
    target.add_instruction(CXGate(), {(0, 1): InstructionProperties(duration=40e-9)})
    if native_delay:
        delay = Delay(Parameter("duration"))
    else:
        definition = QuantumCircuit(1, name="delay")
        definition.z(0)
        delay = definition.to_gate()
    delay_properties = (
        InstructionProperties(duration=12e-9) if not native_delay else None
    )
    target.add_instruction(delay, {(0,): delay_properties, (1,): delay_properties})

    circuit = QuantumCircuit(2)
    circuit.x(0)
    if authored_custom_delay:
        circuit.append(delay, [0])
    circuit.cx(0, 1)
    circuit.x(1)
    circuit.cx(0, 1)
    backend = (
        _AlapScheduledBackend(target)
        if preset_scheduling
        else SimpleNamespace(target=target)
    )
    compiled, metrics = pipeline.compile_one(
        circuit,
        backend,
        StrategySpec(
            optimization_level=0,
            dynamical_decoupling=not preset_scheduling,
            dd_sequence="XX",
        ),
    )

    assert any(isinstance(entry.operation, Delay) for entry in compiled.data) is (
        native_delay
    )
    assert metrics["dd_applied"] is (native_delay and not preset_scheduling)
    if preset_scheduling:
        assert compiled.op_start_times is not None
    if authored_custom_delay:
        starts = [
            start
            for start, entry in zip(compiled.op_start_times, compiled.data, strict=True)
            if entry.operation.name in {"delay", "cx"}
        ]
        assert compiled.count_ops()["delay"] == 1
        assert starts[1] == starts[0] + 12
    assert Operator.from_circuit(compiled).equiv(Operator(circuit))


@pytest.mark.parametrize("custom_gate", [False, True], ids=["directive", "gate"])
@pytest.mark.parametrize("successor", [False, True], ids=["terminal", "successor"])
@pytest.mark.parametrize("dd", [False, True], ids=["preset", "dd"])
def test_compile_barrier_name_uses_operation_semantics(custom_gate, successor, dd):
    target = Target(num_qubits=2, dt=1e-9)
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=4e-9)})
    target.add_instruction(CXGate(), {(0, 1): InstructionProperties(duration=40e-9)})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None, (1,): None})
    circuit = QuantumCircuit(2)
    circuit.cx(0, 1)
    circuit.x(0)
    circuit.barrier(0)
    barrier_duration = 0
    if custom_gate:
        definition = QuantumCircuit(1, name="barrier")
        definition.z(0)
        gate = definition.to_gate()
        target.add_instruction(gate, {(0,): InstructionProperties(duration=12e-9)})
        circuit.append(gate, [0])
        barrier_duration = 12
    if successor:
        circuit.x(0)

    backend = SimpleNamespace(target=target) if dd else _AlapScheduledBackend(target)
    compiled, _ = pipeline.compile_one(
        circuit,
        backend,
        StrategySpec(optimization_level=0, dynamical_decoupling=dd, dd_sequence="XX"),
    )

    starts = {
        name: [
            start
            for entry, start in zip(compiled.data, compiled.op_start_times, strict=True)
            if name == entry.operation.name
        ]
        for name in ("barrier", "x")
    }
    end = 44 + barrier_duration + (4 if successor else 0)
    assert starts["barrier"] == ([44, 44] if custom_gate else [44])
    assert sum(isinstance(entry.operation, Barrier) for entry in compiled.data) == 1
    assert starts["x"] == ([40, 44 + barrier_duration] if successor else [40])
    assert compiled._duration == end
    assert [
        entry.operation.duration
        for entry in compiled.data
        if isinstance(entry.operation, Delay)
        and compiled.find_bit(entry.qubits[0]).index == 1
    ] == [end - 40]
    assert Operator.from_circuit(compiled).equiv(Operator(circuit))


class _TargetWithProviderMetadata(Target):
    calibration_source = "test provider"


@pytest.mark.parametrize("target_type", [Target, _TargetWithProviderMetadata])
@pytest.mark.parametrize("local_override", [False, True])
def test_compile_globally_timed_target_with_local_duration_precedence(
    local_override, target_type
):
    target = target_type(num_qubits=2, dt=1e-9)
    x_properties = {None: InstructionProperties(duration=8e-9, error=0.01)}
    if local_override:
        x_properties[(0,)] = InstructionProperties(duration=4e-9, error=0.02)
    target.add_instruction(XGate(), x_properties)
    target.add_instruction(
        CXGate(), {None: InstructionProperties(duration=24e-9, error=0.03)}
    )
    target.add_instruction(
        Measure(), {None: InstructionProperties(duration=16e-9, error=0)}
    )
    target.add_instruction(Delay(Parameter("duration")), {None: None})
    circuit = QuantumCircuit(2, 1, global_phase=0.23)
    circuit.x(0)
    circuit.cx(0, 1)
    circuit.x(1)
    circuit.measure(1, 0)
    spec = StrategySpec(optimization_level=0, layout_method="trivial")
    ideal = Operator(without_final_measurements(circuit)).data

    unscheduled, _ = pipeline.compile_one(circuit, SimpleNamespace(target=target), spec)
    assert getattr(unscheduled, "op_start_times", None) is None
    assert Operator(without_final_measurements(unscheduled)).data == pytest.approx(
        ideal, abs=1e-14
    )

    backend = _AlapScheduledBackend(target)
    for global_ticks in (8, 12):
        target.update_instruction_properties(
            "x", None, InstructionProperties(duration=global_ticks * 1e-9, error=0.01)
        )
        compiled, metrics = pipeline.compile_one(circuit, backend, spec)
        starts = [
            start
            for entry, start in zip(compiled.data, compiled.op_start_times, strict=True)
            if not isinstance(entry.operation, Delay)
        ]
        first = 4 if local_override else global_ticks
        assert starts == [0, first, first + 24, first + 24 + global_ticks]
        assert compiled._unit == "dt"
        assert compiled._duration == first + 24 + global_ticks + 16
        assert metrics["estimated_error"] == pytest.approx(
            1 - (0.98 if local_override else 0.99) * 0.97 * 0.99
        )
        assert target.durations().get("x", [0]) == first
        assert target.durations().get("x", [1]) == global_ticks
        assert Operator(without_final_measurements(compiled)).data == pytest.approx(
            ideal, abs=1e-14
        )


@pytest.mark.parametrize("target_type", [Target, _TargetWithProviderMetadata])
@pytest.mark.parametrize("measurement_twirling", [False, True])
def test_preset_and_rescheduling_use_a_globally_timed_alias(
    measurement_twirling, target_type
):
    target = target_type(num_qubits=2, dt=1e-9)
    target.add_instruction(XGate(), {None: None})
    target.add_instruction(
        XGate(),
        {None: InstructionProperties(duration=8e-9, error=0.01)},
        name="native_x",
    )
    target.add_instruction(
        Measure(), {(1,): InstructionProperties(duration=16e-9, error=0)}
    )
    target.add_instruction(Delay(Parameter("duration")), {None: None})
    circuit = QuantumCircuit(2, 1)
    circuit.x(1)
    circuit.measure(1, 0)

    compiled, metrics = pipeline.compile_one(
        circuit,
        _AlapScheduledBackend(target),
        StrategySpec(
            optimization_level=0,
            layout_method="trivial",
            measurement_twirling=measurement_twirling,
            seed_suppression=0,
        ),
    )

    operations = [
        (entry.operation.name, start)
        for entry, start in zip(compiled.data, compiled.op_start_times, strict=True)
        if not isinstance(entry.operation, Delay)
    ]
    assert operations == (
        [("native_x", 0), ("native_x", 8), ("measure", 16)]
        if measurement_twirling
        else [("native_x", 0), ("measure", 8)]
    )
    assert compiled._unit == "dt"
    assert compiled._duration == (32 if measurement_twirling else 24)
    assert metrics["estimated_error"] == pytest.approx(
        1 - 0.99 ** (2 if measurement_twirling else 1)
    )


def test_provider_duration_override_takes_precedence_over_timed_global_rows():
    class ProviderTarget(Target):
        def durations(self):
            return durations

    durations = InstructionDurations(
        [("x", None, 8, "dt"), ("measure", None, 8, "dt")], dt=1e-9
    )
    target = ProviderTarget(num_qubits=1, dt=1e-9)
    target.add_instruction(XGate(), {None: InstructionProperties(duration=24e-9)})
    target.add_instruction(Measure(), {None: InstructionProperties(duration=16e-9)})
    target.add_instruction(Delay(Parameter("duration")), {None: None})
    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.measure(0, 0)

    compiled, metrics = pipeline.compile_one(
        circuit,
        _AlapScheduledBackend(target),
        StrategySpec(
            optimization_level=0, measurement_twirling=True, seed_suppression=0
        ),
    )

    assert metrics["measurement_flip_map"] == {0: 1}
    assert [entry.operation.name for entry in compiled.data] == ["x", "x", "measure"]
    assert compiled.op_start_times == [0, 8, 16]
    assert compiled._unit == "dt"
    assert compiled._duration == 24
    assert target.durations() is durations
    assert target._instruction_durations is None
    assert target["x"][None].duration == 24e-9


@pytest.mark.parametrize("target_type", [Target, _TargetWithProviderMetadata])
@pytest.mark.parametrize(
    ("with_dd", "dt"),
    [
        pytest.param(False, None, id="seconds"),
        pytest.param(False, 1e-9, id="ticks"),
        pytest.param(True, 1e-9, id="dd"),
    ],
)
def test_suppression_schedules_global_durations(with_dd, dt, target_type):
    target = target_type(num_qubits=2, dt=dt, pulse_alignment=4, acquire_alignment=8)
    target.add_instruction(XGate(), {None: InstructionProperties(duration=8e-9)})
    target.add_instruction(Measure(), {None: InstructionProperties(duration=16e-9)})
    target.add_instruction(Delay(Parameter("duration")), {None: None})
    circuit = QuantumCircuit(2, 1, global_phase=0.37)
    circuit.x(1)
    circuit.delay(64, 1, unit="ns")
    circuit.measure(1, 0)
    manager = (
        build_dd_pass_manager(SimpleNamespace(target=target), "XX")
        if with_dd
        else build_timing_pass_manager(target)
    )

    compiled = manager.run(circuit)

    operations = [
        (entry.operation.name, start)
        for entry, start in zip(compiled.data, compiled.op_start_times, strict=True)
        if not isinstance(entry.operation, Delay)
    ]
    expected = (
        [("x", 0), ("x", 20), ("x", 52), ("measure", 72)]
        if with_dd
        else [("x", 0), ("measure", 72)]
    )
    scale = 1e-9 if dt is None else 1
    assert [name for name, _ in operations] == [name for name, _ in expected]
    assert [start for _, start in operations] == pytest.approx(
        [start * scale for _, start in expected], abs=1e-22
    )
    assert compiled._unit == ("s" if dt is None else "dt")
    assert compiled._duration == pytest.approx(88 * scale, abs=1e-22)
    assert Operator(without_final_measurements(compiled)).data == pytest.approx(
        Operator(without_final_measurements(circuit)).data, abs=1e-14
    )


class _BackendWithDurationOverride(_AlapScheduledBackend):
    def __init__(self, target, x_duration):
        super().__init__(target)
        rows = [("measure", (0,), 8, "dt")]
        if x_duration is not None:
            rows.append(("x", None, x_duration, "dt"))
        self._override = InstructionDurations(rows, dt=1e-9)

    @property
    def instruction_durations(self):
        return self._override


class _ProviderALAPScheduleAnalysis(ALAPScheduleAnalysis):
    pass


class _ProviderASAPScheduleAnalysis(ASAPScheduleAnalysis):
    pass


def _install_backend_duration_scheduler(
    monkeypatch,
    *,
    use_override,
    override_scheduler=ALAPScheduleAnalysis,
    pad_with_target=False,
):
    from qiskit.passmanager import ConditionalController
    from qiskit.transpiler.preset_passmanagers.builtin_plugins import (
        AlapSchedulingPassManager,
    )

    def scheduling(plugin, config, optimization_level=None):
        target_schedule = ASAPScheduleAnalysis(target=config.target)
        override_schedule = override_scheduler(config.instruction_durations)
        return PassManager(
            [
                ConditionalController(
                    target_schedule, condition=lambda _: not use_override
                ),
                ConditionalController(
                    override_schedule, condition=lambda _: use_override
                ),
                (
                    PadDelay(durations=config.instruction_durations)
                    if use_override and not pad_with_target
                    else PadDelay(target=config.target)
                ),
            ]
        )

    monkeypatch.setattr(AlapSchedulingPassManager, "pass_manager", scheduling)


@pytest.mark.parametrize("wires", [None, (0,)], ids=["global", "local"])
@pytest.mark.parametrize("target_ticks, scheduler_ticks", [(20, 4), (4, 12)])
def test_target_padding_uses_the_selected_provider_duration(
    monkeypatch, wires, target_ticks, scheduler_ticks
):
    target = Target(num_qubits=1, dt=1e-9)
    target.add_instruction(
        XGate(), {wires: InstructionProperties(duration=target_ticks * 1e-9)}
    )
    target.add_instruction(Measure(), {(0,): InstructionProperties(duration=8e-9)})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.measure(0, 0)
    _install_backend_duration_scheduler(
        monkeypatch, use_override=True, pad_with_target=True
    )

    compiled, _ = pipeline.compile_one(
        circuit,
        _BackendWithDurationOverride(target, scheduler_ticks),
        StrategySpec(optimization_level=0),
    )

    assert [entry.operation.name for entry in compiled.data] == ["x", "measure"]
    assert compiled.op_start_times == [0, scheduler_ticks]
    assert compiled._unit == "dt"
    assert compiled._duration == scheduler_ticks + 8
    assert target.durations().get("x", [0]) == target_ticks
    assert BasicSimulator().run(compiled, shots=8).result().get_counts() == {"1": 8}


@pytest.mark.parametrize("target_ticks", [12, 24])
@pytest.mark.parametrize("idle_ticks", [0, 32])
def test_preset_dd_pads_using_provider_operation_durations(
    monkeypatch, target_ticks, idle_ticks
):
    from qiskit.transpiler.preset_passmanagers.builtin_plugins import (
        AlapSchedulingPassManager,
    )

    target = Target(num_qubits=1, dt=1e-9)
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=4e-9)})
    target.add_instruction(
        ZGate(), {(0,): InstructionProperties(duration=target_ticks * 1e-9)}
    )
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    selected = InstructionDurations(
        [("x", (0,), 4, "dt"), ("z", (0,), 20, "dt")], dt=1e-9
    )

    def scheduling(plugin, config, optimization_level=None):
        return PassManager(
            [
                ALAPScheduleAnalysis(durations=selected),
                PadDynamicalDecoupling(
                    target=config.target, dd_sequence=[XGate(), XGate()]
                ),
            ]
        )

    monkeypatch.setattr(AlapSchedulingPassManager, "pass_manager", scheduling)
    circuit = QuantumCircuit(1)
    circuit.z(0)
    if idle_ticks:
        circuit.delay(idle_ticks, 0)
    circuit.z(0)

    compiled, _ = pipeline.compile_one(
        circuit, _AlapScheduledBackend(target), StrategySpec(optimization_level=0)
    )

    events = [
        (entry.operation.name, start)
        for entry, start in zip(compiled.data, compiled.op_start_times, strict=True)
    ]
    if idle_ticks:
        assert events == [
            ("z", 0),
            ("delay", 20),
            ("x", 26),
            ("delay", 30),
            ("x", 42),
            ("delay", 46),
            ("z", 52),
        ]
    else:
        assert events == [("z", 0), ("z", 20)]
    assert compiled._duration == 40 + idle_ticks
    assert Operator.from_circuit(compiled).equiv(Operator(circuit))


@pytest.mark.parametrize(
    "calibration, lengths",
    [
        ("target-fallback", (4, 4)),
        ("scheduler-generic", (8, 8)),
        ("scheduler-exact", (8, 8)),
        ("scheduler-distinct-angles", (8, 12)),
    ],
)
def test_preset_dd_pads_using_effective_pulse_durations(
    monkeypatch, calibration, lengths
):
    from qiskit.transpiler.preset_passmanagers.builtin_plugins import (
        AlapSchedulingPassManager,
    )

    dt = 1e-9
    target = Target(num_qubits=1, dt=dt)
    rows = [("z", (0,), 8, "dt"), ("measure", (0,), 8, "dt")]
    if calibration == "scheduler-distinct-angles":
        registered = RXGate(Parameter("theta"))
        pulses = [RXGate(pi / 4), RXGate(-pi / 4)]
        rows.extend(
            ("rx", (0,), ticks, tuple(pulse.params), "dt")
            for pulse, ticks in zip(pulses, lengths, strict=True)
        )
    else:
        registered = XGate()
        pulses = [XGate(), XGate()]
        if calibration == "scheduler-generic":
            rows.append(("x", (0,), lengths[0], "dt"))
        elif calibration == "scheduler-exact":
            rows.append(("x", (0,), lengths[0], (), "dt"))
    properties = (
        None
        if calibration == "scheduler-exact"
        else InstructionProperties(duration=4e-9)
    )
    target.add_instruction(registered, {(0,): properties})
    target.add_instruction(ZGate(), {(0,): InstructionProperties(duration=8e-9)})
    target.add_instruction(Measure(), {(0,): InstructionProperties(duration=8e-9)})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    selected = InstructionDurations(rows, dt=dt)

    def scheduling(plugin, config, optimization_level=None):
        return PassManager(
            [
                ALAPScheduleAnalysis(durations=selected),
                PadDynamicalDecoupling(target=config.target, dd_sequence=pulses),
            ]
        )

    monkeypatch.setattr(AlapSchedulingPassManager, "pass_manager", scheduling)
    circuit = QuantumCircuit(1, 1)
    circuit.z(0)
    circuit.delay(64, 0)
    circuit.measure(0, 0)

    compiled, _ = pipeline.compile_one(
        circuit, _AlapScheduledBackend(target), StrategySpec(optimization_level=0)
    )

    assert [entry.operation.name for entry in compiled.data] == [
        "z",
        "delay",
        registered.name,
        "delay",
        registered.name,
        "delay",
        "measure",
    ]
    slack = 64 - sum(lengths)
    first_pulse = 8 + slack // 4
    second_pulse = first_pulse + lengths[0] + slack // 2
    assert compiled.op_start_times == [
        0,
        8,
        first_pulse,
        first_pulse + lengths[0],
        second_pulse,
        second_pulse + lengths[1],
        72,
    ]
    assert compiled._duration == 80
    assert target[registered.name][(0,)] is properties
    assert Operator(without_final_measurements(compiled)).equiv(
        Operator(without_final_measurements(circuit))
    )


@pytest.mark.parametrize("scheduler", [ALAPScheduleAnalysis, ASAPScheduleAnalysis])
@pytest.mark.parametrize("time_alias", [False, True])
def test_schedule_uses_a_supported_gate_timed_by_the_active_provider(
    monkeypatch, scheduler, time_alias
):
    from qiskit.passmanager import ConditionalController
    from qiskit.transpiler.preset_passmanagers.builtin_plugins import (
        AlapSchedulingPassManager,
    )

    target = Target(num_qubits=1, dt=1e-9)
    target.add_instruction(XGate(), {(0,): InstructionProperties(error=0.03)})
    target.add_instruction(
        XGate(),
        {(0,): InstructionProperties(duration=12e-9, error=0.17)},
        name="native_x",
    )
    target.add_instruction(
        Measure(), {(0,): InstructionProperties(duration=8e-9, error=0)}
    )
    native = InstructionDurations(
        [("x", (0,), 4, "dt"), ("measure", (0,), 8, "dt")], dt=1e-9
    )
    aliased = InstructionDurations(native, dt=native.dt)
    aliased.update([("native_x", (0,), 12, "dt")])

    def scheduling(plugin, config, optimization_level=None):
        return PassManager(
            [
                ConditionalController(
                    scheduler(native), condition=lambda _: not time_alias
                ),
                ConditionalController(
                    scheduler(aliased), condition=lambda _: time_alias
                ),
                PadDelay(target=target),
            ]
        )

    monkeypatch.setattr(AlapSchedulingPassManager, "pass_manager", scheduling)
    circuit = QuantumCircuit(1, 1, global_phase=0.37)
    circuit.x(0, label="logical pulse")
    circuit.measure(0, 0)

    compiled, metrics = pipeline.compile_one(
        circuit, _AlapScheduledBackend(target), StrategySpec(optimization_level=0)
    )

    pulse, measurement = compiled.data
    assert pulse.operation.name == ("native_x" if time_alias else "x")
    assert pulse.operation.label == "logical pulse"
    assert isinstance(measurement.operation, Measure)
    assert compiled.op_start_times == [0, 12 if time_alias else 4]
    assert compiled._duration == (20 if time_alias else 12)
    assert metrics["estimated_error"] == pytest.approx(0.17 if time_alias else 0.03)
    assert Operator(without_final_measurements(compiled)).data == pytest.approx(
        Operator(without_final_measurements(circuit)).data, abs=1e-14
    )


def test_schedule_does_not_restore_an_unsupported_native_name(monkeypatch):
    from qiskit.transpiler.preset_passmanagers.builtin_plugins import (
        AlapSchedulingPassManager,
    )

    target = Target(num_qubits=1, dt=1e-9)
    target.add_instruction(
        XGate(),
        {(0,): InstructionProperties(duration=12e-9)},
        name="native_x",
    )
    target.add_instruction(Measure(), {(0,): InstructionProperties(duration=8e-9)})
    durations = InstructionDurations(
        [("x", (0,), 4, "dt"), ("measure", (0,), 8, "dt")], dt=1e-9
    )

    def scheduling(plugin, config, optimization_level=None):
        return PassManager([ALAPScheduleAnalysis(durations), PadDelay(target=target)])

    monkeypatch.setattr(AlapSchedulingPassManager, "pass_manager", scheduling)
    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.measure(0, 0)

    with pytest.raises(TranspilerError, match="Duration of native_x"):
        pipeline.compile_one(
            circuit, _AlapScheduledBackend(target), StrategySpec(optimization_level=0)
        )


@pytest.mark.parametrize(
    ("use_override", "override_scheduler"),
    [
        (False, ALAPScheduleAnalysis),
        (True, ALAPScheduleAnalysis),
        (True, _ProviderALAPScheduleAnalysis),
        (True, _ProviderASAPScheduleAnalysis),
    ],
    ids=["target", "override", "provider-alap", "provider-asap"],
)
@pytest.mark.parametrize("target_ticks, override_ticks", [(12, 4), (4, 12)])
def test_compile_preserves_the_duration_table_selected_by_the_scheduler(
    monkeypatch, use_override, override_scheduler, target_ticks, override_ticks
):
    target = Target(num_qubits=1, dt=1e-9)
    target.add_instruction(
        XGate(), {(0,): InstructionProperties(duration=target_ticks * 1e-9)}
    )
    target.add_instruction(Measure(), {(0,): InstructionProperties(duration=8e-9)})
    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.measure(0, 0)
    _install_backend_duration_scheduler(
        monkeypatch, use_override=use_override, override_scheduler=override_scheduler
    )

    compiled, _ = pipeline.compile_one(
        circuit,
        _BackendWithDurationOverride(target, override_ticks),
        StrategySpec(optimization_level=0),
    )

    x_duration = override_ticks if use_override else target_ticks
    assert compiled.op_start_times == [0, x_duration]
    assert compiled._duration == x_duration + 8
    assert target.durations().get("x", 0) == target_ticks


@pytest.mark.parametrize(
    ("measurement_twirl", "dd"),
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["repair", "twirl", "dd", "twirl-and-dd"],
)
def test_rebuilt_schedules_use_the_preset_scheduler_duration_table(
    monkeypatch, measurement_twirl, dd
):
    target = Target(num_qubits=1, dt=1e-9, pulse_alignment=4, acquire_alignment=8)
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=12e-9)})
    target.add_instruction(Measure(), {(0,): InstructionProperties(duration=8e-9)})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.delay(64, 0)
    circuit.measure(0, 0)
    _install_backend_duration_scheduler(
        monkeypatch, use_override=True, override_scheduler=_ProviderALAPScheduleAnalysis
    )

    compiled, metrics = pipeline.compile_one(
        circuit,
        _BackendWithDurationOverride(target, 4),
        StrategySpec(
            optimization_level=0,
            measurement_twirling=measurement_twirl,
            dynamical_decoupling=dd,
            dd_sequence="XX",
            seed_suppression=0,
        ),
    )

    available = 0
    for entry, start in zip(compiled.data, compiled.op_start_times, strict=True):
        operation = entry.operation
        assert start == available
        if isinstance(operation, XGate):
            assert start % 4 == 0
            available += 4
        elif isinstance(operation, Delay):
            available += operation.duration
        else:
            assert isinstance(operation, Measure)
            assert start == 72
            available += 8
    assert available == compiled._duration == 80
    assert metrics["dd_applied"] is dd
    assert compiled.count_ops()["x"] == 1 + int(measurement_twirl) + 2 * int(dd)
    assert target.durations().get("x", 0) == 12
    counts = BasicSimulator().run(compiled, shots=8).result().get_counts()
    assert apply_measurement_untwirl_counts(
        counts, metrics["measurement_flip_map"]
    ) == {"1": 8}


def test_scheduler_preserves_target_durations_for_newly_inserted_pulses(monkeypatch):
    target = Target(num_qubits=1, dt=1e-9)
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=12e-9)})
    target.add_instruction(Measure(), {(0,): InstructionProperties(duration=16e-9)})
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    _install_backend_duration_scheduler(monkeypatch, use_override=True)

    compiled, metrics = pipeline.compile_one(
        circuit,
        _BackendWithDurationOverride(target, None),
        StrategySpec(
            optimization_level=0, measurement_twirling=True, seed_suppression=0
        ),
    )

    assert metrics["measurement_flip_map"] == {0: 1}
    assert [entry.operation.name for entry in compiled.data] == ["x", "measure"]
    assert compiled.op_start_times == [0, 12]
    assert compiled._duration == 20


@pytest.mark.parametrize("custom_table", ["preset", "target"])
@pytest.mark.parametrize("suppression_mode", ["measurement-twirl", "dd"])
def test_suppression_combines_custom_scheduler_and_target_lookups(
    monkeypatch, custom_table, suppression_mode
):
    from qiskit.transpiler.preset_passmanagers.builtin_plugins import (
        AlapSchedulingPassManager,
    )

    class ProviderDurations(InstructionDurations):
        def get(self, inst, qubits, unit="dt", parameters=None):
            name = getattr(inst, "name", inst)
            if name == customized_name:
                return calibrated.get(name, qubits, unit=unit)
            return super().get(inst, qubits, unit=unit, parameters=parameters)

    class ProviderTarget(Target):
        def durations(self):
            return target_durations

    dt = 1e-9
    customized_name, customized_ticks = (
        ("measure", 20) if custom_table == "preset" else ("x", 8)
    )
    calibrated = InstructionDurations(
        [(customized_name, (0,), customized_ticks, "dt")], dt=dt
    )
    if custom_table == "preset":
        target = Target(num_qubits=1, dt=dt)
        selected_durations = ProviderDurations([("measure", (0,), 12, "dt")], dt=dt)
    else:
        target = ProviderTarget(num_qubits=1, dt=dt)
        target_durations = ProviderDurations([("x", (0,), 4, "dt")], dt=dt)
        selected_durations = InstructionDurations([("measure", (0,), 20, "dt")], dt=dt)
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=8e-9)})
    target.add_instruction(ZGate(), {(0,): InstructionProperties(duration=8e-9)})
    target.add_instruction(Measure(), {(0,): InstructionProperties(duration=16e-9)})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})

    def scheduling(plugin, config, optimization_level=None):
        return PassManager(
            [ALAPScheduleAnalysis(selected_durations), PadDelay(target=target)]
        )

    monkeypatch.setattr(AlapSchedulingPassManager, "pass_manager", scheduling)
    dd = suppression_mode == "dd"
    circuit = QuantumCircuit(1, 1, global_phase=0.37)
    if dd:
        selected_durations.update([("z", (0,), 8, "dt")])
        circuit.z(0)
        circuit.delay(64, 0)
    circuit.measure(0, 0)

    compiled, metrics = pipeline.compile_one(
        circuit,
        _AlapScheduledBackend(target),
        StrategySpec(
            optimization_level=0,
            measurement_twirling=not dd,
            seed_suppression=0,
            dynamical_decoupling=dd,
            dd_sequence="XX",
        ),
    )

    operations = [
        (entry.operation.name, start)
        for entry, start in zip(compiled.data, compiled.op_start_times, strict=True)
        if not isinstance(entry.operation, Delay)
    ]
    assert operations == (
        [("z", 0), ("x", 20), ("x", 52), ("measure", 72)]
        if dd
        else [("x", 0), ("measure", 8)]
    )
    assert compiled._duration == (92 if dd else 28)
    assert compiled._unit == "dt"
    assert metrics["dd_applied"] is dd
    assert metrics["measurement_flip_map"] == ({} if dd else {0: 1})
    counts = BasicSimulator().run(compiled, shots=8).result().get_counts()
    assert apply_measurement_untwirl_counts(
        counts, metrics["measurement_flip_map"]
    ) == {"0": 8}


@pytest.mark.parametrize("mode", ["keep-preset", "repair", "twirl", "twirl-with-delay"])
def test_schedule_validation_and_rebuild_match_the_stock_duration_lookup(
    monkeypatch, mode
):
    from qiskit.transpiler.preset_passmanagers.builtin_plugins import (
        AlapSchedulingPassManager,
    )

    class ProviderDurations(InstructionDurations):
        def get(self, inst, qubits, unit="dt", parameters=None):
            # Providers can offer a separate instruction-specific lookup.
            if isinstance(inst, XGate):
                return target.durations().get(inst, qubits, unit=unit)
            return super().get(inst, qubits, unit=unit, parameters=parameters)

    keep_preset = mode == "keep-preset"
    target = Target(
        num_qubits=1,
        dt=1e-9,
        pulse_alignment=1 if keep_preset else 4,
        acquire_alignment=1 if keep_preset else 8,
    )
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=20e-9)})
    target.add_instruction(Measure(), {(0,): InstructionProperties(duration=8e-9)})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    durations = ProviderDurations(
        [("x", (0,), 4, "dt"), ("measure", (0,), 8, "dt")], dt=target.dt
    )

    def scheduling(plugin, config, optimization_level=None):
        return PassManager([ALAPScheduleAnalysis(durations), PadDelay(target=target)])

    monkeypatch.setattr(AlapSchedulingPassManager, "pass_manager", scheduling)
    if keep_preset:

        def unexpected_rebuild(*args, **kwargs):
            pytest.fail("duration validation rejected a valid named schedule")

        monkeypatch.setattr(pipeline, "build_timing_pass_manager", unexpected_rebuild)
    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    with_delay = mode == "twirl-with-delay"
    if with_delay:
        hold = Parameter("hold")
        circuit.delay(hold + 2, 0, unit="ns")
        circuit.assign_parameters({hold: 6}, inplace=True)
    circuit.measure(0, 0)
    twirl = mode in ("twirl", "twirl-with-delay")

    compiled, metrics = pipeline.compile_one(
        circuit,
        _AlapScheduledBackend(target),
        StrategySpec(
            optimization_level=0, measurement_twirling=twirl, seed_suppression=0
        ),
    )

    expected_operations = {
        "keep-preset": ["x", "measure"],
        "repair": ["x", "delay", "measure"],
        "twirl": ["x", "x", "measure"],
        "twirl-with-delay": ["x", "delay", "x", "measure"],
    }
    assert [entry.operation.name for entry in compiled.data] == expected_operations[
        mode
    ]
    expected_starts = [0, 4] if keep_preset else [0, 4, 8]
    if with_delay:
        expected_starts = [0, 4, 12, 16]
    assert compiled.op_start_times == expected_starts
    assert compiled._unit == "dt"
    assert compiled._duration == expected_starts[-1] + 8
    if mode == "repair" or with_delay:
        delay = compiled.data[1].operation
        assert delay.unit == "dt"
        assert delay.duration == (8 if with_delay else 4)
    assert durations.get("x", 0) == 4
    assert durations.get(XGate(), 0) == target.durations().get("x", 0) == 20
    counts = BasicSimulator().run(compiled, shots=8).result().get_counts()
    assert apply_measurement_untwirl_counts(
        counts, metrics["measurement_flip_map"]
    ) == {"1": 8}


@pytest.mark.parametrize("measurement_twirl", [False, True], ids=["manager", "twirl"])
@pytest.mark.parametrize("unit", ["dt", "s"])
def test_timing_rebuild_resolves_bound_provider_durations(
    monkeypatch, unit, measurement_twirl
):
    from qiskit.transpiler.preset_passmanagers.builtin_plugins import (
        AlapSchedulingPassManager,
    )

    class ProviderDurations(InstructionDurations):
        def get(self, inst, qubits, unit="dt", parameters=None):
            if getattr(inst, "name", inst) == "x" and unit == "s":
                return bound_duration
            return super().get(inst, qubits, unit=unit, parameters=parameters)

    dt = 1e-9
    scale = 1 if unit == "dt" else dt
    offset = Parameter("calibration_offset")
    bound_duration = (offset + 3 * scale).bind({offset: scale})
    durations = (
        InstructionDurations(
            [("x", (0,), bound_duration, "dt"), ("measure", (0,), 8, "dt")], dt=dt
        )
        if unit == "dt"
        else ProviderDurations([("x", (0,), 40e-9, "s"), ("measure", (0,), 8e-9, "s")])
    )
    target = Target(num_qubits=1, dt=dt, pulse_alignment=4, acquire_alignment=8)
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=12e-9)})
    target.add_instruction(Measure(), {(0,): InstructionProperties(duration=8e-9)})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    circuit = QuantumCircuit(1, 1)

    if measurement_twirl:

        def scheduling(plugin, config, optimization_level=None):
            return PassManager(
                [ALAPScheduleAnalysis(durations), PadDelay(target=target)]
            )

        monkeypatch.setattr(AlapSchedulingPassManager, "pass_manager", scheduling)
        circuit.measure(0, 0)
        compiled, metrics = pipeline.compile_one(
            circuit,
            _AlapScheduledBackend(target),
            StrategySpec(
                optimization_level=0, measurement_twirling=True, seed_suppression=0
            ),
        )
        assert metrics["measurement_flip_map"] == {0: 1}
    else:
        circuit.x(0)
        circuit.measure(0, 0)
        compiled = build_timing_pass_manager(target, durations=durations).run(circuit)

    assert [entry.operation.name for entry in compiled.data] == [
        "x",
        "delay",
        "measure",
    ]
    assert compiled.op_start_times == pytest.approx(
        [0, 4 * scale, 8 * scale], abs=1e-22
    )
    assert compiled._duration == pytest.approx(16 * scale, abs=1e-22)
    assert compiled._unit == unit
    delay = compiled.data[1].operation
    assert delay.unit == unit
    assert delay.duration == pytest.approx(4 * scale, abs=1e-22)
    assert durations.get("x", 0, unit=unit) is bound_duration
    assert BasicSimulator().run(compiled, shots=8).result().get_counts() == {"1": 8}


def test_suppression_respects_a_provider_scheduler_with_custom_duration_lookup(
    monkeypatch,
):
    from qiskit.transpiler.preset_passmanagers.builtin_plugins import (
        AlapSchedulingPassManager,
    )

    target = Target(num_qubits=1, dt=1e-9)
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=12e-9)})
    target.add_instruction(Measure(), {(0,): InstructionProperties(duration=8e-9)})
    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.measure(0, 0)

    class ProviderScheduler(ALAPScheduleAnalysis):
        def _get_node_duration(self, node, dag):
            qubits = [dag.find_bit(bit).index for bit in node.qargs]
            return target.durations().get(node.op, qubits)

    def scheduling(plugin, config, optimization_level=None):
        return PassManager(
            [
                ProviderScheduler(config.instruction_durations),
                PadDelay(target=target),
            ]
        )

    monkeypatch.setattr(AlapSchedulingPassManager, "pass_manager", scheduling)
    compiled, metrics = pipeline.compile_one(
        circuit,
        _BackendWithDurationOverride(target, 4),
        StrategySpec(
            optimization_level=0, measurement_twirling=True, seed_suppression=0
        ),
    )

    assert metrics["measurement_flip_map"] == {0: 1}
    assert compiled.op_start_times == [0, 12, 24]
    assert compiled._duration == 32


@pytest.mark.parametrize(
    "mode", ["preset", "preset-alias", "rebuild", "target-dd", "legacy-dd"]
)
def test_compile_schedules_tick_durations_without_a_seconds_conversion(mode):
    native_name = "x_fast" if mode == "preset-alias" else "x"
    durations = InstructionDurations(
        [(native_name, (0,), 4, "dt"), ("measure", (0,), 8, "dt")]
    )

    class TickTarget(Target):
        def durations(self):
            return durations

    target = TickTarget(num_qubits=1)
    target.add_instruction(XGate(), {(0,): None})
    if native_name != "x":
        target.add_instruction(XGate(), {(0,): None}, name=native_name)
    target.add_instruction(Measure(), {(0,): None})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    backend = (
        SimpleNamespace(
            name="legacy",
            instruction_durations=durations,
            configuration=lambda: SimpleNamespace(basis_gates=["x", "measure"]),
        )
        if mode == "legacy-dd"
        else _AlapScheduledBackend(target)
    )
    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.delay(64, 0)
    circuit.measure(0, 0)
    dd = mode.endswith("-dd")
    twirl = mode == "rebuild"

    compiled, metrics = pipeline.compile_one(
        circuit,
        backend,
        StrategySpec(
            optimization_level=0,
            measurement_twirling=twirl,
            seed_suppression=0,
            dynamical_decoupling=dd,
            dd_sequence="XX",
        ),
    )

    events = [
        (entry.operation.name, start)
        for entry, start in zip(compiled.data, compiled.op_start_times, strict=True)
        if not isinstance(entry.operation, Delay)
    ]
    expected = [(native_name, 0)]
    if dd:
        expected.extend([("x", 18), ("x", 50)])
    if twirl:
        expected.append(("x", 68))
    expected.append(("measure", 72 if twirl else 68))
    assert events == expected
    assert compiled._unit == "dt"
    assert compiled._duration == expected[-1][1] + 8
    assert metrics["dd_applied"] is dd
    assert metrics["measurement_flip_map"] == ({0: 1} if twirl else {})


@pytest.mark.parametrize(
    "mode, custom_lookup",
    [
        pytest.param("preset", False, id="preset-table"),
        pytest.param("preset", True, id="preset-provider-lookup"),
        pytest.param("rebuild", True, id="rebuilt-schedule"),
        pytest.param("preset-dd", True, id="preset-dd"),
        pytest.param("dd", True, id="dd-without-preset"),
    ],
)
def test_compile_uses_target_clock_for_tick_calibrations_and_si_delays(
    mode, custom_lookup
):
    clock = 1e-9
    resolved_x = InstructionDurations([("x", (0,), 4e-9, "s")])

    class ProviderDurations(InstructionDurations):
        def get(self, inst, qubits, unit="dt", parameters=None):
            if getattr(inst, "name", inst) == "x":
                return resolved_x.get(inst, qubits, unit=unit, parameters=parameters)
            return super().get(inst, qubits, unit=unit, parameters=parameters)

    duration_class = ProviderDurations if custom_lookup else InstructionDurations
    durations = duration_class(
        [("x", (0,), 12 if custom_lookup else 4, "dt"), ("measure", (0,), 8, "dt")]
    )

    class ProviderTarget(Target):
        def durations(self):
            return durations

    target = ProviderTarget(num_qubits=1, dt=clock)
    target.add_instruction(XGate(), {(0,): None})
    target.add_instruction(Measure(), {(0,): None})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    backend = (
        SimpleNamespace(target=target)
        if mode == "dd"
        else _AlapScheduledBackend(target)
    )
    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.delay(64, 0, unit="ns")
    circuit.measure(0, 0)
    dd = mode in {"dd", "preset-dd"}
    twirl = mode == "rebuild"

    compiled, metrics = pipeline.compile_one(
        circuit,
        backend,
        StrategySpec(
            optimization_level=0,
            measurement_twirling=twirl,
            seed_suppression=0,
            dynamical_decoupling=dd,
            dd_sequence="XX",
        ),
    )

    events = [
        (entry.operation.name, start)
        for entry, start in zip(compiled.data, compiled.op_start_times, strict=True)
        if not isinstance(entry.operation, Delay)
    ]
    expect = [("x", 0)]
    if dd:
        expect.extend([("x", 18), ("x", 50)])
    if twirl:
        expect.append(("x", 68))
    expect.append(("measure", 72 if twirl else 68))
    assert events == expect
    assert compiled._unit == "dt"
    assert compiled._duration == expect[-1][1] + 8
    assert metrics["dd_applied"] is dd
    assert metrics["measurement_flip_map"] == ({0: 1} if twirl else {})
    assert durations.dt is None
    assert circuit.data[1].operation.unit == "ns"


@pytest.mark.parametrize("target_clock", [True, False], ids=["target-dt", "table-dt"])
@pytest.mark.parametrize("mode", ["timing", "dd", "preset", "preset-dd", "twirl"])
@pytest.mark.parametrize(
    "untimed_alias", [False, True], ids=["native", "untimed-alias"]
)
@pytest.mark.parametrize("bound_duration", [False, True], ids=["integer", "expression"])
def test_suppression_pads_with_the_provider_targets_effective_table(
    target_clock, mode, untimed_alias, bound_duration
):
    class ProviderTarget(Target):
        def durations(self):
            return durations

    dt = 1e-9
    ticks = Parameter("pulse_ticks")
    pulse_duration = (ticks + 2).bind({ticks: 6}) if bound_duration else 8
    durations = InstructionDurations(
        [("x", (0,), pulse_duration, "dt"), ("measure", (0,), 8, "dt")], dt=dt
    )
    target = ProviderTarget(
        num_qubits=1,
        dt=dt if target_clock else None,
        pulse_alignment=4,
        acquire_alignment=8,
    )
    calibration = InstructionProperties(duration=4e-9)
    target.add_instruction(XGate(), {(0,): None if untimed_alias else calibration})
    if untimed_alias:
        target.add_instruction(XGate(), {(0,): calibration}, name="x_fast")
    target.add_instruction(Measure(), {(0,): InstructionProperties(duration=8e-9)})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    backend = _AlapScheduledBackend(target)
    circuit = QuantumCircuit(1, 1, global_phase=0.37)
    circuit.x(0)
    use_dd = mode in {"dd", "preset-dd"}
    if use_dd:
        circuit.delay(64, 0)
    circuit.measure(0, 0)

    if mode == "timing":
        compiled = build_timing_pass_manager(target).run(circuit)
    elif mode == "dd":
        compiled = build_dd_pass_manager(backend, "XX").run(circuit)
    else:
        compiled, metrics = pipeline.compile_one(
            circuit,
            backend,
            StrategySpec(
                optimization_level=0,
                dynamical_decoupling=use_dd,
                dd_sequence="XX",
                measurement_twirling=mode == "twirl",
                seed_suppression=0,
            ),
        )
        assert metrics["dd_applied"] is use_dd
        assert metrics["measurement_flip_map"] == ({0: 1} if mode == "twirl" else {})
        if mode == "twirl":
            counts = BasicSimulator().run(compiled, shots=8).result().get_counts()
            assert apply_measurement_untwirl_counts(
                counts, metrics["measurement_flip_map"]
            ) == {"1": 8}

    if use_dd:
        expected_names = ["x", "delay", "x", "delay", "x", "delay", "measure"]
        expected_starts = [0, 8, 20, 28, 52, 60, 72]
        expected_delays = [12, 24, 12]
    elif mode == "twirl":
        expected_names = ["x", "x", "measure"]
        expected_starts = [0, 8, 16]
        expected_delays = []
    else:
        expected_names = ["x", "measure"]
        expected_starts = [0, 8]
        expected_delays = []
    assert [entry.operation.name for entry in compiled.data] == expected_names
    assert compiled.op_start_times == expected_starts
    assert compiled._unit == "dt"
    assert compiled._duration == expected_starts[-1] + 8
    assert [
        entry.operation.duration
        for entry in compiled.data
        if isinstance(entry.operation, Delay)
    ] == expected_delays
    assert target.durations() is durations
    assert durations.get("x", 0) is pulse_duration
    if untimed_alias:
        assert target["x"][(0,)] is None
        assert target["x_fast"][(0,)].duration == 4e-9
    else:
        assert target["x"][(0,)].duration == 4e-9
    if mode != "twirl":
        assert Operator(without_final_measurements(compiled)).data == pytest.approx(
            Operator(without_final_measurements(circuit)).data, abs=1e-14
        )


@pytest.mark.parametrize("target_dt", [1e-9, None], ids=["target-dt", "table-dt"])
@pytest.mark.parametrize("mode", ["timing", "preset", "twirl"])
@pytest.mark.parametrize("registration", ["canonical", "optional", "required"])
@pytest.mark.parametrize("unbound", [False, True], ids=["missing", "unbound"])
def test_scheduling_selects_an_alternative_alias_in_the_provider_table(
    target_dt, mode, registration, unbound
):
    class ProviderTarget(Target):
        def durations(self):
            return durations

    preferred = "x" if registration == "canonical" else "x_fast"
    duration_rows = [("x_slow", (0,), 8, "dt"), ("measure", (0,), 8, "dt")]
    unresolved = Parameter("drive_duration")
    if unbound:
        duration_rows.append((preferred, (0,), unresolved, "dt"))
    durations = InstructionDurations(duration_rows, dt=1e-9)
    target = ProviderTarget(
        num_qubits=1, dt=target_dt, pulse_alignment=4, acquire_alignment=8
    )
    if registration == "optional":
        target.add_instruction(XGate(), {(0,): None})
    target.add_instruction(
        XGate(), {(0,): InstructionProperties(duration=4e-9)}, name=preferred
    )
    target.add_instruction(
        XGate(), {(0,): InstructionProperties(duration=8e-9)}, name="x_slow"
    )
    target.add_instruction(Measure(), {(0,): InstructionProperties(duration=8e-9)})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    circuit = QuantumCircuit(1, 1, global_phase=0.37)
    circuit.append(XGate(label="prepare"), [0])
    circuit.measure(0, 0)

    if mode == "timing":
        compiled = build_timing_pass_manager(target).run(circuit)
    else:
        compiled, metrics = pipeline.compile_one(
            circuit,
            _AlapScheduledBackend(target),
            StrategySpec(
                optimization_level=0,
                measurement_twirling=mode == "twirl",
                seed_suppression=0,
            ),
        )
        if mode == "twirl":
            assert metrics["measurement_flip_map"] == {0: 1}
            simulation = compiled.decompose(gates_to_decompose="x_slow")
            counts = BasicSimulator().run(simulation, shots=8).result().get_counts()
            assert apply_measurement_untwirl_counts(
                counts, metrics["measurement_flip_map"]
            ) == {"1": 8}

    num_x = 2 if mode == "twirl" else 1
    assert [entry.operation.name for entry in compiled.data] == ["x_slow"] * num_x + [
        "measure"
    ]
    assert compiled.data[0].operation.label == "prepare"
    assert compiled.op_start_times == list(range(0, (num_x + 1) * 8, 8))
    assert compiled._unit == "dt"
    assert compiled._duration == (num_x + 1) * 8
    assert target[preferred][(0,)].duration == 4e-9
    assert target.durations() is durations
    if unbound:
        assert durations.get(preferred, 0) is unresolved
    if mode != "twirl":
        assert Operator(without_final_measurements(compiled)).data == pytest.approx(
            Operator(without_final_measurements(circuit)).data, abs=1e-14
        )


@pytest.mark.parametrize("source", ["preset", "target", "target-clock-in-table"])
@pytest.mark.parametrize("backing_ticks", [4, 40], ids=["short-row", "long-row"])
def test_dd_uses_provider_pulse_lengths_instead_of_their_backing_rows(
    monkeypatch, source, backing_ticks
):
    from qiskit.transpiler.preset_passmanagers.builtin_plugins import (
        AlapSchedulingPassManager,
    )

    class ProviderDurations(InstructionDurations):
        def get(self, inst, qubits, unit="dt", parameters=None):
            if getattr(inst, "name", inst) == "x":
                return calibrated.get("x", qubits, unit=unit)
            return super().get(inst, qubits, unit=unit, parameters=parameters)

    class ProviderTarget(Target):
        def durations(self):
            return durations

    dt = 1e-9
    calibrated = InstructionDurations([("x", (0,), 8, "dt")], dt=dt)
    durations = ProviderDurations(
        [("x", (0,), backing_ticks, "dt"), ("measure", (0,), 8, "dt")], dt=dt
    )
    target_type = Target if source == "preset" else ProviderTarget
    target = target_type(
        num_qubits=1,
        dt=None if source == "target-clock-in-table" else dt,
        pulse_alignment=4,
        acquire_alignment=8,
    )
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=16e-9)})
    target.add_instruction(Measure(), {(0,): InstructionProperties(duration=8e-9)})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    circuit = QuantumCircuit(1, 1, global_phase=0.37)
    circuit.x(0)
    circuit.delay(64, 0)
    circuit.measure(0, 0)
    backend = _AlapScheduledBackend(target)

    if source == "preset":

        def scheduling(plugin, config, optimization_level=None):
            return PassManager(
                [ALAPScheduleAnalysis(durations), PadDelay(target=target)]
            )

        monkeypatch.setattr(AlapSchedulingPassManager, "pass_manager", scheduling)
        compiled, metrics = pipeline.compile_one(
            circuit,
            backend,
            StrategySpec(
                optimization_level=0, dynamical_decoupling=True, dd_sequence="XX"
            ),
        )
        assert metrics["dd_applied"] is True
        assert metrics["dd_sequence_applied"] == "XX"
    else:
        compiled = build_dd_pass_manager(backend, "XX").run(circuit)

    assert [entry.operation.name for entry in compiled.data] == [
        "x",
        "delay",
        "x",
        "delay",
        "x",
        "delay",
        "measure",
    ]
    assert compiled.op_start_times == [0, 8, 20, 28, 52, 60, 72]
    assert [entry.operation.duration for entry in compiled.data[1:6:2]] == [12, 24, 12]
    assert compiled._duration == 80
    assert compiled._unit == "dt"
    assert durations.duration_by_name_qubits["x", (0,)] == (backing_ticks, "dt")
    assert target["x"][(0,)].duration == 16e-9
    assert Operator(without_final_measurements(compiled)).data == pytest.approx(
        Operator(without_final_measurements(circuit)).data, abs=1e-14
    )


@pytest.mark.parametrize("schedule_preset", [False, True], ids=["manager", "preset"])
@pytest.mark.parametrize("bound", [True, False], ids=["bound", "unbound"])
def test_dd_uses_only_bound_pulse_duration_expressions(
    monkeypatch, schedule_preset, bound
):
    from qiskit.transpiler.preset_passmanagers.builtin_plugins import (
        AlapSchedulingPassManager,
    )

    ticks = Parameter("ticks")
    x_duration = ticks + 3
    if bound:
        x_duration = x_duration.bind({ticks: 1})
    dt = 1e-9
    durations = InstructionDurations(
        [
            ("x", (0,), x_duration, "dt"),
            ("y", (0,), 4, "dt"),
            ("z", (0,), 8, "dt"),
            ("measure", (0,), 8, "dt"),
        ],
        dt=dt,
    )
    target = Target(num_qubits=1, dt=dt, pulse_alignment=4, acquire_alignment=8)
    for pulse in (XGate(), YGate()):
        target.add_instruction(pulse, {(0,): InstructionProperties(duration=4e-9)})
    target.add_instruction(ZGate(), {(0,): InstructionProperties(duration=8e-9)})
    target.add_instruction(Measure(), {(0,): InstructionProperties(duration=8e-9)})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    circuit = QuantumCircuit(1, 1, global_phase=0.37)
    circuit.z(0)
    circuit.delay(64, 0)
    circuit.measure(0, 0)
    backend = _AlapScheduledBackend(target)
    expected_pulse = "x" if bound else "y"

    if schedule_preset:

        def scheduling(plugin, config, optimization_level=None):
            return PassManager(
                [ALAPScheduleAnalysis(durations), PadDelay(target=target)]
            )

        monkeypatch.setattr(AlapSchedulingPassManager, "pass_manager", scheduling)
        compiled, metrics = pipeline.compile_one(
            circuit,
            backend,
            StrategySpec(
                optimization_level=0, dynamical_decoupling=True, dd_sequence="XX"
            ),
        )
        assert metrics["dd_applied"] is True
        assert metrics["dd_sequence_applied"] == expected_pulse.upper() * 2
    else:
        compiled = build_dd_pass_manager(backend, "XX", durations=durations).run(
            circuit
        )

    assert [
        (entry.operation.name, start)
        for entry, start in zip(compiled.data, compiled.op_start_times, strict=True)
        if not isinstance(entry.operation, Delay)
    ] == [("z", 0), (expected_pulse, 20), (expected_pulse, 56), ("measure", 72)]
    assert compiled._duration == 80
    assert compiled._unit == "dt"
    assert durations.get("x", 0) is x_duration
    assert Operator(without_final_measurements(compiled)).data == pytest.approx(
        Operator(without_final_measurements(circuit)).data, abs=1e-14
    )


@pytest.mark.parametrize("source", ["target", "preset", "legacy", "legacy-inferred"])
@pytest.mark.parametrize("fallback", ["none", "global", "local"])
def test_dd_uses_exact_calibrations_for_parameterless_pulses(
    monkeypatch, source, fallback
):
    from qiskit.transpiler.preset_passmanagers.builtin_plugins import (
        AlapSchedulingPassManager,
    )

    class ProviderTarget(Target):
        def durations(self):
            return durations

    rows = [("x", (0,), 8, (), "dt"), ("measure", (0,), 8, "dt")]
    if fallback != "none":
        rows.append(("x", None if fallback == "global" else (0,), 4, "dt"))
    dt = 1e-9
    durations = InstructionDurations(rows, dt=dt)
    target_type = ProviderTarget if source == "target" else Target
    target = target_type(num_qubits=1, dt=dt)
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=4e-9)})
    target.add_instruction(Measure(), {(0,): InstructionProperties(duration=8e-9)})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    circuit = QuantumCircuit(1, 1, global_phase=0.37)
    circuit.x(0)
    circuit.delay(64, 0)
    circuit.measure(0, 0)

    if source == "preset":

        def scheduling(plugin, config, optimization_level=None):
            return PassManager(
                [ALAPScheduleAnalysis(durations), PadDelay(target=target)]
            )

        monkeypatch.setattr(AlapSchedulingPassManager, "pass_manager", scheduling)
        backend = _AlapScheduledBackend(target)
    elif source == "target":
        backend = SimpleNamespace(target=target)
    else:
        backend = SimpleNamespace(instruction_durations=durations)

    if source == "legacy-inferred":
        compiled = build_dd_pass_manager(backend, "XX").run(circuit)
    else:
        compiled, metrics = pipeline.compile_one(
            circuit,
            backend,
            StrategySpec(
                optimization_level=0, dynamical_decoupling=True, dd_sequence="XX"
            ),
        )
        assert metrics["dd_applied"] is True
        assert metrics["dd_sequence_applied"] == "XX"

    assert [entry.operation.name for entry in compiled.data] == [
        "x",
        "delay",
        "x",
        "delay",
        "x",
        "delay",
        "measure",
    ]
    assert compiled.op_start_times == [0, 8, 20, 28, 52, 60, 72]
    assert [entry.operation.duration for entry in compiled.data[1:6:2]] == [12, 24, 12]
    assert compiled._duration == 80
    assert durations.get("x", 0, parameters=()) == 8
    if fallback != "none":
        assert durations.get("x", 0) == 4
    assert Operator(without_final_measurements(compiled)).data == pytest.approx(
        Operator(without_final_measurements(circuit)).data, abs=1e-14
    )


@pytest.mark.parametrize("native_name", ["z", "drive_z"], ids=["canonical", "alias"])
@pytest.mark.parametrize("dd", [False, True], ids=["rebuild", "dd"])
def test_suppression_keeps_pulse_starts_off_the_acquisition_grid(native_name, dd):
    target = Target(num_qubits=1, dt=1e-9, pulse_alignment=4, acquire_alignment=16)
    pulse = InstructionProperties(duration=4e-9)
    target.add_instruction(XGate(), {(0,): pulse})
    target.add_instruction(ZGate(), {(0,): pulse}, name=native_name)
    target.add_instruction(Measure(), {(0,): InstructionProperties(duration=8e-9)})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.z(0)
    if dd:
        circuit.delay(64, 0)
    circuit.measure(0, 0)

    manager = (
        build_dd_pass_manager(SimpleNamespace(target=target), "XX")
        if dd
        else build_timing_pass_manager(target)
    )
    compiled = manager.run(circuit)

    starts = [
        (entry.operation.name, start)
        for entry, start in zip(compiled.data, compiled.op_start_times, strict=True)
        if not isinstance(entry.operation, Delay)
    ]
    assert starts[:2] == [("x", 0), (native_name, 4)]
    measurement_start = 80 if dd else 16
    assert starts[-1] == ("measure", measurement_start)
    assert compiled._duration == measurement_start + 8
    assert compiled.count_ops()["x"] == (3 if dd else 1)
    assert all(start % 4 == 0 for _, start in starts)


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


def test_compile_repairs_overlapping_preset_schedule_without_alignment(monkeypatch):
    target = _target_for_classical_writes(1, alignment=1, measurement_duration=16)
    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.measure(0, 0)
    preset_output = circuit.copy()
    preset_output._op_start_times = [0, 8]
    preset_output._unit = "dt"
    preset_output._duration = 24
    monkeypatch.setattr(
        pipeline, "_compile_with_gate_retries", lambda *args: (preset_output, 0, None)
    )

    compiled, _ = pipeline.compile_one(
        circuit, SimpleNamespace(target=target), StrategySpec(optimization_level=0)
    )

    assert compiled.op_start_times == [0, 16]
    assert compiled._duration == 32


@pytest.mark.parametrize("overlap", [True, False], ids=["overlap", "roundoff"])
def test_compile_checks_schedules_measured_in_seconds(monkeypatch, overlap):
    from qiskit.transpiler import AnalysisPass

    duration = 16e-9
    target = Target(num_qubits=1)
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=duration)})
    target.add_instruction(Measure(), {(0,): InstructionProperties(duration=duration)})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.measure(0, 0)
    preset_start = duration / 2 if overlap else nextafter(duration, 0.0)

    class ShiftAcquisition(AnalysisPass):
        def run(self, dag):
            (measurement,) = dag.named_nodes("measure")
            self.property_set["node_start_time"][measurement] = preset_start

    generate = pipeline._generate_pm

    def scheduled(backend, spec, initial_layout=None, **kwargs):
        preset = generate(backend, spec, initial_layout=initial_layout, **kwargs)
        preset.scheduling = PassManager(
            [
                ALAPScheduleAnalysis(target=target),
                ShiftAcquisition(),
                PadDelay(target=target),
            ]
        )
        return preset

    monkeypatch.setattr(pipeline, "_generate_pm", scheduled)
    if not overlap:

        def unexpected_rebuild(*args, **kwargs):
            pytest.fail("floating-point rounding triggered schedule repair")

        monkeypatch.setattr(pipeline, "build_timing_pass_manager", unexpected_rebuild)

    compiled, _ = pipeline.compile_one(
        circuit, _AlapScheduledBackend(target), StrategySpec(optimization_level=0)
    )

    assert compiled._unit == "s"
    assert compiled.op_start_times == [0.0, duration if overlap else preset_start]
    assert compiled._duration == pytest.approx(2 * duration)


def _install_seconds_scheduling_stage(monkeypatch, target, durations):
    class SecondsPadding(PadDelay):
        def get_duration(self, node, dag):
            qubits = [dag.find_bit(bit).index for bit in node.qargs]
            return durations.get(node.op, qubits, unit="s")

    generate = pipeline._generate_pm

    def scheduled(backend, spec, initial_layout=None, **kwargs):
        preset = generate(backend, spec, initial_layout=initial_layout, **kwargs)
        preset.scheduling = PassManager(
            [ALAPScheduleAnalysis(durations=durations), SecondsPadding(target=target)]
        )
        return preset

    monkeypatch.setattr(pipeline, "_generate_pm", scheduled)


@pytest.mark.parametrize("ticks", [3, 4], ids=["off-grid", "already-aligned"])
def test_compile_aligns_seconds_to_the_targets_hardware_grids(monkeypatch, ticks):
    dt = 1e-9
    pulse_duration = ticks * dt
    target = Target(num_qubits=1, dt=dt, pulse_alignment=4, acquire_alignment=8)
    pulse = InstructionProperties(duration=pulse_duration)
    target.add_instruction(XGate(), {(0,): pulse})
    target.add_instruction(ZGate(), {(0,): pulse})
    target.add_instruction(Measure(), {(0,): InstructionProperties(duration=8 * dt)})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    durations = InstructionDurations(
        [
            ("x", (0,), pulse_duration, "s"),
            ("z", (0,), pulse_duration, "s"),
            ("measure", (0,), 8 * dt, "s"),
        ]
    )
    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.z(0)
    circuit.measure(0, 0)

    _install_seconds_scheduling_stage(monkeypatch, target, durations)
    if ticks == 4:

        def unexpected_rebuild(*args, **kwargs):
            pytest.fail("an aligned seconds-based schedule was rebuilt")

        monkeypatch.setattr(pipeline, "build_timing_pass_manager", unexpected_rebuild)

    compiled, _ = pipeline.compile_one(
        circuit, _AlapScheduledBackend(target), StrategySpec(optimization_level=0)
    )

    starts = [
        start
        for entry, start in zip(compiled.data, compiled.op_start_times, strict=True)
        if not isinstance(entry.operation, Delay)
    ]
    assert compiled._unit == "s"
    assert starts == pytest.approx([0.0, 4 * dt, 8 * dt], rel=0, abs=1e-22)
    assert compiled._duration == pytest.approx(16 * dt, rel=0, abs=1e-22)


@pytest.mark.parametrize(
    ("delay_ns", "use_target_table"),
    [(0.5, False), (1, False), (0.5, True)],
    ids=["fractional-delay", "aligned-delay", "target-table"],
)
def test_seconds_schedules_require_whole_hardware_ticks_for_ordinary_gates(
    monkeypatch, delay_ns, use_target_table
):
    dt = 1e-9
    durations = InstructionDurations(
        [("x", (0,), 4 * dt, "s"), ("measure", (0,), 8 * dt, "s")]
    )

    class SecondsTarget(Target):
        def durations(self):
            return durations

    target_type = SecondsTarget if use_target_table else Target
    target = target_type(num_qubits=1, dt=dt)
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=4 * dt)})
    target.add_instruction(Measure(), {(0,): InstructionProperties(duration=8 * dt)})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    circuit = QuantumCircuit(1, 1)
    circuit.delay(delay_ns, 0, unit="ns")
    circuit.x(0)
    circuit.measure(0, 0)

    _install_seconds_scheduling_stage(monkeypatch, target, durations)
    if delay_ns == 1:

        def unexpected_rebuild(*args, **kwargs):
            pytest.fail("a whole-tick seconds schedule was rebuilt")

        monkeypatch.setattr(pipeline, "build_timing_pass_manager", unexpected_rebuild)

    compiled, _ = pipeline.compile_one(
        circuit, _AlapScheduledBackend(target), StrategySpec(optimization_level=0)
    )

    starts = [
        start
        for entry, start in zip(compiled.data, compiled.op_start_times, strict=True)
        if not isinstance(entry.operation, Delay)
    ]
    assert compiled._unit == "s"
    assert starts == pytest.approx([dt, 5 * dt], rel=0, abs=1e-22)
    assert compiled._duration == pytest.approx(13 * dt, rel=0, abs=1e-22)


@pytest.mark.parametrize(
    ("z_ticks", "custom_lookup"),
    [(4, False), (4.5, False), (8, True)],
    ids=["whole-ticks", "fractional-native-pulse", "provider-duration-lookup"],
)
def test_dd_uses_the_device_clock_with_seconds_only_scheduler_durations(
    monkeypatch, z_ticks, custom_lookup
):
    dt = 1e-9
    target = Target(num_qubits=1, dt=dt, pulse_alignment=4, acquire_alignment=8)
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=8 * dt)})
    target.add_instruction(ZGate(), {(0,): InstructionProperties(duration=8 * dt)})
    target.add_instruction(Measure(), {(0,): InstructionProperties(duration=8 * dt)})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})

    class ProviderDurations(InstructionDurations):
        def get(self, inst, qubits, unit="dt", parameters=None):
            if getattr(inst, "name", inst) == "z" and unit == "s":
                return z_ticks * dt
            return super().get(inst, qubits, unit=unit, parameters=parameters)

    duration_table = ProviderDurations if custom_lookup else InstructionDurations
    durations = duration_table(
        [
            ("x", (0,), 4 * dt, "s"),
            ("z", (0,), (4 if custom_lookup else z_ticks) * dt, "s"),
            ("measure", (0,), 8 * dt, "s"),
        ]
    )
    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.delay(64, 0, unit="ns")
    circuit.z(0)
    circuit.measure(0, 0)
    _install_seconds_scheduling_stage(monkeypatch, target, durations)

    compiled, metrics = pipeline.compile_one(
        circuit,
        _AlapScheduledBackend(target),
        StrategySpec(optimization_level=0, dynamical_decoupling=True),
    )

    starts = {
        entry.operation.name: start
        for entry, start in zip(compiled.data, compiled.op_start_times, strict=True)
        if entry.operation.name in {"z", "measure"}
    }
    if z_ticks == 4:
        assert metrics["dd_applied"] is True
        assert metrics["dd_sequence_applied"] == "XX"
        assert compiled._unit == "dt"
        assert compiled.count_ops()["x"] == 3
        assert starts == {"z": 68, "measure": 72}
        assert compiled._duration == 80
    else:
        assert metrics["dd_applied"] is False
        assert compiled._unit == "s"
        assert compiled.count_ops()["x"] == 1
        assert starts == pytest.approx({"z": 68 * dt, "measure": 80 * dt}, abs=1e-22)
        assert compiled._duration == pytest.approx(88 * dt, abs=1e-22)
    assert durations.dt is None
    assert BasicSimulator().run(compiled, shots=8).result().get_counts() == {"1": 8}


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


@pytest.mark.parametrize("registered", [False, True], ids=["loose", "reordered"])
@pytest.mark.parametrize("mode", ["alap", "measurement-twirl", "dd"])
def test_scheduling_preserves_flat_classical_slots(registered, mode):
    target = _target_for_classical_writes(1, alignment=16, measurement_duration=16)
    circuit = QuantumCircuit(1, global_phase=0.23)
    bits = [Clbit(), Clbit()]
    circuit.add_bits(bits)
    if registered:
        circuit.add_register(ClassicalRegister(name="reversed", bits=bits[::-1]))
    circuit.x(0)
    circuit.delay(128, 0)
    circuit.measure(0, bits[0])
    backend = (
        SimpleNamespace(target=target)
        if mode == "dd"
        else _AlapScheduledBackend(target)
    )
    spec = StrategySpec(
        optimization_level=0,
        dynamical_decoupling=mode == "dd",
        dd_sequence="XX",
        measurement_twirling=mode == "measurement-twirl",
        seed_suppression=0,
    )

    compiled, metrics = pipeline.compile_one(circuit, backend, spec)

    assert compiled.clbits == circuit.clbits
    assert compiled.cregs == circuit.cregs
    assert compiled.global_phase == pytest.approx(circuit.global_phase)
    ((measurement, start),) = [
        (entry, start)
        for entry, start in zip(compiled.data, compiled.op_start_times, strict=True)
        if entry.operation.name == "measure"
    ]
    assert compiled.find_bit(measurement.clbits[0]).index == 0
    assert start == (160 if mode == "measurement-twirl" else 144)
    assert metrics["measurement_flip_map"] == (
        {0: 1} if mode == "measurement-twirl" else {}
    )
    assert metrics["dd_applied"] is (mode == "dd")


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


@pytest.mark.parametrize(
    ("measurement_twirl", "dd"),
    [(True, False), (False, True), (True, True)],
    ids=["measurement-twirl", "dd", "measurement-twirl-and-dd"],
)
def test_suppression_preserves_the_preset_scheduler_io_latency(
    monkeypatch, measurement_twirl, dd
):
    target = _target_for_classical_writes(2, alignment=8, measurement_duration=16)
    circuit = QuantumCircuit(2, 1)
    circuit.x(0)
    circuit.delay(64, 0)
    circuit.measure(0, 0)
    circuit.measure(1, 0)
    generate = pipeline._generate_pm

    def scheduled(backend, spec, initial_layout=None, **kwargs):
        preset = generate(backend, spec, initial_layout=initial_layout, **kwargs)
        preset.scheduling = PassManager(
            [
                SetIOLatency(clbit_write_latency=8, conditional_latency=5),
                ALAPScheduleAnalysis(target=target),
                PadDelay(target=target),
            ]
        )
        return preset

    monkeypatch.setattr(pipeline, "_generate_pm", scheduled)
    compiled, metrics = pipeline.compile_one(
        circuit,
        _AlapScheduledBackend(target),
        StrategySpec(
            optimization_level=0,
            dynamical_decoupling=dd,
            dd_sequence="XX",
            measurement_twirling=measurement_twirl,
            seed_suppression=0,
        ),
    )

    starts = [
        start
        for entry, start in zip(compiled.data, compiled.op_start_times, strict=True)
        if isinstance(entry.operation, Measure)
    ]
    assert starts == ([96, 104] if measurement_twirl else [80, 88])
    assert compiled._duration == (120 if measurement_twirl else 104)
    assert compiled._clbit_write_latency == 8
    assert compiled._conditional_latency == 5
    assert metrics["dd_applied"] is dd
    assert metrics["measurement_flip_map"] == ({0: 1} if measurement_twirl else {})
    counts = BasicSimulator().run(compiled, shots=8).result().get_counts()
    assert apply_measurement_untwirl_counts(
        counts, metrics["measurement_flip_map"]
    ) == {"0": 8}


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


@pytest.mark.parametrize("schedule_preset", [False, True], ids=["manager", "preset"])
@pytest.mark.parametrize("window", ["room-for-echo", "short", "after-reset"])
def test_dd_uses_the_aligned_interior_of_an_idle_window(schedule_preset, window):
    target = Target(num_qubits=1, dt=1e-9, pulse_alignment=16, acquire_alignment=8)
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=16e-9)})
    for instruction in (ZGate(), Reset(), Measure()):
        target.add_instruction(
            instruction, {(0,): InstructionProperties(duration=8e-9)}
        )
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    circuit = QuantumCircuit(1, 1, global_phase=0.37)
    first = "reset" if window == "after-reset" else "z"
    if first == "reset":
        circuit.reset(0)
    else:
        circuit.z(0)
    idle_ticks = 48 if window == "short" else 64
    circuit.delay(idle_ticks, 0)
    circuit.measure(0, 0)
    expect_echo = window == "room-for-echo"
    backend = _AlapScheduledBackend(target)

    if schedule_preset:
        compiled, metrics = pipeline.compile_one(
            circuit,
            backend,
            StrategySpec(
                optimization_level=0, dynamical_decoupling=True, dd_sequence="XX"
            ),
        )
        assert metrics["dd_applied"] is expect_echo
    else:
        compiled = build_dd_pass_manager(backend, "XX").run(circuit)

    assert [
        (entry.operation.name, start)
        for entry, start in zip(compiled.data, compiled.op_start_times, strict=True)
    ] == (
        [
            (first, 0),
            ("delay", 8),
            ("x", 16),
            ("delay", 32),
            ("x", 48),
            ("delay", 64),
            ("measure", 72),
        ]
        if expect_echo
        else [(first, 0), ("delay", 8), ("measure", idle_ticks + 8)]
    )
    assert [
        entry.operation.duration
        for entry in compiled.data
        if isinstance(entry.operation, Delay)
    ] == ([8, 16, 8] if expect_echo else [idle_ticks])
    assert compiled._duration == idle_ticks + 16
    assert compiled._unit == "dt"
    if first == "z":
        assert Operator(without_final_measurements(compiled)).data == pytest.approx(
            Operator(without_final_measurements(circuit)).data, abs=1e-14
        )
    assert BasicSimulator().run(compiled, shots=8).result().get_counts() == {"0": 8}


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


@pytest.mark.parametrize("dd", [False, True])
def test_schedule_aligns_independent_pulses_to_the_pulse_grid(dd):
    target = Target(num_qubits=2, dt=1e-9, pulse_alignment=8, acquire_alignment=2)
    target.add_instruction(
        XGate(),
        {
            (0,): InstructionProperties(duration=24e-9),
            (1,): InstructionProperties(duration=32e-9),
        },
    )
    target.add_instruction(Reset(), {(1,): InstructionProperties(duration=9e-9)})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None, (1,): None})
    circuit = QuantumCircuit(2)
    circuit.x(0)
    circuit.x(1)
    circuit.delay(128, 1)
    circuit.reset(1)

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

    end_times = [0, 0]
    durations = target.durations()
    for entry, start in zip(compiled.data, compiled.op_start_times, strict=True):
        operation = entry.operation
        qubit = compiled.find_bit(entry.qubits[0]).index
        if operation.name == "x":
            assert start % 8 == 0
        elif operation.name == "reset":
            assert start % 2 == 0
        assert start >= end_times[qubit]
        end_times[qubit] = start + durations.get(operation, [qubit])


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
        if name == "rx_full":
            assert qubit == 0
            assert entry.operation.params == [pi]
    assert starts["measure", 0] >= starts["rx_full", 0] + 48
    simulated = compiled.decompose(gates_to_decompose="rx_full")
    counts = BasicSimulator().run(simulated, shots=8).result().get_counts()
    assert apply_measurement_untwirl_counts(
        counts, metrics["measurement_flip_map"]
    ) == {"10": 8}


@pytest.mark.parametrize("scheduled", [False, True])
def test_measurement_twirl_synthesizes_x_from_physical_sx_aliases(scheduled):
    target = Target(num_qubits=2, dt=1e-9, pulse_alignment=8, acquire_alignment=16)
    readout = InstructionProperties(duration=16e-9, error=0.01)
    pulse = InstructionProperties(duration=24e-9, error=0.001)
    target.add_instruction(SXGate(), {(0,): readout}, name="other_sx")
    target.add_instruction(SXGate(), {(1,): pulse}, name="readout_sx")
    target.add_instruction(CXGate(), {(0, 1): None, (1, 0): None})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None, (1,): None})
    target.add_instruction(Measure(), {(0,): readout, (1,): readout})
    circuit = QuantumCircuit(2, 1, global_phase=0.37)
    circuit.measure(1, 0)
    backend = (
        _AlapScheduledBackend(target) if scheduled else SimpleNamespace(target=target)
    )

    compiled, metrics = pipeline.compile_one(
        circuit,
        backend,
        StrategySpec(
            optimization_level=0, layout_method="trivial", measurement_twirling=True
        ),
    )

    assert metrics["measurement_flip_map"] == {0: 1}
    events = [
        (index, entry)
        for index, entry in enumerate(compiled.data)
        if entry.operation.name != "delay"
    ]
    assert [entry.operation.name for _, entry in events] == [
        "readout_sx",
        "readout_sx",
        "measure",
    ]
    assert all(entry.qubits == (compiled.qubits[1],) for _, entry in events)
    if scheduled:
        starts = [compiled.op_start_times[index] for index, _ in events]
        assert starts[1] >= starts[0] + 24
        assert starts[2] >= starts[1] + 24
        assert starts[0] % 8 == starts[1] % 8 == starts[2] % 16 == 0
    ideal = QuantumCircuit(2, global_phase=circuit.global_phase)
    ideal.x(1)
    assert Operator(without_final_measurements(compiled)).data == pytest.approx(
        Operator(ideal).data, abs=1e-14
    )
    simulated = compiled.decompose(gates_to_decompose="readout_sx")
    counts = BasicSimulator().run(simulated, shots=8).result().get_counts()
    assert apply_measurement_untwirl_counts(
        counts, metrics["measurement_flip_map"]
    ) == {"0": 8}


@pytest.mark.parametrize(
    "y_qubits, expected_sequence",
    [
        pytest.param((), "XX", id="untimed-y"),
        pytest.param((0,), "XY4", id="jointly-timed"),
        pytest.param((1,), "XX", id="disjoint-calibrations"),
        pytest.param((2,), "XX", id="joint-timing-on-unused-wire"),
    ],
)
def test_dd_uses_timed_pulses_on_legacy_backend_wires(y_qubits, expected_sequence):
    durations = InstructionDurations(
        [
            ("x", (0,), 4, "dt"),
            ("x", (2,), 4, "dt"),
            ("measure", (0,), 8, "dt"),
            ("measure", (1,), 8, "dt"),
            *(("y", (wire,), 4, "dt") for wire in y_qubits),
        ],
        dt=1e-9,
    )
    backend = SimpleNamespace(
        name="legacy",
        num_qubits=3,
        configuration=lambda: SimpleNamespace(basis_gates=["x", "y", "measure"]),
        instruction_durations=durations,
    )
    circuit = QuantumCircuit(2, 2, global_phase=0.3)
    circuit.x(0)
    circuit.delay(64, 0)
    circuit.measure(range(2), range(2))

    compiled, metrics = pipeline.compile_one(
        circuit,
        backend,
        StrategySpec(
            optimization_level=0, dynamical_decoupling=True, dd_sequence="XY4"
        ),
    )

    assert metrics["dd_applied"]
    assert metrics["dd_sequence_applied"] == expected_sequence
    pulses = [
        entry.operation.name
        for entry in compiled.data
        if isinstance(entry.operation, (XGate, YGate))
    ]
    assert pulses == (
        ["x", "x", "y", "x", "y"] if expected_sequence == "XY4" else ["x"] * 3
    )
    assert compiled._duration == 76
    assert Operator(without_final_measurements(compiled)).data == pytest.approx(
        Operator(without_final_measurements(circuit)).data, abs=1e-14
    )


@pytest.mark.parametrize("fallback_y", [False, True])
def test_dd_checks_exact_pulses_with_required_target_aliases(fallback_y):
    from qiskit import transpile

    target = Target(num_qubits=2, dt=1e-9)
    pulse = InstructionProperties(duration=16e-9)
    long_pulse = InstructionProperties(duration=32e-9)
    target.add_instruction(RXGate(pi / 2), {(0,): pulse, (1,): pulse}, name="x")
    target.add_instruction(
        XGate(), {(0,): long_pulse, (1,): long_pulse}, name="x_exact"
    )
    if fallback_y:
        target.add_instruction(YGate(), {(0,): long_pulse, (1,): long_pulse})
    target.add_instruction(CZGate(), {(0, 1): pulse}, name="cx")
    target.add_instruction(CXGate(), {(0, 1): long_pulse}, name="cx_exact")
    target.add_instruction(Delay(Parameter("duration")), {(0,): None, (1,): None})
    target.add_instruction(Measure(), {(0,): pulse, (1,): pulse})
    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.delay(256, 0)
    circuit.cx(0, 1)
    circuit.measure(range(2), range(2))

    compiled, metrics = pipeline.compile_one(
        circuit,
        _AlapScheduledBackend(target),
        StrategySpec(
            optimization_level=0,
            measurement_twirling=True,
            dynamical_decoupling=True,
            dd_sequence="XX",
        ),
    )

    assert metrics["dd_applied"] is fallback_y
    assert metrics.get("dd_sequence_applied") == ("YY" if fallback_y else None)
    assert compiled.count_ops()["cx_exact"] == 1
    assert compiled.count_ops()["x_exact"] == 3
    assert "x" not in compiled.count_ops()
    assert compiled.count_ops().get("y", 0) == (2 if fallback_y else 0)
    starts = compiled.op_start_times
    for index, entry in enumerate(compiled.data):
        if entry.operation.name == "y":
            next_on_wire = next(
                following
                for following in range(index + 1, len(compiled.data))
                if entry.qubits[0] in compiled.data[following].qubits
            )
            assert starts[next_on_wire] >= starts[index] + 32

    simulator = BasicSimulator()
    counts = (
        simulator.run(transpile(compiled, simulator), shots=8).result().get_counts()
    )
    assert apply_measurement_untwirl_counts(
        counts, metrics["measurement_flip_map"]
    ) == {"11": 8}


@pytest.mark.parametrize("level", [0, 3])
@pytest.mark.parametrize(
    ("native", "alias"),
    [(XGate(), "drive_x"), (RXGate(pi), "rx_full")],
    ids=["x", "rx"],
)
@pytest.mark.parametrize(
    "canonical_wire",
    [None, 0, 1],
    ids=["alias-only", "canonical-on-other-wire", "canonical-on-preparation-wire"],
)
def test_preset_compiles_an_input_gate_under_a_native_target_alias(
    level, native, alias, canonical_wire
):
    target = Target(num_qubits=2, dt=1e-9, pulse_alignment=16, acquire_alignment=32)
    short = InstructionProperties(duration=16e-9)
    long = InstructionProperties(duration=48e-9)
    target.add_instruction(native, {(1,): long}, name=alias)
    if canonical_wire is not None:
        target.add_instruction(native, {(canonical_wire,): short})
    target.add_instruction(CXGate(), {(0, 1): short, (1, 0): short})
    target.add_instruction(Delay(Parameter("duration")), {(q,): None for q in range(2)})
    target.add_instruction(Measure(), {(q,): short for q in range(2)})
    circuit = QuantumCircuit(2, 1, global_phase=0.3)
    preparation = native.to_mutable()
    preparation.label = "preparation"
    circuit.append(preparation, [1])
    circuit.measure(1, 0)

    (compiled,), _ = pipeline.compile_ensemble(
        circuit,
        _AlapScheduledBackend(target),
        StrategySpec(optimization_level=level, layout_method="trivial"),
    )

    assert _counts_from_target_registrations(compiled, target) == {"1": 8}
    assert compiled.layout.final_index_layout() == [0, 1]
    (pulse, pulse_start), (readout, acquire_start) = [
        (entry, start)
        for entry, start in zip(compiled.data, compiled.op_start_times, strict=True)
        if entry.operation.name != "delay"
    ]
    expected = native.name if canonical_wire == 1 else alias
    duration = 16 if canonical_wire == 1 else 48
    assert pulse.operation.name == expected
    assert pulse.operation.label == preparation.label
    assert pulse.operation.params == preparation.params
    assert readout.operation.name == "measure"
    assert compiled.find_bit(pulse.qubits[0]).index == 1
    assert compiled.find_bit(readout.qubits[0]).index == 1
    assert pulse_start % 16 == acquire_start % 32 == 0
    assert acquire_start >= pulse_start + duration
    actual = Operator.from_circuit(without_final_measurements(compiled))
    ideal = Operator(without_final_measurements(circuit))
    assert actual.data == pytest.approx(ideal.data, abs=1e-14)


@pytest.mark.parametrize(
    "generic_duration, alias_duration, name, acquire_start, translate_x",
    [
        (16, 48, "rx_full", 48, False),
        (None, 48, "rx_full", 48, False),
        (16, None, "rx", 16, False),
        (16, 48, "rx_full", 48, True),
        (16, 48, "rx", None, False),
    ],
)
def test_preset_scheduling_prefers_the_most_specific_timed_registration(
    generic_duration, alias_duration, name, acquire_start, translate_x
):
    target = Target(num_qubits=1, dt=1e-9, pulse_alignment=16, acquire_alignment=16)

    def properties(ticks):
        return (
            InstructionProperties(duration=ticks * 1e-9) if ticks is not None else None
        )

    target.add_instruction(
        RXGate(Parameter("angle")), {(0,): properties(generic_duration)}
    )
    target.add_instruction(
        RXGate(pi), {(0,): properties(alias_duration)}, name="rx_full"
    )
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    target.add_instruction(Measure(), {(0,): properties(16)})
    circuit = QuantumCircuit(1, 1, global_phase=0.3)
    if translate_x:
        circuit.x(0)
    else:
        circuit.rx(pi, 0)
    circuit.measure(0, 0)

    backend = (
        SimpleNamespace(target=target)
        if acquire_start is None
        else _AlapScheduledBackend(target)
    )
    compiled, _ = pipeline.compile_one(
        circuit, backend, StrategySpec(optimization_level=0)
    )

    assert compiled.layout.final_index_layout() == [0]
    assert [entry.operation.name for entry in compiled.data] == [name, "measure"]
    if acquire_start is None:
        assert getattr(compiled, "op_start_times", None) is None
    else:
        assert compiled.op_start_times == [0, acquire_start]
    actual = Operator(without_final_measurements(compiled))
    ideal = Operator(without_final_measurements(circuit))
    assert actual.data == pytest.approx(ideal.data, abs=1e-14)
    assert _counts_from_target_registrations(compiled, target) == {"1": 8}


def test_preset_keeps_the_registration_used_to_schedule_rz():
    target = Target(num_qubits=1, dt=1e-9, pulse_alignment=16, acquire_alignment=16)
    target.add_instruction(
        RZGate(Parameter("angle")),
        {(0,): InstructionProperties(duration=64e-9, error=0.2)},
    )
    target.add_instruction(
        RZGate(0.2),
        {(0,): InstructionProperties(duration=16e-9, error=0.01)},
        name="rz_calibrated",
    )
    target.add_instruction(Measure(), {(0,): InstructionProperties(duration=16e-9)})
    circuit = QuantumCircuit(1, 1, global_phase=0.3)
    circuit.append(RZGate(0.2, label="fixed phase"), [0])
    circuit.measure(0, 0)

    compiled, metrics = pipeline.compile_one(
        circuit, _AlapScheduledBackend(target), StrategySpec(optimization_level=0)
    )

    pulse, readout = compiled.data
    assert pulse.operation.name == "rz_calibrated"
    assert pulse.operation.label == "fixed phase"
    assert readout.operation.name == "measure"
    assert compiled.op_start_times == [0, 16]
    assert Operator(pulse.operation).data == pytest.approx(Operator(RZGate(0.2)).data)
    assert metrics["estimated_error"] == pytest.approx(1 - 0.99 * 0.98)


@pytest.mark.parametrize(
    ("dd", "reflected"),
    [
        pytest.param(False, False, id="preset-scheduling"),
        pytest.param(True, False, id="dd-scheduling"),
        pytest.param(True, True, id="dd-scheduling-reflected"),
    ],
)
def test_preset_schedules_the_dispatched_u_registration_for_a_lowered_rx(dd, reflected):
    target = Target(num_qubits=1, dt=1e-9, pulse_alignment=16, acquire_alignment=16)
    target.add_instruction(RXGate(0.3), {(0,): InstructionProperties(duration=32e-9)})
    phi = pi / 2 if reflected else -pi / 2
    parameters = [0.4, phi, -phi]
    if reflected:
        native_u = UGate(*parameters)
        native_duration = None
    else:
        native_u = UGate(Parameter("theta"), Parameter("phi"), Parameter("lambda"))
        native_duration = 16e-9
    target.add_instruction(
        native_u, {(0,): InstructionProperties(duration=native_duration, error=0.01)}
    )
    target.add_instruction(
        UGate(*parameters),
        {(0,): InstructionProperties(duration=48e-9, error=0.2)},
        name="precise_u",
    )
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    target.add_instruction(
        Measure(), {(0,): InstructionProperties(duration=16e-9, error=0.05)}
    )
    if dd:
        target.add_instruction(XGate(), {(0,): InstructionProperties(duration=16e-9)})
        backend = SimpleNamespace(target=target, dt=target.dt)
    else:
        backend = _AlapScheduledBackend(target)
    circuit = QuantumCircuit(1, 1, global_phase=0.3)
    circuit.append(RXGate(-0.4 if reflected else 0.4, label="calibrated_rotation"), [0])
    circuit.measure(0, 0)

    compiled, metrics = pipeline.compile_one(
        circuit,
        backend,
        StrategySpec(optimization_level=0, dynamical_decoupling=dd, dd_sequence="XX"),
    )

    pulse, readout = compiled.data
    assert pulse.operation.name == "precise_u"
    assert pulse.operation.params == parameters
    assert pulse.operation.label == "calibrated_rotation"
    assert readout.operation.name == "measure"
    assert compiled.op_start_times == [0, 48]
    assert sum(_counts_from_target_registrations(compiled, target).values()) == 8
    assert metrics["estimated_error"] == pytest.approx(1 - (1 - 0.2) * (1 - 0.05))
    actual = Operator.from_circuit(without_final_measurements(compiled))
    ideal = Operator(without_final_measurements(circuit))
    assert actual.data == pytest.approx(ideal.data, abs=1e-14)


@pytest.mark.parametrize(
    ("timing", "alias_kind"),
    [
        pytest.param("alap", "exact", id="preset-scheduling"),
        pytest.param("dd", "exact", id="dd-with-inserted-pulses"),
        pytest.param("alap", "near", id="nearby-fixed-registration"),
        pytest.param("alap", "unsafe", id="unsafe-built-in-spelling"),
        pytest.param("none", "exact", id="unscheduled"),
    ],
)
def test_preset_dispatches_the_calibration_used_to_schedule_an_ordinary_u(
    timing, alias_kind
):
    target = Target(num_qubits=1, dt=1e-9, pulse_alignment=16, acquire_alignment=16)
    native = InstructionProperties(duration=16e-9, error=0.01)
    target.add_instruction(
        UGate(Parameter("theta"), Parameter("phi"), Parameter("lambda")), {(0,): native}
    )
    parameters = [0.41, -0.76, 0.23]
    alias_parameters = (
        [nextafter(parameters[0], inf), *parameters[1:]]
        if alias_kind == "near"
        else parameters
    )
    target.add_instruction(
        UGate(*alias_parameters),
        {(0,): InstructionProperties(duration=48e-9, error=0.2)},
        name="x" if alias_kind == "unsafe" else "precise_u",
    )
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    target.add_instruction(
        Measure(), {(0,): InstructionProperties(duration=16e-9, error=0.05)}
    )
    if alias_kind != "unsafe":
        target.add_instruction(XGate(), {(0,): native})
    backend = (
        _AlapScheduledBackend(target)
        if timing == "alap"
        else SimpleNamespace(target=target, dt=target.dt)
    )
    circuit = QuantumCircuit(1, 1, global_phase=0.37)
    circuit.append(UGate(*parameters, label="calibrated_rotation"), [0])
    if timing == "dd":
        circuit.delay(160, 0)
    circuit.measure(0, 0)

    compiled, metrics = pipeline.compile_one(
        circuit,
        backend,
        StrategySpec(
            optimization_level=0, dynamical_decoupling=timing == "dd", dd_sequence="XX"
        ),
    )

    scheduled_alias = timing != "none" and alias_kind == "exact"
    pulse = compiled.data[0]
    assert pulse.operation.name == ("precise_u" if scheduled_alias else "u")
    assert pulse.operation.params == parameters
    assert pulse.operation.label == "calibrated_rotation"
    assert compiled.data[-1].operation.name == "measure"
    assert all(entry.qubits == (compiled.qubits[0],) for entry in compiled.data)
    assert sum(_counts_from_target_registrations(compiled, target).values()) == 8
    dd_pulses = compiled.count_ops().get("x", 0)
    assert dd_pulses == (2 if timing == "dd" else 0)
    assert metrics["dd_applied"] is (timing == "dd")
    if timing == "none":
        assert getattr(compiled, "op_start_times", None) is None
    else:
        duration = 48 if scheduled_alias else 16
        idle = 160 if timing == "dd" else 0
        assert compiled.op_start_times[0] == 0
        assert compiled.op_start_times[-1] == duration + idle
    if alias_kind == "unsafe":
        from qbalance.transpile._dd_padding import schedule_requires_repair

        assert not schedule_requires_repair(
            compiled, target, compiled.op_start_times, 0
        )
    error = 0.2 if scheduled_alias else 0.01
    assert metrics["estimated_error"] == pytest.approx(
        1 - (1 - error) * (1 - 0.01) ** dd_pulses * (1 - 0.05)
    )
    implementation = QuantumCircuit(1, global_phase=compiled.global_phase)
    for entry in compiled.data:
        if entry.operation.name not in {"delay", "measure"}:
            implementation.append(entry.operation, [0])
    ideal = QuantumCircuit(1, global_phase=circuit.global_phase)
    ideal.u(*parameters, 0)
    assert Operator(implementation).data == pytest.approx(
        Operator(ideal).data, abs=1e-14
    )


@pytest.mark.skipif(
    not hasattr(Target, "has_angle_bounds"), reason="Qiskit has no angle bounds"
)
def test_preset_keeps_the_calibrated_u_alias_after_optimized_angle_repair():
    target = Target(num_qubits=1, dt=1e-9)
    target.add_instruction(
        RXGate(0.3), {(0,): InstructionProperties(duration=12e-9, error=0.01)}
    )
    target.add_instruction(
        UGate(Parameter("theta"), Parameter("phi"), Parameter("lambda")),
        {(0,): InstructionProperties(duration=18e-9, error=0.02)},
        angle_bounds=[(0, pi), (0, tau), (0, tau)],
    )
    parameters = [0.4, 3 * pi / 2, pi / 2]
    target.add_instruction(
        UGate(*parameters),
        {(0,): InstructionProperties(duration=16e-9, error=0.004)},
        name="optimal_u",
    )
    target.add_instruction(
        Measure(), {(0,): InstructionProperties(duration=24e-9, error=0.03)}
    )
    circuit = QuantumCircuit(1, 1, global_phase=0.37)
    circuit.rx(0.4, 0)
    circuit.measure(0, 0)

    compiled, metrics = pipeline.compile_one(
        circuit,
        _AlapScheduledBackend(target),
        StrategySpec(optimization_level=3, layout_method="trivial"),
    )

    pulse, readout = compiled.data
    assert pulse.qubits == readout.qubits == (compiled.qubits[0],)
    assert pulse.operation.name == "optimal_u"
    assert pulse.operation.params == parameters
    assert readout.operation.name == "measure"
    assert compiled.op_start_times == [0, 16]
    assert sum(_counts_from_target_registrations(compiled, target).values()) == 8
    assert metrics["estimated_error"] == pytest.approx(1 - (1 - 0.004) * (1 - 0.03))
    implementation = QuantumCircuit(1, global_phase=compiled.global_phase)
    implementation.append(pulse.operation, [0])
    ideal = Operator(without_final_measurements(circuit))
    assert Operator(implementation).data == pytest.approx(ideal.data, abs=1e-14)


@pytest.mark.parametrize("parameters", [[], [0.3], [0.5]])
def test_preset_validates_fixed_parameters_of_native_custom_instructions(parameters):
    target = Target(num_qubits=2)
    target.add_instruction(Instruction("custom_pulse", 1, 0, [0.5]), {(0,): None})
    target.add_instruction(CXGate(), {(0, 1): None, (1, 0): None})
    circuit = QuantumCircuit(1, global_phase=0.3)
    circuit.append(Instruction("custom_pulse", 1, 0, parameters), [0])
    backend = SimpleNamespace(target=target)
    spec = StrategySpec(optimization_level=0)

    if parameters == [0.5]:
        compiled, _ = pipeline.compile_one(circuit, backend, spec)
        assert compiled.data[0].operation == circuit.data[0].operation
        assert compiled.find_bit(compiled.data[0].qubits[0]).index == 0
        assert compiled.layout.final_index_layout() == [0]
        assert compiled.global_phase == pytest.approx(circuit.global_phase)
    else:
        with pytest.raises(
            TranspilerError, match=r"unsupported 'custom_pulse' on \(0,\)"
        ):
            pipeline.compile_one(circuit, backend, spec)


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


@pytest.mark.parametrize("level, native_x", [(0, True), (3, True), (0, False)])
def test_preset_preserves_custom_gate_semantics_when_its_name_is_native(
    level, native_x
):
    target = Target(num_qubits=2)
    if native_x:
        target.add_instruction(XGate(), {(0,): None, (1,): None})
    target.add_instruction(HGate(), {(0,): None, (1,): None})
    target.add_instruction(ZGate(), {(0,): None, (1,): None})
    target.add_instruction(CXGate(), {(0, 1): None, (1, 0): None})
    target.add_instruction(Measure(), {(0,): None, (1,): None})
    definition = QuantumCircuit(1, name="x", global_phase=0.3)
    definition.z(0)
    circuit = QuantumCircuit(1, 1)
    circuit.h(0)
    circuit.append(definition.to_gate(), [0])
    circuit.h(0)
    circuit.measure(0, 0)

    compiled, _ = pipeline.compile_one(
        circuit, SimpleNamespace(target=target), StrategySpec(optimization_level=level)
    )

    assert compiled.layout is not None
    unitary = Operator.from_circuit(without_final_measurements(compiled))
    ideal = QuantumCircuit(2, global_phase=definition.global_phase)
    ideal.x(0)
    assert unitary.data == pytest.approx(Operator(ideal).data, abs=1e-14)
    assert BasicSimulator().run(compiled, shots=8).result().get_counts() == {"1": 8}


@pytest.mark.parametrize(
    ("level", "with_target"),
    [(0, True), (3, True), (0, False)],
    ids=["preset-level-0", "preset-level-3", "basis-only"],
)
def test_compile_ensemble_distinguishes_annotated_bases_with_the_same_native_name(
    level, with_target
):
    if with_target:
        backend = GenericBackendV2(2, coupling_map=[[0, 1], [1, 0]], seed=8)
    else:
        backend = SimpleNamespace(
            configuration=lambda: SimpleNamespace(basis_gates=["rz", "sx", "x", "cx"])
        )
    z_definition = QuantumCircuit(1, global_phase=0.3)
    z_definition.z(0)
    s_definition = QuantumCircuit(1)
    s_definition.s(0)
    circuit = QuantumCircuit(2, global_phase=0.17)
    for definition in (z_definition, s_definition):
        base = Gate("x", 1, [])
        base.definition = definition
        circuit.append(AnnotatedOperation(base, ControlModifier(1)), [0, 1])

    (compiled,), _ = pipeline.compile_ensemble(
        circuit, backend, StrategySpec(optimization_level=level)
    )

    if with_target:
        assert compiled.layout is not None
    assert [entry.operation.base_op.name for entry in circuit.data] == ["x", "x"]
    ideal = QuantumCircuit(2, global_phase=0.17)
    ideal.p(0.3, 0)
    ideal.cz(0, 1)
    ideal.cp(pi / 2, 0, 1)
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(ideal).data, abs=1e-14
    )


@pytest.mark.parametrize("level", [0, 3])
def test_compile_ensemble_preserves_parameters_of_an_annotated_native_name_collision(
    level,
):
    backend = GenericBackendV2(2, coupling_map=[[0, 1], [1, 0]], seed=8)
    phase = Parameter("phase")
    control_phase = Parameter("control_phase")
    definition = QuantumCircuit(1)
    definition.rz(phase, 0)
    base = Gate("x", 1, [phase])
    base.definition = definition
    circuit = QuantumCircuit(2, global_phase=0.17)
    circuit.rz(control_phase, 0)
    circuit.append(AnnotatedOperation(base, ControlModifier(1)), [0, 1])

    (compiled,), _ = pipeline.compile_ensemble(
        circuit, backend, StrategySpec(optimization_level=level)
    )

    assert compiled.layout is not None
    assert circuit.data[-1].operation.base_op.name == "x"
    assert set(compiled.parameters) == {phase, control_phase}
    for angle, control_angle in [(0.3, -0.4), (-0.8, 0.2)]:
        ideal = QuantumCircuit(2, global_phase=0.17)
        ideal.rz(control_angle, 0)
        ideal.crz(angle, 0, 1)
        bound = compiled.assign_parameters({phase: angle, control_phase: control_angle})
        assert Operator.from_circuit(bound).data == pytest.approx(
            Operator(ideal).data, abs=1e-14
        )


def test_compile_ensemble_expands_a_nested_annotated_collision_in_control_flow():
    backend = GenericBackendV2(
        2, basis_gates=["rz", "sx", "x", "cz"], seed=0, control_flow=True
    )
    inner = QuantumCircuit(1, name="x", global_phase=0.12)
    inner.ry(0.3, 0)
    outer = QuantumCircuit(1, name="outer", global_phase=0.37)
    outer.append(inner.to_gate(), [0])
    circuit = QuantumCircuit(2, 1)
    circuit.h(0)
    circuit.measure(0, 0)
    with circuit.if_test((circuit.clbits[0], True)):
        circuit.append(
            AnnotatedOperation(outer.to_gate(), ControlModifier(1, 0)), [0, 1]
        )

    (compiled,), _ = pipeline.compile_ensemble(
        circuit, backend, StrategySpec(optimization_level=0, layout_method="trivial")
    )

    (branch,) = [
        entry for entry in compiled.data if isinstance(entry.operation, IfElseOp)
    ]
    assert compiled.layout.final_index_layout() == [0, 1]
    assert [compiled.find_bit(qubit).index for qubit in branch.qubits] == [0, 1]
    ideal = QuantumCircuit(2)
    ideal.x(0)
    ideal.p(0.49, 0)
    ideal.cry(0.3, 0, 1)
    ideal.x(0)
    assert Operator(branch.operation.blocks[0]).equiv(Operator(ideal))


def test_compile_ensemble_preserves_an_annotated_gate_subclass():
    class CustomGate(Gate):
        def __init__(self):
            super().__init__("x", 1, [])
            self.definition = QuantumCircuit(1)
            self.definition.z(0)

    backend = GenericBackendV2(2, basis_gates=["rz", "sx", "x", "cx"], seed=8)
    circuit = QuantumCircuit(2)
    circuit.append(AnnotatedOperation(CustomGate(), ControlModifier(1)), [0, 1])

    (compiled,), _ = pipeline.compile_ensemble(
        circuit, backend, StrategySpec(optimization_level=0)
    )

    expected = QuantumCircuit(2)
    expected.cz(0, 1)
    assert Operator.from_circuit(compiled).equiv(Operator(expected))
    assert circuit.data[0].operation.base_op.name == "x"


@pytest.mark.parametrize("inner_state", [0, 1])
@pytest.mark.parametrize("name", ["cx", "custom_control"])
def test_compile_ensemble_preserves_a_controlled_definition_under_annotation(
    inner_state, name
):
    base = Gate("x", 1, [])
    base.definition = QuantumCircuit(1)
    base.definition.z(0)
    closed = QuantumCircuit(2)
    closed.cz(0, 1)
    inner = ControlledGate(
        name,
        2,
        [],
        num_ctrl_qubits=1,
        ctrl_state=inner_state,
        definition=closed,
        base_gate=base,
    )
    backend = GenericBackendV2(3, basis_gates=["rz", "sx", "x", "cx"], seed=8)
    circuit = QuantumCircuit(3)
    circuit.append(AnnotatedOperation(inner, ControlModifier(1)), [0, 1, 2])

    (compiled,), _ = pipeline.compile_ensemble(
        circuit, backend, StrategySpec(optimization_level=3)
    )

    expected = QuantumCircuit(3)
    if inner_state == 0:
        expected.x(1)
    expected.h(2)
    expected.ccx(0, 1, 2)
    expected.h(2)
    if inner_state == 0:
        expected.x(1)
    assert Operator.from_circuit(compiled).equiv(Operator(expected))


def test_preset_expands_a_named_collision_inside_supported_control_flow():
    qiskit_aer = pytest.importorskip("qiskit_aer")
    target = Target(num_qubits=2)
    for gate in (XGate(), HGate(), ZGate(), Measure()):
        target.add_instruction(gate, {(0,): None, (1,): None})
    target.add_instruction(CXGate(), {(0, 1): None, (1, 0): None})
    target.add_instruction(IfElseOp, name="if_else")
    definition = QuantumCircuit(1, name="x")
    definition.z(0)
    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.measure(0, 0)
    with circuit.if_test((circuit.clbits[0], True)):
        circuit.h(1)
        circuit.append(definition.to_gate(), [1])
        circuit.h(1)
    circuit.measure(1, 1)

    compiled, _ = pipeline.compile_one(
        circuit, SimpleNamespace(target=target), StrategySpec(optimization_level=0)
    )

    block = next(
        entry.operation.blocks[0]
        for entry in compiled.data
        if isinstance(entry.operation, IfElseOp)
    )
    assert [entry.operation.name for entry in block.data] == ["h", "z", "h"]
    assert qiskit_aer.AerSimulator().run(compiled, shots=8).result().get_counts() == {
        "11": 8
    }


@pytest.mark.parametrize("same_definition", [False, True])
@pytest.mark.parametrize("use_subclass", [False, True])
def test_preset_checks_definitions_of_custom_gates_with_the_same_name(
    same_definition, use_subclass
):
    class CalibratedGate(Gate):
        def __init__(self, definition):
            super().__init__(definition.name, definition.num_qubits, [])
            self.definition = definition

    gate_from_definition = CalibratedGate if use_subclass else QuantumCircuit.to_gate
    target = Target(num_qubits=2)
    native_definition = QuantumCircuit(1, name="calibrated")
    native_definition.x(0)
    native = gate_from_definition(native_definition)
    target.add_instruction(native, {(0,): None, (1,): None})
    target.add_instruction(ZGate(), {(0,): None, (1,): None})
    target.add_instruction(CXGate(), {(0, 1): None, (1, 0): None})
    circuit = QuantumCircuit(1)
    definition = QuantumCircuit(1, name="calibrated")
    if same_definition:
        definition.x(0)
    else:
        definition.z(0)
    circuit.append(gate_from_definition(definition), [0])

    compiled, _ = pipeline.compile_one(
        circuit, SimpleNamespace(target=target), StrategySpec(optimization_level=0)
    )

    assert compiled.layout is not None
    assert [entry.operation.name for entry in compiled.data] == [
        "calibrated" if same_definition else "z"
    ]
    ideal = QuantumCircuit(2)
    ideal.compose(definition, [0], inplace=True)
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(ideal).data, abs=1e-14
    )


@pytest.mark.parametrize("control_state", [0, 1])
@pytest.mark.parametrize("difference", ["none", "base", "definition"])
def test_preset_checks_exact_controlled_gate_target_identity(control_state, difference):
    def controlled(base, body_gate):
        definition = QuantumCircuit(2)
        definition.append(body_gate, [0, 1])
        return ControlledGate(
            "calibrated_control",
            2,
            [],
            num_ctrl_qubits=1,
            ctrl_state=control_state,
            base_gate=base,
            definition=definition,
        )

    target = Target(num_qubits=2)
    native = controlled(XGate(), CXGate())
    target.add_instruction(native, {(0, 1): InstructionProperties(error=0.1)})
    target.add_instruction(CXGate(), {(0, 1): InstructionProperties(error=0.02)})
    target.add_instruction(CZGate(), {(0, 1): InstructionProperties(error=0.02)})
    target.add_instruction(XGate(), {(0,): InstructionProperties(error=0.0)})
    body_gate = CZGate() if difference == "definition" else CXGate()
    input_gate = controlled(ZGate() if difference == "base" else XGate(), body_gate)
    circuit = QuantumCircuit(2)
    circuit.append(input_gate, [0, 1])

    compiled, metrics = pipeline.compile_one(
        circuit, SimpleNamespace(target=target), StrategySpec(optimization_level=0)
    )

    if difference == "none":
        expected_names = [native.name]
    elif control_state == 0:
        expected_names = ["x", body_gate.name, "x"]
    else:
        expected_names = [body_gate.name]
    assert [entry.operation.name for entry in compiled.data] == expected_names
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(circuit).data, abs=1e-14
    )
    assert metrics["estimated_error"] == pytest.approx(
        0.1 if difference == "none" else 0.02
    )


def test_preset_rejects_conflicting_exact_controlled_gate_without_an_alternative():
    native_body = QuantumCircuit(2)
    native_body.cx(0, 1)
    native = ControlledGate(
        "calibrated_control",
        2,
        [],
        num_ctrl_qubits=1,
        base_gate=XGate(),
        definition=native_body,
    )
    target = Target(num_qubits=2)
    target.add_instruction(native, {(0, 1): None})
    conflicting = native.copy()
    conflicting.definition = QuantumCircuit(2)
    conflicting.definition.cz(0, 1)
    circuit = QuantumCircuit(2)
    circuit.append(conflicting, [0, 1])

    with pytest.raises(TranspilerError, match="[Tt]ranslate"):
        pipeline.compile_one(
            circuit, SimpleNamespace(target=target), StrategySpec(optimization_level=0)
        )


@pytest.mark.parametrize("control_state", [0, 1])
def test_preset_checks_native_control_state_under_a_target_alias(control_state):
    open_control = CXGate(ctrl_state=0)
    target = Target(num_qubits=2)
    target.add_instruction(open_control, {(0, 1): None}, name="cx")
    backend = SimpleNamespace(target=target)
    spec = StrategySpec(optimization_level=0)
    circuit = QuantumCircuit(2)
    circuit.append(CXGate(ctrl_state=control_state), [0, 1])

    if control_state == 1:
        with pytest.raises(TranspilerError, match="[Tt]ranslate"):
            pipeline.compile_one(circuit, backend, spec)
    else:
        compiled, _ = pipeline.compile_one(circuit, backend, spec)
        assert compiled.data[0].operation.ctrl_state == 0
        assert Operator.from_circuit(compiled).data == pytest.approx(
            Operator(open_control).data, abs=1e-14
        )


@pytest.mark.parametrize("level", [0, 3])
def test_preset_keeps_the_alias_of_a_conflicting_standard_gate(level):
    from qiskit.circuit.library import ZGate

    target = Target(num_qubits=1, dt=1e-9)
    target.add_instruction(
        ZGate(), {(0,): InstructionProperties(duration=16e-9, error=0.3)}, name="x"
    )
    target.add_instruction(
        XGate(),
        {(0,): InstructionProperties(duration=32e-9, error=0.02)},
        name="drive_x",
    )
    unrelated = QuantumCircuit(1, name="drive_x")
    unrelated.y(0)
    target.add_instruction(unrelated.to_gate(), {(0,): None}, name="other_pulse")
    target.add_instruction(Measure(), {(0,): InstructionProperties(duration=16e-9)})
    circuit = QuantumCircuit(1, 1)
    circuit.append(XGate(label="prepare"), [0])
    circuit.measure(0, 0)

    compiled, metrics = pipeline.compile_one(
        circuit, _AlapScheduledBackend(target), StrategySpec(optimization_level=level)
    )

    assert [entry.operation.name for entry in compiled.data] == ["drive_x", "measure"]
    assert compiled.data[0].operation.label == "prepare"
    assert compiled.op_start_times == [0, 32]
    assert metrics["estimated_error"] == pytest.approx(1 - 0.98**2)
    unitary = QuantumCircuit(1, global_phase=compiled.global_phase)
    unitary.append(compiled.data[0].operation, [0])
    assert Operator(unitary).data == pytest.approx(Operator(XGate()).data)


def test_error_estimate_uses_only_the_calibration_of_a_required_alias():
    target = Target(num_qubits=1)
    target.add_instruction(ZGate(), {(0,): InstructionProperties(error=0.3)}, name="x")
    target.add_instruction(XGate(), {(0,): None}, name="drive_x")
    other_pulse = QuantumCircuit(1, name="drive_x")
    other_pulse.x(0)
    target.add_instruction(
        other_pulse.to_gate(),
        {(0,): InstructionProperties(error=0.75)},
        name="other_pulse",
    )
    circuit = QuantumCircuit(1)
    circuit.x(0)

    compiled, metrics = pipeline.compile_one(
        circuit, SimpleNamespace(target=target), StrategySpec(optimization_level=0)
    )

    assert compiled.data[0].operation.name == "drive_x"
    assert metrics["estimated_error"] == pytest.approx(0.001)


@pytest.mark.parametrize("control_state", [0, 1])
@pytest.mark.parametrize("level", [0, 3])
def test_preset_keeps_a_conflicting_custom_controlled_gate_alias(control_state, level):
    from qiskit.circuit.library import ZGate

    native_body = QuantumCircuit(2)
    native_body.cx(0, 1)
    input_body = QuantumCircuit(2)
    input_body.cz(0, 1)
    native = ControlledGate(
        "calibrated",
        2,
        [],
        num_ctrl_qubits=1,
        ctrl_state=control_state,
        base_gate=XGate(),
        definition=native_body,
    )
    incoming = ControlledGate(
        "calibrated",
        2,
        [],
        num_ctrl_qubits=1,
        ctrl_state=control_state,
        base_gate=ZGate(),
        definition=input_body,
    )
    target = Target(num_qubits=2)
    target.add_instruction(native, {(0, 1): InstructionProperties(error=0.2)})
    target.add_instruction(
        incoming, {(0, 1): InstructionProperties(error=0.04)}, name="alternate_control"
    )
    circuit = QuantumCircuit(2)
    circuit.append(incoming, [0, 1])

    compiled, metrics = pipeline.compile_one(
        circuit, SimpleNamespace(target=target), StrategySpec(optimization_level=level)
    )

    assert [entry.operation.name for entry in compiled.data] == ["alternate_control"]
    assert Operator.from_circuit(compiled).data == pytest.approx(Operator(circuit).data)
    assert metrics["estimated_error"] == pytest.approx(0.04)


def test_preset_expands_a_conflict_when_its_alias_cannot_use_the_physical_wire():
    from qiskit.circuit.library import ZGate

    native_body = QuantumCircuit(1, name="calibrated")
    native_body.x(0)
    input_body = QuantumCircuit(1, name="calibrated")
    input_body.z(0)
    target = Target(num_qubits=2)
    target.add_instruction(native_body.to_gate(), {(0,): None})
    target.add_instruction(input_body.to_gate(), {(1,): None}, name="drive_z")
    target.add_instruction(ZGate(), {(0,): None})
    target.add_instruction(CXGate(), {(0, 1): None})
    circuit = QuantumCircuit(1)
    circuit.append(input_body.to_gate(), [0])

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, layout_method="trivial"),
    )

    assert [entry.operation.name for entry in compiled.data] == ["z"]
    assert compiled.layout.final_index_layout() == [0]


@pytest.mark.parametrize("conflicting_native_name", [False, True])
def test_preset_keeps_a_required_alias_on_the_outer_wire_of_a_loop(
    conflicting_native_name,
):
    from qiskit.circuit import ForLoopOp

    target = Target(num_qubits=2)
    if conflicting_native_name:
        target.add_instruction(
            ZGate(), {(1,): InstructionProperties(error=0.2)}, name="x"
        )
    target.add_instruction(
        XGate(), {(1,): InstructionProperties(error=0.05)}, name="drive_x"
    )
    target.add_instruction(ForLoopOp, name="for_loop")
    body = QuantumCircuit(1)
    body.x(0)
    circuit = QuantumCircuit(2)
    circuit.for_loop(range(3), None, body, [1], [])

    compiled, metrics = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, layout_method="trivial"),
    )

    (entry,) = compiled.data
    assert compiled.find_bit(entry.qubits[0]).index == 1
    (pulse,) = entry.operation.blocks[0].data
    assert pulse.operation.name == "drive_x"
    assert target.instruction_supported(operation_name=pulse.operation.name, qargs=(1,))
    assert Operator(pulse.operation).data == pytest.approx(Operator(XGate()).data)
    assert metrics["estimated_error"] == pytest.approx(1 - 0.95**3)


def test_preset_keeps_a_switch_label_when_rewriting_a_target_alias():
    from qiskit.circuit import SwitchCaseOp
    from qiskit.circuit.controlflow import CASE_DEFAULT

    target = Target(num_qubits=2)
    target.add_instruction(RXGate(0.3))
    target.add_instruction(RXGate(pi), name="drive_rx")
    target.add_instruction(HGate())
    target.add_instruction(Measure())
    target.add_instruction(SwitchCaseOp, name="switch_case")
    selected = QuantumCircuit(1, 1, global_phase=0.13)
    selected.append(RXGate(pi, label="logical_pulse"), [0])
    otherwise = QuantumCircuit(1, 1, global_phase=0.19)
    otherwise.h(0)
    circuit = QuantumCircuit(2, 2, global_phase=0.37)
    circuit.append(
        SwitchCaseOp(
            circuit.clbits[1],
            [((0, 1), selected), (CASE_DEFAULT, otherwise)],
            label="calibrated_switch",
        ),
        [1],
        [1],
    )
    circuit.measure(1, 1)

    compiled, _ = pipeline.compile_one(
        circuit, SimpleNamespace(target=target), StrategySpec(optimization_level=0)
    )

    entry, measurement = compiled.data
    assert entry.operation.label == "calibrated_switch"
    assert entry.operation.target == compiled.clbits[1]
    assert entry.qubits == measurement.qubits == (compiled.qubits[1],)
    assert entry.clbits == measurement.clbits == (compiled.clbits[1],)
    (values, body), (remaining, default) = entry.operation.cases_specifier()
    assert values == (0, 1)
    assert remaining == (CASE_DEFAULT,)
    (pulse,) = body.data
    assert pulse.operation.name == "drive_rx"
    assert pulse.operation.label == "logical_pulse"
    assert target.instruction_supported(
        operation_name=pulse.operation.name, qargs=(1,), parameters=[pi]
    )
    assert Operator(body).data == pytest.approx(Operator(selected).data, abs=1e-14)
    assert Operator(default).data == pytest.approx(Operator(otherwise).data, abs=1e-14)
    assert compiled.global_phase == circuit.global_phase


@pytest.mark.parametrize(
    ("registration", "control_state", "expected_name", "gate_error"),
    [
        pytest.param("alias", 1, "drive_cx", 0.173, id="closed-directed-alias"),
        pytest.param("alias", 0, "drive_cx", 0.173, id="open-directed-alias"),
        pytest.param("canonical", 1, "cx", 0.041, id="co-registered-canonical"),
        pytest.param("reverse", 1, None, None, id="reverse-only-rejected"),
    ],
)
def test_preset_dispatches_exact_cx_on_nested_physical_wires(
    registration, control_state, expected_name, gate_error
):
    from qiskit.circuit import SwitchCaseOp
    from qiskit.circuit.controlflow import CASE_DEFAULT

    control_and_target = (2, 0)
    target = Target(num_qubits=3)
    alias_wires = (
        control_and_target[::-1] if registration == "reverse" else control_and_target
    )
    target.add_instruction(
        CXGate(ctrl_state=control_state),
        {alias_wires: InstructionProperties(error=0.173)},
        name="drive_cx",
    )
    if registration == "canonical":
        target.add_instruction(
            CXGate(), {control_and_target: InstructionProperties(error=0.041)}
        )
    no_error = InstructionProperties(error=0)
    target.add_instruction(XGate(), {(0,): no_error, (1,): no_error, (2,): no_error})
    target.add_instruction(SwitchCaseOp, name="switch_case")
    selected = QuantumCircuit(2, 2, global_phase=0.19)
    selected.append(CXGate(ctrl_state=control_state, label="logical_entangler"), [0, 1])
    otherwise = QuantumCircuit(2, 2, global_phase=0.31)
    otherwise.x(1)
    circuit = QuantumCircuit(3, 2, global_phase=0.37)
    circuit.append(
        SwitchCaseOp(
            circuit.cregs[0],
            [((0, 2), selected), (CASE_DEFAULT, otherwise)],
            label="conditional_cx",
        ),
        control_and_target,
        circuit.clbits,
    )
    backend = SimpleNamespace(target=target)
    spec = StrategySpec(
        optimization_level=0,
        layout_method="trivial",
        routing_method="sabre",
        seed_transpiler=27,
    )
    if registration == "reverse":
        with pytest.raises(TranspilerError, match="[Tt]ranslate|unsupported"):
            pipeline.compile_one(circuit, backend, spec)
        return

    compiled, metrics = pipeline.compile_one(circuit, backend, spec)

    assert compiled.layout.final_index_layout() == [0, 1, 2]
    assert compiled.global_phase == circuit.global_phase
    (switch,) = compiled.data
    assert switch.operation.label == "conditional_cx"
    assert switch.operation.target == compiled.cregs[0]
    assert switch.clbits == tuple(compiled.clbits)
    (selected_keys, active), (default_keys, default) = (
        switch.operation.cases_specifier()
    )
    assert (selected_keys, default_keys) == ((0, 2), (CASE_DEFAULT,))
    (pulse,) = active.data
    assert pulse.operation.name == expected_name
    assert pulse.operation.label == "logical_entangler"
    wires = tuple(compiled.find_bit(bit).index for bit in switch.qubits)
    assert (
        tuple(wires[active.find_bit(bit).index] for bit in pulse.qubits)
        == control_and_target
    )
    assert target.instruction_supported(
        operation_name=expected_name, qargs=control_and_target
    )
    if registration == "alias":
        (native,) = pulse.operation.definition.data
        assert native.operation.ctrl_state == control_state
    assert metrics["estimated_error"] == pytest.approx(gate_error)
    assert Operator(default).data == pytest.approx(Operator(otherwise).data, abs=1e-14)

    physical = QuantumCircuit(3, 2, global_phase=compiled.global_phase)
    physical.compose(active, qubits=wires, inplace=True)
    expected = QuantumCircuit(
        3, global_phase=circuit.global_phase + selected.global_phase
    )
    expected.append(CXGate(ctrl_state=control_state), control_and_target)
    assert Operator(physical).data == pytest.approx(Operator(expected).data, abs=1e-14)
    for start, outcome in [
        ("100", "101" if control_state else "100"),
        ("001", "001" if control_state else "000"),
    ]:
        probs = Statevector.from_label(start).evolve(physical).probabilities_dict()
        assert probs == pytest.approx({outcome: 1.0})


@pytest.mark.parametrize(
    ("remote", "native_swap"),
    [
        pytest.param(False, True, id="adjacent"),
        pytest.param(True, True, id="native-swap"),
        pytest.param(True, False, id="synthesized-swap"),
    ],
)
def test_preset_keeps_nested_switch_labels_through_sabre_routing(remote, native_swap):
    from qiskit.circuit import ClassicalRegister, SwitchCaseOp
    from qiskit.circuit.controlflow import CASE_DEFAULT

    backend = GenericBackendV2(
        3,
        basis_gates=["rz", "sx", "cx", "swap" if native_swap else "x"],
        coupling_map=CouplingMap.from_line(3),
        seed=311,
        control_flow=True,
    )
    if native_swap:
        # The required alias keeps native blocks out of stock basis synthesis.
        backend.target.add_instruction(XGate(), {(2,): None}, name="drive_x")
    inner_selected = QuantumCircuit(2, 1, global_phase=0.21)
    inner_selected.cx(0, 1)
    inner_default = QuantumCircuit(2, 1, global_phase=0.24)
    inner_default.cx(1, 0)
    outer_default = QuantumCircuit(2, 3, global_phase=0.17)
    outer_default.x(1)
    circuit = QuantumCircuit(3, 3, global_phase=0.37)
    selector = ClassicalRegister(2, "selector")
    circuit.add_register(selector)
    logical_qubits = [0, 2] if remote else [1, 2]
    circuit.cx(*logical_qubits)
    labels = [
        ("route_select", "qiskit.transpiler.internal.routing.protection.barrier"),
        ("route_select_next", "nested_select_next"),
    ]
    for outer_label, inner_label in labels:
        # The two switches differ only by their labels.
        outer_selected = QuantumCircuit(2, 3, global_phase=0.13)
        outer_selected.append(
            SwitchCaseOp(
                outer_selected.clbits[2],
                [(0, inner_selected), (CASE_DEFAULT, inner_default)],
                label=inner_label,
            ),
            [0, 1],
            [2],
        )
        circuit.append(
            SwitchCaseOp(
                selector,
                [((0, 2), outer_selected), (CASE_DEFAULT, outer_default)],
                label=outer_label,
            ),
            logical_qubits,
            [*selector, circuit.clbits[2]],
        )
    circuit.measure(range(3), range(3))

    compiled, _ = pipeline.compile_one(
        circuit,
        backend,
        StrategySpec(
            optimization_level=0,
            layout_method="trivial",
            routing_method="sabre",
            seed_transpiler=311,
        ),
    )

    final_layout = compiled.layout.final_index_layout()
    assert final_layout == ([1, 0, 2] if remote else [0, 1, 2])
    assert "barrier" not in compiled.count_ops()
    physical = QuantumCircuit(3, global_phase=compiled.global_phase)
    for entry in compiled.data:
        name = entry.operation.name
        if name in {"cx", "swap"}:
            qargs = tuple(compiled.find_bit(bit).index for bit in entry.qubits)
            assert backend.target.instruction_supported(
                operation_name=name, qargs=qargs
            )
            physical.append(entry.operation, qargs)
    if remote:
        assert physical.count_ops() == (
            {"cx": 1, "swap": 1} if native_swap else {"cx": 4}
        )
    expected = QuantumCircuit(3, global_phase=circuit.global_phase)
    expected.cx(*logical_qubits)
    if remote:
        expected.swap(0, 1)
    assert Operator(physical).data == pytest.approx(Operator(expected).data, abs=1e-14)
    assert sorted(
        (
            compiled.find_bit(entry.clbits[0]).index,
            compiled.find_bit(entry.qubits[0]).index,
        )
        for entry in compiled.data
        if entry.operation.name == "measure"
    ) == list(enumerate(final_layout))

    outer_switches = [
        entry for entry in compiled.data if isinstance(entry.operation, SwitchCaseOp)
    ]
    source_switches = [
        entry for entry in circuit.data if isinstance(entry.operation, SwitchCaseOp)
    ]
    for outer, source, (outer_label, inner_label) in zip(
        outer_switches, source_switches, labels, strict=True
    ):
        assert type(outer.operation) is SwitchCaseOp
        assert outer.operation.label == outer_label
        assert "replace_blocks" not in vars(outer.operation)
        assert source.operation.label == outer_label
        assert "replace_blocks" not in vars(source.operation)
        assert outer.operation.target == compiled.cregs[1]
        assert outer.qubits == (compiled.qubits[1], compiled.qubits[2])
        assert outer.clbits == (*compiled.cregs[1], compiled.clbits[2])
        (outer_keys, outer_body), (outer_fallback, otherwise) = (
            outer.operation.cases_specifier()
        )
        assert (outer_keys, outer_fallback) == ((0, 2), (CASE_DEFAULT,))
        assert (outer_body.num_qubits, outer_body.num_clbits) == (2, 3)
        assert outer_body.global_phase == 0.13
        (default_pulse,) = otherwise.data
        assert default_pulse.operation.name == ("drive_x" if native_swap else "x")
        assert Operator(otherwise).data == pytest.approx(
            Operator(outer_default).data, abs=1e-14
        )

        (inner,) = outer_body.data
        assert type(inner.operation) is SwitchCaseOp
        assert inner.operation.label == inner_label
        assert "replace_blocks" not in vars(inner.operation)
        source_inner = source.operation.blocks[0].data[0].operation
        assert source_inner.label == inner_label
        assert "replace_blocks" not in vars(source_inner)
        assert inner.operation.target == outer_body.clbits[2]
        assert inner.qubits == tuple(outer_body.qubits)
        assert inner.clbits == (outer_body.clbits[2],)
        (inner_keys, inner_body), (inner_fallback, inner_otherwise) = (
            inner.operation.cases_specifier()
        )
        assert (inner_keys, inner_fallback) == ((0,), (CASE_DEFAULT,))
        assert (inner_body.num_qubits, inner_body.num_clbits) == (2, 1)
        assert Operator(inner_body).data == pytest.approx(
            Operator(inner_selected).data, abs=1e-14
        )
        assert Operator(inner_otherwise).data == pytest.approx(
            Operator(inner_default).data, abs=1e-14
        )


def test_basis_translation_preserves_native_switches_without_leaking_hooks():
    from qiskit.circuit import SwitchCaseOp
    from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary
    from qiskit.converters import circuit_to_dag, dag_to_circuit
    from qiskit.transpiler.passes import BasisTranslator

    from qbalance.transpile._synthesis_switch import _basis_with_switch_labels

    leaf = QuantumCircuit(1, 1, global_phase=0.23)
    leaf.x(0)
    nested = QuantumCircuit(1, 1, global_phase=0.13)
    nested.append(
        SwitchCaseOp(nested.clbits[0], [(0, leaf)], label="nested"),
        [0],
        [0],
    )
    circuit = QuantumCircuit(2, 2, global_phase=0.41)
    circuit.append(
        SwitchCaseOp(circuit.clbits[0], [(0, nested)], label="first"), [0], [0]
    )
    circuit.append(
        SwitchCaseOp(circuit.clbits[1], [(0, leaf)], label="second"),
        [1],
        [1],
    )
    translator = BasisTranslator(SessionEquivalenceLibrary, ["x", "switch_case"])
    stock_input = circuit_to_dag(circuit)
    stock_output = translator.run(stock_input)
    prepared_input = circuit_to_dag(circuit)
    output = _basis_with_switch_labels(translator.run)(prepared_input)

    assert (output is prepared_input) == (stock_output is stock_input)
    for program in (
        dag_to_circuit(output, copy_operations=False),
        dag_to_circuit(prepared_input, copy_operations=False),
        circuit,
    ):
        assert program == circuit
        first, second = program.data
        inner = first.operation.blocks[0].data[0].operation
        for operation, label in (
            (first.operation, "first"),
            (inner, "nested"),
            (second.operation, "second"),
        ):
            assert type(operation) is SwitchCaseOp
            assert operation.label == label
            assert "replace_blocks" not in vars(operation)


def test_nested_swap_repair_keeps_stock_translation_for_native_directed_swap():
    from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary
    from qiskit.circuit.library import SwapGate
    from qiskit.transpiler.passes import BasisTranslator

    from qbalance.transpile._basis_translation import _basis_with_nested_swap_repair

    target = Target(num_qubits=2)
    target.add_instruction(SwapGate(), {(0, 1): None})
    translator = BasisTranslator(SessionEquivalenceLibrary, None, target=target)
    stock_run = translator.run

    assert _basis_with_nested_swap_repair(translator, stock_run) is stock_run


@pytest.mark.parametrize(
    ("swap_name", "swap_edge"),
    [
        pytest.param("swap", (0, 1), id="canonical-forward"),
        pytest.param("swap", (1, 0), id="canonical-reverse"),
        pytest.param("routed_swap", (0, 1), id="disjoint-alias"),
    ],
)
def test_preset_uses_the_target_registration_for_a_routed_native_swap(
    swap_name, swap_edge
):
    from qiskit.circuit.library import SwapGate

    target = Target(num_qubits=3)
    target.add_instruction(
        CXGate(), {edge: None for edge in ((0, 1), (1, 0), (1, 2), (2, 1))}
    )
    target.add_instruction(SwapGate(), {swap_edge: None}, name=swap_name)
    if swap_name != "swap":
        target.add_instruction(SwapGate(), {(1, 2): None})
    circuit = QuantumCircuit(3, global_phase=0.37)
    circuit.cx(0, 2)

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(
            optimization_level=0,
            layout_method="trivial",
            routing_method="sabre",
            seed_transpiler=27,
        ),
    )

    assert compiled.layout.final_index_layout() == [1, 0, 2]
    assert [
        (
            entry.operation.name,
            tuple(compiled.find_bit(qubit).index for qubit in entry.qubits),
        )
        for entry in compiled.data
    ] == [(swap_name, swap_edge), ("cx", (1, 2))]
    assert target.instruction_supported(operation_name=swap_name, qargs=swap_edge)
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(circuit).data, abs=1e-14
    )


def test_preset_dispatches_the_calibration_used_to_schedule_a_native_swap():
    from qiskit.circuit.library import SwapGate

    target = Target(num_qubits=2, dt=1e-9)
    target.add_instruction(SwapGate(), {(0, 1): None})
    target.add_instruction(
        SwapGate(),
        {(0, 1): InstructionProperties(duration=53e-9, error=0.173)},
        name="routed_swap",
    )
    acquire = InstructionProperties(duration=16e-9, error=0)
    target.add_instruction(Measure(), {(0,): acquire, (1,): acquire})
    circuit = QuantumCircuit(2, 2, global_phase=0.37)
    circuit.append(SwapGate(label="calibrated_swap"), [0, 1])
    circuit.measure(range(2), range(2))

    spec = StrategySpec(optimization_level=0, layout_method="trivial")
    compiled, scheduled_metrics = pipeline.compile_one(
        circuit, _AlapScheduledBackend(target), spec
    )

    pulse, *measurements = compiled.data
    assert pulse.operation.name == "routed_swap"
    assert pulse.operation.label == "calibrated_swap"
    assert pulse.qubits == tuple(compiled.qubits)
    assert [entry.operation.name for entry in measurements] == ["measure", "measure"]
    assert compiled.op_start_times == [0, 53, 53]
    assert compiled._duration == 69
    assert scheduled_metrics["estimated_error"] == pytest.approx(0.173)
    assert compiled.layout.final_index_layout() == [0, 1]
    assert compiled.global_phase == circuit.global_phase
    assert Operator(pulse.operation).data == pytest.approx(
        Operator(circuit.data[0].operation).data, abs=1e-14
    )

    unscheduled, unscheduled_metrics = pipeline.compile_one(
        circuit, SimpleNamespace(target=target), spec
    )
    assert unscheduled.data[0].operation.name == "swap"
    assert getattr(unscheduled, "op_start_times", None) is None
    assert unscheduled_metrics["estimated_error"] == pytest.approx(0.01)


@pytest.mark.parametrize(
    "gate",
    [
        CPhaseGate(0.61),
        CSGate(),
        CSdgGate(),
        CZGate(),
        iSwapGate(),
        RXXGate(0.53),
        RYYGate(0.43),
        RZZGate(0.33),
        XXMinusYYGate(0.71, 0.43),
    ],
    ids=lambda gate: gate.name,
)
@pytest.mark.parametrize("aliased", [False, True], ids=["canonical", "alias"])
def test_preset_orients_a_symmetric_two_qubit_gate_to_its_registration(gate, aliased):
    name = f"{gate.name}_pulse" if aliased else gate.name
    target = Target(num_qubits=2)
    target.add_instruction(gate, {(0, 1): None}, name=name)
    circuit = QuantumCircuit(2, global_phase=0.37)
    operation = gate.to_mutable()
    operation.label = "routed gate"
    circuit.append(operation, [1, 0])

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, layout_method="trivial"),
    )

    (entry,) = compiled.data
    assert entry.operation.name == name
    assert entry.operation.label == operation.label
    assert entry.qubits == tuple(compiled.qubits)
    assert target.instruction_supported(
        operation_name=name, qargs=(0, 1), parameters=entry.operation.params
    )
    assert compiled.layout.final_index_layout() == [0, 1]
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(circuit).data, abs=1e-14
    )


@pytest.mark.parametrize(
    "gate", [CZGate(), iSwapGate(), RZZGate(0.61)], ids=lambda gate: gate.name
)
def test_recompile_orients_a_restored_symmetric_alias_to_its_registration(gate):
    from io import BytesIO

    from qiskit import qpy

    name = f"{gate.name}_pulse"
    target = Target(num_qubits=2)
    target.add_instruction(gate, {(0, 1): InstructionProperties(error=0.17)}, name=name)
    target.add_instruction(
        gate, {(1, 0): InstructionProperties(error=0.31)}, name=f"{gate.name}_other"
    )
    backend = SimpleNamespace(target=target)
    spec = StrategySpec(optimization_level=0, layout_method="trivial")
    circuit = QuantumCircuit(2)
    original = gate.to_mutable()
    original.label = "selected calibration"
    circuit.append(original, [0, 1])
    compiled, _ = pipeline.compile_one(circuit, backend, spec)
    assert compiled.data[0].operation.name == name
    stream = BytesIO()
    qpy.dump(compiled, stream)
    stream.seek(0)
    (restored,) = qpy.load(stream)
    reversed_operands = QuantumCircuit(2, global_phase=0.32)
    reversed_operands.append(restored.data[0].operation, [1, 0])

    recompiled, metrics = pipeline.compile_one(reversed_operands, backend, spec)

    (entry,) = recompiled.data
    assert entry.operation.name == name
    assert entry.operation.label == original.label
    assert entry.qubits == tuple(recompiled.qubits)
    assert metrics["estimated_error"] == pytest.approx(0.17)
    assert Operator.from_circuit(recompiled).data == pytest.approx(
        Operator(reversed_operands).data, abs=1e-14
    )


def test_preset_orients_a_symmetric_alias_inside_a_placed_block():
    target = Target(num_qubits=3)
    target.add_instruction(IfElseOp, name="if_else")
    target.add_instruction(CZGate(), {(0, 2): None}, name="cz_pulse")
    circuit = QuantumCircuit(3, 1)
    body = QuantumCircuit(2, 1, global_phase=0.17)
    body.cz(0, 1)
    condition = (circuit.clbits[0], True)
    circuit.append(IfElseOp(condition, body, label="branch"), [2, 0], [0])

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, layout_method="trivial"),
    )

    (wrapper,) = compiled.data
    assert wrapper.operation.label == "branch"
    assert wrapper.operation.condition == (compiled.clbits[0], True)
    (placed_body,) = wrapper.operation.blocks
    (entry,) = placed_body.data
    assert entry.operation.name == "cz_pulse"
    qargs = tuple(
        compiled.find_bit(wrapper.qubits[placed_body.find_bit(bit).index]).index
        for bit in entry.qubits
    )
    assert qargs == (0, 2)
    assert Operator(placed_body).data == pytest.approx(Operator(body).data, abs=1e-14)


@pytest.mark.parametrize(
    ("gate", "registered"),
    [
        pytest.param(RZZGate(0.61), RZZGate(0.61), id="fixed-rzz"),
        pytest.param(
            XXMinusYYGate(0.71, 0.43, label="spin pulse"),
            XXMinusYYGate(Parameter("theta"), Parameter("beta")),
            id="parameterized-xx-minus-yy",
        ),
    ],
)
def test_preset_schedules_a_reversed_symmetric_gate_using_its_alias_calibration(
    gate, registered
):
    target = Target(num_qubits=2, dt=1e-9)
    name = f"{gate.name}_pulse"
    target.add_instruction(
        registered,
        {(0, 1): InstructionProperties(duration=53e-9, error=0.173)},
        name=name,
    )
    acquire = InstructionProperties(duration=16e-9, error=0)
    target.add_instruction(Measure(), {(0,): acquire, (1,): acquire})
    circuit = QuantumCircuit(2, 2, global_phase=0.37)
    circuit.append(gate, [1, 0])
    circuit.measure(range(2), range(2))

    compiled, metrics = pipeline.compile_one(
        circuit,
        _AlapScheduledBackend(target),
        StrategySpec(optimization_level=0, layout_method="trivial"),
    )

    pulse, *measurements = compiled.data
    assert pulse.operation.name == name
    assert pulse.operation.params == gate.params
    assert pulse.operation.label == gate.label
    assert pulse.qubits == tuple(compiled.qubits)
    assert [entry.operation.name for entry in measurements] == ["measure", "measure"]
    assert compiled.op_start_times == [0, 53, 53]
    assert compiled._duration == 69
    assert metrics["estimated_error"] == pytest.approx(0.173)
    assert Operator.from_circuit(without_final_measurements(compiled)).data == (
        pytest.approx(Operator(without_final_measurements(circuit)).data, abs=1e-14)
    )


@pytest.mark.parametrize("name", ["xx_plus_yy", "native_xy"])
@pytest.mark.parametrize(
    "registration", ["fixed", "flexible", "wrong-phase", "both-directions", "global"]
)
def test_reversed_xx_plus_yy_uses_only_a_supported_phase(name, registration):
    theta, beta = 0.71, 0.43
    registered = (
        XXPlusYYGate(Parameter("theta"), Parameter("beta"))
        if registration == "flexible"
        else XXPlusYYGate(theta, beta if registration == "wrong-phase" else -beta)
    )
    target = Target(num_qubits=2, dt=1e-9)
    qargs = {
        "both-directions": ((0, 1), (1, 0)),
        "global": (None,),
    }.get(registration, ((0, 1),))
    scheduled = registration != "global"
    pulse_properties = InstructionProperties(
        duration=53e-9 if scheduled else None, error=0.17
    )
    target.add_instruction(
        registered, dict.fromkeys(qargs, pulse_properties), name=name
    )
    measurement = InstructionProperties(duration=16e-9, error=0)
    target.add_instruction(Measure(), {(0,): measurement, (1,): measurement})
    circuit = QuantumCircuit(2, 2, global_phase=0.37)
    circuit.append(XXPlusYYGate(theta, beta, label="spin pulse"), [1, 0])
    circuit.measure(range(2), range(2))
    backend = (
        _AlapScheduledBackend(target) if scheduled else SimpleNamespace(target=target)
    )
    spec = StrategySpec(optimization_level=0, layout_method="trivial")
    if registration == "wrong-phase":
        with pytest.raises(TranspilerError, match="xx_plus_yy"):
            pipeline.compile_one(circuit, backend, spec)
        return

    compiled, metrics = pipeline.compile_one(circuit, backend, spec)

    pulse, *measurements = compiled.data
    assert pulse.operation.name == name
    assert pulse.operation.label == "spin pulse"
    assert pulse.operation.params == [theta, -beta]
    assert pulse.qubits == tuple(compiled.qubits)
    assert [entry.operation.name for entry in measurements] == ["measure", "measure"]
    if scheduled:
        assert compiled.op_start_times == [0, 53, 53]
        assert compiled._duration == 69
    assert metrics["estimated_error"] == pytest.approx(0.17)
    assert Operator.from_circuit(without_final_measurements(compiled)).data == (
        pytest.approx(Operator(without_final_measurements(circuit)).data, abs=1e-14)
    )


def test_recompile_reverses_the_phase_of_a_retained_xx_plus_yy_alias():
    target = Target(num_qubits=2)
    name = "native_xy"
    target.add_instruction(
        XXPlusYYGate(Parameter("theta"), Parameter("beta")), {(0, 1): None}, name=name
    )
    backend = SimpleNamespace(target=target)
    spec = StrategySpec(optimization_level=0, layout_method="trivial")
    theta, beta = 0.71, 0.43
    forward = QuantumCircuit(2)
    forward.append(XXPlusYYGate(theta, beta, label="retained pulse"), [0, 1])
    compiled, _ = pipeline.compile_one(forward, backend, spec)
    reverse = QuantumCircuit(2, global_phase=0.19)
    reverse.append(compiled.data[0].operation, [1, 0])

    recompiled, _ = pipeline.compile_one(reverse, backend, spec)

    (pulse,) = recompiled.data
    assert pulse.operation.name == name
    assert pulse.operation.params == [theta, -beta]
    assert pulse.operation.label == "retained pulse"
    assert pulse.qubits == tuple(recompiled.qubits)
    assert Operator.from_circuit(recompiled).data == pytest.approx(
        Operator(reverse).data, abs=1e-14
    )


@pytest.mark.parametrize(
    "distractor", [True, False], ids=["competing-edge", "single-edge"]
)
@pytest.mark.parametrize("name", ["xx_plus_yy", "reverse_exchange"])
def test_automatic_layout_can_select_phase_reversed_xx_plus_yy(name, distractor):
    theta, beta = 0.72, 0.41
    target = Target(num_qubits=3)
    target.add_instruction(CXGate(), {(1, 2): InstructionProperties(error=0.12)})
    if distractor:
        target.add_instruction(
            XXPlusYYGate(theta, beta),
            {(0, 1): InstructionProperties(error=0.03)},
            name="forward_exchange",
        )
    target.add_instruction(
        XXPlusYYGate(theta, -beta),
        {(2, 1): InstructionProperties(error=0.17)},
        name=name,
    )
    circuit = QuantumCircuit(2, global_phase=0.37)
    circuit.cx(0, 1)
    circuit.append(XXPlusYYGate(theta, beta, label="exchange"), [0, 1])

    compiled, metrics = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, routing_method="none", seed_transpiler=5),
    )

    assert compiled.layout.final_index_layout() == [1, 2]
    assert [
        (
            entry.operation.name,
            tuple(compiled.find_bit(bit).index for bit in entry.qubits),
        )
        for entry in compiled.data
    ] == [("cx", (1, 2)), (name, (2, 1))]
    pulse = compiled.data[1].operation
    assert pulse.params == [theta, -beta]
    assert pulse.label == "exchange"
    assert metrics["estimated_error"] == pytest.approx(1 - 0.88 * 0.83)
    expected = QuantumCircuit(3)
    expected.compose(circuit, qubits=[0, 1], inplace=True)
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(expected).data, abs=1e-14
    )


@pytest.mark.parametrize(("level", "scheduled"), [(0, False), (3, True)])
def test_preset_accepts_an_exact_calibrated_fixed_unitary(level, scheduled):
    target = Target(num_qubits=2, dt=1e-9)
    target.add_instruction(
        UnitaryGate(CXGate()),
        {(1, 0): InstructionProperties(error=0.27, duration=32e-9)},
    )
    acquire = InstructionProperties(error=0, duration=16e-9)
    target.add_instruction(Measure(), {(0,): acquire, (1,): acquire})
    circuit = QuantumCircuit(2, 2, global_phase=0.37)
    circuit.append(UnitaryGate(CXGate(), label="source matrix"), [1, 0])
    circuit.measure(range(2), range(2))
    backend = (
        _AlapScheduledBackend(target) if scheduled else SimpleNamespace(target=target)
    )

    compiled, metrics = pipeline.compile_one(
        circuit,
        backend,
        StrategySpec(optimization_level=level, layout_method="trivial"),
    )

    matrix, *measurements = compiled.data
    assert type(matrix.operation) is UnitaryGate
    assert matrix.operation.label == "source matrix"
    assert matrix.qubits == tuple(reversed(compiled.qubits))
    assert all(isinstance(entry.operation, Measure) for entry in measurements)
    assert metrics["estimated_error"] == pytest.approx(0.27)
    assert Operator.from_circuit(without_final_measurements(compiled)).data == (
        pytest.approx(Operator(without_final_measurements(circuit)).data, abs=1e-14)
    )
    if scheduled:
        assert compiled.op_start_times == [0, 32, 32]
        assert compiled._duration == 48


def test_preset_does_not_dispatch_a_different_matrix_as_the_fixed_unitary():
    target = Target(num_qubits=1)
    target.add_instruction(UnitaryGate(XGate()), {(0,): None})
    circuit = QuantumCircuit(1)
    circuit.append(UnitaryGate(YGate()), [0])

    with pytest.raises(TranspilerError, match="[Tt]ranslate"):
        pipeline.compile_one(
            circuit, SimpleNamespace(target=target), StrategySpec(optimization_level=0)
        )


def test_preset_rejects_a_swap_without_an_available_target_implementation():
    from qiskit.circuit.library import SwapGate

    target = Target(num_qubits=3)
    target.add_instruction(SwapGate(), {(0, 1): None})
    target.add_instruction(CXGate(), {(1, 2): None})
    circuit = QuantumCircuit(3)
    circuit.swap(1, 2)

    with pytest.raises(TranspilerError, match="[Tt]ranslate"):
        pipeline.compile_one(
            circuit,
            SimpleNamespace(target=target),
            StrategySpec(optimization_level=0, layout_method="trivial"),
        )


@pytest.mark.parametrize(
    ("entangler", "native_swap_edge", "swap_name"),
    [
        pytest.param(CXGate, None, None, id="cx"),
        pytest.param(CZGate, None, None, id="one-order-cz"),
        pytest.param(CXGate, (0, 1), "swap", id="native-swap-forward"),
        pytest.param(CXGate, (1, 0), "swap", id="native-swap-reverse"),
        pytest.param(CXGate, (1, 0), "routed_swap", id="native-swap-alias"),
    ],
)
def test_preset_translates_swaps_confined_to_a_nested_switch_branch(
    entangler, native_swap_edge, swap_name
):
    from qiskit.circuit import SwitchCaseOp
    from qiskit.circuit.controlflow import CASE_DEFAULT
    from qiskit.circuit.library import SwapGate

    target = Target(num_qubits=3)
    gate = entangler()
    neighbors = [(0, 1), (1, 2)]
    single_qubit_gates = [XGate(), ZGate(), Measure()]
    if entangler is CXGate:
        neighbors.extend([(1, 0), (2, 1)])
    else:
        single_qubit_gates.extend([HGate(), SXGate(), RZGate(Parameter("angle"))])
    for operation in single_qubit_gates:
        target.add_instruction(operation, {(0,): None, (1,): None, (2,): None})
    target.add_instruction(gate, {edge: None for edge in neighbors})
    if native_swap_edge is not None:
        target.add_instruction(SwapGate(), {native_swap_edge: None}, name=swap_name)
    target.add_instruction(SwitchCaseOp, name="switch_case")

    selected = QuantumCircuit(2, 1, global_phase=0.11)
    selected.append(gate, [0, 1])
    selected.append(XGate(label="branch_x"), [1])
    inner_default = QuantumCircuit(2, 1, global_phase=0.13)
    inner_default.z(1)
    grouped = QuantumCircuit(2, 2, global_phase=0.17)
    grouped.append(
        SwitchCaseOp(
            grouped.clbits[1],
            [(0, selected), (CASE_DEFAULT, inner_default)],
            label="inner_select",
        ),
        [0, 1],
        [1],
    )
    outer_default = QuantumCircuit(2, 2, global_phase=0.29)
    outer_default.x(1)
    circuit = QuantumCircuit(3, 2, global_phase=0.37)
    circuit.x(0)
    circuit.measure(0, 0)
    circuit.append(
        SwitchCaseOp(
            circuit.cregs[0],
            [((1, 3), grouped), (CASE_DEFAULT, outer_default)],
            label="outer_select",
        ),
        [0, 2],
        [0, 1],
    )
    circuit.measure(2, 1)

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(
            optimization_level=0,
            layout_method="trivial",
            routing_method="sabre",
            seed_transpiler=27,
        ),
    )

    assert compiled.layout.final_index_layout() == [0, 1, 2]
    assert compiled.global_phase == circuit.global_phase
    assert [entry.operation.name for entry in compiled.data] == [
        "x",
        "measure",
        "switch_case",
        "measure",
    ]
    _, first_readout, outer, final_readout = compiled.data
    assert (first_readout.qubits, first_readout.clbits) == (
        (compiled.qubits[0],),
        (compiled.clbits[0],),
    )
    assert (final_readout.qubits, final_readout.clbits) == (
        (compiled.qubits[2],),
        (compiled.clbits[1],),
    )
    assert outer.operation.label == "outer_select"
    assert outer.operation.target == compiled.cregs[0]
    assert outer.qubits == tuple(compiled.qubits)
    assert outer.clbits == tuple(compiled.clbits)
    (outer_keys, outer_body), (fallback_keys, outer_fallback) = (
        outer.operation.cases_specifier()
    )
    assert (outer_keys, fallback_keys) == ((1, 3), (CASE_DEFAULT,))
    assert outer_body.global_phase == grouped.global_phase

    (inner,) = outer_body.data
    assert inner.operation.label == "inner_select"
    assert inner.operation.target == outer_body.clbits[1]
    assert inner.qubits == tuple(outer_body.qubits)
    assert inner.clbits == (outer_body.clbits[1],)
    (inner_keys, routed_body), (fallback_keys, inner_fallback) = (
        inner.operation.cases_specifier()
    )
    assert (inner_keys, fallback_keys) == ((0,), (CASE_DEFAULT,))
    if native_swap_edge is not None:
        assert routed_body.count_ops() == {swap_name: 2, "cx": 1, "x": 1}
        assert [
            tuple(routed_body.find_bit(qubit).index for qubit in entry.qubits)
            for entry in routed_body.data
            if entry.operation.name == swap_name
        ] == [native_swap_edge, native_swap_edge]
    else:
        assert routed_body.count_ops()[gate.name] == 7
    if native_swap_edge is None and entangler is CXGate:
        assert routed_body.count_ops() == {"cx": 7, "x": 1}
    (labeled_pulse,) = [
        entry for entry in routed_body.data if entry.operation.label == "branch_x"
    ]
    assert labeled_pulse.qubits == (routed_body.qubits[2],)
    for actual, expected in (
        (routed_body, selected),
        (inner_fallback, inner_default),
        (outer_fallback, outer_default),
    ):
        for entry in actual.data:
            qargs = tuple(actual.find_bit(bit).index for bit in entry.qubits)
            assert target.instruction_supported(
                operation_name=entry.operation.name, qargs=qargs
            )
        ideal = QuantumCircuit(3, expected.num_clbits)
        ideal.compose(expected, qubits=[0, 2], inplace=True)
        assert Operator(actual).data == pytest.approx(Operator(ideal).data, abs=1e-14)


def test_a_required_alias_preserves_parameter_binding_after_qpy(tmp_path):
    from qiskit import qpy
    from qiskit.circuit.library import RYGate

    target = Target(num_qubits=1)
    target.add_instruction(RYGate(Parameter("y")), {(0,): None}, name="rx")
    target.add_instruction(RXGate(Parameter("x")), {(0,): None}, name="drive_rx")
    phase = Parameter("phase")
    circuit = QuantumCircuit(1)
    circuit.rx(phase, 0)
    backend = SimpleNamespace(target=target)
    spec = StrategySpec(optimization_level=3)
    compiled, _ = pipeline.compile_one(circuit, backend, spec)

    artifact = tmp_path / "alias.qpy"
    with artifact.open("wb") as stream:
        qpy.dump(compiled, stream)
    with artifact.open("rb") as stream:
        (restored,) = qpy.load(stream)
    recompiled, _ = pipeline.compile_one(restored, backend, spec)

    for program in (compiled, restored, recompiled):
        assert program.data[0].operation.name == "drive_rx"
        assert set(program.parameters) == {phase}
        assert Operator(program.assign_parameters({phase: 0.7})).data == pytest.approx(
            Operator(RXGate(0.7)).data
        )


def test_preset_rejects_an_unrelated_definition_under_a_registered_alias():
    target = Target(num_qubits=1)
    target.add_instruction(XGate(), {(0,): None}, name="drive_x")
    body = QuantumCircuit(1, name="drive_x")
    body.z(0)
    circuit = QuantumCircuit(1)
    circuit.append(body.to_gate(), [0])

    with pytest.raises(TranspilerError, match="[Tt]ranslate"):
        pipeline.compile_one(
            circuit, SimpleNamespace(target=target), StrategySpec(optimization_level=0)
        )


def test_preset_rejects_an_alias_that_would_dispatch_an_unrelated_builtin_gate():
    from qiskit.circuit.library import ZGate

    target = Target(num_qubits=1)
    target.add_instruction(ZGate(), {(0,): None}, name="x")
    target.add_instruction(XGate(), {(0,): None}, name="z")
    circuit = QuantumCircuit(1)
    circuit.x(0)

    with pytest.raises(TranspilerError, match="[Tt]ranslate"):
        pipeline.compile_one(
            circuit, SimpleNamespace(target=target), StrategySpec(optimization_level=0)
        )


def test_preset_rejects_an_opaque_instruction_that_collides_with_a_target_gate():
    target = Target(num_qubits=1)
    target.add_instruction(XGate(), {(0,): None})
    circuit = QuantumCircuit(1)
    circuit.append(Instruction("x", 1, 0, []), [0])

    with pytest.raises(TranspilerError, match="Unable to translate.*'x'"):
        pipeline.compile_one(
            circuit,
            SimpleNamespace(target=target),
            StrategySpec(optimization_level=0),
        )


def test_compile_ensemble_rejects_unchecked_strategy_updates():
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    backend = GenericBackendV2(2, seed=0)
    spec = StrategySpec(measurement_twirling=True).model_copy(update={"num_twirls": 0})

    with pytest.raises(ValueError, match="num_twirls"):
        pipeline.compile_ensemble(circuit, backend, spec)


@pytest.mark.parametrize("level, scheduled", [(0, False), (2, False), (2, True)])
def test_preset_resynthesizes_unsupported_rx_in_its_native_sx_basis(level, scheduled):
    target = Target(num_qubits=1, dt=1e-9, pulse_alignment=16, acquire_alignment=32)
    pulse = InstructionProperties(duration=16e-9)
    target.add_instruction(RXGate(pi / 2), {(0,): pulse})
    target.add_instruction(
        RZGate(Parameter("angle")), {(0,): InstructionProperties(duration=0)}
    )
    target.add_instruction(SXGate(), {(0,): pulse})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None})
    target.add_instruction(Measure(), {(0,): pulse})
    circuit = QuantumCircuit(1, 1, global_phase=0.3)
    circuit.rx(0.4, 0)
    circuit.measure(0, 0)
    backend = (
        _AlapScheduledBackend(target) if scheduled else SimpleNamespace(target=target)
    )

    compiled, _ = pipeline.compile_one(
        circuit, backend, StrategySpec(optimization_level=level)
    )

    assert compiled.layout.final_index_layout() == [0]
    unitary = QuantumCircuit(1, global_phase=compiled.global_phase)
    for entry in compiled.data:
        operation = entry.operation
        assert target.instruction_supported(
            operation.name, (0,), parameters=operation.params
        )
        if operation.name not in {"measure", "delay"}:
            unitary.append(operation, [0])
    ideal = without_final_measurements(circuit)
    assert Operator(unitary).data == pytest.approx(Operator(ideal).data, abs=1e-14)
    if scheduled:
        end = 0
        for entry, start in zip(compiled.data, compiled.op_start_times, strict=True):
            assert start >= end
            operation = entry.operation
            if operation.name != "delay":
                assert start % (32 if operation.name == "measure" else 16) == 0
            end = start + target.durations().get(operation, [0])


@pytest.mark.parametrize(
    ("level", "scheduled", "input_count", "native_full", "labelled"),
    [
        pytest.param(2, False, 2, False, False, id="half-only-o2"),
        pytest.param(3, True, 2, False, True, id="half-only-scheduled-o3"),
        pytest.param(2, False, 2, True, False, id="full-only-o2"),
        pytest.param(3, True, 2, True, False, id="full-only-scheduled-o3"),
        pytest.param(2, False, 3, False, True, id="three-halves-o2"),
        pytest.param(2, False, 4, False, False, id="four-halves-o2"),
    ],
)
@pytest.mark.parametrize("half_angle", [pi / 2, -pi / 2], ids=["positive", "negative"])
def test_preset_optimizes_rx_sequences_only_to_supported_canonical_angles(
    level, scheduled, input_count, native_full, labelled, half_angle
):
    if scheduled:
        target = Target(num_qubits=2, dt=1e-9, pulse_alignment=16, acquire_alignment=32)
        target.add_instruction(Delay(Parameter("duration")), {(0,): None, (1,): None})
        backend = _AlapScheduledBackend(target)
    else:
        target = Target(num_qubits=2)
        backend = SimpleNamespace(target=target)
    native_angle = 2 * half_angle if native_full else half_angle
    target.add_instruction(
        RXGate(native_angle), {(1,): InstructionProperties(duration=48e-9)}
    )
    short = InstructionProperties(duration=16e-9)
    target.add_instruction(HGate(), {(0,): short})
    target.add_instruction(CXGate(), {(0, 1): short, (1, 0): short})
    target.add_instruction(Measure(), {(0,): short, (1,): short})
    circuit = QuantumCircuit(2, 1, global_phase=0.3)
    circuit.h(0)
    circuit.h(0)
    labels = [f"pulse-{index}" if labelled else None for index in range(input_count)]
    for label in labels:
        circuit.append(RXGate(half_angle, label=label), [1])
    circuit.measure(1, 0)

    (compiled,), _ = pipeline.compile_ensemble(
        circuit,
        backend,
        StrategySpec(optimization_level=level, layout_method="trivial"),
    )

    counts = _counts_from_target_registrations(compiled, target)
    if input_count % 2 == 0:
        assert counts == {str((input_count // 2) % 2): 8}
    else:
        assert sum(counts.values()) == 8
    assert compiled.layout.final_index_layout() == [0, 1]
    actual = Operator.from_circuit(without_final_measurements(compiled))
    ideal = Operator(without_final_measurements(circuit))
    assert actual.data == pytest.approx(ideal.data, abs=1e-14)
    other_ops = [
        entry.operation.name
        for entry in compiled.data
        if entry.operation.name != "delay" and entry.qubits == (compiled.qubits[0],)
    ]
    assert other_ops == [] or (not native_full and other_ops == ["h", "h"])
    active = [
        (index, entry)
        for index, entry in enumerate(compiled.data)
        if entry.operation.name != "delay" and entry.qubits == (compiled.qubits[1],)
    ]
    pulse_count = len(active) - 1
    expected_pulse_counts = {1} if native_full else {input_count}
    if input_count == 4:
        expected_pulse_counts.add(0)
    assert pulse_count in expected_pulse_counts
    assert [entry.operation.name for _, entry in active] == ["rx"] * pulse_count + [
        "measure"
    ]
    assert all(entry.operation.params == [native_angle] for _, entry in active[:-1])
    if labelled:
        assert [entry.operation.label for _, entry in active[:-1]] == labels
    if scheduled:
        starts = [compiled.op_start_times[index] for index, _ in active]
        assert all(start % 16 == 0 for start in starts[:-1])
        assert starts[-1] % 32 == 0
        assert all(right >= left + 48 for left, right in zip(starts, starts[1:]))


def test_preset_keeps_native_fixed_rx_pulses_in_a_loop_on_a_sparse_wire():
    from qiskit.circuit import ForLoopOp

    target = Target(num_qubits=2)
    target.add_instruction(RXGate(pi / 2), {(1,): None})
    target.add_instruction(CXGate(), {(0, 1): None, (1, 0): None})
    target.add_instruction(Measure(), {(1,): None})
    target.add_instruction(ForLoopOp, name="for_loop")
    circuit = QuantumCircuit(2, 1, global_phase=0.37)
    labels = [f"half_{index}" for index in range(4)]
    with circuit.for_loop(range(1)):
        for label in labels:
            circuit.append(RXGate(pi / 2, label=label), [1])
    circuit.measure(1, 0)

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=3, layout_method="trivial"),
    )

    (loop,) = [
        entry for entry in compiled.data if isinstance(entry.operation, ForLoopOp)
    ]
    assert loop.qubits == (compiled.qubits[1],)
    (body,) = loop.operation.blocks
    assert [entry.operation.label for entry in body.data] == labels
    assert all(entry.operation.params == [pi / 2] for entry in body.data)
    expected = Operator(QuantumCircuit(1, global_phase=pi))
    assert Operator(body).data == pytest.approx(expected.data, abs=1e-14)
    assert compiled.global_phase == pytest.approx(circuit.global_phase)


@pytest.mark.skipif(
    not hasattr(Target, "has_angle_bounds"), reason="Qiskit has no angle bounds"
)
@pytest.mark.parametrize(
    ("nested", "wire", "theta", "alternate_basis"),
    [
        pytest.param(False, 1, 0.2, False, id="loop-on-nonzero-wire"),
        pytest.param(True, 1, 0.2, False, id="nested-loop-on-nonzero-wire"),
        pytest.param(False, 1, 0.2, True, id="alternate-basis-only-on-other-wire"),
        pytest.param(False, 0, 0.2, False, id="wrong-physical-wire"),
        pytest.param(
            False, 1, nextafter(0.25, inf), False, id="just-outside-angle-bound"
        ),
    ],
)
def test_preset_keeps_bounded_u_in_loops_on_a_sparse_physical_wire(
    nested, wire, theta, alternate_basis
):
    from qiskit.circuit import ForLoopOp

    target = Target(num_qubits=2)
    target.add_instruction(
        UGate(Parameter("theta"), Parameter("phi"), Parameter("lambda")),
        {(1,): None},
        angle_bounds=[(0, 0.25), None, None],
    )
    target.add_instruction(HGate(), {(0,): None})
    if alternate_basis:
        target.add_instruction(RZGate(Parameter("angle")), {(0,): None})
        target.add_instruction(SXGate(), {(0,): None})
    target.add_instruction(CXGate(), {(0, 1): None, (1, 0): None})
    target.add_instruction(Measure(), {(0,): None, (1,): None})
    target.add_instruction(ForLoopOp, name="for_loop")
    leaf = QuantumCircuit(1, global_phase=0.23)
    leaf.append(UGate(theta, 3 * pi / 2, pi / 2, label="first"), [0])
    leaf.append(UGate(0.2, 3 * pi / 2, pi / 2, label="second"), [0])
    body = leaf
    if nested:
        body = QuantumCircuit(1, global_phase=0.19)
        body.append(ForLoopOp(range(3), None, leaf, label="inner"), [0])
    circuit = QuantumCircuit(2, 1, global_phase=0.37)
    if not alternate_basis and wire == 1 and theta <= 0.25:
        circuit.h(0)
        circuit.h(0)
    circuit.append(ForLoopOp(range(2), None, body, label="outer"), [wire])
    circuit.measure(wire, 0)
    backend = SimpleNamespace(target=target)
    spec = StrategySpec(
        optimization_level=0 if alternate_basis else 3,
        layout_method="trivial",
        routing_method="sabre",
        seed_transpiler=3,
    )

    if wire == 0 or theta > 0.25:
        with pytest.raises(TranspilerError, match="Unable to translate"):
            pipeline.compile_one(circuit, backend, spec)
        return

    compiled, _ = pipeline.compile_one(circuit, backend, spec)

    loop, readout = compiled.data
    assert compiled.layout.final_index_layout() == [0, 1]
    assert loop.qubits == readout.qubits == (compiled.qubits[1],)
    assert loop.clbits == ()
    assert readout.operation.name == "measure"
    assert readout.clbits == (compiled.clbits[0],)
    assert isinstance(loop.operation, ForLoopOp)
    assert loop.operation.params[:2] == [range(2), None]
    assert loop.operation.label == "outer"
    (compiled_body,) = loop.operation.blocks
    assert compiled_body.num_qubits == 1 and compiled_body.num_clbits == 0
    assert compiled_body.global_phase == pytest.approx(body.global_phase)
    compiled_leaf = compiled_body
    if nested:
        (inner,) = compiled_body.data
        assert isinstance(inner.operation, ForLoopOp)
        assert inner.operation.params[:2] == [range(3), None]
        assert inner.operation.label == "inner"
        assert inner.qubits == (compiled_body.qubits[0],) and inner.clbits == ()
        (compiled_leaf,) = inner.operation.blocks
    assert [entry.operation.label for entry in compiled_leaf.data] == [
        "first",
        "second",
    ]
    for entry in compiled_leaf.data:
        assert entry.operation.name == "u"
        assert entry.operation.params == [0.2, 3 * pi / 2, pi / 2]
        assert entry.qubits == (compiled_leaf.qubits[0],) and entry.clbits == ()
        assert target.instruction_supported(
            operation_name="u", qargs=(1,), parameters=entry.operation.params
        )
    assert compiled_leaf.global_phase == pytest.approx(leaf.global_phase)
    assert compiled.global_phase == pytest.approx(circuit.global_phase)
    assert Operator(compiled_leaf).data == pytest.approx(Operator(leaf).data, abs=1e-14)


@pytest.mark.skipif(
    not hasattr(Target, "has_angle_bounds"), reason="Qiskit has no angle bounds"
)
@pytest.mark.parametrize(
    ("wire", "theta", "rx_angle", "bounded_phi"),
    [
        pytest.param(2, 0.04, None, False, id="native-u-and-symbolic-rx"),
        pytest.param(2, 0.04, 0.1, True, id="numeric-rx-needs-positive-u-phase"),
        pytest.param(1, 0.04, None, False, id="wrong-physical-wire"),
        pytest.param(
            2, nextafter(0.25, inf), None, False, id="just-outside-angle-bound"
        ),
        pytest.param(2, 0.04, 0.3, False, id="rx-decomposition-exceeds-u-bound"),
        pytest.param(2, nan, 0.1, False, id="nonfinite-native-u-in-mixed-recovery"),
    ],
)
def test_preset_translates_rx_beside_native_bounded_u_inside_a_sparse_loop(
    wire, theta, rx_angle, bounded_phi
):
    from qiskit.circuit import ForLoopOp

    if isnan(theta):
        from qbalance.transpile._basis_translation import (
            _basis_translator_uses_block_local_wires,
        )

        if not _basis_translator_uses_block_local_wires():
            pytest.skip("Qiskit does not need sparse-loop translation recovery")
    target = Target(num_qubits=3)
    target.add_instruction(
        UGate(Parameter("theta"), Parameter("phi"), Parameter("lambda")),
        {(2,): None},
        angle_bounds=[(0, 0.25), (0, tau) if bounded_phi else None, None],
    )
    target.add_instruction(HGate(), {(0,): None})
    target.add_instruction(
        CXGate(), {(0, 1): None, (1, 0): None, (1, 2): None, (2, 1): None}
    )
    target.add_instruction(Measure(), {(qubit,): None for qubit in range(3)})
    target.add_instruction(ForLoopOp, name="for_loop")
    iteration = Parameter("iteration")
    body = QuantumCircuit(1, 1, global_phase=0.13)
    body.append(UGate(theta, 3 * pi / 2, pi / 2, label="first_native"), [0])
    body.rx(0.05 + 0.05 * iteration if rx_angle is None else rx_angle, 0)
    body.append(UGate(0.04, 3 * pi / 2, pi / 2, label="second_native"), [0])
    body.measure(0, 0)
    circuit = QuantumCircuit(3, 2, global_phase=0.37)
    loop_parameter = iteration if rx_angle is None else None
    circuit.append(
        ForLoopOp(range(2), loop_parameter, body, label="scope"), [wire], [1]
    )
    backend = SimpleNamespace(target=target)
    spec = StrategySpec(optimization_level=0, layout_method="trivial")

    if (
        wire != 2
        or not 0 <= theta <= 0.25
        or (rx_angle is not None and rx_angle > 0.25)
    ):
        with pytest.raises(TranspilerError, match="Unable to translate"):
            pipeline.compile_one(circuit, backend, spec)
        return

    compiled, _ = pipeline.compile_one(circuit, backend, spec)

    (loop,) = compiled.data
    assert isinstance(loop.operation, ForLoopOp)
    assert loop.operation.label == "scope"
    assert loop.operation.params[:2] == [range(2), loop_parameter]
    assert loop.qubits == (compiled.qubits[2],)
    assert loop.clbits == (compiled.clbits[1],)
    assert compiled.layout.final_index_layout() == [0, 1, 2]
    assert compiled.global_phase == pytest.approx(circuit.global_phase)
    (compiled_body,) = loop.operation.blocks
    assert set(compiled_body.parameters) == ({iteration} if rx_angle is None else set())
    assert compiled_body.global_phase == pytest.approx(body.global_phase)
    first, translated, second, readout = compiled_body.data
    for entry, label in [(first, "first_native"), (second, "second_native")]:
        assert entry.operation.name == "u"
        assert entry.operation.label == label
        assert entry.operation.params == [0.04, 3 * pi / 2, pi / 2]
    assert translated.operation.name == "u"
    if bounded_phi:
        assert translated.operation.params == [rx_angle, 3 * pi / 2, pi / 2]
    assert readout.operation.name == "measure"
    assert readout.clbits == (compiled_body.clbits[0],)
    assert all(
        entry.qubits == (compiled_body.qubits[0],) for entry in compiled_body.data
    )
    assignments = ({iteration: 0}, {iteration: 1}) if rx_angle is None else ({},)
    for assignment in assignments:
        bound = compiled_body.assign_parameters(assignment)
        original = body.assign_parameters(assignment)
        assert bound.data[1].operation.params[0] == pytest.approx(
            original.data[1].operation.params[0]
        )
        for entry in bound.data:
            assert target.instruction_supported(
                operation_name=entry.operation.name,
                qargs=(2,),
                parameters=entry.operation.params,
            )
        exact = Operator(without_final_measurements(original))
        actual = Operator(without_final_measurements(bound))
        assert actual.data == pytest.approx(exact.data, abs=1e-14)


@pytest.mark.skipif(
    not hasattr(Target, "has_angle_bounds"), reason="Qiskit has no angle bounds"
)
@pytest.mark.parametrize("kind", ["signed-phases", "already-legal", "fixed-adjacent"])
def test_preset_repairs_signed_u_phases_in_nested_control_flow(kind):
    from qiskit.circuit import ForLoopOp

    fixed = kind == "fixed-adjacent"
    already_legal = kind == "already-legal"
    target = Target(num_qubits=3)
    registered_phi = 3 * pi / 2 if fixed else Parameter("phi")
    target.add_instruction(
        UGate(Parameter("theta"), registered_phi, Parameter("lambda")),
        {(2,): None},
        angle_bounds=[(0, 0.25), None if fixed else (0, tau), (0, tau)],
    )
    target.add_instruction(HGate(), {(0,): None})
    target.add_instruction(
        CXGate(), {(0, 1): None, (1, 0): None, (1, 2): None, (2, 1): None}
    )
    target.add_instruction(ForLoopOp, name="for_loop")
    target.add_instruction(IfElseOp, name="if_else")
    true_phi = 3 * pi / 2 if already_legal else -pi / 2
    if fixed:
        true_phi = nextafter(true_phi, -inf)
        assert true_phi + tau == registered_phi
        assert registered_phi - tau != true_phi
    true_body = QuantumCircuit(1, 1, global_phase=0.19)
    true_body.append(
        UGate(0.1, true_phi, -pi / 2 if fixed else pi / 2, label="signed_phi"), [0]
    )
    false_body = QuantumCircuit(1, 1, global_phase=0.23)
    false_body.append(
        UGate(
            0.07,
            3 * pi / 2 if fixed else pi / 2,
            3 * pi / 2 if already_legal else -pi / 2,
            label="signed_lambda",
        ),
        [0],
    )
    body = QuantumCircuit(1, 1, global_phase=0.27)
    body.append(UGate(0.04, 3 * pi / 2, pi / 2, label="native_witness"), [0])
    body.append(
        IfElseOp((body.clbits[0], True), true_body, false_body, label="branch"),
        [0],
        [0],
    )
    circuit = QuantumCircuit(3, 2, global_phase=0.37)
    if already_legal:
        circuit.h(0)
        circuit.h(0)
    circuit.append(ForLoopOp(range(2), None, body, label="outer"), [2], [1])
    backend = SimpleNamespace(target=target)
    spec = StrategySpec(
        optimization_level=3 if already_legal else 0, layout_method="trivial"
    )

    if fixed:
        with pytest.raises(TranspilerError, match="Unable to translate"):
            pipeline.compile_one(circuit, backend, spec)
        return

    compiled, _ = pipeline.compile_one(circuit, backend, spec)

    (loop,) = compiled.data
    assert isinstance(loop.operation, ForLoopOp)
    assert loop.operation.label == "outer"
    assert loop.operation.params[:2] == [range(2), None]
    assert loop.qubits == (compiled.qubits[2],)
    assert loop.clbits == (compiled.clbits[1],)
    assert compiled.global_phase == pytest.approx(circuit.global_phase)
    (compiled_body,) = loop.operation.blocks
    assert compiled_body.global_phase == pytest.approx(body.global_phase)
    native, branch = compiled_body.data
    assert native.operation.label == "native_witness"
    assert native.operation.params == [0.04, 3 * pi / 2, pi / 2]
    assert isinstance(branch.operation, IfElseOp)
    assert branch.operation.label == "branch"
    assert branch.operation.condition == (compiled_body.clbits[0], True)
    assert branch.qubits == (compiled_body.qubits[0],)
    assert branch.clbits == (compiled_body.clbits[0],)
    for block, original, parameters in zip(
        branch.operation.blocks,
        [true_body, false_body],
        [[0.1, 3 * pi / 2, pi / 2], [0.07, pi / 2, 3 * pi / 2]],
        strict=True,
    ):
        (pulse,) = block.data
        assert pulse.qubits == (block.qubits[0],)
        assert pulse.operation.name == "u"
        assert pulse.operation.label == original.data[0].operation.label
        assert pulse.operation.params == parameters
        assert target.instruction_supported(
            operation_name="u", qargs=(2,), parameters=pulse.operation.params
        )
        assert Operator(block).data == pytest.approx(Operator(original).data, abs=1e-14)


@pytest.mark.skipif(
    not hasattr(Target, "has_angle_bounds"), reason="Qiskit has no angle bounds"
)
@pytest.mark.parametrize(
    ("unsafe_theta", "unsafe_phi"),
    [
        pytest.param(nan, 0.0, id="nonfinite-angle"),
        pytest.param(
            Parameter("input_theta"), -pi / 2, id="known-invalid-symbolic-slot"
        ),
    ],
)
def test_preset_rejects_unsafe_neighbors_of_a_repairable_nested_u(
    unsafe_theta, unsafe_phi
):
    from qiskit.circuit import ForLoopOp
    from qiskit.converters import circuit_to_dag
    from qiskit.transpiler import WrapAngleRegistry
    from qiskit.transpiler.passes import WrapAngles

    from qbalance.transpile._target_rx import _missing_u_angle_wrapper

    target = Target(num_qubits=1)
    target.add_instruction(
        UGate(Parameter("theta"), Parameter("phi"), Parameter("lambda")),
        {(0,): None},
        angle_bounds=[(0, 0.25), (0, tau), None],
    )
    target.add_instruction(ForLoopOp, name="for_loop")
    probe = QuantumCircuit(1)
    with probe.for_loop(range(2)):
        probe.u(0.12, -pi / 2, pi / 2, 0)
    try:
        WrapAngles(target, registry=WrapAngleRegistry()).run(circuit_to_dag(probe))
    except KeyError as error:
        if not _missing_u_angle_wrapper(error, target):
            raise
        pytest.skip("Stock Qiskit already checks angle bounds within control flow")
    circuit = QuantumCircuit(1, global_phase=0.37)
    with circuit.for_loop(range(2)):
        circuit.u(0.12, -pi / 2, pi / 2, 0)
        circuit.u(unsafe_theta, unsafe_phi, pi / 2, 0)

    with pytest.raises(TranspilerError, match="Unable to translate"):
        pipeline.compile_one(
            circuit,
            SimpleNamespace(target=target),
            StrategySpec(optimization_level=0, layout_method="trivial"),
        )


@pytest.mark.skipif(
    not hasattr(Target, "has_angle_bounds"), reason="Qiskit has no angle bounds"
)
def test_preset_repairs_nested_u_phases_on_both_physical_wires():
    from qiskit.circuit import ForLoopOp

    target = Target(num_qubits=3)
    target.add_instruction(
        UGate(Parameter("theta"), Parameter("phi"), Parameter("lambda")),
        {(1,): None, (2,): None},
        angle_bounds=[(0, 0.25), (0, tau), None],
    )
    target.add_instruction(
        CXGate(), {(0, 1): None, (1, 0): None, (1, 2): None, (2, 1): None}
    )
    target.add_instruction(ForLoopOp, name="for_loop")
    body = QuantumCircuit(2, global_phase=0.23)
    body.append(UGate(0.04, 3 * pi / 2, pi / 2, label="witness"), [0])
    body.append(UGate(0.12, -pi / 2, pi / 2, label="first"), [0])
    body.append(UGate(0.07, -pi / 2, pi / 2, label="second"), [1])
    circuit = QuantumCircuit(3, global_phase=0.37)
    circuit.append(ForLoopOp(range(2), None, body), [1, 2])

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, layout_method="trivial"),
    )

    (loop,) = compiled.data
    assert loop.qubits == (compiled.qubits[1], compiled.qubits[2])
    (compiled_body,) = loop.operation.blocks
    expected = {"witness": (1, 0.04), "first": (1, 0.12), "second": (2, 0.07)}
    assert {entry.operation.label for entry in compiled_body.data} == set(expected)
    for entry in compiled_body.data:
        wire, theta = expected[entry.operation.label]
        assert entry.qubits == (compiled_body.qubits[wire - 1],)
        assert entry.operation.name == "u"
        assert entry.operation.params == [theta, 3 * pi / 2, pi / 2]
        assert target.instruction_supported(
            operation_name="u", qargs=(wire,), parameters=entry.operation.params
        )
    assert compiled.global_phase == pytest.approx(circuit.global_phase)
    assert Operator(compiled_body).data == pytest.approx(Operator(body).data, abs=1e-14)


@pytest.mark.skipif(
    not hasattr(Target, "has_angle_bounds"), reason="Qiskit has no angle bounds"
)
def test_preset_preserves_a_successful_sparse_loop_alias_decomposition(monkeypatch):
    from qiskit.circuit import ForLoopOp

    from qbalance.transpile import _basis_translation

    target = Target(num_qubits=2)
    target.add_instruction(
        UGate(Parameter("theta"), Parameter("phi"), Parameter("lambda")),
        {(1,): None},
        angle_bounds=[(0, 0.25), None, None],
    )
    target.add_instruction(RZGate(Parameter("angle")), {(0,): None})
    target.add_instruction(SXGate(), {(0,): None})
    target.add_instruction(
        RZGate(Parameter("drive_angle")), {(1,): None}, name="drive_rz"
    )
    target.add_instruction(SXGate(), {(1,): None}, name="drive_sx")
    target.add_instruction(CXGate(), {(0, 1): None, (1, 0): None})
    target.add_instruction(ForLoopOp, name="for_loop")
    body = QuantumCircuit(1, global_phase=0.13)
    body.append(UGate(0.2, 3 * pi / 2, pi / 2, label="chosen"), [0])
    circuit = QuantumCircuit(2, global_phase=0.37)
    circuit.append(ForLoopOp(range(2), None, body, label="scope"), [1])
    backend = SimpleNamespace(target=target)
    spec = StrategySpec(optimization_level=0, layout_method="trivial")

    with monkeypatch.context() as patch:
        patch.setattr(
            _basis_translation, "preserve_sparse_bounded_u_basis", lambda _: None
        )
        baseline, _ = pipeline.compile_one(circuit, backend, spec)
    compiled, _ = pipeline.compile_one(circuit, backend, spec)

    (loop,) = compiled.data
    (compiled_body,) = loop.operation.blocks
    (baseline_body,) = baseline.data[0].operation.blocks
    assert loop.qubits == (compiled.qubits[1],)
    assert [
        (entry.operation.name, entry.operation.params, entry.operation.label)
        for entry in compiled_body.data
    ] == [
        (entry.operation.name, entry.operation.params, entry.operation.label)
        for entry in baseline_body.data
    ]
    for entry in compiled_body.data:
        assert target.instruction_supported(
            operation_name=entry.operation.name, qargs=(1,)
        )
        assert target.instruction_supported(
            operation_name=entry.operation.name,
            qargs=(1,),
            parameters=entry.operation.params,
        )
    assert compiled.global_phase == pytest.approx(circuit.global_phase)
    assert Operator(compiled_body).data == pytest.approx(Operator(body).data, abs=1e-14)


def test_default_layout_retries_sparse_target_aliases_on_compatible_qubits():
    target = Target(num_qubits=3)
    native = InstructionProperties(error=0.01)
    target.add_instruction(RXGate(pi), {(1,): native, (2,): native}, name="rx_full")
    target.add_instruction(RXGate(pi / 2), {(1,): native}, name="rx_half")
    target.add_instruction(Measure(), {(q,): native for q in range(3)})
    circuit = QuantumCircuit(2, 2)
    circuit.rx(pi, 0)
    circuit.rx(pi / 2, 1)
    circuit.measure(range(2), range(2))

    compiled, _ = pipeline.compile_one(
        circuit, SimpleNamespace(target=target), StrategySpec(optimization_level=0)
    )

    assert compiled.layout.final_index_layout() == [2, 1]
    physical = QuantumCircuit(3, global_phase=compiled.global_phase)
    for entry in compiled.data:
        if isinstance(entry.operation, Gate):
            wires = tuple(compiled.find_bit(bit).index for bit in entry.qubits)
            physical.append(entry.operation, wires)
    ideal = QuantumCircuit(3)
    ideal.rx(pi, 2)
    ideal.rx(pi / 2, 1)
    assert Operator(physical).data == pytest.approx(Operator(ideal).data, abs=1e-14)


@pytest.mark.parametrize("native", [Measure(), Reset()], ids=["measure", "reset"])
def test_default_layout_retries_sparse_measurement_and_reset(native):
    target = Target(num_qubits=2)
    target.add_instruction(CXGate(), {(0, 1): None})
    target.add_instruction(native, {(1,): None})
    circuit = QuantumCircuit(1, native.num_clbits)
    circuit.append(native, [0], circuit.clbits)
    backend = SimpleNamespace(target=target)
    spec = StrategySpec(optimization_level=0)

    compiled, _ = pipeline.compile_one(circuit, backend, spec)

    assert compiled.layout.final_index_layout() == [1]
    (entry,) = compiled.data
    assert entry.operation == native
    assert entry.qubits == (compiled.qubits[1],)
    with pytest.raises(TranspilerError):
        pipeline.compile_one(
            circuit, backend, spec.model_copy(update={"layout_method": "trivial"})
        )


@pytest.mark.parametrize(
    ("layout_method", "routing_method"),
    [
        pytest.param(None, "sabre", id="default"),
        pytest.param("qbalance_noise_aware", "sabre", id="noise-aware"),
        pytest.param(None, "none", id="default-without-routing"),
        pytest.param("trivial", "sabre", id="explicit-trivial-rejected"),
    ],
)
def test_automatic_layout_finds_the_directed_cx_alias_calibration(
    layout_method, routing_method
):
    target = Target(num_qubits=3, dt=1e-9)
    edge = (2, 1)
    target.add_instruction(
        CXGate(),
        {edge: InstructionProperties(duration=78e-9, error=0.018)},
        name="bridge_cx",
    )
    target.add_instruction(
        CXGate(ctrl_state=0),
        {edge: InstructionProperties(duration=70e-9, error=0.083)},
        name="bridge_open_cx",
    )
    x_pulse = InstructionProperties(duration=8e-9, error=0)
    target.add_instruction(XGate(), {(wire,): x_pulse for wire in range(3)})
    target.add_instruction(
        Delay(Parameter("duration")), {(wire,): None for wire in range(3)}
    )
    acquire = InstructionProperties(duration=11e-9, error=0)
    target.add_instruction(Measure(), {(wire,): acquire for wire in range(3)})
    circuit = QuantumCircuit(2, 2, global_phase=0.37)
    circuit.x(0)
    circuit.append(CXGate(label="logical_bridge"), [0, 1])
    circuit.measure(1, 0)
    circuit.measure(0, 1)
    backend = _AlapScheduledBackend(target)
    spec = StrategySpec(
        optimization_level=0,
        layout_method=layout_method,
        routing_method=routing_method,
    )
    if layout_method == "trivial":
        with pytest.raises(
            TranspilerError, match="invalid layout|disconnected components"
        ):
            pipeline.compile_one(circuit, backend, spec)
        return

    compiled, metrics = pipeline.compile_one(circuit, backend, spec)

    assert compiled.layout.initial_index_layout(filter_ancillas=True) == [2, 1]
    assert compiled.layout.final_index_layout() == [2, 1]
    assert compiled.global_phase == circuit.global_phase
    physical = QuantumCircuit(3, global_phase=compiled.global_phase)
    entanglers = []
    measurements = {}
    for entry, start in zip(compiled.data, compiled.op_start_times, strict=True):
        operation = entry.operation
        wires = tuple(compiled.find_bit(bit).index for bit in entry.qubits)
        if isinstance(operation, Gate):
            assert target.instruction_supported(
                operation_name=operation.name, qargs=wires
            )
            physical.append(operation, wires)
            if len(wires) == 2:
                entanglers.append((operation.name, wires, start, operation.label))
        elif operation.name == "measure":
            measurements[compiled.find_bit(entry.clbits[0]).index] = (wires[0], start)

    assert entanglers == [("bridge_cx", edge, 8, "logical_bridge")]
    assert measurements == {0: (1, 86), 1: (2, 86)}
    assert compiled._duration == 97
    assert metrics["estimated_error"] == pytest.approx(0.018)
    ideal = QuantumCircuit(3)
    ideal.compose(without_final_measurements(circuit), qubits=edge, inplace=True)
    assert Operator(physical).data == pytest.approx(Operator(ideal).data, abs=1e-14)


def test_sparse_alias_layout_keeps_interacting_logical_wires_adjacent():
    target = Target(num_qubits=3)
    native = InstructionProperties(error=0.01)
    target.add_instruction(RXGate(pi), {(2,): native}, name="rx_full")
    target.add_instruction(
        CXGate(), {(0, 1): native, (1, 0): native, (1, 2): native, (2, 1): native}
    )
    target.add_instruction(Measure(), {(q,): native for q in range(3)})
    circuit = QuantumCircuit(2, 2)
    circuit.cx(0, 1)
    circuit.rx(pi, 0)
    circuit.measure(range(2), range(2))

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, routing_method="basic"),
    )

    assert compiled.layout.final_index_layout() == [2, 1]
    assert compiled.count_ops()["cx"] == 1
    assert compiled.count_ops()["rx_full"] == 1
    assert _counts_from_target_registrations(compiled, target) == {"01": 8}


@pytest.mark.parametrize("gate_name", ["h", "ecr"])
@pytest.mark.parametrize("layout_method", [None, "qbalance_noise_aware"])
def test_automatic_layout_places_sparse_native_gates(gate_name, layout_method):
    from qiskit.circuit.library import ECRGate

    gate = (
        HGate(label="native pulse")
        if gate_name == "h"
        else ECRGate(label="native pulse")
    )
    wires = (1,) if gate_name == "h" else (2, 1)
    target = Target(num_qubits=3)
    target.add_instruction(CXGate(), dict.fromkeys(((0, 1), (1, 0), (1, 2), (2, 1))))
    target.add_instruction(gate, {wires: None})
    target.add_instruction(
        Measure(), {(q,): InstructionProperties(error=0.01 * (q + 1)) for q in range(3)}
    )
    circuit = QuantumCircuit(gate.num_qubits, gate.num_qubits, global_phase=0.37)
    circuit.append(gate, range(gate.num_qubits))
    circuit.measure(range(gate.num_qubits), range(gate.num_qubits))

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, layout_method=layout_method),
    )

    assert compiled.layout.final_index_layout() == list(wires)
    (pulse,) = [entry for entry in compiled.data if entry.operation.name != "measure"]
    assert pulse.operation.name == gate.name
    assert pulse.operation.label == gate.label
    assert tuple(compiled.find_bit(bit).index for bit in pulse.qubits) == wires
    assert target.instruction_supported(
        operation_name=pulse.operation.name, qargs=wires
    )
    ideal = QuantumCircuit(3, global_phase=circuit.global_phase)
    ideal.append(gate, wires)
    assert Operator(without_final_measurements(compiled)).data == pytest.approx(
        Operator(ideal).data, abs=1e-14
    )


@pytest.mark.parametrize(
    ("gate", "registration", "wires"),
    [
        (RXGate(0.37), "unitary", (3,)),
        (CXGate(), "unitary", (3, 2)),
        (CXGate(), "matrix_pulse", (3, 2)),
    ],
)
def test_noise_aware_layout_retries_sparse_native_matrix_registrations(
    gate, registration, wires
):
    target = Target(num_qubits=4)
    target.add_instruction(
        UnitaryGate(gate),
        {wires: InstructionProperties(error=0.23)},
        name=registration,
    )
    circuit = QuantumCircuit(gate.num_qubits, global_phase=0.42)
    circuit.append(UnitaryGate(gate, label="pulse"), circuit.qubits)

    compiled, metrics = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, layout_method=pipeline.NOISE_AWARE_LAYOUT),
    )

    (entry,) = compiled.data
    assert type(entry.operation) is UnitaryGate
    assert entry.operation.name == registration
    assert entry.operation.label == "pulse"
    assert entry.qubits == tuple(compiled.qubits[wire] for wire in wires)
    assert compiled.layout.final_index_layout() == list(wires)
    assert metrics["estimated_error"] == pytest.approx(0.23)
    assert metrics["layout_fallback"] == "sparse_alias"
    ideal = QuantumCircuit(4, global_phase=circuit.global_phase)
    ideal.append(gate, wires)
    assert Operator(compiled).data == pytest.approx(Operator(ideal).data, abs=1e-14)


@pytest.mark.parametrize("aliased", [False, True], ids=["canonical", "aliases"])
@pytest.mark.parametrize("routing_method", ["sabre", "basic", "lookahead"])
def test_automatic_layout_recovers_from_a_disconnected_idle_wire(
    aliased, routing_method
):
    target = Target(num_qubits=3)
    name = "isolated_cx" if aliased else "cx"
    edge = (1, 2)
    target.add_instruction(
        CXGate(), {edge: InstructionProperties(error=0.12)}, name=name
    )
    circuit = QuantumCircuit(2, global_phase=0.37)
    circuit.cx(0, 1, label="native pulse")

    compiled, metrics = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(
            optimization_level=0, routing_method=routing_method, seed_transpiler=5
        ),
    )

    assert compiled.layout.final_index_layout() == list(edge)
    (pulse,) = compiled.data
    assert pulse.operation.name == name
    assert pulse.operation.label == "native pulse"
    assert tuple(compiled.find_bit(bit).index for bit in pulse.qubits) == edge
    assert target.instruction_supported(operation_name=name, qargs=edge)
    assert metrics["estimated_error"] == pytest.approx(0.12)
    ideal = QuantumCircuit(3)
    ideal.compose(circuit, qubits=[0, 1], inplace=True)
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(ideal).data, abs=1e-14
    )


def test_unrelated_type_error_does_not_reject_an_initial_layout():
    with pytest.raises(TypeError) as exc_info:
        raise TypeError("list indices must be integers or slices, not NoneType")

    assert not pipeline._rejected_initial_layout(exc_info.value)


@pytest.mark.parametrize("routing_method", ["sabre", "basic", "lookahead", "none"])
def test_automatic_placement_recovers_before_a_non_native_gate_is_translated(
    routing_method,
):
    target = Target(num_qubits=3)
    h_properties = InstructionProperties(error=0)
    target.add_instruction(HGate(), {(q,): h_properties for q in range(3)})
    cx_properties = InstructionProperties(error=0.12)
    target.add_instruction(CXGate(), {(1, 2): cx_properties, (2, 1): cx_properties})
    circuit = QuantumCircuit(2, global_phase=0.37)
    circuit.cz(0, 1)
    backend = SimpleNamespace(target=target)
    spec = StrategySpec(
        optimization_level=0, routing_method=routing_method, seed_transpiler=5
    )

    compiled, metrics = pipeline.compile_one(circuit, backend, spec)

    assert set(compiled.layout.final_index_layout()) == {1, 2}
    assert compiled.count_ops() == {"h": 2, "cx": 1}
    for entry in compiled.data:
        qargs = tuple(compiled.find_bit(bit).index for bit in entry.qubits)
        assert target.instruction_supported(
            operation_name=entry.operation.name, qargs=qargs
        )
    ideal = QuantumCircuit(3)
    ideal.compose(circuit, qubits=[0, 1], inplace=True)
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(ideal).data, abs=1e-14
    )
    assert metrics["layout_fallback"] == "sabre"
    assert metrics["estimated_error"] == pytest.approx(0.12)
    with pytest.raises(
        TranspilerError, match="invalid layout|No routing method selected"
    ):
        pipeline.compile_one(
            circuit, backend, spec.model_copy(update={"layout_method": "trivial"})
        )


@pytest.mark.parametrize("with_cx", [False, True], ids=["triple", "triple-and-pair"])
def test_automatic_layout_uses_a_calibrated_ordered_three_qubit_tuple(with_cx):
    target = Target(num_qubits=4)
    wires = (3, 1, 2)
    calibrations = {wires: InstructionProperties(error=0.12)}
    if with_cx:
        calibrations[(1, 2, 3)] = InstructionProperties(error=0.13)
        cx_calibrations = {(3, 1): InstructionProperties(error=0.17)}
    else:
        cx_calibrations = dict.fromkeys(
            (left, right) for left in range(4) for right in range(4) if left != right
        )
    target.add_instruction(CCZGate(), calibrations)
    target.add_instruction(CXGate(), cx_calibrations)
    backend = SimpleNamespace(target=target)
    circuit = QuantumCircuit(3, global_phase=0.37)
    circuit.append(CCZGate(label="three-wire pulse"), [0, 1, 2])
    if with_cx:
        circuit.cx(0, 1)
    spec = StrategySpec(optimization_level=0, routing_method="none", seed_transpiler=5)

    with pytest.raises(TranspilerError, match="ccz|No routing method selected"):
        pipeline.compile_one(
            circuit, backend, spec.model_copy(update={"layout_method": "trivial"})
        )
    compiled, metrics = pipeline.compile_one(circuit, backend, spec)

    assert compiled.layout.final_index_layout() == list(wires)
    expected_gates = [("ccz", wires)]
    if with_cx:
        expected_gates.append(("cx", (3, 1)))
    assert [
        (
            entry.operation.name,
            tuple(compiled.find_bit(bit).index for bit in entry.qubits),
        )
        for entry in compiled.data
    ] == expected_gates
    assert compiled.data[0].operation.label == "three-wire pulse"
    expected_error = 1 - 0.88 * 0.83 if with_cx else 0.12
    assert metrics["estimated_error"] == pytest.approx(expected_error)
    ideal = QuantumCircuit(4)
    ideal.compose(circuit, qubits=[0, 1, 2], inplace=True)
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(ideal).data, abs=1e-14
    )


@pytest.mark.parametrize("aliased", [False, True], ids=["canonical", "aliases"])
@pytest.mark.parametrize(
    "entangler", [iSwapGate(), CXGate()], ids=["symmetric", "directed"]
)
def test_automatic_layout_places_gates_with_opposite_registrations(aliased, entangler):
    target = Target(num_qubits=3)
    cz_name = "calibrated_cz" if aliased else "cz"
    entangler_name = "calibrated_entangler" if aliased else entangler.name
    target.add_instruction(
        CZGate(), {(1, 2): InstructionProperties(error=0.12)}, name=cz_name
    )
    target.add_instruction(
        entangler, {(2, 1): InstructionProperties(error=0.13)}, name=entangler_name
    )
    circuit = QuantumCircuit(2, global_phase=0.23)
    circuit.cz(0, 1)
    circuit.append(entangler, [0, 1])

    compiled, metrics = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=0, routing_method="none", seed_transpiler=13),
    )

    layout = compiled.layout.final_index_layout()
    assert set(layout) == {1, 2}
    if isinstance(entangler, CXGate):
        assert layout == [2, 1]
    assert [
        (
            entry.operation.name,
            tuple(compiled.find_bit(bit).index for bit in entry.qubits),
        )
        for entry in compiled.data
    ] == [(cz_name, (1, 2)), (entangler_name, (2, 1))]
    ideal = QuantumCircuit(3)
    ideal.compose(circuit, qubits=[0, 1], inplace=True)
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(ideal).data, abs=1e-14
    )
    assert metrics["estimated_error"] == pytest.approx(1 - 0.88 * 0.87)


@pytest.mark.parametrize("scheduled", [False, True])
@pytest.mark.parametrize("has_u", [False, True])
def test_compiler_places_x_with_a_calibrated_sx_alias(scheduled, has_u):
    target = Target(num_qubits=2, dt=1e-9, pulse_alignment=8, acquire_alignment=16)
    short = InstructionProperties(duration=16e-9)
    target.add_instruction(
        SXGate(), {(1,): InstructionProperties(duration=24e-9)}, name="native_sx"
    )
    if has_u:
        target.add_instruction(
            UGate(*map(Parameter, ("theta", "phi", "lam"))), {(0,): short}
        )
    target.add_instruction(CXGate(), {(0, 1): short, (1, 0): short})
    target.add_instruction(Measure(), {(0,): short, (1,): short})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None, (1,): None})
    circuit = QuantumCircuit(1, 1, global_phase=0.37)
    circuit.x(0)
    circuit.measure(0, 0)
    backend = (
        _AlapScheduledBackend(target) if scheduled else SimpleNamespace(target=target)
    )

    compiled, _ = pipeline.compile_one(
        circuit, backend, StrategySpec(optimization_level=0)
    )

    physical = 0 if has_u else 1
    assert compiled.layout.final_index_layout() == [physical]
    events = [
        (index, entry)
        for index, entry in enumerate(compiled.data)
        if entry.operation.name != "delay"
    ]
    pulses = ["u"] if has_u else ["native_sx"] * 2
    assert [entry.operation.name for _, entry in events] == [*pulses, "measure"]
    assert all(entry.qubits == (compiled.qubits[physical],) for _, entry in events)
    if scheduled:
        starts = [compiled.op_start_times[index] for index, _ in events]
        assert starts[-1] >= (16 if has_u else 48)
        assert starts[-1] % 16 == 0
    ideal = QuantumCircuit(2, global_phase=circuit.global_phase)
    ideal.x(physical)
    assert Operator(without_final_measurements(compiled)).data == pytest.approx(
        Operator(ideal).data, abs=1e-14
    )


@pytest.mark.parametrize("level", [0, 3])
def test_compiler_keeps_two_sx_aliases_on_the_physical_loop_wire(level):
    from qiskit.circuit import ForLoopOp

    target = Target(num_qubits=2)
    target.add_instruction(SXGate(), {(1,): None}, name="native_sx")
    target.add_instruction(ForLoopOp, name="for_loop")
    circuit = QuantumCircuit(2)
    with circuit.for_loop(range(3)):
        circuit.x(1)

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=level, layout_method="trivial"),
    )

    (loop,) = compiled.data
    assert loop.qubits == (compiled.qubits[1],)
    (body,) = loop.operation.blocks
    assert [entry.operation.name for entry in body.data] == ["native_sx"] * 2
    assert Operator(body).data == pytest.approx(Operator(XGate()).data, abs=1e-14)


@pytest.mark.parametrize("level", [0, 3])
@pytest.mark.parametrize("mixed_basis", [False, True])
def test_sparse_control_flow_translates_on_physical_operands(level, mixed_basis):
    from qiskit.circuit import ForLoopOp
    from qiskit.circuit.library import ECRGate

    target = Target(num_qubits=3)
    target.add_instruction(ForLoopOp, name="for_loop")
    target.add_instruction(CXGate(), dict.fromkeys(((0, 1), (1, 0), (1, 2), (2, 1))))
    body = QuantumCircuit(2, global_phase=0.37)
    if mixed_basis:
        wires = (2, 0)
        target.add_instruction(XGate(), {(2,): None})
        target.add_instruction(RZGate(Parameter("angle")), {(0,): None})
        target.add_instruction(SXGate(), {(0,): None})
        body.x(0)
        body.h(1)
    else:
        wires = (2, 1)
        target.add_instruction(ECRGate(), {wires: None})
        body.append(ECRGate(label="fixed pulse"), [0, 1])
    circuit = QuantumCircuit(3)
    circuit.append(ForLoopOp(range(2), None, body, label="calibrated loop"), wires)

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=level, layout_method="trivial"),
    )

    assert compiled.layout.final_index_layout() == [0, 1, 2]
    (loop,) = compiled.data
    assert loop.operation.label == "calibrated loop"
    assert tuple(compiled.find_bit(bit).index for bit in loop.qubits) == wires
    (compiled_body,) = loop.operation.blocks
    for leaf in compiled_body.data:
        qubits = tuple(wires[compiled_body.find_bit(bit).index] for bit in leaf.qubits)
        assert target.instruction_supported(
            operation_name=leaf.operation.name,
            qargs=qubits,
            parameters=leaf.operation.params,
        )
    assert Operator(compiled_body).data == pytest.approx(Operator(body).data, abs=1e-14)


@pytest.mark.parametrize("level", [0, 3])
def test_sparse_control_flow_keeps_builtin_classical_store(level):
    from qiskit.circuit import ForLoopOp, Store

    simulator = pytest.importorskip("qiskit_aer").AerSimulator()
    target = Target(num_qubits=2)
    target.add_instruction(XGate(), {(1,): None})
    target.add_instruction(Measure(), {(1,): None})
    target.add_instruction(ForLoopOp, name="for_loop")
    circuit = QuantumCircuit(2, 2)
    with circuit.for_loop(range(3)):
        circuit.x(1)
        circuit.store(circuit.clbits[0], True)
    circuit.measure(1, 1)

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(optimization_level=level, layout_method="trivial"),
    )

    loop, measurement = compiled.data
    assert loop.qubits == measurement.qubits == (compiled.qubits[1],)
    assert loop.clbits == (compiled.clbits[0],)
    assert measurement.clbits == (compiled.clbits[1],)
    (body,) = loop.operation.blocks
    pulse, store = body.data
    assert pulse.operation.name == "x"
    assert isinstance(store.operation, Store)
    assert store.operation.lvalue.var == body.clbits[0]
    assert simulator.run(compiled, shots=8).result().get_counts() == {"11": 8}


@pytest.mark.parametrize("gate_name", ["cz", "ecr", "iswap", "rxx"])
@pytest.mark.parametrize("carried", [False, True])
def test_default_layout_places_sparse_two_qubit_aliases(gate_name, carried):
    from qiskit.circuit.library import ECRGate, RXXGate, iSwapGate

    from qbalance.transpile._target_operations import make_target_alias_gate

    gate = {
        "cz": CZGate(label="entangler"),
        "ecr": ECRGate(label="entangler"),
        "iswap": iSwapGate(label="entangler"),
        "rxx": RXXGate(0.26, label="entangler"),
    }[gate_name]
    wires = (2, 1)
    target = Target(num_qubits=3)
    target.add_instruction(CXGate(), dict.fromkeys(((0, 1), (1, 0), (1, 2), (2, 1))))
    target.add_instruction(gate, {wires: None}, name="native_pulse")
    if gate_name == "rxx":
        target.add_instruction(RXXGate(0.31), {(0, 1): None}, name="other_angle")
    circuit = QuantumCircuit(2, global_phase=0.37)
    operation = make_target_alias_gate("native_pulse", gate) if carried else gate
    circuit.append(operation, [0, 1])

    compiled, _ = pipeline.compile_one(
        circuit, SimpleNamespace(target=target), StrategySpec(optimization_level=0)
    )

    assert compiled.layout.final_index_layout() == list(wires)
    (pulse,) = compiled.data
    assert pulse.operation.name == "native_pulse"
    assert pulse.operation.label == gate.label
    assert tuple(compiled.find_bit(bit).index for bit in pulse.qubits) == wires
    assert target.instruction_supported(
        operation_name=pulse.operation.name,
        qargs=wires,
        parameters=pulse.operation.params,
    )
    ideal = QuantumCircuit(3, global_phase=circuit.global_phase)
    ideal.append(gate, wires)
    assert Operator(compiled).data == pytest.approx(Operator(ideal).data, abs=1e-14)


def test_directed_cx_alias_layout_preserves_a_working_canonical_rx_layout():
    target = Target(num_qubits=5)
    target.add_instruction(CXGate(), {(1, 2): InstructionProperties(error=0.01)})
    target.add_instruction(
        CXGate(), {(4, 3): InstructionProperties(error=0.3)}, name="bridge_cx"
    )
    target.add_instruction(XGate(), {(4,): InstructionProperties(error=0.08)})
    target.add_instruction(RXGate(pi / 2), {(1,): InstructionProperties(error=0.001)})
    target.add_instruction(
        Measure(),
        {
            (wire,): InstructionProperties(error=0.001 if wire in (1, 2) else 0.2)
            for wire in range(5)
        },
    )
    circuit = QuantumCircuit(2, 2, global_phase=0.37)
    circuit.x(0)
    circuit.cx(0, 1)
    circuit.measure(range(2), range(2))

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(
            optimization_level=0,
            layout_method="qbalance_noise_aware",
            routing_method="sabre",
        ),
    )

    assert compiled.layout.initial_index_layout(filter_ancillas=True) == [1, 2]
    assert compiled.layout.final_index_layout() == [1, 2]
    physical = QuantumCircuit(5, global_phase=compiled.global_phase)
    gates = []
    for entry in compiled.data:
        if isinstance(entry.operation, Gate):
            wires = tuple(compiled.find_bit(bit).index for bit in entry.qubits)
            gates.append((entry.operation.name, wires, entry.operation.params))
            physical.append(entry.operation, wires)
    assert gates == [("rx", (1,), [pi / 2]), ("rx", (1,), [pi / 2]), ("cx", (1, 2), [])]
    ideal = QuantumCircuit(5, global_phase=circuit.global_phase)
    ideal.x(1)
    ideal.cx(1, 2)
    assert Operator(physical).data == pytest.approx(Operator(ideal).data, abs=1e-14)


@pytest.mark.parametrize(
    ("level", "destination", "phase"),
    [
        pytest.param(0, 2, 0.37, id="remote-o0"),
        pytest.param(3, 2, 0.37, id="remote-o3"),
        pytest.param(0, 1, 0.37, id="already-adjacent"),
        pytest.param(0, 2, 0.0, id="remote-zero-phase"),
        pytest.param(0, 2, Parameter("route_phase"), id="remote-symbolic-phase"),
    ],
)
def test_preset_preserves_the_exact_operator_when_basic_swap_routes_a_chain(
    level, destination, phase
):
    target = Target(num_qubits=3)
    native = InstructionProperties(error=0.01)
    target.add_instruction(
        CXGate(), {(0, 1): native, (1, 0): native, (1, 2): native, (2, 1): native}
    )
    target.add_instruction(
        RZGate(Parameter("angle")), {(wire,): native for wire in range(3)}
    )
    target.add_instruction(SXGate(), {(wire,): native for wire in range(3)})
    circuit = QuantumCircuit(3, global_phase=phase)
    circuit.h(2)
    circuit.cx(0, destination)

    compiled, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(
            optimization_level=level,
            layout_method="trivial",
            routing_method="basic",
            translation_method="translator",
        ),
    )

    routed = destination == 2
    assert compiled.layout.final_index_layout() == ([1, 0, 2] if routed else [0, 1, 2])
    assert compiled.count_ops()["cx"] == (4 if routed else 1)
    for entry in compiled.data:
        qargs = tuple(compiled.find_bit(bit).index for bit in entry.qubits)
        assert target.instruction_supported(
            operation_name=entry.operation.name, qargs=qargs
        )
        assert target.instruction_supported(
            operation_name=entry.operation.name,
            qargs=qargs,
            parameters=entry.operation.params,
        )
    if isinstance(phase, Parameter):
        assert list(compiled.parameters) == [phase]
        compiled = compiled.assign_parameters({phase: 0.37})
        circuit = circuit.assign_parameters({phase: 0.37})
    assert Operator.from_circuit(compiled).data == pytest.approx(
        Operator(circuit).data, abs=1e-14
    )


def test_explicit_trivial_layout_retains_its_physical_alias_requirements():
    target = _fixed_rx_measurement_target("rx_full", physical=1, angle=pi)
    circuit = QuantumCircuit(1, 1)
    circuit.rx(pi, 0)
    circuit.measure(0, 0)

    with pytest.raises(TranspilerError, match="Unable to translate"):
        pipeline.compile_one(
            circuit,
            SimpleNamespace(target=target),
            StrategySpec(optimization_level=0, layout_method="trivial"),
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


@pytest.mark.parametrize("target_aware", [False, True])
def test_public_pauli_twirl_preserves_routed_layout(target_aware):
    from qiskit.circuit.library import IGate

    target = Target(num_qubits=3)
    for gate in (IGate(), XGate(), YGate(), ZGate()):
        target.add_instruction(gate)
    target.add_instruction(CXGate(), dict.fromkeys(((0, 1), (1, 0), (1, 2), (2, 1))))
    circuit = QuantumCircuit(3, global_phase=0.37)
    circuit.x(0)
    circuit.cx(0, 2)
    circuit.y(1)
    routed, _ = pipeline.compile_one(
        circuit,
        SimpleNamespace(target=target),
        StrategySpec(
            optimization_level=0, layout_method="trivial", routing_method="basic"
        ),
    )
    assert routed.layout.final_index_layout() == [1, 0, 2]

    instances = apply_pauli_twirling(
        routed, num_twirls=4, seed=0, target=target if target_aware else None
    )

    expected = Operator(circuit).data
    for instance in instances:
        assert instance.layout.final_index_layout() == [1, 0, 2]
        assert Operator.from_circuit(instance).data == pytest.approx(
            expected, abs=1e-14
        )


def test_noop_pauli_twirls_keep_the_original_provider_schedule(monkeypatch):
    from qiskit.transpiler.preset_passmanagers.builtin_plugins import (
        AlapSchedulingPassManager,
    )

    target = Target(num_qubits=2, dt=1e-9)
    pulse = InstructionProperties(duration=8e-9)
    target.add_instruction(XGate(), {(0,): pulse, (1,): pulse})
    target.add_instruction(Measure(), {(0,): pulse, (1,): pulse})
    target.add_instruction(Delay(Parameter("duration")), {(0,): None, (1,): None})

    def scheduling(plugin, config, optimization_level=None):
        return PassManager(
            [
                ASAPScheduleAnalysis(target=target),
                PadDelay(fill_very_end=False, target=target),
            ]
        )

    monkeypatch.setattr(AlapSchedulingPassManager, "pass_manager", scheduling)
    circuit = QuantumCircuit(2, 2, global_phase=0.37)
    circuit.x(0)
    circuit.delay(64, 0)
    circuit.measure(range(2), range(2))
    backend = _AlapScheduledBackend(target)

    def unexpected_rebuild(*args, **kwargs):
        pytest.fail("a no-op twirl replaced the provider's valid schedule")

    monkeypatch.setattr(pipeline, "build_timing_pass_manager", unexpected_rebuild)
    instances, metrics = pipeline.compile_ensemble(
        circuit,
        backend,
        StrategySpec(
            optimization_level=0, pauli_twirling=True, num_twirls=3, seed_suppression=42
        ),
    )

    assert metrics["twirl_instances"] == len(instances) == 3
    assert len({id(instance) for instance in instances}) == 3
    for instance in instances:
        assert [
            (
                entry.operation.name,
                instance.find_bit(entry.qubits[0]).index,
                start,
            )
            for entry, start in zip(instance.data, instance.op_start_times, strict=True)
        ] == [("x", 0, 0), ("delay", 0, 8), ("measure", 0, 72), ("measure", 1, 0)]
        assert instance._unit == "dt"
        assert instance._duration == 80
        assert instance.global_phase == circuit.global_phase
        assert instance.layout.final_index_layout() == [0, 1]
        assert BasicSimulator().run(instance, shots=8).result().get_counts() == {
            "01": 8
        }


def test_pauli_twirl_clears_the_schedule_when_it_inserts_pulses():
    target = Target(num_qubits=2, dt=1e-9)
    target.add_instruction(CXGate(), {(0, 1): InstructionProperties(duration=16e-9)})
    circuit = QuantumCircuit(2, global_phase=0.37)
    circuit.cx(0, 1)
    scheduled = build_timing_pass_manager(target).run(circuit)
    original_starts = scheduled.op_start_times.copy()

    (twirled,) = apply_pauli_twirling(scheduled, seed=42)

    assert twirled.count_ops() != scheduled.count_ops()
    assert getattr(twirled, "op_start_times", None) is None
    assert twirled._duration is None
    assert scheduled.op_start_times == original_starts
    assert Operator(twirled).data == pytest.approx(Operator(circuit).data, abs=1e-14)


@pytest.mark.parametrize("mode", ["direct", "target-aware", "compiled"])
def test_pauli_twirl_preserves_nested_switch_labels(mode):
    from qiskit.circuit import SwitchCaseOp
    from qiskit.circuit.library import IGate

    target = Target(num_qubits=2)
    for gate in (IGate(), XGate(), YGate(), ZGate(), CXGate()):
        target.add_instruction(gate)
    target.add_instruction(SwitchCaseOp, name="switch_case")
    leaf = QuantumCircuit(2, 1, global_phase=0.41)
    leaf.cx(0, 1)
    body = QuantumCircuit(2, 1)
    body.append(SwitchCaseOp(body.clbits[0], [(0, leaf)], label="inner"), [1, 0], [0])
    circuit = QuantumCircuit(2, 1, global_phase=0.37)
    circuit.append(
        SwitchCaseOp(circuit.clbits[0], [(0, body)], label="outer"), [0, 1], [0]
    )

    if mode == "compiled":
        instances, _ = pipeline.compile_ensemble(
            circuit,
            SimpleNamespace(target=target),
            StrategySpec(
                optimization_level=0,
                pauli_twirling=True,
                num_twirls=3,
                seed_suppression=15,
            ),
        )
    else:
        instances = apply_pauli_twirling(
            circuit,
            num_twirls=3,
            seed=15,
            target=target if mode == "target-aware" else None,
        )

    for instance in instances:
        (outer,) = instance.data
        (inner,) = outer.operation.blocks[0].data
        assert outer.operation.label == "outer"
        assert inner.operation.label == "inner"
        assert outer.operation.target == instance.clbits[0]
        assert inner.operation.target == outer.operation.blocks[0].clbits[0]
        assert inner.qubits == tuple(reversed(outer.operation.blocks[0].qubits))
        assert "replace_blocks" not in vars(outer.operation)
        assert "replace_blocks" not in vars(inner.operation)
        twirled_leaf = inner.operation.blocks[0]
        assert len(twirled_leaf.data) > len(leaf.data)
        assert Operator(twirled_leaf).data == pytest.approx(
            Operator(leaf).data, abs=1e-14
        )
    assert circuit.data[0].operation.label == "outer"
    assert body.data[0].operation.label == "inner"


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
