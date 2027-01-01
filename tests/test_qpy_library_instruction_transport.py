# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from io import BytesIO
from operator import and_, eq, or_
from pickle import dumps, loads

import numpy as np
import pytest
from qiskit import QuantumCircuit, qasm3, qpy, transpile
from qiskit.circuit import (
    CASE_DEFAULT,
    AnnotatedOperation,
    Barrier,
    BoxOp,
    BreakLoopOp,
    ClassicalRegister,
    Clbit,
    ContinueLoopOp,
    ControlledGate,
    ControlModifier,
    Delay,
    Duration,
    ForLoopOp,
    Gate,
    IfElseOp,
    Instruction,
    InverseModifier,
    Measure,
    Parameter,
    ParameterVector,
    Reset,
    Store,
    SwitchCaseOp,
    WhileLoopOp,
    library,
)
from qiskit.circuit.classical import expr, types
from qiskit.circuit.library import Isometry, StatePreparation, UCGate, UCPauliRotGate
from qiskit.circuit.library.generalized_gates import MCGupDiag
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.providers.basic_provider import BasicSimulator
from qiskit.quantum_info import (
    Operator,
    Pauli,
    SparseObservable,
    SparsePauliOp,
    Statevector,
)
from qiskit.synthesis.evolution import (
    LieTrotter,
    MatrixExponential,
    QDrift,
    SuzukiTrotter,
)
from qiskit.transpiler import PassManager, Target
from qiskit.transpiler.passes import TimeUnitConversion

from qbalance import load_qpy_circuits, save_dataset
from qbalance._named_instructions import (
    native_base_of_named_instruction,
    rename_native_instruction,
)
from qbalance._qpy import _uses_rust_qpy, dump_qpy, load_qpy
from qbalance._qpy_cache_safety import cache_safe_circuit
from qbalance._qpy_open_controls import native_qpy_readable_payload
from qbalance._qpy_wide_switch import _target_from_selector
from qbalance.cache import (
    fingerprint_circuit,
    get_entry,
    load_compiled_ensemble,
    save_compiled,
)


def _circuit(operation):
    circuit = QuantumCircuit(operation.num_qubits, name="preparation")
    circuit.append(operation, circuit.qubits)
    return circuit


def _round_trip(circuit):
    stream = BytesIO()
    dump_qpy(qpy, circuit, stream)
    stream.seek(0)
    (restored,) = load_qpy(qpy, stream)
    return restored


@pytest.mark.parametrize(
    "state", [[2**-0.5, 2**-0.5 * 1j], "r1", 1], ids=["amplitudes", "label", "mask"]
)
def test_dataset_preserves_inverse_state_preparation(tmp_path, state):
    options = {"num_qubits": 2} if isinstance(state, int) else {}
    operation = StatePreparation(state, inverse=True, label="prepare", **options)
    circuit = _circuit(operation)
    saved = save_dataset(tmp_path / "dataset", [circuit])
    (restored,) = load_qpy_circuits(saved.root / saved.records[0].artifact)
    result = restored.data[0].operation

    assert type(result) is StatePreparation
    assert result.label == operation.label
    assert result.name == operation.name
    assert fingerprint_circuit(restored) == fingerprint_circuit(circuit)
    assert Operator(restored).equiv(Operator(circuit))
    forward = _circuit(StatePreparation(state, **options))
    if not isinstance(state, int):
        assert not Operator(restored).equiv(Operator(forward))
    assert fingerprint_circuit(restored) != fingerprint_circuit(forward)


def test_forward_state_preparation_remains_readable_by_plain_qpy():
    source = _circuit(StatePreparation("r1"))
    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    stream.seek(0)
    (restored,) = qpy.load(stream)

    assert type(restored.data[0].operation) is StatePreparation
    assert Operator(restored).equiv(Operator(source))


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "annotated"])
@pytest.mark.parametrize(
    ("kind", "args", "options"),
    [
        pytest.param(StatePreparation, ("r1",), {"inverse": True}, id="inverse-label"),
        pytest.param(
            StatePreparation, ([0.6, 0.8j],), {"inverse": True}, id="inverse-amplitudes"
        ),
        pytest.param(library.RVGate, (0.2, 0.3, 0.4), {"basis": "ZYZ"}, id="rotation"),
    ],
)
def test_plain_qpy_executes_lazy_library_carriers(
    tmp_path, wrapped, kind, args, options
):
    base = kind(*args, **options)
    modifier = ControlModifier(1, 0)
    source = _circuit(AnnotatedOperation(base, modifier) if wrapped else base)
    original = fingerprint_circuit(source)
    dataset = save_dataset(tmp_path / "dataset", [source])
    (restored,) = dataset.load_circuits()
    result = restored.data[0].operation
    if wrapped:
        assert result.modifiers == [modifier]
        result = result.base_op
    assert type(result) is kind
    assert result.params == base.params
    assert result._definition is None
    assert base._definition is None
    assert fingerprint_circuit(restored) == original

    with (dataset.root / dataset.records[0].artifact).open("rb") as stream:
        (plain,) = qpy.load(stream)
    expected = Operator(source)
    assert Operator(plain).equiv(expected)
    assert Operator(restored).equiv(expected)


def test_qpy_preserves_multiplexer_controls_and_diagonal_under_annotation():
    identity, flip = np.eye(2), np.array([[0, 1], [1, 0]])
    matrices = [identity, identity, flip, flip]
    multiplexer = UCGate(matrices, up_to_diagonal=True)
    multiplexer.label = "simplified"
    source = _circuit(AnnotatedOperation(multiplexer, InverseModifier()))
    restored = _round_trip(source)

    annotation = restored.data[0].operation
    result = annotation.base_op
    assert type(result) is UCGate
    assert result.simp_contr == multiplexer.simp_contr
    assert result.simp_contr == (True, {1})
    assert result.up_to_diagonal
    assert result.label == "simplified"
    assert annotation.modifiers == [InverseModifier()]
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    full = UCGate(matrices, up_to_diagonal=False)
    full.label = multiplexer.label
    assert fingerprint_circuit(source) != fingerprint_circuit(
        _circuit(AnnotatedOperation(full, InverseModifier()))
    )
    assert Operator(restored).equiv(Operator(source))


def test_qpy_preserves_uniformly_controlled_pauli_rotation():
    rotation = UCPauliRotGate([0.25, 0.5], "Y")
    source = _circuit(rotation)
    restored = _round_trip(source)
    result = restored.data[0].operation

    assert type(result) is UCPauliRotGate
    assert result.rot_axes == "Y"
    assert result.params == [0.25, 0.5]
    assert Operator(restored).equiv(Operator(source))


@pytest.mark.parametrize("modifier", [InverseModifier(), ControlModifier(1, 0)])
def test_qpy_preserves_annotated_qft_width(modifier):
    gate = library.QFTGate(2)
    gate.label = "transform"
    source = _circuit(AnnotatedOperation(gate, modifier))
    baseline = fingerprint_circuit(source)
    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    (plain,) = qpy.load(BytesIO(stream.getvalue()))
    (restored,) = load_qpy(qpy, BytesIO(stream.getvalue()))

    operation = restored.data[0].operation
    assert type(operation.base_op) is library.QFTGate
    assert operation.base_op.num_qubits == 2
    assert operation.base_op.label == "transform"
    assert operation.modifiers == [modifier]
    assert operation.base_op._definition is None
    assert fingerprint_circuit(restored) == baseline
    expected = Operator(source)
    assert Operator(plain).equiv(expected)
    assert Operator(restored).equiv(expected)


def test_qpy_reads_stock_legacy_annotated_qft_base():
    source = QuantumCircuit(3, name="historical")
    source.append(library.QFTGate(3), [0, 1, 2])
    base = library.QFTGate(2)
    base.label = "embedded transform"
    source.append(AnnotatedOperation(base, InverseModifier()), [0, 1])
    stream = BytesIO()
    qpy.dump(source, stream, version=14)
    stream.seek(0)
    (restored,) = load_qpy(qpy, stream)

    direct, annotated = (entry.operation for entry in restored.data)
    assert type(direct) is library.QFTGate
    assert direct.num_qubits == 3
    assert type(annotated.base_op) is library.QFTGate
    assert annotated.base_op.num_qubits == 2
    assert annotated.base_op.label == "embedded transform"
    assert annotated.modifiers == [InverseModifier()]
    assert Operator(restored).equiv(Operator(source))


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "annotated"])
def test_dataset_preserves_authored_qft_definition(tmp_path, wrapped):
    qft = library.QFTGate(2)
    qft.label = "timed Fourier transform"
    definition = qft.definition.copy(name="timed_synthesis")
    definition.metadata = {"stage": "routing"}
    definition.delay(19, 0, unit="ns")
    qft.definition = definition
    source = _circuit(AnnotatedOperation(qft, InverseModifier()) if wrapped else qft)
    ordinary = library.QFTGate(2)
    ordinary.label = qft.label
    default = _circuit(
        AnnotatedOperation(ordinary, InverseModifier()) if wrapped else ordinary
    )

    saved = save_dataset(tmp_path / "dataset", [source])
    (restored,) = saved.load_circuits()
    operation = restored.data[0].operation
    if wrapped:
        assert operation.modifiers == [InverseModifier()]
        operation = operation.base_op
    assert type(operation) is library.QFTGate
    assert operation.label == qft.label
    assert operation.definition == definition
    assert operation.definition.name == definition.name
    assert operation.definition.metadata == definition.metadata
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(restored) != fingerprint_circuit(default)

    with (saved.root / saved.records[0].artifact).open("rb") as stream:
        (plain,) = qpy.load(stream)
    carrier = plain.data[0].operation
    if wrapped:
        carrier = carrier.base_op
    assert carrier.definition.count_ops() == definition.count_ops()


@pytest.mark.parametrize(
    ("kind", "args"),
    [
        pytest.param(library.Initialize, ("r1",), id="initialize-label"),
        pytest.param(library.Initialize, (1, 3), id="initialize-mask"),
        pytest.param(library.Initialize, ([0.6, 0.8],), id="initialize-amplitudes"),
        pytest.param(StatePreparation, ([0.6, 0.8],), id="state-preparation"),
        pytest.param(library.RVGate, (0.2, 0.3, 0.4), id="rv"),
    ],
)
def test_dataset_preserves_stored_preparation_and_rotation_definitions(
    tmp_path, kind, args
):
    operation = kind(*args)
    operation.label = "timed preparation"
    definition = operation.definition.copy(name="authored_synthesis")
    definition.metadata = {"stage": "routing"}
    definition.delay(21, 0, unit="ns")
    operation.definition = definition
    source = _circuit(operation)
    ordinary = kind(*args)
    ordinary.label = operation.label
    default = _circuit(ordinary)

    dataset = save_dataset(tmp_path / "dataset", [source])
    (restored,) = dataset.load_circuits()
    result = restored.data[0].operation
    assert type(result) is kind
    assert result.params == operation.params
    assert result.label == operation.label
    assert result.definition.name == definition.name
    assert result.definition.metadata == definition.metadata
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(restored) != fingerprint_circuit(default)
    assert restored.decompose().count_ops()["delay"] == 1
    assert result.definition == definition

    with (dataset.root / dataset.records[0].artifact).open("rb") as stream:
        (plain,) = qpy.load(stream)
    assert plain.decompose().count_ops()["delay"] == 1
    stream = BytesIO()
    dump_qpy(qpy, default, stream)
    (plain_default,) = qpy.load(BytesIO(stream.getvalue()))
    assert type(plain_default.data[0].operation) is kind


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "annotated"])
@pytest.mark.parametrize(
    ("kind", "args"),
    [
        pytest.param(library.PauliGate, ("YZ",), id="pauli"),
        pytest.param(
            library.HamiltonianGate, (np.diag([1.0, -1.0]), 0.2), id="hamiltonian"
        ),
        pytest.param(library.UnitaryGate, (np.array([[0, 1], [1, 0]]),), id="unitary"),
        pytest.param(library.UCRXGate, ([0.25, 0.5],), id="uniform-x"),
        pytest.param(library.UCRYGate, ([0.25, 0.5],), id="uniform-y"),
        pytest.param(library.UCRZGate, ([0.25, 0.5],), id="uniform-z"),
    ],
)
def test_dataset_preserves_stored_native_gate_definitions(
    tmp_path, kind, args, wrapped
):
    gate = kind(*args)
    ordinary = kind(*args)
    gate.label = ordinary.label = "routed operation"
    definition = gate.definition.copy(name="routed_body")
    definition.metadata = {"stage": "routing"}
    definition.delay(21, 0, unit="ns")
    gate.definition = definition
    modifier = InverseModifier()
    source = _circuit(AnnotatedOperation(gate, modifier) if wrapped else gate)
    default = _circuit(AnnotatedOperation(ordinary, modifier) if wrapped else ordinary)

    dataset = save_dataset(tmp_path / "dataset", [source])
    (restored,) = dataset.load_circuits()
    operation = restored.data[0].operation
    if wrapped:
        assert operation.modifiers == [modifier]
        operation = operation.base_op
    assert type(operation) is kind
    assert operation.label == gate.label
    for actual, expected in zip(operation.params, gate.params, strict=True):
        np.testing.assert_equal(actual, expected)
    assert operation.definition.name == definition.name
    assert operation.definition.metadata == definition.metadata
    assert operation.definition.count_ops()["delay"] == 1
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(restored) != fingerprint_circuit(default)

    with (dataset.root / dataset.records[0].artifact).open("rb") as stream:
        (plain,) = qpy.load(stream)
    carrier = plain.data[0].operation
    if wrapped:
        carrier = carrier.base_op
    assert carrier.definition.count_ops()["delay"] == 1
    assert ordinary._definition is None
    stream = BytesIO()
    dump_qpy(qpy, default, stream)
    (plain_default,) = qpy.load(BytesIO(stream.getvalue()))
    native = plain_default.data[0].operation
    assert type(native.base_op if wrapped else native) is kind


def test_qpy_preserves_parameterized_hamiltonian_definition_in_conditional():
    angle = Parameter("duration")
    gate = library.HamiltonianGate(np.diag([1.0, -1.0]), angle)
    definition = QuantumCircuit(1, name="calibrated_evolution")
    definition.rz(2 * angle, 0)
    definition.delay(21, 0, unit="ns")
    gate.definition = definition

    branch = QuantumCircuit(1, 1, name="evolution_branch")
    branch.append(gate, [0])
    source = QuantumCircuit(1, 1, name="conditional_evolution")
    source.if_else((source.clbits[0], True), branch, None, source.qubits, source.clbits)
    restored = _round_trip(source)
    assert tuple(restored.parameters) == (angle,)
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)

    bound = restored.assign_parameters({angle: 0.125})
    operation = bound.data[0].operation.blocks[0].data[0].operation
    assert type(operation) is library.HamiltonianGate
    assert operation.params[1] == 0.125
    assert operation.definition.name == definition.name
    assert operation.definition.data[0].operation.params == [0.25]
    assert operation.definition.count_ops()["delay"] == 1


@pytest.mark.parametrize("kind", [library.Initialize, StatePreparation])
@pytest.mark.parametrize(
    ("mask", "width", "edited_parameter", "x_wires", "stored"),
    [
        pytest.param(2**32 + 1, 33, None, [0, 32], False, id="wide-mask"),
        pytest.param(2**53 + 1, 54, None, [53], True, id="stored-original-mask"),
        pytest.param(3, 54, 2**53 + 1, [0, 53], False, id="edited-live-parameter"),
    ],
)
def test_dataset_preserves_integer_preparation_masks(
    tmp_path, kind, mask, width, edited_parameter, x_wires, stored
):
    operation = kind(mask, width)
    operation.label = "basis state"
    if edited_parameter is not None:
        operation.params[0] = edited_parameter
    if stored:
        definition = operation.definition.copy(name="timed_basis_state")
        definition.delay(21, 0, unit="ns")
        operation.definition = definition
    source = _circuit(operation)
    dataset = save_dataset(tmp_path / "dataset", [source])
    (restored,) = dataset.load_circuits()
    result = restored.data[0].operation
    assert type(result) is kind
    assert result.num_qubits == width
    assert result.label == operation.label
    assert result.params == operation.params
    assert type(result.params[0]) is type(operation.params[0])
    state = result._stateprep if kind is library.Initialize else result
    assert state._params_arg == mask
    assert (result._definition is not None) == stored
    assert (source.data[0].operation._definition is not None) == stored
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)

    with (dataset.root / dataset.records[0].artifact).open("rb") as stream:
        (plain,) = qpy.load(stream)
    for circuit in (source, restored, plain):
        body = circuit.decompose(
            ["initialize", "state_preparation", "qbalance_library_instruction"], reps=2
        )
        assert [
            body.find_bit(entry.qubits[0]).index
            for entry in body.data
            if entry.operation.name == "x"
        ] == x_wires
        assert body.count_ops().get("delay", 0) == int(stored)


def test_qpy_reads_historical_inverse_state_preparation_mask():
    carrier = Instruction("qbalance_library_instruction", 3, 0, [5 + 0j])
    source = _circuit(carrier)
    source.metadata = {
        "_qbalance_qpy_delays": {
            "format": "qbalance.delay.v1",
            "library_instructions": {
                "0": {
                    "class": "StatePreparation",
                    "name": "state_preparation_dg",
                    "label": "historical inverse",
                    "input": "mask",
                    "inverse": True,
                }
            },
        }
    }
    stream = BytesIO()
    qpy.dump(source, stream, version=14)
    (restored,) = load_qpy(qpy, BytesIO(stream.getvalue()))
    result = restored.data[0].operation
    assert type(result) is StatePreparation
    assert result._inverse
    assert result._params_arg == 5
    assert result.num_qubits == 3
    assert result.label == "historical inverse"


@pytest.mark.parametrize("materialized", [False, True])
def test_dataset_preserves_linear_function_origin(tmp_path, materialized):
    original = QuantumCircuit(3, name="source_mapping", metadata={"stage": "routing"})
    original.cx(0, 2)
    original.swap(0, 1)
    operation = library.LinearFunction(original)
    operation.label = "routing map"
    matrix = operation.linear.copy()
    # The stored matrix and the circuit that produced it are independent.
    original.cx(1, 2)
    if materialized:
        operation.definition.name = "stored_synthesis"
    source = _circuit(operation)
    baseline = fingerprint_circuit(source)

    saved = save_dataset(tmp_path / "dataset", [source])
    (restored,) = saved.load_circuits()
    result = restored.data[0].operation
    assert type(result) is library.LinearFunction
    assert result.label == "routing map"
    assert np.array_equal(result.linear, matrix)
    assert result.original_circuit == original
    assert result.original_circuit.name == original.name
    assert result.original_circuit.metadata == original.metadata
    assert (source.data[0].operation._definition is not None) == materialized
    assert (result._definition is not None) == materialized
    if materialized:
        assert result.definition.name == "stored_synthesis"
    assert fingerprint_circuit(restored) == baseline
    assert fingerprint_circuit(_circuit(library.LinearFunction(matrix))) != baseline

    with (saved.root / saved.records[0].artifact).open("rb") as stream:
        (plain,) = qpy.load(stream)
    expected = Operator(_circuit(library.LinearFunction(matrix)))
    assert Operator(plain).equiv(expected)
    assert Operator(restored).equiv(expected)


@pytest.mark.parametrize(
    ("gate", "constructor_argument", "decomposition"),
    [
        (library.LinearFunction, [[True, False], [True, True]], "cx"),
        (library.DiagonalGate, [1j, -1j], "z"),
        (library.PermutationGate, [1, 0], "swap"),
    ],
    ids=["linear-function", "diagonal", "permutation"],
)
def test_dataset_preserves_authored_library_definition(
    tmp_path, gate, constructor_argument, decomposition
):
    operation = gate(constructor_argument)
    operation.name = "authored_gate"
    operation.label = "authored label"
    definition = QuantumCircuit(
        operation.num_qubits, name="authored_synthesis", metadata={"stage": 2}
    )
    if decomposition == "z":
        definition.h(0)
        definition.x(0)
        definition.h(0)
        definition.global_phase = np.pi / 2
    elif decomposition == "swap":
        definition.cx(0, 1)
        definition.cx(1, 0)
        definition.cx(0, 1)
    else:
        definition.x(0)
        definition.x(0)
        definition.cx(0, 1)
    operation.definition = definition
    source = _circuit(operation)
    default = gate(constructor_argument)
    default.name = operation.name
    default.label = operation.label
    default_circuit = _circuit(default)

    saved = save_dataset(tmp_path / "dataset", [source])
    (restored,) = saved.load_circuits()
    result = restored.data[0].operation
    assert type(result) is gate
    assert result.name == operation.name
    assert result.label == operation.label
    for restored_param, source_param in zip(
        result.params, operation.params, strict=True
    ):
        np.testing.assert_array_equal(restored_param, source_param)
    assert result.definition == definition
    assert result.definition.name == definition.name
    assert result.definition.metadata == definition.metadata
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(restored) != fingerprint_circuit(default_circuit)

    with (saved.root / saved.records[0].artifact).open("rb") as stream:
        (plain,) = qpy.load(stream)
    assert plain.decompose().count_ops() == definition.count_ops()

    stream = BytesIO()
    dump_qpy(qpy, default_circuit, stream)
    stream.seek(0)
    (plain_default,) = qpy.load(stream)
    assert type(plain_default.data[0].operation) is gate

    expected = Operator(default_circuit).data
    np.testing.assert_allclose(Operator(plain).data, expected, atol=1e-12)
    np.testing.assert_allclose(Operator(restored).data, expected, atol=1e-12)


def test_cache_preserves_isometry_ancilla_options(tmp_path):
    operation = Isometry([[0], [1]], 1, 2, epsilon=1e-8)
    source = _circuit(operation)
    swapped_ancillas = _circuit(Isometry([[0], [1]], 2, 1, epsilon=1e-8))
    entry = get_entry("isometry", tmp_path / "cache")
    save_compiled(entry, [source], {"depth": 1})
    (restored,), metrics = load_compiled_ensemble(entry)
    result = restored.data[0].operation

    assert metrics == {"depth": 1}
    assert type(result) is Isometry
    assert (result.num_ancillas_zero, result.num_ancillas_dirty) == (1, 2)
    assert result._epsilon == 1e-8
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(source) != fingerprint_circuit(swapped_ancillas)
    assert Statevector.from_instruction(restored).equiv(
        Statevector.from_instruction(source)
    )


def test_qpy_preserves_uniform_superposition_integer_and_width():
    gate = getattr(library, "UniformSuperpositionGate", None)
    if gate is None:
        pytest.skip("UniformSuperpositionGate is unavailable in this Qiskit version")
    source = _circuit(gate(3, num_qubits=4))
    restored = _round_trip(source)
    result = restored.data[0].operation

    assert type(result) is gate
    assert result.num_qubits == 4
    assert result.params == [3]
    assert type(result.params[0]) is int
    assert Operator(restored).equiv(Operator(source))


@pytest.mark.parametrize(
    ("name", "sizes"),
    [
        ("ModularAdderGate", (2,)),
        ("HalfAdderGate", (2,)),
        ("FullAdderGate", (2,)),
        ("MultiplierGate", (1, 2)),
    ],
)
def test_qpy_preserves_arithmetic_gate_register_sizes(name, sizes):
    constructor = getattr(library, name, None)
    if constructor is None:
        pytest.skip(f"{name} is unavailable in this Qiskit release")
    operation = constructor(*sizes, label="arithmetic")
    source = _circuit(operation)
    restored = _round_trip(source)
    result = restored.data[0].operation

    assert type(result) is constructor
    assert result.label == operation.label
    assert result._num_state_qubits == sizes[0]
    if name == "MultiplierGate":
        assert result._num_result_qubits == sizes[1]
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert Operator(restored).equiv(Operator(source))


def test_qpy_fingerprint_distinguishes_multiplier_register_shapes():
    constructor = getattr(library, "MultiplierGate", None)
    if constructor is None:
        pytest.skip("MultiplierGate is unavailable in this Qiskit release")
    first = _circuit(constructor(3, 6))
    second = _circuit(constructor(4, 4))
    assert first.num_qubits == second.num_qubits == 12
    assert fingerprint_circuit(first) != fingerprint_circuit(second)


def test_qpy_preserves_piecewise_linear_amplitude_function():
    constructor = getattr(library, "LinearAmplitudeFunctionGate", None)
    if constructor is None:
        pytest.skip("LinearAmplitudeFunctionGate is unavailable in this Qiskit release")
    operation = constructor(
        2,
        [0.6, 0.25],
        [0.1, 0.8],
        (0, 2),
        (0, 1),
        rescaling_factor=0.8,
        breakpoints=[0, 1],
        label="function",
    )
    source = _circuit(operation)
    restored = _round_trip(source)
    result = restored.data[0].operation

    assert type(result) is constructor
    assert result.label == operation.label
    for field in (
        "slope",
        "offset",
        "domain",
        "image",
        "breakpoints",
        "rescaling_factor",
    ):
        assert getattr(result, field) == getattr(operation, field)
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert Operator(restored).equiv(Operator(source))


@pytest.mark.parametrize("ctrl_state", [1, 3])
def test_qpy_preserves_controlled_multitarget_gate(ctrl_state):
    theta = Parameter("theta")
    operation = library.MCMTGate(
        library.RXGate(theta), 2, 2, ctrl_state=ctrl_state, label="multitarget"
    )
    source = _circuit(operation)
    original = source.data[0].operation
    assert original._definition is None

    restored = _round_trip(source)
    result = restored.data[0].operation
    assert original._definition is None
    assert result._definition is None
    assert type(result) is library.MCMTGate
    assert type(result.base_gate) is library.RXGate
    assert (result.num_ctrl_qubits, result.num_target_qubits) == (2, 2)
    assert result.ctrl_state == ctrl_state
    assert (result.name, result.label) == (original.name, original.label)
    assert tuple(restored.parameters) == (theta,)
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)

    angle = 0.25
    expected = QuantumCircuit(4)
    for target in (2, 3):
        expected.append(
            library.RXGate(angle).control(2, ctrl_state=ctrl_state, annotated=False),
            [0, 1, target],
        )
    assert Operator(restored.assign_parameters({theta: angle})).equiv(
        Operator(expected)
    )


@pytest.mark.parametrize("ctrl_state", [1, 3], ids=["open", "closed"])
@pytest.mark.parametrize("authored_base", [False, True], ids=["rv", "authored-ucr"])
def test_dataset_replays_lazy_mcmt_with_library_carrier_base(
    tmp_path, ctrl_state, authored_base
):
    if authored_base:
        base = library.UCRXGate([0.25])
        definition = base.definition.copy(name="controlled_rotation_base")
        definition.metadata = {"stage": "routing"}
        definition.z(0)
        base.definition = definition
    else:
        base = library.RVGate(0.2, 0.3, 0.4, basis="ZYZ")
    base.label = "target gate"
    mcmt = library.MCMTGate(
        base, 2, 2, ctrl_state=ctrl_state, label="controlled targets"
    )
    source = _circuit(mcmt)
    expected = Operator(source.copy())
    assert source.data[0].operation._definition is None

    dataset = save_dataset(tmp_path / "dataset", [source])
    (restored,) = dataset.load_circuits()
    result = restored.data[0].operation
    assert type(result) is library.MCMTGate
    assert type(result.base_gate) is type(base)
    assert (result.label, result.base_gate.label) == (mcmt.label, base.label)
    assert (result.num_ctrl_qubits, result.num_target_qubits) == (2, 2)
    assert result.ctrl_state == ctrl_state
    assert result._definition is None
    assert source.data[0].operation._definition is None
    assert (result.base_gate._definition is not None) == authored_base
    if authored_base:
        assert result.base_gate.definition.metadata == base.definition.metadata
        assert result.base_gate.definition.name == base.definition.name
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)

    with (dataset.root / dataset.records[0].artifact).open("rb") as stream:
        (plain,) = qpy.load(stream)
    assert Operator(plain).equiv(expected)
    assert Operator(restored).equiv(expected)


def test_qpy_reads_stock_pauli_products_with_sparse_vector():
    constructor = getattr(library, "PauliProductMeasurement", None)
    if constructor is None:
        pytest.skip("PauliProductMeasurement is unavailable in this Qiskit release")
    vector = ParameterVector("angles", 8)
    source = QuantumCircuit(3, 2)
    source.rx(vector[5], 0)
    source.append(constructor(Pauli("XYZ"), label="positive"), source.qubits, [0])
    source.append(constructor(Pauli("-XYZ"), label="negative"), source.qubits, [1])
    rotation = getattr(library, "PauliProductRotationGate", None)
    if rotation is not None:
        source.append(rotation(Pauli("-XYZ"), vector[5], label="turn"), source.qubits)
    stream = BytesIO()
    qpy.dump(source, stream)
    stream.seek(0)
    (restored,) = load_qpy(qpy, stream)

    parameter = restored.data[0].operation.params[0]
    assert parameter == vector[5]
    assert parameter.vector[6] == vector[6]
    for entry, original in zip(restored.data[1:3], source.data[1:3], strict=True):
        assert type(entry.operation) is constructor
        assert entry.operation == original.operation
        assert entry.operation.label == original.operation.label
        assert entry.clbits == original.clbits
    if rotation is not None:
        result = restored.data[3].operation
        assert type(result) is rotation
        assert result.pauli() == Pauli("XYZ")
        assert result.label == "turn"
        assert result.params == [-vector[5]]
        bound = restored.assign_parameters({vector[5]: 0.25})
        assert bound.data[3].operation.params == [-0.25]


@pytest.mark.parametrize(
    ("constructor", "args", "alternate_args"),
    [
        (library.AndGate, (3, [1, 0, -1]), (3, [1, 0, 1])),
        (library.OrGate, (3, [1, 0, -1]), (3, [1, 0, 1])),
        (library.BitwiseXorGate, (3, 5), (3, 6)),
        (library.IntegerComparatorGate, (2, 2, False), (2, 2, True)),
        (library.InnerProductGate, (2,), None),
    ],
)
def test_qpy_preserves_boolean_gate_constructors(constructor, args, alternate_args):
    operation = constructor(*args)
    operation.label = "predicate"
    source = _circuit(operation)
    restored = _round_trip(source)
    result = restored.data[0].operation

    assert type(result) is constructor
    assert result.label == operation.label
    fingerprint = fingerprint_circuit(source)
    assert fingerprint_circuit(restored) == fingerprint
    if alternate_args is not None:
        alternate = constructor(*alternate_args)
        alternate.label = operation.label
        assert fingerprint_circuit(_circuit(alternate)) != fingerprint
    assert Operator(restored).equiv(Operator(source))


def test_qpy_preserves_large_xor_mask_without_float_conversion():
    amount = (1 << 61) + 3
    source = _circuit(library.BitwiseXorGate(62, amount))
    restored = _round_trip(source)

    assert restored.data[0].operation.amount == amount
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(source) != fingerprint_circuit(
        _circuit(library.BitwiseXorGate(62, amount - 1))
    )


def test_qpy_preserves_weighted_sum_integer_arguments():
    operation = library.WeightedSumGate(2, [0, 1], label="sum")
    source = _circuit(operation)
    restored = _round_trip(source)
    result = restored.data[0].operation

    assert type(result) is library.WeightedSumGate
    assert (result.num_state_qubits, result.num_sum_qubits) == (2, 1)
    assert result.params == [0, 1]
    assert all(type(weight) is int for weight in result.params)
    assert result.label == operation.label
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    expected = QuantumCircuit(3)
    expected.cx(1, 2)
    assert Operator(transpile(restored, basis_gates=["u", "cx"])).equiv(
        Operator(expected)
    )


@pytest.mark.parametrize(
    ("quadratic", "linear"),
    [
        ([[1, 0.5], [0.5, -1]], [1, 2]),
        (None, [-1, 2]),
        ([[1, 0.25], [0.25, 0.5]], None),
    ],
)
def test_qpy_preserves_quadratic_form_coefficients(quadratic, linear):
    constructor = library.QuadraticFormGate
    source = _circuit(constructor(2, quadratic, linear, 1, label="form"))
    restored = _round_trip(source)
    result = restored.data[0].operation
    alternate = _circuit(constructor(2, quadratic, linear, 0, label="form"))

    assert type(result) is constructor
    assert (result.num_input_qubits, result.num_result_qubits) == (2, 2)
    assert result.quadratic == (quadratic or [])
    assert result.linear == (linear or [])
    assert result.offset == 1
    assert result.label == "form"
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(restored) != fingerprint_circuit(alternate)
    assert Operator(restored).equiv(Operator(source))
    assert not Operator(restored).equiv(Operator(alternate))


def test_qpy_preserves_rotation_vector_decomposition_basis():
    angle = Parameter("angle")
    operation = library.RVGate(angle, 0.2, 0.3, basis="ZYZ")
    operation.label = "rotate"
    source = _circuit(operation)
    default = library.RVGate(angle, 0.2, 0.3, basis="U")
    default.label = operation.label
    alternate = _circuit(default)
    restored = _round_trip(source)
    result = restored.data[0].operation

    assert type(result) is library.RVGate
    assert result.label == "rotate"
    assert tuple(restored.parameters) == (angle,)
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(restored) != fingerprint_circuit(alternate)
    bound = restored.assign_parameters({angle: 0.1})
    assert bound.data[0].operation.definition.count_ops() == {"rz": 2, "ry": 1}
    assert Operator(bound).equiv(Operator(source.assign_parameters({angle: 0.1})))


@pytest.mark.parametrize(
    "theta",
    [0.25, [[0, 0.125, 0.25], [0, 0, 0.5], [0, 0, 0]]],
    ids=["scalar", "matrix"],
)
def test_qpy_preserves_ms_interaction_angles(theta):
    source = _circuit(library.MSGate(3, theta, label="entangle"))
    restored = _round_trip(source)
    result = restored.data[0].operation

    assert type(result) is library.MSGate
    assert result.label == "entangle"
    assert result.params == [theta]
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert Operator(restored).equiv(Operator(source))


def test_qpy_preserves_symbolic_ms_matrix_without_registering_literal_parameters():
    vector = ParameterVector("angle", 4)
    angle = vector[3]
    vector.resize(1)
    source = _circuit(library.MSGate(3, [[0, angle, 0.25], [0, 0, 0.5], [0, 0, 0]]))
    restored = _round_trip(source)
    result = restored.data[0].operation
    recovered = result.params[0][0][1]

    assert not source.parameters
    assert not restored.parameters
    assert type(recovered) is type(angle)
    assert recovered == angle
    assert recovered.vector[0] == vector[0]
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)


def _sparse_evolution_circuit():
    vector = ParameterVector("theta", 4)
    observable = SparseObservable.from_list([("0X", 2), ("Y0", 0.5), ("II", -1)])
    grouped = [
        observable,
        SparsePauliOp.from_list([("XI", -0.75)]),
        SparseObservable.zero(2),
    ]
    synthesis = SuzukiTrotter(order=4, reps=2, preserve_order=False)
    source = QuantumCircuit(2, name="sparse")
    source.append(
        library.PauliEvolutionGate(observable, vector[3], label="standalone"),
        [0, 1],
    )
    source.append(
        library.PauliEvolutionGate(
            grouped, vector[3] + 0.5, synthesis=synthesis, label="grouped"
        ),
        [0, 1],
    )
    return source, vector


def _check_sparse_evolution_circuit(source, restored, vector):
    assert tuple(restored.parameters) == (vector[3],)
    parameter = tuple(restored.parameters)[0]
    assert parameter.vector[0] == vector[0]
    for entry, original in zip(restored.data, source.data, strict=True):
        result = entry.operation
        assert type(result) is library.PauliEvolutionGate
        assert result.operator == original.operation.operator
        assert result.synthesis.settings == original.operation.synthesis.settings
        assert result.label == original.operation.label
    bound = restored.assign_parameters({vector[3]: 0.125})
    assert [entry.operation.time for entry in bound.data] == [0.125, 0.625]


@pytest.mark.parametrize("time", [np.int64(1), np.int64(-3)])
def test_qpy_preserves_integer_pauli_evolution_time(time):
    operator = SparsePauliOp("Z")
    source = _circuit(library.PauliEvolutionGate(operator, time, label="integer time"))
    ordinary = _circuit(
        library.PauliEvolutionGate(operator, float(time), label="integer time")
    )
    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    (plain,) = qpy.load(BytesIO(stream.getvalue()))
    (restored,) = load_qpy(qpy, BytesIO(stream.getvalue()))

    original_gate = source.data[0].operation
    restored_gate = restored.data[0].operation
    assert type(original_gate.time) is type(restored_gate.time) is int
    assert (restored_gate.time, restored_gate.label) == (time, "integer time")
    assert restored_gate.operator == operator
    assert restored_gate.synthesis.settings == original_gate.synthesis.settings
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(restored) != fingerprint_circuit(ordinary)

    plain_gate = plain.data[0].operation
    assert type(plain_gate) is library.PauliEvolutionGate
    assert type(plain_gate.time) is float and plain_gate.time == time
    expected = Operator(source.decompose())
    assert Operator(plain.decompose()).equiv(expected)
    assert Operator(restored.decompose()).equiv(expected)


def test_qpy_rejects_a_rounded_pauli_evolution_time():
    gate = library.PauliEvolutionGate(SparsePauliOp("Z"), np.int64((1 << 53) + 1))
    stream = BytesIO()
    with pytest.raises(ValueError, match="integer Pauli evolution time"):
        dump_qpy(qpy, _circuit(gate), stream)
    assert stream.getvalue() == b""


def test_qpy_preserves_sparse_observable_evolution():
    source, vector = _sparse_evolution_circuit()
    restored = _round_trip(source)
    _check_sparse_evolution_circuit(source, restored, vector)
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    alternate = source.copy_empty_like()
    operation = source.data[0].operation.copy()
    operation.operator = SparseObservable.from_list(
        [("0X", 2), ("Y0", 0.75), ("II", -1)]
    )
    alternate.append(operation, [0, 1])
    alternate.append(source.data[1].operation, [0, 1])
    assert fingerprint_circuit(alternate) != fingerprint_circuit(source)


@pytest.mark.parametrize("lengths_in_bytes", [False, True], ids=["counts", "bytes"])
def test_qpy_reads_both_sparse_observable_header_encodings(lengths_in_bytes):
    if qpy.QPY_VERSION < 17:
        pytest.skip("This Qiskit release cannot write stock sparse evolution QPY")
    source, vector = _sparse_evolution_circuit()
    stream = BytesIO()
    qpy.dump(source, stream, version=17)
    payload = stream.getvalue()
    encoded, detached = native_qpy_readable_payload(
        payload, reverse_complex=False, sparse_lengths_in_bytes=lengths_in_bytes
    )
    assert encoded is not None
    assert not detached
    assert len(encoded) == len(payload)
    (restored,) = load_qpy(qpy, BytesIO(encoded))
    _check_sparse_evolution_circuit(source, restored, vector)


@pytest.mark.parametrize("operator_type", [SparsePauliOp, SparseObservable])
def test_qpy_preserves_lie_trotter_reordering(operator_type):
    hamiltonian = operator_type.from_list([("YX", 0.2), ("XX", 0.3), ("ZZ", 0.4)])
    time = Parameter("time")
    synthesis = LieTrotter(reps=2, preserve_order=False)
    source = _circuit(
        library.PauliEvolutionGate(hamiltonian, time, synthesis=synthesis)
    )
    alternate = _circuit(
        library.PauliEvolutionGate(hamiltonian, time, synthesis=LieTrotter(reps=2))
    )
    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    stream.seek(0)
    (restored,) = load_qpy(qpy, stream)

    assert type(source.data[0].operation.synthesis) is LieTrotter
    assert source.data[0].operation._definition is None
    assert tuple(restored.parameters) == (time,)
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(restored) != fingerprint_circuit(alternate)

    def approximate_operator(circuit):
        operation = circuit.assign_parameters({time: 0.3}).data[0].operation
        return Operator(operation.definition)

    expected = approximate_operator(source)
    assert not expected.equiv(approximate_operator(alternate))
    assert type(restored.data[0].operation.synthesis) is LieTrotter
    assert not restored.data[0].operation.synthesis.preserve_order
    assert expected.equiv(approximate_operator(restored))
    if qpy.QPY_VERSION >= 17 or operator_type is SparsePauliOp:
        stream.seek(0)
        (plain,) = qpy.load(stream)
        assert type(plain.data[0].operation.synthesis) is LieTrotter
        assert not plain.data[0].operation.synthesis.preserve_order
        assert expected.equiv(approximate_operator(plain))


@pytest.mark.parametrize("operator_type", [SparsePauliOp, SparseObservable])
@pytest.mark.parametrize("materialized", [False, True])
def test_qpy_preserves_nested_matrix_exponential_evolution(operator_type, materialized):
    hamiltonian = [
        operator_type.from_list([("X", 0.25)]),
        operator_type.from_list([("Z", 0.5)]),
    ]
    matrix = 0.25 * library.XGate().to_matrix() + 0.5 * library.ZGate().to_matrix()
    time = Parameter("time")

    def program(strategy, *, build_definition=False):
        evolution = library.PauliEvolutionGate(hamiltonian, time, synthesis=strategy)
        if build_definition:
            decomposition = QuantumCircuit(1, name="matrix_decomposition")
            decomposition.append(library.HamiltonianGate(matrix, time), [0])
            evolution.definition = decomposition
        body = QuantumCircuit(1, name="evolution_body")
        body.append(evolution, [0])
        return _circuit(body.to_gate())

    def evolution(circuit):
        return circuit.data[0].operation.definition.data[0].operation

    source = program(MatrixExponential(), build_definition=materialized)
    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    stream.seek(0)
    (plain,) = qpy.load(stream)
    stream.seek(0)
    (restored,) = load_qpy(qpy, stream)

    assert type(evolution(source).synthesis) is MatrixExponential
    assert type(evolution(restored).synthesis) is MatrixExponential
    assert evolution(restored).operator == hamiltonian
    assert (evolution(restored)._definition is not None) is materialized
    assert tuple(restored.parameters) == (time,)
    fingerprint = fingerprint_circuit(source)
    assert fingerprint_circuit(restored) == fingerprint
    assert fingerprint_circuit(program(LieTrotter())) != fingerprint

    native = not materialized and (
        operator_type is SparsePauliOp or qpy.QPY_VERSION >= 17
    )
    if native:
        assert type(evolution(plain).synthesis) is MatrixExponential

    def bound_operator(circuit):
        return Operator(circuit.assign_parameters({time: 0.7}).decompose(reps=2))

    expected = Operator(library.HamiltonianGate(matrix, 0.7))
    assert expected.equiv(bound_operator(restored))
    if native:
        assert expected.equiv(bound_operator(plain))


@pytest.mark.parametrize("grouped", [False, True])
def test_qpy_synthesizes_a_lazy_matrix_exponential_of_projectors(grouped):
    observable = SparseObservable.from_list([("0+", 0.75), ("ZI", -0.25)])
    hamiltonian = (
        [observable, SparsePauliOp("XI", coeffs=[0.375])] if grouped else observable
    )
    time = Parameter("time")
    source = _circuit(
        library.PauliEvolutionGate(hamiltonian, time, synthesis=MatrixExponential())
    )
    restored = _round_trip(source)
    gate = restored.data[0].operation
    assert gate._definition is None
    assert gate.operator == hamiltonian
    assert tuple(restored.parameters) == (time,)
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)

    x = library.XGate().to_matrix()
    z = library.ZGate().to_matrix()
    i = np.eye(2)
    expected = 0.75 * np.kron((i + z) / 2, (i + x) / 2) - 0.25 * np.kron(z, i)
    if grouped:
        expected += 0.375 * np.kron(x, i)
    bound = restored.assign_parameters({time: 0.37}).data[0].operation
    assert Operator(bound.definition).equiv(
        Operator(library.HamiltonianGate(expected, 0.37))
    )
    assert bound.operator == hamiltonian
    worker_gate = loads(dumps(gate))
    worker_gate.time = 0.37
    assert Operator(worker_gate.definition).equiv(Operator(bound.definition))
    assert gate._definition is None
    assert fingerprint_circuit(_round_trip(restored)) == fingerprint_circuit(source)


def test_qpy_preserves_an_explicit_pauli_evolution_decomposition():
    time = Parameter("time")

    def program(axis):
        gate = library.PauliEvolutionGate(
            SparsePauliOp("Z"),
            time,
            label="custom evolution",
            synthesis=LieTrotter(reps=2),
        )
        decomposition = QuantumCircuit(
            1, name="evolution_decomposition", metadata={"method": axis}
        )
        getattr(decomposition, axis)(time, 0)
        gate.definition = decomposition
        return _circuit(gate)

    source = program("rx")
    alternate = program("ry")
    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    stream.seek(0)
    (plain,) = qpy.load(stream)
    stream.seek(0)
    (restored,) = load_qpy(qpy, stream)

    assert fingerprint_circuit(source) == fingerprint_circuit(restored)
    assert fingerprint_circuit(source) != fingerprint_circuit(alternate)
    gate = restored.data[0].operation
    assert type(gate) is library.PauliEvolutionGate
    assert gate.label == "custom evolution"
    assert gate.definition.metadata == {"method": "rx"}
    assert type(gate.synthesis) is LieTrotter
    assert gate.synthesis.reps == 2

    expected = Operator(source.assign_parameters({time: 0.7}).decompose())
    assert not expected.equiv(
        Operator(alternate.assign_parameters({time: 0.7}).decompose())
    )
    for circuit in (plain, restored):
        assert tuple(circuit.parameters) == (time,)
        assert expected.equiv(
            Operator(circuit.assign_parameters({time: 0.7}).decompose())
        )


@pytest.mark.parametrize("bit_generator", [np.random.PCG64, np.random.MT19937])
def test_qpy_preserves_qdrift_generator_state(bit_generator):
    hamiltonian = SparsePauliOp.from_list([("X", 0.5), ("Y", 0.7), ("Z", 0.6)])

    def program(seed):
        strategy = QDrift(
            reps=4, seed=np.random.Generator(bit_generator(seed)), preserve_order=False
        )
        circuit = QuantumCircuit(1, name="qdrift")
        for _ in range(2):
            evolution = library.PauliEvolutionGate(hamiltonian, 0.7, synthesis=strategy)
            circuit.append(evolution, [0])
        return circuit

    source = program(123)
    alternate = program(456)
    source_first, source_second = [entry.operation for entry in source.data]
    assert fingerprint_circuit(source) != fingerprint_circuit(alternate)
    first_operator = Operator(source_first.definition)
    assert source_second._definition is None

    restored = _round_trip(source)
    restored_first, restored_second = [entry.operation for entry in restored.data]
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert type(restored_first.synthesis) is QDrift
    assert not restored_first.synthesis.preserve_order
    assert restored_first.synthesis.rng is restored_second.synthesis.rng
    assert type(restored_first.synthesis.rng.bit_generator) is bit_generator
    assert restored_first._definition is not None
    assert restored_second._definition is None
    assert Operator(restored_first.definition).equiv(first_operator)
    assert Operator(restored_second.definition).equiv(
        Operator(source_second.definition)
    )


@pytest.mark.parametrize("mode", ["shared", "independent", "legacy"])
def test_qpy_preserves_qdrift_streams_across_top_level_circuits(mode):
    hamiltonian = SparsePauliOp.from_list([("X", 0.5), ("Y", 0.7), ("Z", 0.6)])
    first = QDrift(reps=4, seed=123)
    second = first if mode == "shared" else QDrift(reps=4, seed=123)
    source = [
        _circuit(library.PauliEvolutionGate(hamiltonian, 0.7, synthesis=strategy))
        for strategy in (first, second)
    ]
    stream = BytesIO()
    if mode == "legacy":
        # Independently written QBalance programs both have local RNG ID zero.
        encoded = []
        for circuit in source:
            individual = BytesIO()
            dump_qpy(qpy, circuit, individual)
            individual.seek(0)
            encoded.extend(qpy.load(individual))
        qpy.dump(encoded, stream)
    else:
        dump_qpy(qpy, source, stream)
    stream.seek(0)
    restored = load_qpy(qpy, stream)
    actual_first, actual_second = [circuit.data[0].operation for circuit in restored]
    assert (actual_first.synthesis.rng is actual_second.synthesis.rng) == (
        mode == "shared"
    )
    expected = [Operator(circuit.data[0].operation.definition) for circuit in source]
    assert expected[0].equiv(expected[1]) == (mode != "shared")
    assert Operator(actual_first.definition).equiv(expected[0])
    assert Operator(actual_second.definition).equiv(expected[1])


def test_qpy_preserves_signed_ticks_in_classical_expressions():
    source = QuantumCircuit(1, name="classical_ticks")
    offset = source.add_var("offset", Duration.dt(-2))
    with source.if_test(expr.less(offset, Duration.dt(-1))):
        with source.while_loop(expr.greater(offset, Duration.dt(-3))):
            source.x(0)
            source.store(offset, expr.add(offset, Duration.dt(-2)))

    def expressions(circuit):
        initial, branch = (entry.operation for entry in circuit.data)
        loop = branch.blocks[0].data[0].operation
        store = loop.blocks[0].data[-1].operation
        assert tuple(loop.blocks[0].iter_captures()) == (offset,)
        assert initial.lvalue == store.lvalue == offset
        return initial.rvalue, branch.condition, loop.condition, store.rvalue

    expected = expressions(source)
    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    (plain,) = qpy.load(BytesIO(stream.getvalue()))
    (restored,) = load_qpy(qpy, BytesIO(stream.getvalue()))
    assert expressions(source) == expressions(restored) == expected
    assert qasm3.dumps(restored) == qasm3.dumps(source)
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    if _uses_rust_qpy(qpy):
        assert expressions(plain) == expected
    else:
        zero = Duration.dt(0)
        one = expr.sub(zero, Duration.dt(1))
        two = expr.sub(zero, Duration.dt(2))
        three = expr.sub(zero, Duration.dt(3))
        assert expressions(plain) == (
            two,
            expr.less(offset, one),
            expr.greater(offset, three),
            expr.add(offset, two),
        )


@pytest.mark.parametrize("wide", [False, True])
def test_qpy_preserves_signed_ticks_in_switch_selectors(wide):
    source = QuantumCircuit(1, name="timed_switch")
    offset = source.add_var("offset", Duration.dt(0))
    value = 1 << 63 if wide else 1

    def selector(limit):
        comparison = expr.less(offset, limit)
        if not wide:
            return comparison
        width = types.Uint(64)
        return expr.mul(expr.cast(comparison, width), expr.Value(value, width))

    target = selector(Duration.dt(-1))
    with source.switch(target, label="timing") as case:
        with case(value):
            source.store(offset, Duration.dt(2))
            source.x(0)
        with case(case.DEFAULT):
            source.z(0)

    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    (plain,) = qpy.load(BytesIO(stream.getvalue()))
    (restored,) = load_qpy(qpy, BytesIO(stream.getvalue()))

    switch = restored.data[-1].operation
    assert switch.target == target
    assert switch.label == "timing"
    assert list(switch.cases()) == [value, CASE_DEFAULT]
    assert tuple(switch.blocks[0].iter_captured_vars()) == (offset,)
    assert qasm3.dumps(restored) == qasm3.dumps(source)
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)

    wire = plain.data[-1].operation
    wire_selector = _target_from_selector(wire.target) if wide else wire.target
    if _uses_rust_qpy(qpy):
        assert wire_selector == target
    else:
        assert wire_selector == selector(expr.sub(Duration.dt(0), Duration.dt(1)))


@pytest.mark.parametrize("negative", [-2, -(1 << 63)])
def test_qpy_preserves_signed_tick_literals_in_delay_expressions(negative):
    duration = expr.add(
        expr.add(Duration.dt(negative), Duration.dt(-negative - 1)), Duration.dt(7)
    )
    source = QuantumCircuit(1, name="signed_ticks")
    operation = Delay(duration)
    operation.label = "offset"
    source.append(operation, [0])

    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    (plain,) = qpy.load(BytesIO(stream.getvalue()))
    (restored,) = load_qpy(qpy, BytesIO(stream.getvalue()))
    assert source.data[0].operation.duration == duration
    assert restored.data[0].operation.duration == duration
    assert restored.data[0].operation.label == "offset"
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    if _uses_rust_qpy(qpy):
        assert plain.data[0].operation.duration == duration

    manager = PassManager(TimeUnitConversion())
    for circuit in (source, plain, restored):
        delay = manager.run(circuit).data[0].operation
        assert (delay.duration, delay.unit) == (6, "dt")


@pytest.mark.parametrize("nested", [False, True])
def test_qpy_preserves_signed_tick_literals_in_box_expressions(nested):
    duration = expr.add(Duration.dt(8), Duration.dt(-2))
    body = QuantumCircuit(1, name="box_body")
    body.x(0)
    operation = BoxOp(body, duration=duration, unit="expr", label="offset")
    source = QuantumCircuit(1, 1, name="box_timing")
    if nested:
        with source.if_test((source.clbits[0], True)):
            source.append(operation, [0])
    else:
        source.append(operation, [0])

    def box(circuit):
        first = circuit.data[0].operation
        return first.blocks[0].data[0].operation if nested else first

    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    (plain,) = qpy.load(BytesIO(stream.getvalue()))
    (restored,) = load_qpy(qpy, BytesIO(stream.getvalue()))
    assert box(source).duration == duration
    assert box(restored).duration == duration
    assert box(restored).body.name == box(source).body.name
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    if _uses_rust_qpy(qpy):
        assert box(plain).duration == duration

    manager = PassManager(TimeUnitConversion())
    for circuit in (plain, restored):
        loaded = box(circuit)
        assert type(loaded) is BoxOp
        assert loaded.body.data == body.data
        assert (loaded.unit, loaded.label) == ("expr", "offset")
        probe = QuantumCircuit(1)
        probe.delay(loaded.duration, 0)
        delay = manager.run(probe).data[0].operation
        assert (delay.duration, delay.unit) == (6, "dt")


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    "ticks",
    [(1 << 59) + 3, -((1 << 59) + 3), -(1 << 63)],
    ids=["positive", "negative", "signed-minimum"],
)
def test_qpy_preserves_large_integer_box_duration(nested, ticks):
    def program(duration):
        body = QuantumCircuit(1, name="box_body")
        body.x(0)
        operation = BoxOp(body, duration=duration, unit="dt", label="timed")
        source = QuantumCircuit(1, 1, name="timing")
        if nested:
            branch = QuantumCircuit(1, 1, name="branch")
            branch.append(operation, [0])
            source.append(IfElseOp((source.clbits[0], True), branch), [0], [0])
        else:
            source.append(operation, [0])
        return source

    def box(circuit):
        operation = circuit.data[0].operation
        return operation.blocks[0].data[0].operation if nested else operation

    source = program(ticks)
    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    stream.seek(0)
    (plain,) = qpy.load(stream)
    stream.seek(0)
    (restored,) = load_qpy(qpy, stream)

    assert type(box(restored)) is BoxOp
    assert (box(restored).duration, box(restored).unit) == (ticks, "dt")
    assert box(restored).label == "timed"
    assert fingerprint_circuit(source) == fingerprint_circuit(restored)
    neighbor = ticks + 1 if ticks < 0 else ticks - 3
    assert fingerprint_circuit(source) != fingerprint_circuit(program(neighbor))
    if _uses_rust_qpy(qpy):
        assert box(plain).unit == "expr"
        assert box(plain).duration == expr.lift(Duration.dt(ticks))
    else:
        assert (box(plain).duration, box(plain).unit) == (ticks, "dt")


@pytest.mark.parametrize("ticks", [-(1 << 63) - 1, 1 << 63], ids=["low", "high"])
def test_qpy_rejects_integer_box_durations_outside_the_tick_range(ticks):
    source = QuantumCircuit(1)
    source.append(BoxOp(QuantumCircuit(1), duration=ticks, unit="dt"), [0])

    stream = BytesIO()
    with pytest.raises(ValueError, match="Box duration exceeds the QPY tick range"):
        dump_qpy(qpy, source, stream)
    assert not stream.getvalue()


@pytest.mark.parametrize(
    ("magnitude", "unit"),
    [(20, "ns"), ((1 << 53) + 1, "ns"), ((1 << 65) + 1, "ps")],
    ids=["whole-nanoseconds", "wide-nanoseconds", "wide-picoseconds"],
)
def test_qpy_preserves_integer_box_durations_in_physical_units(magnitude, unit):
    body = QuantumCircuit(1, name="box_body")
    body.x(0)

    def program(duration):
        circuit = QuantumCircuit(1, name="timed_box")
        box = BoxOp(body, duration=duration, unit=unit, label="timed")
        # Recent Qiskit constructors coerce physical integers to floats.
        # Exercise an exact integer already present on the box, as on replay.
        box.duration = duration
        circuit.append(box, [0])
        return circuit

    source = program(magnitude)
    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    (plain,) = qpy.load(BytesIO(stream.getvalue()))
    (restored,) = load_qpy(qpy, BytesIO(stream.getvalue()))

    operation = restored.data[0].operation
    assert type(operation.duration) is int
    assert (operation.duration, operation.unit, operation.label) == (
        magnitude,
        unit,
        "timed",
    )
    assert operation.body.data == body.data
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(source) != fingerprint_circuit(program(magnitude - 1))
    carrier = plain.data[0].operation
    assert carrier.unit == unit
    if _uses_rust_qpy(qpy) or magnitude >= 1 << 63:
        assert type(carrier.duration) is float
        assert carrier.duration == float(magnitude)
    else:
        assert type(carrier.duration) is int
        assert carrier.duration == magnitude


@pytest.mark.parametrize(
    ("dtype", "magnitude"),
    [
        (np.int32, 3),
        (np.int64, (1 << 53) + 1),
        (np.uint64, (1 << 64) - 1),
        (np.longlong, (1 << 53) + 1),
        (np.ulonglong, (1 << 64) - 1),
    ],
)
def test_qpy_preserves_physical_box_integer_scalars(dtype, magnitude):
    body = QuantumCircuit(1, name="box_body")
    body.x(0)
    source = QuantumCircuit(1, name="timed_box")
    source.append(BoxOp(body, duration=dtype(magnitude), unit="ns", label="timed"), [0])

    artifact = BytesIO()
    dump_qpy(qpy, source, artifact)
    (plain,) = qpy.load(BytesIO(artifact.getvalue()))
    (restored,) = load_qpy(qpy, BytesIO(artifact.getvalue()))

    plain_operation = plain.data[0].operation
    assert (plain_operation.duration, plain_operation.unit) == (float(magnitude), "ns")
    operation = restored.data[0].operation
    assert type(operation.duration) is dtype
    assert int(operation.duration) == magnitude
    assert (operation.unit, operation.label) == ("ns", "timed")
    assert operation.body.data == body.data
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)


@pytest.mark.parametrize(
    ("dtype", "ticks"),
    [
        (np.int32, 7),
        (np.int64, -9),
        (np.int64, -(1 << 63)),
        (np.uint64, (1 << 63) - 1),
        (np.longlong, -((1 << 53) + 1)),
        (np.ulonglong, (1 << 63) - 1),
    ],
)
def test_qpy_preserves_integer_box_tick_scalars(dtype, ticks):
    body = QuantumCircuit(1, name="box_body")
    body.x(0)
    source = QuantumCircuit(1, name="timed_box")
    source.append(BoxOp(body, duration=dtype(ticks), unit="dt", label="timed"), [0])

    artifact = BytesIO()
    dump_qpy(qpy, source, artifact)
    (plain,) = qpy.load(BytesIO(artifact.getvalue()))
    (restored,) = load_qpy(qpy, BytesIO(artifact.getvalue()))

    carrier = plain.data[0].operation
    if _uses_rust_qpy(qpy) and abs(ticks) > 1 << 53:
        assert (carrier.duration, carrier.unit) == (
            expr.lift(Duration.dt(ticks)),
            "expr",
        )
    else:
        assert (carrier.duration, carrier.unit) == (ticks, "dt")
        assert type(carrier.duration) is int
    operation = restored.data[0].operation
    assert type(operation.duration) is dtype
    assert int(operation.duration) == ticks
    assert (operation.unit, operation.label) == ("dt", "timed")
    assert operation.body.data == body.data
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)


@pytest.mark.parametrize("dtype", [float, np.float16, np.float32, np.float64])
def test_qpy_preserves_fractional_box_ticks(dtype):
    ticks = dtype(29.5)
    body = QuantumCircuit(1, name="box_body")
    body.x(0)

    def program(duration):
        circuit = QuantumCircuit(1, name="fractional_box")
        circuit.append(BoxOp(body, duration=duration, unit="dt", label="timed"), [0])
        return circuit

    source = program(ticks)
    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    (plain,) = qpy.load(BytesIO(stream.getvalue()))
    (restored,) = load_qpy(qpy, BytesIO(stream.getvalue()))
    operation = restored.data[0].operation
    assert type(operation.duration) is dtype
    assert (operation.duration, operation.unit, operation.label) == (
        ticks,
        "dt",
        "timed",
    )
    assert operation.body.data == body.data
    assert qasm3.dumps(restored) == qasm3.dumps(source)
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(source) != fingerprint_circuit(program(int(ticks)))
    if dtype is not float:
        assert fingerprint_circuit(source) != fingerprint_circuit(program(float(ticks)))

    carrier = plain.data[0].operation
    assert (carrier.duration, carrier.unit) == (
        expr.mul(Duration.dt(1), float(ticks)),
        "expr",
    )


@pytest.mark.parametrize(
    "ticks",
    [
        pytest.param(-0.0, id="negative-zero"),
        pytest.param(20.0, id="whole-ticks"),
        pytest.param(-2.5, id="signed-fraction"),
        pytest.param(float(1 << 64), id="wide-ticks"),
    ],
)
def test_qpy_preserves_integral_and_signed_float_box_ticks(ticks):
    body = QuantumCircuit(1, name="box_body")
    body.x(0)
    source = QuantumCircuit(1, name="timed_box")
    source.append(BoxOp(body, duration=ticks, unit="dt", label="timed"), [0])

    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    (plain,) = qpy.load(BytesIO(stream.getvalue()))
    (restored,) = load_qpy(qpy, BytesIO(stream.getvalue()))

    operation = restored.data[0].operation
    assert type(operation) is BoxOp
    assert type(operation.duration) is float
    assert operation.duration.hex() == ticks.hex()
    assert (operation.unit, operation.label) == ("dt", "timed")
    assert operation.body.data == body.data
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    carrier = plain.data[0].operation
    if _uses_rust_qpy(qpy):
        assert (carrier.duration, carrier.unit) == (
            expr.mul(Duration.dt(1), ticks),
            "expr",
        )
    else:
        assert (carrier.duration.hex(), carrier.unit) == (ticks.hex(), "dt")


@pytest.mark.parametrize("ticks", [float("inf"), float("nan")], ids=["inf", "nan"])
def test_qpy_does_not_coerce_nonfinite_box_ticks_to_integers(ticks):
    source = QuantumCircuit(1)
    source.append(BoxOp(QuantumCircuit(1), duration=ticks, unit="dt"), [0])
    stream = BytesIO()

    if _uses_rust_qpy(qpy):
        with pytest.raises(
            ValueError, match="Box duration needs a finite QPY tick carrier"
        ):
            dump_qpy(qpy, source, stream)
    else:
        dump_qpy(qpy, source, stream)
        (restored,) = load_qpy(qpy, BytesIO(stream.getvalue()))
        assert restored.data[0].operation.duration.hex() == ticks.hex()


@pytest.mark.parametrize(
    ("dtype", "magnitude", "unit"),
    [
        pytest.param(np.float16, 0.125, "us", id="half-microseconds"),
        pytest.param(np.float32, 3.0, "dt", id="single-whole-ticks"),
        pytest.param(np.float64, 0.125, "ns", id="double-nanoseconds"),
        pytest.param(np.longdouble, 0.125, "dt", id="extended-fractional-ticks"),
        pytest.param(np.longdouble, 3.0, "dt", id="extended-near-whole-ticks"),
        pytest.param(np.longdouble, 0.125, "ps", id="extended-picoseconds"),
    ],
)
def test_qpy_preserves_box_scalar_type_and_precision(dtype, magnitude, unit):
    duration = dtype(magnitude)
    if dtype is np.longdouble:
        duration = np.nextafter(duration, dtype(np.inf))
    body = QuantumCircuit(1, name="body")
    body.x(0)
    source = QuantumCircuit(1, name="timed_box")
    source.append(BoxOp(body, duration=duration, unit=unit, label="timed"), [0])

    artifact = BytesIO()
    dump_qpy(qpy, source, artifact)
    (plain,) = qpy.load(BytesIO(artifact.getvalue()))
    (restored,) = load_qpy(qpy, BytesIO(artifact.getvalue()))

    operation = restored.data[0].operation
    assert type(operation.duration) is dtype
    assert (operation.duration, operation.unit, operation.label) == (
        duration,
        unit,
        "timed",
    )
    assert operation.body.data == body.data
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    carrier = plain.data[0].operation
    if unit == "dt":
        assert (carrier.duration, carrier.unit) == (
            expr.mul(Duration.dt(1), float(duration)),
            "expr",
        )
    else:
        assert (carrier.duration, carrier.unit) == (float(duration), unit)


@pytest.mark.parametrize("constructor", [IfElseOp, WhileLoopOp])
@pytest.mark.parametrize("value", [2, -2, 1 << 80, -(1 << 80)])
def test_qpy_preserves_legacy_clbit_condition_integer(constructor, value):
    source = QuantumCircuit(1, 2, name="bit_predicate")
    body = QuantumCircuit(1, 2, name="body")
    body.x(0)
    operation = constructor((source.clbits[1], value), body, label="guard")
    source.append(operation, [0], source.clbits)

    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    (plain,) = qpy.load(BytesIO(stream.getvalue()))
    (restored,) = load_qpy(qpy, BytesIO(stream.getvalue()))

    assert plain.data[0].operation.condition == (plain.clbits[1], True)
    restored_operation = restored.data[0].operation
    assert type(restored_operation) is constructor
    assert restored_operation.condition == (restored.clbits[1], value)
    assert type(restored_operation.condition[1]) is int
    assert restored_operation.label == "guard"
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)


@pytest.mark.parametrize("constructor", [IfElseOp, WhileLoopOp])
@pytest.mark.parametrize("register_width", [4, 72])
@pytest.mark.parametrize("previous_carrier", [False, True])
def test_qpy_preserves_large_register_predicate(
    constructor, register_width, previous_carrier
):
    value = (1 << 64) + 3

    def program(comparison):
        source = QuantumCircuit(1, register_width, name="wide_predicate")
        body = QuantumCircuit(1, register_width, name="body")
        body.x(0)
        operation = constructor((source.cregs[0], comparison), body, label="guard")
        source.append(operation, [0], source.clbits)
        return source

    source = program(value)
    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    stream.seek(0)
    (plain,) = qpy.load(stream)
    register = plain.cregs[0]
    plain_predicate = plain.data[0].operation.condition
    identity = expr.equal(register, register)
    assert plain_predicate.op == expr.Binary.Op.LOGIC_AND
    assert plain_predicate.right == identity
    if register_width < value.bit_length():
        assert plain_predicate == expr.logic_and(False, identity)
    else:
        assert {
            identifier.var for identifier in expr.iter_identifiers(plain_predicate.left)
        } == set(register)

    if previous_carrier:
        # Earlier artifacts put the same integer in metadata and used typed equality.
        entry = plain.data[0]
        operation = entry.operation.copy()
        operation.condition = expr.lift_legacy_condition((register, value))
        plain.data[0] = entry.replace(operation=operation)
        stream = BytesIO()
        qpy.dump(plain, stream)
    stream.seek(0)
    (restored,) = load_qpy(qpy, stream)

    operation = restored.data[0].operation
    assert type(operation) is constructor
    assert operation.condition == (restored.cregs[0], value)
    assert operation.label == "guard"
    assert operation.blocks[0].data[0].operation.name == "x"
    assert fingerprint_circuit(source) == fingerprint_circuit(restored)
    assert fingerprint_circuit(source) != fingerprint_circuit(program(value - 1))


@pytest.mark.parametrize("constructor", [IfElseOp, WhileLoopOp])
@pytest.mark.parametrize("matches", [False, True])
def test_qpy_executes_large_register_predicate_on_aer(constructor, matches):
    aer = pytest.importorskip("qiskit_aer")
    source = QuantumCircuit(2, 64)
    source.x(0)
    source.measure(0, 63 if matches else 1)
    scope = QuantumCircuit(*source.qregs, *source.cregs)
    body = QuantumCircuit(2, 64)
    body.x(1)
    body.reset(0)
    body.measure(0, 63)  # Clear the guard so the while loop runs once.
    scope.append(constructor((scope.cregs[0], 1 << 63), body), [0, 1], scope.clbits)
    source.append(IfElseOp(expr.lift(True), scope), [0, 1], source.clbits)
    source.measure(1, 0)

    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    stream.seek(0)
    (plain,) = qpy.load(stream)
    stream.seek(0)
    (restored,) = load_qpy(qpy, stream)
    expected = {f"{1 if matches else 2:064b}": 8}
    backend = aer.AerSimulator(max_parallel_threads=1)
    for circuit in (plain, restored):
        assert (
            backend.run(circuit, shots=8, seed_simulator=7).result().get_counts()
            == expected
        )


def test_qpy_stock_aer_never_matches_out_of_range_register_predicate():
    aer = pytest.importorskip("qiskit_aer")
    source = QuantumCircuit(2, 4)
    source.x(0)
    source.measure(0, 0)
    source.measure(0, 1)
    with source.if_test((source.cregs[0], (1 << 64) + 3)):
        source.x(1)
    source.measure(1, 2)

    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    stream.seek(0)
    (plain,) = qpy.load(stream)
    backend = aer.AerSimulator(max_parallel_threads=1)
    result = backend.run(plain, shots=8, seed_simulator=7).result().get_counts()
    assert result == {"0011": 8}


@pytest.mark.parametrize("name", ["résultat", "結果", "\x00résultat"])
def test_qpy_preserves_classical_expression_register_utf8_names(name):
    aer = pytest.importorskip("qiskit_aer")
    register = ClassicalRegister(2, name)
    output = ClassicalRegister(1, "output")
    source = QuantumCircuit(2, name="typed_register_condition")
    source.add_register(register, output)
    source.x(0)
    source.measure(0, register[0])
    condition = expr.logic_and(expr.equal(register, 1), expr.logic_not(register[1]))
    with source.if_test(condition):
        source.x(1)
    source.measure(1, output[0])

    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    (plain,) = qpy.load(BytesIO(stream.getvalue()))
    (restored,) = load_qpy(qpy, BytesIO(stream.getvalue()))
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)

    backend = aer.AerSimulator(max_parallel_threads=1)
    for circuit in (plain, restored):
        assert circuit.cregs[0].name == name
        assert circuit.data[2].operation.condition == condition
        assert backend.run(circuit, shots=4).result().get_counts() == {"1 01": 4}


@pytest.mark.parametrize("constructor", [IfElseOp, WhileLoopOp])
@pytest.mark.parametrize(
    ("name", "selector"), [("\x000", 3), ("\x00selector", 1), ("", 1)]
)
def test_qpy_preserves_legacy_named_register_conditions(constructor, name, selector):
    aer = pytest.importorskip("qiskit_aer")
    register = ClassicalRegister(2, name)
    output = ClassicalRegister(1, "output")
    source = QuantumCircuit(2, name="register_condition")
    source.add_register(register, output)
    source.x(0)
    source.measure(0, register[0])
    if selector == 3:
        source.measure(0, register[1])
    body = QuantumCircuit(2, 2)
    body.x(1)
    body.reset(0)
    body.measure(0, 0)  # Clear the guard so the while loop runs once.
    bit_test = source.copy()
    source.append(constructor((register, 1), body), source.qubits, register)
    condition_index = len(source.data) - 1
    source.measure(1, output[0])

    bit_test.append(constructor((register[0], 1), body), bit_test.qubits, register)
    bit_test.measure(1, output[0])
    assert fingerprint_circuit(source) != fingerprint_circuit(bit_test)

    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    (plain,) = qpy.load(BytesIO(stream.getvalue()))
    (restored,) = load_qpy(qpy, BytesIO(stream.getvalue()))
    plain_condition = plain.data[condition_index].operation.condition
    expected_condition = (plain.cregs[0], 1)
    if qpy.QPY_VERSION < 18:
        expected_condition = expr.lift_legacy_condition(expected_condition)
    assert plain_condition == expected_condition
    instruction = restored.data[condition_index].operation
    assert type(instruction) is constructor
    assert instruction.condition == (restored.cregs[0], 1)
    assert fingerprint_circuit(source) == fingerprint_circuit(restored)

    backend = aer.AerSimulator(max_parallel_threads=1)
    expected = {"1 00": 4} if selector == 1 else {"0 11": 4}
    for circuit in (source, plain, restored):
        assert (
            backend.run(circuit, shots=4, seed_simulator=7).result().get_counts()
            == expected
        )


@pytest.mark.parametrize(
    ("name", "selector"), [("\x000", 3), ("\x00selector", 1), ("", 2)]
)
def test_qpy_preserves_legacy_named_register_switch_targets(name, selector):
    aer = pytest.importorskip("qiskit_aer")
    register = ClassicalRegister(2, name)
    output = ClassicalRegister(1, "output")
    source = QuantumCircuit(2, name="register_switch")
    source.add_register(register, output)
    source.x(0)
    for index, bit in enumerate(register):
        if selector & (1 << index):
            source.measure(0, bit)
    condition_index = len(source.data)
    match = QuantumCircuit(2, 2, name="match")
    match.x(1)
    default = QuantumCircuit(2, 2, name="default")
    cases = [((1, 2), match), (CASE_DEFAULT, default)]

    typed = source.copy()
    for circuit, target in ((source, register), (typed, expr.lift(register))):
        circuit.append(
            SwitchCaseOp(target, cases, label="selector"), circuit.qubits, register
        )
        circuit.measure(1, output[0])
    assert fingerprint_circuit(source) != fingerprint_circuit(typed)

    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    (plain,) = qpy.load(BytesIO(stream.getvalue()))
    (restored,) = load_qpy(qpy, BytesIO(stream.getvalue()))
    plain_target = plain.data[condition_index].operation.target
    expected_target = plain.cregs[0]
    if qpy.QPY_VERSION < 18:
        expected_target = expr.lift(expected_target)
    assert plain_target == expected_target
    instruction = restored.data[condition_index].operation
    assert instruction.target == restored.cregs[0]
    assert instruction.label == "selector"
    assert [labels for labels, _ in instruction.cases_specifier()] == [
        (1, 2),
        (CASE_DEFAULT,),
    ]
    assert fingerprint_circuit(source) == fingerprint_circuit(restored)

    backend = aer.AerSimulator(max_parallel_threads=1)
    expected = {f"{int(selector in (1, 2))} {selector:02b}": 4}
    for circuit in (source, plain, restored):
        assert (
            backend.run(circuit, shots=4, seed_simulator=7).result().get_counts()
            == expected
        )


@pytest.mark.parametrize("with_default", [False, True])
@pytest.mark.parametrize("carry_register", [False, True])
def test_qpy_preserves_wide_switch_groups(with_default, carry_register):
    value = (1 << 64) + 3

    def program(wide_label):
        source = QuantumCircuit(1, 72, name="wide_switch")
        width = 72 if carry_register else 0
        flip = QuantumCircuit(1, width, name="flip")
        flip.x(0)
        rotate = QuantumCircuit(1, width, name="rotate", metadata={"case": 2})
        rotate.h(0)
        cases = [((3, wide_label), flip), ((value + 1,), rotate)]
        if with_default:
            fallback = QuantumCircuit(1, width, name="fallback")
            fallback.z(0)
            cases.append(((value + 2, CASE_DEFAULT), fallback))
        source.append(
            SwitchCaseOp(source.cregs[0], cases, label=""),
            [0],
            source.clbits if carry_register else [],
        )
        return source

    binary = {
        expr.Binary.Op.EQUAL: eq,
        expr.Binary.Op.LOGIC_AND: and_,
        expr.Binary.Op.LOGIC_OR: or_,
    }

    def evaluate(node, number):
        if isinstance(node, expr.Value):
            return node.value
        if isinstance(node, expr.Var):
            if isinstance(node.var, Clbit):
                return bool(number & (1 << plain.find_bit(node.var).index))
            return number
        if isinstance(node, expr.Unary):
            assert node.op == expr.Unary.Op.LOGIC_NOT
            return not evaluate(node.operand, number)
        return binary[node.op](
            evaluate(node.left, number), evaluate(node.right, number)
        )

    source = program(value)
    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    stream.seek(0)
    (plain,) = qpy.load(stream)
    stream.seek(0)
    (restored,) = load_qpy(qpy, stream)
    original = source.data[0].operation
    result = restored.data[0].operation

    def selected_body(circuit, number):
        operation = circuit.data[0].operation
        if not isinstance(operation, IfElseOp):
            return circuit
        if evaluate(operation.condition, number):
            return selected_body(operation.blocks[0], number)
        if len(operation.blocks) == 2:
            return selected_body(operation.blocks[1], number)
        return None

    for number in (0, 3, value - 1, value, value + 1, value + 2, (1 << 72) - 1):
        expected = original.cases().get(number, original.cases().get(CASE_DEFAULT))
        actual = selected_body(plain, number)
        assert (actual is None) == (expected is None)
        if expected is not None:
            assert actual.data[0].operation.name == expected.data[0].operation.name

    assert type(result) is SwitchCaseOp
    assert result.target == restored.cregs[0]
    assert list(result.cases()) == list(original.cases())
    assert result.label == ""
    assert restored.data[0].clbits == (tuple(restored.clbits) if carry_register else ())
    assert result.cases()[value + 1].metadata == {"case": 2}
    assert fingerprint_circuit(source) == fingerprint_circuit(restored)
    assert fingerprint_circuit(source) != fingerprint_circuit(program(value - 1))


def test_qpy_preserves_nested_wide_switch_with_captured_expression():
    value = (1 << 64) + 3
    runtime_type = types.Uint(72)
    variable = expr.Var.new("runtime", runtime_type)
    source = QuantumCircuit(1, 1, inputs=[variable], name="capturing")
    body = QuantumCircuit(1, 1, captures=[variable], name="nested")
    case = QuantumCircuit(1, 1, captures=[variable], name="case")
    case.store(variable, expr.Value(0, runtime_type))
    case.measure(0, 0)
    target = expr.bit_xor(variable, expr.Value(7, runtime_type))
    body.append(SwitchCaseOp(target, [(value, case)], label="wide"), [0], [0])
    source.append(IfElseOp((source.clbits[0], True), body), [0], [0])
    restored = _round_trip(source)
    loaded_body = restored.data[0].operation.blocks[0]
    switch = loaded_body.data[0].operation
    loaded_case = switch.cases()[value]

    assert switch.target == target
    assert switch.label == "wide"
    assert tuple(loaded_body.iter_captured_vars()) == (variable,)
    assert tuple(loaded_case.iter_captured_vars()) == (variable,)
    assert loaded_body.data[0].clbits == tuple(loaded_body.clbits)
    assert [entry.operation.name for entry in loaded_case.data] == ["store", "measure"]
    assert fingerprint_circuit(source) == fingerprint_circuit(restored)


@pytest.mark.parametrize(
    "constructor", [library.BitFlipOracleGate, library.PhaseOracleGate]
)
def test_qpy_preserves_oracle_expression_and_variable_order(constructor):
    expression = "a & ~b"
    variables = ["b", "a"]
    source = _circuit(constructor(expression, var_order=variables, label="predicate"))
    default_order = _circuit(constructor(expression, label="predicate"))
    alternate = _circuit(constructor("a | ~b", var_order=variables, label="predicate"))
    restored = _round_trip(source)
    result = restored.data[0].operation

    assert source.data[0].operation._definition is None
    assert result._definition is None
    assert type(result) is constructor
    assert result.label == "predicate"
    assert result.boolean_expression.expression == expression
    assert result.boolean_expression.args == variables
    assert result.boolean_expression.simulate("01")
    assert not result.boolean_expression.simulate("10")
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(restored) != fingerprint_circuit(default_order)
    assert fingerprint_circuit(restored) != fingerprint_circuit(alternate)
    assert Operator(restored).equiv(Operator(source))
    assert not Operator(restored).equiv(Operator(default_order))


@pytest.mark.parametrize(
    ("constructor", "options"),
    [
        (library.LinearPauliRotationsGate, {"slope": 0.25, "offset": -0.125}),
        (library.PolynomialPauliRotationsGate, {"coeffs": [0.25, 0.5, -0.125]}),
        (
            library.PiecewiseLinearPauliRotationsGate,
            {"breakpoints": [0, 1], "slopes": [0.25, 0.75], "offsets": [0.5, 1]},
        ),
        (
            library.PiecewisePolynomialPauliRotationsGate,
            {"breakpoints": [0, 1], "coeffs": [[0.25, 0.5], [0.5]]},
        ),
    ],
)
def test_qpy_preserves_function_controlled_pauli_rotations(constructor, options):
    operation = constructor(2, **options, basis="X", label="rotate")
    source = _circuit(operation)
    restored = _round_trip(source)
    result = restored.data[0].operation
    alternate = _circuit(constructor(2, **options, basis="Y", label="rotate"))

    assert type(result) is constructor
    assert result.num_qubits == operation.num_qubits
    assert result.basis == operation.basis
    assert result.label == "rotate"
    for name in options:
        assert getattr(result, name) == getattr(operation, name)
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(restored) != fingerprint_circuit(alternate)
    assert Operator(restored).equiv(Operator(source))


def test_qpy_preserves_literal_symbolic_pauli_rotation_coefficient():
    vector = ParameterVector("slope", 4)
    slope = vector[3]
    vector.resize(1)
    source = _circuit(library.LinearPauliRotationsGate(2, slope=slope, offset=0.125))
    restored = _round_trip(source)
    recovered = restored.data[0].operation.slope

    assert not source.parameters
    assert not restored.parameters
    assert type(recovered) is type(slope)
    assert recovered == slope
    assert recovered.vector[0] == vector[0]
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    alternate = _circuit(
        library.LinearPauliRotationsGate(2, slope=vector[0], offset=0.125)
    )
    assert fingerprint_circuit(restored) != fingerprint_circuit(alternate)


def test_qpy_preserves_signed_exact_reciprocal():
    constructor = library.ExactReciprocalGate
    source = _circuit(constructor(2, 0.125, neg_vals=True, label="reciprocal"))
    restored = _round_trip(source)
    result = restored.data[0].operation
    alternate = _circuit(constructor(2, 0.125, neg_vals=False, label="reciprocal"))

    assert type(result) is constructor
    assert result.scaling == 0.125
    assert result.neg_vals is True
    assert result.label == "reciprocal"
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(restored) != fingerprint_circuit(alternate)
    assert Operator(restored).equiv(Operator(source))
    assert not Operator(restored).equiv(Operator(alternate))


def test_qpy_preserves_up_to_diagonal_control_and_ancilla_counts():
    flip = np.array([[0, 1], [1, 0]], dtype=complex)
    operation = MCGupDiag(flip, 2, 1, 1)
    operation.label = "controlled"
    source = _circuit(operation)
    restored = _round_trip(source)
    result = restored.data[0].operation
    alternate = MCGupDiag(flip, 1, 2, 1)
    alternate.label = operation.label

    assert type(result) is MCGupDiag
    assert result.label == operation.label
    assert (
        result.num_controls,
        result.num_ancillas_zero,
        result.num_ancillas_dirty,
    ) == (2, 1, 1)
    assert np.array_equal(result.params[0], flip)
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    other = _circuit(alternate)
    assert fingerprint_circuit(restored) != fingerprint_circuit(other)
    assert Operator(restored).equiv(Operator(source))
    assert not Operator(restored).equiv(Operator(other))


def test_qpy_preserves_constant_chebyshev_approximation():
    constructor = library.PiecewiseChebyshevGate
    source = _circuit(constructor(0.125, 2, 2, [0, 1], label="approximation"))
    restored = _round_trip(source)
    result = restored.data[0].operation
    alternate = _circuit(constructor(0.25, 2, 2, [0, 1], label="approximation"))

    assert type(result) is constructor
    assert result.f_x == 0.125
    assert result.degree == 2
    assert result.breakpoints == [0, 1, 4]
    assert result.polynomials == source.data[0].operation.polynomials
    assert result.label == "approximation"
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(restored) != fingerprint_circuit(alternate)
    assert Operator(restored).equiv(Operator(source))
    assert not Operator(restored).equiv(Operator(alternate))


def test_qpy_fingerprints_callable_chebyshev_without_exporting_function(tmp_path):
    calls = []

    def function(value):
        calls.append(value)
        return 0.125 * value

    constructor = library.PiecewiseChebyshevGate
    source = _circuit(constructor(function, 2, 2, [0, 1]))
    alternate = _circuit(constructor(lambda value: 0.25 * value, 2, 2, [0, 1]))
    assert calls
    calls.clear()

    assert fingerprint_circuit(source) != fingerprint_circuit(alternate)
    assert cache_safe_circuit(source)
    assert not cache_safe_circuit(source, for_storage=True)
    root = tmp_path / "dataset"
    with pytest.raises(ValueError, match="Python callable"):
        save_dataset(root, [source])
    assert not root.exists()
    assert not calls


@pytest.mark.parametrize("label", [None, "", "authored label"])
def test_qpy_preserves_labels_on_native_library_gates(label):
    operations = [
        library.Initialize("r1"),
        library.StatePreparation("r1"),
        library.QFTGate(2),
        library.DiagonalGate([1, 1j, -1, -1j]),
        library.UCRXGate([0.125, 0.25]),
        library.UCRYGate([0.125, 0.25]),
        library.UCRZGate([0.125, 0.25]),
    ]
    body = QuantumCircuit(2, name="native_gates")
    for operation in operations:
        operation.label = label
        body.append(operation, body.qubits)
    source = _circuit(body.to_instruction())
    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    stream.seek(0)
    (plain,) = qpy.load(stream)
    stream.seek(0)
    (restored,) = load_qpy(qpy, stream)

    for circuit in (plain, restored):
        assert tuple(
            type(entry.operation) for entry in circuit.data[0].operation.definition.data
        ) == tuple(map(type, operations))
    assert [
        entry.operation.label for entry in restored.data[0].operation.definition.data
    ] == [label] * len(operations)
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)


def test_qpy_fingerprints_forward_state_preparation_labels():
    fingerprints = set()
    for label in (None, "", "first", "second"):
        operation = library.StatePreparation([0.6, 0.8])
        operation.label = label
        fingerprints.add(fingerprint_circuit(_circuit(operation)))
    assert len(fingerprints) == 4


def test_qpy_preserves_empty_labels_in_nested_gate_definitions():
    angle = Parameter("angle")

    def program(label):
        body = QuantumCircuit(2, name="body")
        unitary = library.XGate().to_matrix()
        controlled = library.XGate(label="base").control(
            1, label=label, ctrl_state=0, annotated=False
        )
        custom = Gate("custom", 1, [], label=label)
        custom.definition = QuantumCircuit(1, name="custom_body")
        custom.definition.h(0)
        operations = [
            library.RXGate(angle, label=label),
            AnnotatedOperation(library.RZGate(angle, label=label), InverseModifier()),
            controlled,
            Barrier(2, label=label),
            library.UnitaryGate(unitary, label=label),
            library.PauliEvolutionGate(SparsePauliOp("X"), angle, label=label),
            custom,
        ]
        for operation in operations:
            body.append(operation, body.qubits[: operation.num_qubits])
        wrapper = Instruction("outer", 2, 0, [angle], label=label)
        wrapper.definition = body
        return _circuit(wrapper)

    def instructions(circuit):
        wrapper = circuit.data[0].operation
        operations = [wrapper]
        for entry in wrapper.definition.data:
            operation = entry.operation
            operations.append(
                operation.base_op
                if isinstance(operation, AnnotatedOperation)
                else operation
            )
        return operations

    source = program("")
    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    stream.seek(0)
    (plain,) = qpy.load(stream)
    stream.seek(0)
    (restored,) = load_qpy(qpy, stream)

    assert [operation.label for operation in instructions(restored)] == [""] * 8
    assert [operation.label for operation in instructions(plain)] == [
        operation.label for operation in instructions(program(None))
    ]
    assert instructions(restored)[3].base_gate.label == "base"
    assert tuple(restored.parameters) == (angle,)
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(program(None)) != fingerprint_circuit(source)


def test_qpy_preserves_empty_control_flow_labels_and_retained_loop_body():
    vector = ParameterVector("index", 4)
    index = vector[3]
    vector.resize(1)

    def program(label):
        circuit = QuantumCircuit(1, 1, name="control_flow_labels")
        bit = circuit.clbits[0]
        body = QuantumCircuit(1, name="body")
        body.x(0)
        indexed = QuantumCircuit(1, name="indexed")
        indexed.append(library.RXGate(index, label=label), [0], copy=False)
        for operation in (
            IfElseOp((bit, True), body, label=label),
            WhileLoopOp((bit, False), body, label=label),
            ForLoopOp(range(2), index, indexed, label=label),
            SwitchCaseOp(bit, [(True, body)], label=label),
            BoxOp(body, label=label),
        ):
            circuit.append(operation, [0], [], copy=False)
        return circuit

    source = program("")
    restored = _round_trip(source)
    assert [entry.operation.label for entry in restored.data] == [""] * 5
    inner = restored.data[2].operation.blocks[0].data[0].operation
    assert inner.label == ""
    assert inner.params == [index]
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(program(None)) != fingerprint_circuit(source)


@pytest.mark.parametrize(
    ("gate", "controls", "state", "outer_label"),
    [
        (library.XGate, 1, 1, None),
        (library.XGate, 1, 0, "controlled"),
        (library.RZGate, 1, 0, "rotation"),
        (library.PhaseGate, 3, 3, "phase"),
    ],
)
def test_qpy_preserves_native_controlled_base_names_and_labels(
    gate, controls, state, outer_label
):
    angle = Parameter("angle")
    params = () if gate is library.XGate else (angle,)

    def program(base_label, rename=True):
        base = gate(*params, label=base_label)
        operation = base.control(
            controls, label=outer_label, ctrl_state=state, annotated=False
        )
        if rename:
            operation = operation.to_mutable()
            operation.base_gate = operation.base_gate.to_mutable()
            operation.base_gate.name = "custom_base"
        return _circuit(operation)

    source = program("base")
    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    stream.seek(0)
    (plain,) = qpy.load(stream)
    stream.seek(0)
    (restored,) = load_qpy(qpy, stream)

    operation = restored.data[0].operation
    assert operation.base_class is source.data[0].operation.base_class
    assert operation.base_gate.label == "base"
    assert operation.base_gate.name == "custom_base"
    assert plain.data[0].operation.base_gate.name == gate(*params).name
    assert operation.ctrl_state == state
    assert operation.label == outer_label
    assert fingerprint_circuit(source) == fingerprint_circuit(restored)
    assert fingerprint_circuit(source) != fingerprint_circuit(program("alternate"))
    assert fingerprint_circuit(source) != fingerprint_circuit(program(None))
    assert fingerprint_circuit(source) != fingerprint_circuit(
        program("base", rename=False)
    )
    assert program(None).data[0].operation.base_gate.label is None

    def operator(circuit):
        return Operator(circuit.assign_parameters({angle: 0.4}) if params else circuit)

    assert operator(source).equiv(operator(plain))
    assert operator(source).equiv(operator(restored))


def test_qpy_preserves_native_controlled_base_name_in_a_retained_loop():
    vector = ParameterVector("index", 4)
    index = vector[3]
    vector.resize(1)
    controlled = library.RZGate(index).control(1, ctrl_state=0, annotated=False)
    controlled.base_gate.name = "calibrated_drive"
    body = QuantumCircuit(2, name="controlled_rotation")
    body.append(controlled, [0, 1], copy=False)
    source = QuantumCircuit(2, name="indexed_program")
    source.append(ForLoopOp(range(2), index, body), [0, 1], copy=False)

    restored = _round_trip(source)
    loop = restored.data[0].operation
    operation = loop.blocks[0].data[0].operation
    assert operation.base_gate.label is None
    assert operation.base_gate.name == "calibrated_drive"
    assert operation.params == [index]
    assert loop.params[1] == index
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)


@pytest.mark.parametrize("state", [1, 3])
def test_qpy_preserves_generic_controlled_gate_labels(state):
    angle = Parameter("angle")

    def program(label):
        gate = library.RYGate(angle, label="base").control(
            2, label=label, ctrl_state=state, annotated=False
        )
        return _circuit(gate)

    source = program("controlled rotation")
    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    (plain,) = qpy.load(BytesIO(stream.getvalue()))
    (restored,) = load_qpy(qpy, BytesIO(stream.getvalue()))
    assert source.data[0].operation.label == "controlled rotation"
    operation = restored.data[0].operation
    assert type(operation) is ControlledGate
    assert operation.label == "controlled rotation"
    assert operation.base_gate.label == "base"
    assert operation.ctrl_state == state
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(source) != fingerprint_circuit(program("different"))
    assert fingerprint_circuit(source) != fingerprint_circuit(program(None))

    expected = Operator(source.assign_parameters({angle: 0.4}))
    for circuit in (plain, restored):
        assert Operator(circuit.assign_parameters({angle: 0.4})).equiv(expected)


@pytest.mark.parametrize(
    ("constructor", "args"),
    [
        (library.HamiltonianGate, (np.diag([1.0, -1.0]), 0.2)),
        (library.PauliGate, ("YZ",)),
    ],
)
def test_qpy_preserves_native_library_names_used_by_targets(constructor, args):
    canonical = constructor(*args)
    canonical.label = "calibrated gate"
    gate = canonical.copy()
    gate.name = f"calibrated_{canonical.name}"
    source = _circuit(gate)
    target = Target(num_qubits=gate.num_qubits)
    target.add_instruction(
        canonical, {tuple(range(gate.num_qubits)): None}, name=gate.name
    )

    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    (plain,) = qpy.load(BytesIO(stream.getvalue()))
    (restored,) = load_qpy(qpy, BytesIO(stream.getvalue()))
    restored_gate = restored.data[0].operation
    assert type(restored_gate) is constructor
    assert restored_gate.name == gate.name
    assert restored_gate.label == gate.label
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(source) != fingerprint_circuit(_circuit(canonical))

    for circuit in (source, restored):
        compiled = transpile(circuit, target=target, optimization_level=0)
        assert compiled.count_ops() == {gate.name: 1}
    assert type(plain.data[0].operation) is constructor
    assert plain.data[0].operation.name == canonical.name
    assert Operator(plain).equiv(Operator(source))
    assert Operator(restored).equiv(Operator(source))


def test_qpy_preserves_native_names_in_nested_definitions():
    angle = Parameter("angle")

    def program(rename):
        operations = [
            library.RXGate(angle, label="rotation"),
            library.CXGate(ctrl_state=0, label="control"),
            library.QFTGate(2),
        ]
        body = QuantumCircuit(2, name="native_names")
        for operation, name in zip(
            operations, ("drive", "couple", "fourier"), strict=True
        ):
            if rename:
                operation.name = name
            body.append(operation, body.qubits[: operation.num_qubits])
        wrapper = Instruction("native_names", 2, 0, [angle])
        wrapper.definition = body
        circuit = QuantumCircuit(2, name="preparation")
        circuit.append(wrapper, circuit.qubits, copy=False)
        return circuit

    source = program(True)
    default = program(False)
    assert source.data[0].operation.definition.data[0].operation.name == "drive"
    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    stream.seek(0)
    (plain,) = qpy.load(stream)
    stream.seek(0)
    (restored,) = load_qpy(qpy, stream)

    plain_ops = [entry.operation for entry in plain.data[0].operation.definition.data]
    assert [operation.name for operation in plain_ops] == ["rx", "cx_o0", "qft"]
    restored_ops = [
        entry.operation for entry in restored.data[0].operation.definition.data
    ]
    assert [operation.name for operation in restored_ops] == [
        "drive",
        "couple_o0",
        "fourier",
    ]
    assert [operation.base_class for operation in restored_ops] == [
        library.RXGate,
        library.CXGate,
        library.QFTGate,
    ]
    assert [operation.label for operation in restored_ops] == [
        "rotation",
        "control",
        None,
    ]
    assert restored_ops[1].ctrl_state == 0
    assert tuple(restored.parameters) == (angle,)
    assert Operator(restored.assign_parameters({angle: 0.25})).equiv(
        Operator(source.assign_parameters({angle: 0.25}))
    )
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(source) != fingerprint_circuit(default)


def test_qpy_preserves_authored_names_on_native_non_gate_instructions():
    runtime = expr.Var.new("condition", types.Bool())

    def program(rename):
        circuit = QuantumCircuit(1, 1, name="native_instructions")
        circuit.add_uninitialized_var(runtime)
        body = QuantumCircuit(1, name="loop_body")
        for operation in (BreakLoopOp(1, 0), ContinueLoopOp(1, 0)):
            if rename:
                operation.name = f"custom_{operation.name}"
            body.append(operation, [0])
        bit = circuit.clbits[0]
        simple = QuantumCircuit(1, name="block")
        simple.x(0)
        operations = [
            Measure().to_mutable(),
            Reset().to_mutable(),
            Barrier(1),
            Delay(3.5, "ns"),
            Store(runtime, expr.lift(True)),
            IfElseOp((bit, True), simple),
            WhileLoopOp((bit, False), simple),
            ForLoopOp(range(2), None, body),
            SwitchCaseOp(bit, [(True, simple)]),
            BoxOp(simple),
        ]
        for operation in operations:
            if rename:
                operation.name = f"custom_{operation.name}"
            circuit.append(
                operation,
                circuit.qubits[: operation.num_qubits],
                circuit.clbits[: operation.num_clbits],
            )
        return circuit

    def operations(circuit):
        loop = circuit.data[7].operation
        return [entry.operation for entry in (*circuit.data, *loop.blocks[0].data)]

    source = program(True)
    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    stream.seek(0)
    (plain,) = qpy.load(stream)
    stream.seek(0)
    (restored,) = load_qpy(qpy, stream)

    assert [
        native_base_of_named_instruction(op) or op.base_class
        for op in operations(restored)
    ] == [op.base_class for op in operations(source)]
    assert [op.name for op in operations(restored)] == [
        op.name for op in operations(source)
    ]
    assert [op.name for op in operations(plain)] == [
        op.name for op in operations(program(False))
    ]
    assert restored.data[3].operation.unit == "ns"
    assert restored.data[3].operation.duration == 3.5
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(program(False)) != fingerprint_circuit(source)


@pytest.mark.parametrize("label", [None, "", "readout calibration"])
def test_dataset_preserves_typed_measurement_and_reset_aliases(tmp_path, label):
    source = QuantumCircuit(2, 2, name="calibrated_readout")
    source.x(1)
    source.append(Reset(label=label).copy("clear_readout"), [1])
    source.append(Measure(label=label).copy("read_mid_circuit"), [1], [1])
    source.x(1)
    source.measure(1, 0)
    source._op_start_times = [0, 3, 8, 11, 14]
    source._duration = 20
    source._unit = "dt"

    expected_fingerprint = fingerprint_circuit(source)
    dataset = save_dataset(tmp_path / "dataset", [source])
    (restored,) = dataset.load_circuits()
    assert restored._op_start_times == source._op_start_times
    assert restored._duration == source._duration
    assert restored._unit == source._unit
    assert cache_safe_circuit(restored, for_storage=True)

    copied = restored.copy()
    for circuit in (
        restored,
        copied,
        dag_to_circuit(circuit_to_dag(restored)),
        _round_trip(copied),
    ):
        reset, measure = circuit.data[1], circuit.data[2]
        assert isinstance(reset.operation, Reset)
        assert isinstance(measure.operation, Measure)
        assert reset.operation.name == "clear_readout"
        assert measure.operation.name == "read_mid_circuit"
        assert reset.operation.label == measure.operation.label == label
        assert reset.qubits == measure.qubits == (circuit.qubits[1],)
        assert reset.clbits == ()
        assert measure.clbits == (circuit.clbits[1],)
        assert fingerprint_circuit(circuit) == expected_fingerprint

    with (dataset.root / dataset.records[0].artifact).open("rb") as stream:
        (plain,) = qpy.load(stream)
    assert isinstance(plain.data[1].operation, Reset)
    assert isinstance(plain.data[2].operation, Measure)
    assert plain.data[1].operation.name == "reset"
    assert plain.data[2].operation.name == "measure"
    assert BasicSimulator().run(plain, shots=16).result().get_counts() == {"01": 16}


def test_qpy_preserves_named_readout_in_a_retained_loop():
    vector = ParameterVector("angles", 4)
    angle = vector[3]
    vector.resize(1)
    body = QuantumCircuit(1, 1, name="readout_step")
    body.rx(angle, 0)
    body.append(rename_native_instruction(Reset(label=""), "clear_qubit"), [0])
    body.append(
        rename_native_instruction(Measure(label="readout"), "read_qubit"), [0], [0]
    )
    body._op_start_times = [0, 5, 8]
    body._duration = 13
    body._unit = "dt"
    source = QuantumCircuit(1, 1, name="readout_loop")
    source.append(ForLoopOp(range(3), angle, body), [0], [0], copy=False)

    restored = _round_trip(source)
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    restored_body = restored.data[0].operation.blocks[0]
    assert restored_body._op_start_times == body._op_start_times
    assert (restored_body._duration, restored_body._unit) == (
        body._duration,
        body._unit,
    )
    loop = restored.copy().data[0].operation
    assert loop.params[1] == angle
    block = loop.blocks[0]
    assert block.data[0].operation.params == [angle]
    reset, measurement = block.data[1:]
    assert isinstance(reset.operation, Reset)
    assert isinstance(measurement.operation, Measure)
    assert (reset.operation.name, reset.operation.label) == ("clear_qubit", "")
    assert (measurement.operation.name, measurement.operation.label) == (
        "read_qubit",
        "readout",
    )
    assert measurement.clbits == (block.clbits[0],)


@pytest.mark.parametrize("annotated", [False, True])
def test_qpy_preserves_authored_name_on_a_symbolic_delay(annotated):
    duration = Parameter("duration")
    delay = Delay(duration, "ns")
    delay.name = "custom_delay"
    source = _circuit(AnnotatedOperation(delay, []) if annotated else delay)
    restored = _round_trip(source)
    result = restored.data[0].operation
    if annotated:
        result = result.base_op
    assert type(result) is Delay
    assert result.name == "custom_delay"
    assert result.unit == "ns"
    assert result.duration == duration
    assert tuple(restored.parameters) == (duration,)
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)


def test_qpy_normalizes_renamed_pauli_product_measurement_on_wire():
    constructor = getattr(library, "PauliProductMeasurement", None)
    if constructor is None:
        pytest.skip("PauliProductMeasurement is unavailable in this Qiskit release")
    operation = constructor(Pauli("-IX"), label="parity")
    operation.name = "read_parity"
    source = QuantumCircuit(2, 1, name="measurement")
    source.append(operation, source.qubits, source.clbits)
    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    stream.seek(0)
    (plain,) = qpy.load(stream)
    stream.seek(0)
    (restored,) = load_qpy(qpy, stream)

    result = restored.data[0].operation
    assert type(result) is constructor
    assert result == operation
    assert result.name == "read_parity"
    assert result.label == "parity"
    assert plain.data[0].operation.name == "pauli_product_measurement"
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)


@pytest.mark.parametrize(
    ("constructor", "arguments"),
    [
        (library.LinearFunction, ([[1, 0], [1, 1]],)),
        (library.RVGate, (0.1, 0.2, 0.3)),
    ],
    ids=["matrix-linear-function", "default-rotation-basis"],
)
def test_dataset_preserves_native_names_used_by_backend_targets(
    tmp_path, constructor, arguments
):
    operation = constructor(*arguments)
    operation.label = "authored label"
    canonical_name = operation.name
    default = _circuit(operation.copy())
    operation.name = "target_primitive"
    source = _circuit(operation)
    assert source.data[0].operation._definition is None

    dataset = save_dataset(tmp_path / "dataset", [source])
    (restored,) = dataset.load_circuits()
    result = restored.data[0].operation
    assert type(result) is constructor
    assert result.name == operation.name
    assert result.label == operation.label
    assert result._definition is None
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(restored) != fingerprint_circuit(default)

    with (dataset.root / dataset.records[0].artifact).open("rb") as stream:
        (stock,) = qpy.load(stream)
    assert type(stock.data[0].operation) is constructor
    assert stock.data[0].operation.name == canonical_name

    target = Target(num_qubits=source.num_qubits)
    target.add_instruction(operation, {tuple(range(source.num_qubits)): None})
    compiled = transpile(restored, target=target, optimization_level=0)
    assert [entry.operation.name for entry in compiled.data] == [operation.name]
    expected = Operator(source).data
    np.testing.assert_allclose(Operator(stock).data, expected, atol=1e-12)
    np.testing.assert_allclose(Operator(compiled).data, expected, atol=1e-12)


def test_qpy_preserves_native_names_after_loop_binder_restoration():
    vector = ParameterVector("angles", 4)
    angle = vector[3]
    vector.resize(1)
    rotation = library.RXGate(angle)
    rotation.name = "drive"
    body = QuantumCircuit(1, name="loop_body")
    body.append(rotation, [0], copy=False)
    source = QuantumCircuit(1, name="loop")
    source.append(ForLoopOp(range(3), angle, body), [0], copy=False)
    restored = _round_trip(source)

    loop = restored.data[0].operation
    operation = loop.blocks[0].data[0].operation
    assert operation.name == "drive"
    assert operation.base_class is library.RXGate
    assert operation.params == [angle]
    assert loop.params[1] == angle
