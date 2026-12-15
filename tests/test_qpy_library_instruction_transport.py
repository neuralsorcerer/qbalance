# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from io import BytesIO

import numpy as np
import pytest
from qiskit import QuantumCircuit, qpy, transpile
from qiskit.circuit import (
    AnnotatedOperation,
    InverseModifier,
    Parameter,
    ParameterVector,
    library,
)
from qiskit.circuit.library import Isometry, StatePreparation, UCGate, UCPauliRotGate
from qiskit.quantum_info import (
    Operator,
    Pauli,
    SparseObservable,
    SparsePauliOp,
    Statevector,
)
from qiskit.synthesis.evolution import SuzukiTrotter

from qbalance import load_qpy_circuits, save_dataset
from qbalance._qpy import dump_qpy, load_qpy
from qbalance._qpy_open_controls import native_qpy_readable_payload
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
