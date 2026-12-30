# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import pytest
from qiskit import QuantumCircuit, qpy
from qiskit.circuit import AnnotatedOperation, ClassicalRegister, Gate, Instruction
from qiskit.circuit.classical import expr
from qiskit.circuit.library import XGate
from qiskit.quantum_info import Operator

from qbalance import load_dataset, load_qpy_circuits, save_dataset
from qbalance._qpy_scalar_arguments import decode_scalar_argument
from qbalance.cache import fingerprint_circuit


@pytest.mark.parametrize("annotated", [False, True])
def test_qpy_preserves_scalar_arguments_inside_control_flow(tmp_path, annotated):
    circuit = QuantumCircuit(1, 1, name="scalar_payloads")
    integer = (1 << 53) + 1
    unsigned = np.uint64((1 << 63) + 1)
    small = np.float32(0.125)
    complex_scalar = np.complex64(2 + 3j)
    instruction = Instruction(
        "opaque_payload",
        1,
        0,
        [integer, unsigned, (small, (True, complex_scalar), unsigned)],
    )
    operation = AnnotatedOperation(instruction, []) if annotated else instruction
    with circuit.if_test((circuit.clbits[0], True), label="payload branch"):
        circuit.append(operation, [0])
    saved = save_dataset(tmp_path / "dataset", [circuit])
    artifact = saved.root / saved.records[0].artifact

    (restored,) = load_qpy_circuits(artifact)
    branch = restored.data[0].operation.blocks[0]
    payload = branch.data[0].operation
    if annotated:
        assert isinstance(payload, AnnotatedOperation)
        payload = payload.base_op
    (
        actual_integer,
        actual_unsigned,
        (actual_small, (flag, actual_complex), nested_unsigned),
    ) = payload.params
    assert type(actual_integer) is int and actual_integer == integer
    assert type(actual_unsigned) is np.uint64 and actual_unsigned == unsigned
    assert type(nested_unsigned) is np.uint64 and nested_unsigned == unsigned
    assert type(actual_small) is np.float32 and actual_small == small
    assert type(actual_complex) is np.complex64 and actual_complex == complex_scalar
    assert flag is True

    with artifact.open("rb") as stream:
        (native,) = qpy.load(stream)
    assert native.data[0].operation.label == "payload branch"


def test_dataset_preserves_legacy_named_register_instruction_arguments(tmp_path):
    numeric = ClassicalRegister(2, "\x000")
    named = ClassicalRegister(2, "\x00payload")
    empty = ClassicalRegister(2, "")
    definition = QuantumCircuit(1, 6, name="implementation")
    definition.x(0)

    def program(direct):
        circuit = QuantumCircuit(1, name="register_payload")
        circuit.add_register(numeric, named, empty)
        instruction = Instruction(
            "opaque_payload",
            1,
            6,
            [direct, (named, (empty, numeric[0])), expr.lift(numeric)],
        )
        instruction.definition = definition
        circuit.append(instruction, circuit.qubits, circuit.clbits)
        return circuit

    source = program(numeric)
    saved = save_dataset(tmp_path / "dataset", [source])
    (restored,) = load_dataset(saved.root).load_circuits()
    assert fingerprint_circuit(source) == fingerprint_circuit(restored)
    assert fingerprint_circuit(source) != fingerprint_circuit(program(numeric[0]))

    def expected_arguments(circuit, *, carrier=False):
        direct, nested, unnamed = circuit.cregs
        reference = expr.lift if carrier else lambda register: register
        return [
            reference(direct),
            (reference(nested), (reference(unnamed), direct[0])),
            expr.lift(direct),
        ]

    assert source.data[0].operation.params == expected_arguments(source)
    assert restored.data[0].operation.params == expected_arguments(restored)
    with (saved.root / saved.records[0].artifact).open("rb") as stream:
        (plain,) = qpy.load(stream)
    plain_instruction = plain.data[0].operation
    assert plain_instruction.params == expected_arguments(
        plain, carrier=qpy.QPY_VERSION < 18
    )
    assert plain_instruction.definition == definition


def test_dataset_preserves_list_instruction_arguments(tmp_path):
    definition = QuantumCircuit(1, name="implementation")
    definition.x(0)
    child = QuantumCircuit(1, name="argument", metadata={"kind": "list payload"})
    child.z(0)
    number = np.float32(0.25)

    def program(value):
        source = QuantumCircuit(1, name="list_arguments")
        instruction = Instruction("opaque_payload", 1, 0, [value])
        instruction.definition = definition
        source.append(instruction, [0])
        return source

    source = program([True, (number, [], child), [0, False]])
    saved = save_dataset(tmp_path / "dataset", [source])
    (restored,) = load_dataset(saved.root).load_circuits()
    (argument,) = restored.data[0].operation.params
    assert type(argument) is list
    assert type(argument[1]) is tuple
    assert type(argument[1][0]) is np.float32 and argument[1][0] == number
    assert argument[1][1] == []
    assert argument[1][2] == child
    assert argument[1][2].name == child.name
    assert argument[1][2].metadata == child.metadata
    assert type(argument[2]) is list
    assert argument[0] is True and argument[2][1] is False
    assert fingerprint_circuit(source) == fingerprint_circuit(restored)
    assert fingerprint_circuit(source) != fingerprint_circuit(
        program((True, (number, (), child), (0, False)))
    )

    with (saved.root / saved.records[0].artifact).open("rb") as stream:
        (plain,) = qpy.load(stream)
    (carrier,) = plain.data[0].operation.params
    assert type(carrier) is tuple
    assert carrier[1][1] == () and carrier[2] == (0, False)
    assert Operator(plain).equiv(Operator(XGate()))
    assert Operator(restored).equiv(Operator(XGate()))


@pytest.mark.parametrize("nested", [False, True], ids=["direct", "nested"])
@pytest.mark.parametrize(
    ("scalar", "number", "native_type"),
    [
        (np.longlong, (1 << 53) + 1, np.int64),
        (np.ulonglong, (1 << 63) + 1, np.uint64),
    ],
    ids=["signed", "unsigned"],
)
def test_dataset_preserves_numpy_long_long_instruction_scalars(
    tmp_path, scalar, number, native_type, nested
):
    def program(value):
        body = QuantumCircuit(1, name="implementation")
        body.x(0)
        operation = Instruction(
            "integer_payload", 1, 0, [(value,) if nested else value]
        )
        operation.definition = body
        source = QuantumCircuit(1, name="integer_aliases")
        source.append(operation, [0])
        return source

    def payload(circuit):
        (param,) = circuit.data[0].operation.params
        return param[0] if nested else param

    source = program(scalar(number))
    dataset = save_dataset(tmp_path / "dataset", [source])
    (restored,) = dataset.load_circuits()
    actual = payload(restored)
    assert type(actual) is scalar
    assert int(actual) == number
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(restored) != fingerprint_circuit(
        program(scalar(number - 1))
    )
    if scalar is not native_type:
        assert fingerprint_circuit(restored) != fingerprint_circuit(
            program(native_type(number))
        )

    with (dataset.root / dataset.records[0].artifact).open("rb") as stream:
        (stock,) = qpy.load(stream)
    carrier = payload(stock)
    if qpy.QPY_VERSION >= 17 and not nested:
        (carrier,) = carrier
    assert isinstance(carrier, np.ndarray)
    assert carrier.shape == (1,)
    assert int(carrier[0]) == number
    assert Operator(stock).equiv(Operator(XGate()))
    assert Operator(restored).equiv(Operator(XGate()))


@pytest.mark.skipif(np.longdouble is np.float64, reason="no distinct longdouble scalar")
@pytest.mark.parametrize("nested", [False, True], ids=["direct", "nested"])
def test_dataset_preserves_finite_numpy_longdouble_instruction_arguments(
    tmp_path, nested
):
    limits = np.finfo(np.longdouble)

    def program(first, zero):
        # NumPy may use float64 for constants on hosts with binary64 longdouble.
        values = tuple(
            np.longdouble(value)
            for value in (first, zero, -limits.max, limits.smallest_subnormal)
        )
        body = QuantumCircuit(1, name="implementation")
        body.x(0)
        operation = Instruction(
            "real_payload", 1, 0, [values] if nested else list(values)
        )
        operation.definition = body
        source = QuantumCircuit(1, name="exact_extended_precision")
        source.append(operation, [0])
        return source

    def payload(circuit):
        params = circuit.data[0].operation.params
        return params[0] if nested else params

    one, two = np.longdouble(1), np.longdouble(2)
    distinct = np.nextafter(one, two)
    source = program(distinct, np.longdouble("-0"))
    dataset = save_dataset(tmp_path / "dataset", [source])
    (restored,) = dataset.load_circuits()
    actual = payload(restored)
    assert all(type(value) is np.longdouble for value in actual)
    assert [value.as_integer_ratio() for value in actual] == [
        value.as_integer_ratio() for value in payload(source)
    ]
    assert np.signbit(actual[1])
    fingerprint = fingerprint_circuit(source)
    assert fingerprint == fingerprint_circuit(restored)
    assert fingerprint == fingerprint_circuit(
        program(np.nextafter(one, two), np.longdouble("-0"))
    )
    assert fingerprint != fingerprint_circuit(program(one, np.longdouble("-0")))
    assert fingerprint != fingerprint_circuit(program(distinct, np.longdouble(0)))

    with (dataset.root / dataset.records[0].artifact).open("rb") as stream:
        (stock,) = qpy.load(stream)
    assert all(type(value) is str for value in payload(stock))
    assert Operator(stock).equiv(Operator(XGate()))
    assert Operator(restored).equiv(Operator(XGate()))


def test_qpy_longdouble_rejects_precision_unavailable_on_this_platform():
    precision = np.finfo(np.longdouble).nmant + 1
    significand = (1 << precision) + 1
    with pytest.raises(ValueError, match="cannot .*exactly on this platform"):
        decode_scalar_argument(f"{significand:#x}p{-precision}", ["numpy_longdouble"])


@pytest.mark.parametrize(
    ("scalar", "number"),
    [
        (np.int64, (1 << 53) + 1),
        (np.int64, -(1 << 53) - 1),
        (np.uint64, (1 << 63) + 1),
        (int, (1 << 63) - 1),
        (int, -(1 << 63) + 1),
    ],
    ids=["signed", "negative", "unsigned", "python-positive", "python-negative"],
)
def test_stock_qpy_reads_the_exact_direct_integer_argument(tmp_path, scalar, number):
    body = QuantumCircuit(1, name="implementation")
    body.x(0)
    operation = Instruction("integer_payload", 1, 0, [scalar(number)])
    operation.definition = body
    source = QuantumCircuit(1, name="native_integer")
    source.append(operation, [0])

    dataset = save_dataset(tmp_path / "dataset", [source])
    with (dataset.root / dataset.records[0].artifact).open("rb") as stream:
        (stock,) = qpy.load(stream)
    (carrier,) = stock.data[0].operation.params
    if isinstance(carrier, tuple):
        (carrier,) = carrier
    assert int(np.asarray(carrier).item()) == number
    assert Operator(stock).equiv(Operator(XGate()))

    (restored,) = dataset.load_circuits()
    (value,) = restored.data[0].operation.params
    assert type(value) is scalar
    assert int(value) == number
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)


@pytest.mark.skipif(np.clongdouble is np.complex128, reason="no distinct clongdouble")
@pytest.mark.parametrize("nested", [False, True], ids=["direct", "nested"])
def test_dataset_preserves_finite_numpy_clongdouble_instruction_arguments(
    tmp_path, nested
):
    def complex_scalar(real, imag):
        value = np.empty((), dtype=np.clongdouble)
        value.real[...] = real
        value.imag[...] = imag
        return np.clongdouble(value[()])

    def program(value):
        body = QuantumCircuit(1, name="implementation")
        body.x(0)
        operation = Instruction(
            "complex_payload", 1, 0, [(value,) if nested else value]
        )
        operation.definition = body
        source = QuantumCircuit(1, name="exact_complex")
        source.append(operation, [0])
        return source

    def payload(circuit):
        (value,) = circuit.data[0].operation.params
        return value[0] if nested else value

    one, two = np.longdouble(1), np.longdouble(2)
    distinct = np.nextafter(one, two)
    negative_zero = np.longdouble("-0")
    source = program(complex_scalar(distinct, negative_zero))
    dataset = save_dataset(tmp_path / "dataset", [source])
    (restored,) = dataset.load_circuits()
    actual = payload(restored)
    assert type(actual) is np.clongdouble
    assert actual.real.as_integer_ratio() == distinct.as_integer_ratio()
    assert actual.imag == 0 and np.signbit(actual.imag)
    fingerprint = fingerprint_circuit(source)
    assert fingerprint == fingerprint_circuit(restored)
    assert fingerprint != fingerprint_circuit(
        program(complex_scalar(one, negative_zero))
    )
    assert fingerprint != fingerprint_circuit(program(complex_scalar(distinct, 0)))

    with (dataset.root / dataset.records[0].artifact).open("rb") as stream:
        (stock,) = qpy.load(stream)
    assert type(payload(stock)) is str
    assert Operator(stock).equiv(Operator(XGate()))
    assert Operator(restored).equiv(Operator(XGate()))


@pytest.mark.parametrize("nested", [False, True], ids=["direct", "nested"])
@pytest.mark.parametrize(
    ("value", "native_type"),
    [
        (np.longdouble("inf"), np.float64),
        (np.longdouble("-inf"), np.float64),
        (np.clongdouble(complex(float("-inf"), float("inf"))), np.complex128),
    ],
    ids=["positive", "negative", "complex"],
)
def test_dataset_preserves_extended_numpy_infinities(
    tmp_path, nested, value, native_type
):
    if type(value) is native_type:
        pytest.skip("NumPy uses the standard scalar type for this precision")

    body = QuantumCircuit(1, name="implementation")
    body.x(0)
    operation = Instruction("extended_infinity", 1, 0, [(value,) if nested else value])
    operation.definition = body
    source = QuantumCircuit(1, name="infinity_payload")
    source.append(operation, [0])

    def payload(circuit):
        (argument,) = circuit.data[0].operation.params
        return argument[0] if nested else argument

    dataset = save_dataset(tmp_path / "dataset", [source])
    (restored,) = dataset.load_circuits()
    actual = payload(restored)
    assert type(actual) is type(value)
    assert actual.real == value.real and actual.imag == value.imag
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)

    with (dataset.root / dataset.records[0].artifact).open("rb") as stream:
        (stock,) = qpy.load(stream)
    assert type(payload(stock)) is str
    assert Operator(stock).equiv(Operator(XGate()))
    assert Operator(restored).equiv(Operator(XGate()))


@pytest.mark.parametrize("nested", [False, True], ids=["direct", "nested"])
@pytest.mark.parametrize(
    ("shape", "dtype", "number"),
    [
        ((), ">i8", (1 << 53) + 1),
        ((), "<u8", (1 << 63) + 1),
        ((), "f4", -0.0),
        ((1, 1), ">i8", (1 << 53) + 1),
    ],
    ids=["signed", "unsigned", "signed-zero", "matrix"],
)
def test_dataset_preserves_single_element_numpy_instruction_arguments(
    tmp_path, nested, shape, dtype, number
):
    body = QuantumCircuit(1, name="implementation")
    body.x(0)

    def program(value):
        operation = Instruction("array_payload", 1, 0, [(value,) if nested else value])
        operation.definition = body
        circuit = QuantumCircuit(1, name="zero_dimensional_array")
        circuit.append(operation, [0])
        return circuit

    def payload(circuit):
        (param,) = circuit.data[0].operation.params
        return param[0] if nested else param

    original = np.array(number, dtype=dtype).reshape(shape)
    source = program(original)
    dataset = save_dataset(tmp_path / "dataset", [source])
    (restored,) = dataset.load_circuits()
    actual = payload(restored)
    assert type(actual) is np.ndarray
    assert actual.shape == shape and actual.dtype == original.dtype
    assert actual.tobytes() == original.tobytes()
    fingerprint = fingerprint_circuit(source)
    assert fingerprint == fingerprint_circuit(restored)
    assert fingerprint != fingerprint_circuit(program(original.reshape(1)))
    assert fingerprint != fingerprint_circuit(program(float(number)))
    assert fingerprint != fingerprint_circuit(program((original,)))

    with (dataset.root / dataset.records[0].artifact).open("rb") as stream:
        (stock,) = qpy.load(stream)
    carrier = payload(stock)
    if qpy.QPY_VERSION >= 17 and not nested:
        (carrier,) = carrier
    assert type(carrier) is np.ndarray
    assert carrier.shape == shape
    assert carrier.dtype == original.dtype and carrier.tobytes() == original.tobytes()
    assert Operator(stock).equiv(Operator(XGate()))
    assert Operator(restored).equiv(Operator(XGate()))


@pytest.mark.parametrize("kind", [Instruction, Gate])
def test_qpy_fingerprint_distinguishes_exact_integer_arguments(kind):
    integer = (1 << 53) + 1

    def circuit_argument(value):
        circuit = QuantumCircuit(1, name="exact_integer")
        operation = (
            Gate("large_integer", 1, [value])
            if kind is Gate
            else Instruction("large_integer", 1, 0, [value])
        )
        circuit.append(operation, [0])
        return circuit

    source = circuit_argument(integer)
    assert fingerprint_circuit(source) == fingerprint_circuit(source)
    assert fingerprint_circuit(source) != fingerprint_circuit(
        circuit_argument(integer - 1)
    )


@pytest.mark.parametrize("placement", ["direct", "tuple", "annotated"])
@pytest.mark.parametrize(
    "integer",
    [(1 << 63) + 1, -(1 << 63) - 1, (1 << 15000) + 1],
    ids=["positive", "negative", "arbitrary_precision"],
)
def test_qpy_preserves_unbounded_integer_instruction_arguments(
    tmp_path, placement, integer
):
    def program(value):
        params = [(17, (value,))] if placement == "tuple" else [value]
        instruction = Instruction("integer_payload", 1, 0, params)
        definition = QuantumCircuit(1, name="implementation")
        definition.x(0)
        instruction.definition = definition
        if placement == "annotated":
            instruction = AnnotatedOperation(instruction, [])
        body = QuantumCircuit(1, name="body")
        body.append(instruction, [0])
        outer = Instruction("outer", 1, 0, [])
        outer.definition = body
        circuit = QuantumCircuit(1, name="large_integer")
        circuit.append(outer, [0])
        return circuit

    def payload(circuit):
        operation = circuit.data[0].operation.definition.data[0].operation
        return operation.base_op if placement == "annotated" else operation

    def argument(operation):
        (value,) = operation.params
        if placement == "tuple":
            sibling, (value,) = value
            assert sibling == 17
        return value

    source = program(integer)
    saved = save_dataset(tmp_path / "dataset", [source])
    (restored,) = saved.load_circuits()
    assert type(argument(payload(restored))) is int
    assert argument(payload(restored)) == integer
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(program(hex(integer))) != fingerprint_circuit(source)
    assert fingerprint_circuit(program(integer + 1)) != fingerprint_circuit(source)

    with (saved.root / saved.records[0].artifact).open("rb") as stream:
        (plain,) = qpy.load(stream)
    plain_payload = payload(plain)
    assert argument(plain_payload) == hex(integer)
    assert Operator(plain_payload.definition).equiv(Operator(XGate()))
