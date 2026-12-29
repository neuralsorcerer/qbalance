# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import re
import warnings
from io import BytesIO
from types import SimpleNamespace
from uuid import UUID

import numpy as np
import pytest
from qiskit import QuantumCircuit, qpy
from qiskit.circuit import (
    AnnotatedOperation,
    Delay,
    ForLoopOp,
    Instruction,
    InverseModifier,
    Parameter,
    ParameterVector,
    PowerModifier,
)
from qiskit.circuit.library import RXGate, RYGate
from qiskit.circuit.parametervector import ParameterVectorElement
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import UnrollForLoops

from qbalance._qpy import _uses_rust_qpy, dump_qpy, load_qpy
from qbalance._qpy_loop_parameters import (
    encode_loop_parameter,
    parameter_vector,
    restore_loop_parameter,
)
from qbalance.cache import fingerprint_circuit
from qbalance.dataset import save_dataset


def _round_trip(circuit, reader=qpy):
    buffer = BytesIO()
    dump_qpy(qpy, circuit, buffer)
    buffer.seek(0)
    (loaded,) = load_qpy(reader, buffer)
    return loaded


def _assert_loop(operation, index, label):
    assert type(operation) is ForLoopOp
    assert operation.label == label
    restored = operation.params[1]
    assert type(restored) is ParameterVectorElement
    assert restored == index
    assert restored.index == index.index
    assert restored.vector.name == index.vector.name
    assert len(restored.vector) == len(index.vector)
    assert list(restored.vector) == list(index.vector)
    return operation.blocks[0]


def _append_exact_loop(circuit, loop):
    try:
        circuit.append(loop, [0])
    except TypeError as error:
        message = str(error)
        if (
            qpy.QPY_VERSION == 17
            and "failed to extract enum ForCollection" in message
            and (
                "can't convert negative int to unsigned" in message
                or "Python int too large to convert to C long" in message
            )
        ):
            pytest.skip("Qiskit does not accept these authored loop indices")
        raise


@pytest.mark.parametrize("use_index", [True, False])
def test_qpy_preserves_used_and_unused_vector_loop_parameters(use_index):
    index = ParameterVector("index", 1)[0]
    circuit = QuantumCircuit(1)
    with circuit.for_loop(range(3), index, label="outer"):
        if use_index:
            circuit.rx(index, 0)
        else:
            circuit.h(0)

    loaded = _round_trip(circuit)

    body = _assert_loop(loaded.data[0].operation, index, "outer")
    assert set(loaded.parameters) == set(circuit.parameters)
    assert list(body.parameters) == ([index] if use_index else [])
    assert circuit.data[0].operation.params[1] == index


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_qpy_preserves_numpy_loop_indices_that_can_bind(legacy, mixed):
    parameter = Parameter("iteration")
    values = (
        (np.int8(-2), 1, np.uint16(4)) if mixed else np.arange(-2, 5, 3, dtype=np.int64)
    )

    def program(indices):
        iteration = QuantumCircuit(1, name="iteration")
        iteration.ry(parameter, 0)
        definition = QuantumCircuit(1, name="loop_definition")
        _append_exact_loop(definition, ForLoopOp(indices, parameter, iteration))
        wrapper = Instruction("loop_wrapper", 1, 0, list(definition.parameters))
        wrapper.definition = definition
        circuit = QuantumCircuit(1, name="numpy_loop")
        circuit.append(wrapper, [0])
        return circuit

    def bound_angles(circuit):
        definition = circuit.data[0].operation.definition
        unrolled = PassManager(UnrollForLoops()).run(definition)
        return [entry.operation.params[0] for entry in unrolled.data]

    source = program(values)
    stream = BytesIO()
    if legacy:
        qpy.dump(source, stream, version=14)
    else:
        dump_qpy(qpy, source, stream)
        stream.seek(0)
        (stock,) = qpy.load(stream)
        stock_indices = stock.data[0].operation.definition.data[0].operation.params[0]
        assert all(type(index) is int for index in stock_indices)
        assert bound_angles(stock) == [-2.0, 1.0, 4.0]

    stream.seek(0)
    (restored,) = load_qpy(qpy, stream)
    indices = restored.data[0].operation.definition.data[0].operation.params[0]
    assert indices == tuple(values)
    assert [type(value) for value in indices] == [type(value) for value in values]
    assert bound_angles(restored) == bound_angles(source) == [-2.0, 1.0, 4.0]
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(program(tuple(map(int, values)))) != fingerprint_circuit(
        source
    )


@pytest.mark.parametrize(
    "indices",
    [
        range(2, 3, 1 << 63),
        range(2, -2, -(1 << 63) - 1),
        range(0, 0, 1 << 63),
        range(-5, 1 << 63, 1 << 62),
    ],
    ids=["wide-step", "wide-negative-step", "empty", "wide-stop"],
)
def test_qpy_preserves_wide_ranges_with_representable_loop_indices(indices):
    parameter = Parameter("iteration")
    body = QuantumCircuit(1, name="iteration")
    body.ry(parameter, 0)

    def program(indexset):
        circuit = QuantumCircuit(1, name="range_loop")
        _append_exact_loop(circuit, ForLoopOp(indexset, parameter, body, label="sweep"))
        return circuit

    def bound_angles(circuit):
        unrolled = PassManager(UnrollForLoops()).run(circuit)
        return [entry.operation.params[0] for entry in unrolled.data]

    source = program(indices)
    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    stream.seek(0)
    (stock,) = qpy.load(stream)
    assert tuple(stock.data[0].operation.params[0]) == tuple(indices)
    assert bound_angles(stock) == bound_angles(source)

    stream.seek(0)
    (restored,) = load_qpy(qpy, stream)
    operation = restored.data[0].operation
    assert operation.label == "sweep"
    result = operation.params[0]
    assert type(result) is range
    assert (result.start, result.stop, result.step) == (
        indices.start,
        indices.stop,
        indices.step,
    )
    assert bound_angles(restored) == bound_angles(source)
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(restored) != fingerprint_circuit(program(tuple(indices)))


@pytest.mark.parametrize("retained", [False, True])
def test_qpy_preserves_distinct_vector_sizes_for_a_loop_binder(retained):
    short = ParameterVector("index", 4)
    long = parameter_vector("index", 4, short[0].uuid)
    element = 3 if retained else 0
    index = short[element]
    short.resize(1 if retained else 2)

    def program(argument):
        body = QuantumCircuit(1, name="body")
        body.rx(index, 0)
        body.ry(2 * argument, 0)
        circuit = QuantumCircuit(1, name="program")
        circuit.rz(long[element], 0)
        circuit.append(ForLoopOp(range(2, 4), index, body), [0])
        return circuit

    source = program(long[element])
    restored = _round_trip(source)
    body = _assert_loop(restored.data[1].operation, index, None)
    first = body.data[0].operation.params[0]
    (second,) = body.data[1].operation.params[0].parameters
    assert first == second == index
    assert len(first.vector) == len(short)
    assert len(second.vector) == len(long)
    assert len(restored.data[0].operation.params[0].vector) == len(long)
    assert tuple(restored.parameters) == (index,)
    bound_body = body.assign_parameters({index: 0.25})
    assert [entry.operation.params[0] for entry in bound_body.data] == [0.25, 0.5]
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(program(index)) != fingerprint_circuit(source)


@pytest.mark.parametrize(
    ("shadow", "retained"), [(False, False), (False, True), (True, True)]
)
def test_qpy_preserves_shadowed_and_inherited_vector_binder_sizes(shadow, retained):
    short_vector = ParameterVector("index", 4)
    long_vector = parameter_vector("index", 4, short_vector[0].uuid)
    element = 3 if retained else 0
    short, long = short_vector[element], long_vector[element]
    short_vector.resize(1 if retained else 2)
    inner_index = long if shadow else ParameterVector("inner", 2)[0]
    inner = QuantumCircuit(1, name="inner_body-123")
    inner.rx(short if shadow else long, 0)
    inner.ry(inner_index, 0)
    outer = QuantumCircuit(1, name="outer_body")
    outer.rx(long, 0)
    outer.append(ForLoopOp(range(5, 7), inner_index, inner), [0])
    source = QuantumCircuit(1, name="nested_loops")
    source.rz(long, 0)
    source.append(ForLoopOp(range(2, 4), short, outer), [0])

    stream = BytesIO()
    dump_qpy(qpy, source, stream)
    stream.seek(0)
    (restored,) = load_qpy(qpy, stream)
    loaded_outer = _assert_loop(restored.data[1].operation, short, None)
    loaded_inner = _assert_loop(loaded_outer.data[1].operation, inner_index, None)
    assert len(loaded_outer.data[0].operation.params[0].vector) == 4
    assert [len(entry.operation.params[0].vector) for entry in loaded_inner.data] == (
        [1, 4] if shadow else [4, 2]
    )
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    if not _uses_rust_qpy(qpy):
        assert loaded_inner.name == "inner_body-123"
        return

    stream.seek(0)
    if qpy.QPY_VERSION == 17:
        # The native reader can report unused vector UUIDs. The bound
        # semantics below still apply to the circuit produced by that reader.
        missing = "0, 1, 2" if retained else "1, 2, 3"
        expected_warning = (
            "The ParameterVector: 'index' is not fully identical to its "
            f"pre-serialization state. Elements {missing} in the ParameterVector "
            "will be not equal to the pre-serialized ParameterVector as they "
            "weren't used in the circuit: nested_loops"
        )
        with warnings.catch_warnings(record=True) as warned:
            warnings.filterwarnings(
                "always",
                message=rf"{re.escape(expected_warning)}\Z",
                category=UserWarning,
                module=r"qiskit\.qpy\.binary_io\.circuits\Z",
            )
            (plain,) = qpy.load(stream)
        assert [str(item.message) for item in warned] in ([], [expected_warning])
    else:
        (plain,) = qpy.load(stream)
    expected = [0.125]
    for outer_value in (2, 3):
        expected.append(outer_value)
        for inner_value in (5, 6):
            expected.extend((inner_value if shadow else outer_value, inner_value))
    for circuit in (source, restored, plain):
        (free,) = circuit.parameters
        assert free == short
        bound = circuit.assign_parameters({free: 0.125})
        unrolled = PassManager(UnrollForLoops()).run(bound)
        assert not unrolled.parameters
        assert [entry.operation.params[0] for entry in unrolled.data] == expected


@pytest.mark.parametrize("exponent", [0.5, 3, (1 << 53) + 1])
def test_qpy_fingerprint_preserves_retained_annotated_loop(exponent):
    vector = ParameterVector("index", 4)
    index = vector[3]
    vector.resize(1)

    def program(stop=3, gate=RXGate, body_name="calibrated-body"):
        body = QuantumCircuit(1, name=body_name)
        base = gate(index, label="rotation")
        body.append(AnnotatedOperation(base, PowerModifier(exponent)), [0])
        circuit = QuantumCircuit(1, name="loop-program")
        circuit.append(ForLoopOp(range(stop), index, body), [0])
        return circuit

    source = program()
    restored = _round_trip(source)
    loop = restored.data[0].operation
    body = _assert_loop(loop, index, None)
    annotation = body.data[0].operation
    assert annotation.modifiers == [PowerModifier(exponent)]
    assert type(annotation.modifiers[0].power) is type(exponent)
    assert annotation.base_op.params == [index]
    assert annotation.base_op.label == "rotation"
    assert body.assign_parameters({index: 0.32}).data[0].operation.base_op.params == [
        0.32
    ]

    expected = fingerprint_circuit(source)
    assert fingerprint_circuit(source) == expected
    assert fingerprint_circuit(restored) == expected
    assert fingerprint_circuit(_round_trip(restored)) == expected
    assert fingerprint_circuit(program(stop=4)) != expected
    assert fingerprint_circuit(program(gate=RYGate)) != expected
    assert body.name == "calibrated-body"
    assert fingerprint_circuit(program(body_name="calibrated-body-120-121")) != expected


@pytest.mark.skipif(not _uses_rust_qpy(qpy), reason="requires lexical loop binders")
@pytest.mark.parametrize("shadow", [True, False])
def test_qpy_preserves_nested_vector_loop_parameters_and_free_outer_reference(shadow):
    index = ParameterVector("index", 1)[0]
    inner_index = index if shadow else ParameterVector("inner_index", 1)[0]
    offset = Parameter("offset")
    circuit = QuantumCircuit(1)
    circuit.ry(index, 0)
    with circuit.for_loop(range(1, 3), index, label="outer"):
        circuit.rx(index + offset, 0)
        with circuit.for_loop(range(3, 5), inner_index, label="inner"):
            angle = inner_index + 2 * offset
            circuit.rz(angle if shadow else angle + index, 0)

    loaded = _round_trip(circuit)

    body = _assert_loop(loaded.data[1].operation, index, "outer")
    inner = _assert_loop(body.data[1].operation, inner_index, "inner")
    assert set(loaded.parameters) == {index, offset}
    assert set(inner.parameters) == {index, inner_index, offset}
    bound = loaded.assign_parameters({index: 0.7, offset: 0.2})
    unrolled = PassManager(UnrollForLoops()).run(bound)
    assert not unrolled.parameters
    assert [entry.operation.name for entry in unrolled.data] == [
        "ry",
        "rx",
        "rz",
        "rz",
        "rx",
        "rz",
        "rz",
    ]
    expected_angles = (
        [0.7, 1.2, 3.4, 4.4, 2.2, 3.4, 4.4]
        if shadow
        else [0.7, 1.2, 4.4, 5.4, 2.2, 5.4, 6.4]
    )
    assert [entry.operation.params[0] for entry in unrolled.data] == pytest.approx(
        expected_angles
    )


@pytest.mark.skipif(not _uses_rust_qpy(qpy), reason="requires lexical loop binders")
@pytest.mark.parametrize("restore_vectors", [False, True])
def test_qpy_preserves_same_named_binders_in_different_scopes(restore_vectors):
    first = ParameterVector("index", 3)[1]
    second = ParameterVector("index", 4)[1]
    circuit = QuantumCircuit(1)
    with circuit.for_loop(range(3), first, label="first"):
        circuit.rx(first, 0)
    with circuit.for_loop(range(2), second, label="second"):
        circuit.ry(second, 0)

    reader = qpy if restore_vectors else SimpleNamespace(load=qpy.load)
    loaded = _round_trip(circuit, reader)

    assert not loaded.parameters
    for entry, binder, label in zip(
        loaded.data, (first, second), ("first", "second"), strict=True
    ):
        if restore_vectors:
            body = _assert_loop(entry.operation, binder, label)
            assert body.data[0].operation.params == [binder]
        else:
            temporary = entry.operation.params[1]
            assert type(temporary) is Parameter
            assert entry.operation.blocks[0].data[0].operation.params == [temporary]
    unrolled = PassManager(UnrollForLoops()).run(loaded)
    assert [entry.operation.params[0] for entry in unrolled.data] == [0, 1, 2, 0, 1]


def test_qpy_preserves_wrapped_loop_delay_and_dataset_schedule(tmp_path):
    index = ParameterVector("index", 1)[0]
    definition = QuantumCircuit(1, name="body")
    with definition.for_loop(range(1, 3), index, label="loop"):
        delay = Delay(2 * index, "ns")
        delay.label = "wait"
        definition.append(delay, [0])
    # Assembly and defensive copies can drop a nested native Delay label.
    original = definition.data[0].operation.blocks[0]
    original.data[0] = original.data[0].replace(operation=delay)
    circuit = QuantumCircuit(1, name="scheduled", metadata={"owner": "workflow"})
    circuit.x(0)
    container = Instruction("wrapped", 1, 0, list(definition.parameters))
    container.definition = definition
    circuit.append(container, [0], copy=False)
    circuit._op_start_times = [0, 8]
    circuit._duration = 16
    circuit._unit = "ns"
    assembled = circuit.data[1].operation.definition.data[0].operation.blocks[0]
    assert assembled.data[0].operation.label == "wait"

    dataset = save_dataset(tmp_path / "dataset", [circuit])
    (loaded,) = dataset.load_circuits()

    assert loaded.metadata == {"owner": "workflow"}
    assert loaded.op_start_times == [0, 8]
    assert (loaded._duration, loaded._unit) == (16, "ns")
    wrapped = loaded.data[1].operation.definition
    body = _assert_loop(wrapped.data[0].operation, index, "loop")
    assert body.data[0].operation.label == "wait"
    restored = body.assign_parameters({index: 1.25}).data[0].operation
    assert type(restored) is Delay
    assert (restored.duration, restored.unit) == (2.5, "ns")


@pytest.mark.skipif(not _uses_rust_qpy(qpy), reason="requires native annotation repair")
def test_qpy_restores_vector_loop_references_in_annotated_operations():
    index = ParameterVector("index", 1)[0]
    circuit = QuantumCircuit(1)
    with circuit.for_loop(range(1, 3), index, label="loop"):
        annotation = AnnotatedOperation(RXGate(index), InverseModifier())
        circuit.append(annotation, [0])
        circuit.delay(2 * index, 0, "ns")

    loaded = _round_trip(circuit)

    body = _assert_loop(loaded.data[0].operation, index, "loop")
    assert not loaded.parameters
    bound = body.assign_parameters({index: 1.25})
    restored = bound.data[0].operation
    assert type(restored) is AnnotatedOperation
    assert restored.base_op.params == [1.25]
    assert restored.modifiers == [InverseModifier()]
    delay = bound.data[1].operation
    assert type(delay) is Delay
    assert (delay.duration, delay.unit) == (2.5, "ns")


def test_loop_placeholder_retries_a_name_and_uuid_collision(monkeypatch):
    from qbalance import _qpy_loop_parameters

    index = ParameterVector("index", 1)[0]
    name_uuid = UUID(int=1)
    used_uuid = UUID(int=2)
    available_uuid = UUID(int=3)
    named = Parameter(f"_qbalance_loop_{name_uuid.hex}")
    identified = Parameter("outside", uuid=used_uuid)
    circuit = QuantumCircuit(1)
    with circuit.for_loop(range(3), index, label="loop"):
        circuit.rx(index + named + identified, 0)
    original = circuit.data[0].operation
    generate = iter((name_uuid, used_uuid, available_uuid))
    monkeypatch.setattr(_qpy_loop_parameters, "uuid4", lambda: next(generate))

    encoded, record = encode_loop_parameter(original)
    restored = restore_loop_parameter(encoded, record)

    assert encoded.params[1].uuid == available_uuid
    assert set(original.blocks[0].parameters) == {index, named, identified}
    body = _assert_loop(restored, index, "loop")
    assert set(body.parameters) == {index, named, identified}
    with pytest.raises(ValueError, match="does not match its instruction"):
        restore_loop_parameter(original, record)
