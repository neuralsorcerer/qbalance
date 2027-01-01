# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the root directory of this source tree.

from io import BytesIO

import numpy as np
import pytest
from qiskit import QuantumCircuit, qpy
from qiskit.circuit import (
    AncillaQubit,
    AncillaRegister,
    AnnotatedOperation,
    ControlledGate,
    Delay,
    Gate,
    Instruction,
    ParameterVector,
    QuantumRegister,
)
from qiskit.circuit.library import XGate
from qiskit.quantum_info import Operator
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import UnrollForLoops

from qbalance import load_dataset, load_qpy_circuits, save_dataset
from qbalance._qpy import dump_qpy, load_qpy
from qbalance.cache import fingerprint_circuit


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "annotated"])
@pytest.mark.parametrize("magnitude", [np.nextafter(1.0, 2.0), -0.0])
def test_qpy_preserves_numpy_float64_physical_delays(wrapped, magnitude):
    def program(value):
        circuit = QuantumCircuit(1, name="timed")
        delay = Delay(value, "ns")
        delay.label = "physical delay"
        operation = AnnotatedOperation(delay, []) if wrapped else delay
        circuit.append(operation, [0], copy=False)
        return circuit

    source = program(np.float64(magnitude))
    payload = BytesIO()
    dump_qpy(qpy, source, payload)
    (restored,) = load_qpy(qpy, BytesIO(payload.getvalue()))

    operation = restored.data[0].operation
    delay = operation.base_op if wrapped else operation
    assert type(delay.duration) is np.float64
    assert delay.duration.tobytes() == np.float64(magnitude).tobytes()
    assert (delay.unit, delay.label) == ("ns", "physical delay")
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(source) != fingerprint_circuit(program(float(magnitude)))


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "annotated"])
def test_qpy_rejects_delays_outside_the_tick_range_before_writing(wrapped):
    delay = Delay(1 << 63, "dt")
    circuit = QuantumCircuit(1)
    operation = AnnotatedOperation(delay, []) if wrapped else delay
    try:
        circuit.append(operation, [0], copy=False)
    except OverflowError:
        pytest.skip("Qiskit rejects out-of-range ticks when adding the delay")

    payload = BytesIO()
    with pytest.raises(ValueError, match="Delay duration exceeds the QPY tick range"):
        dump_qpy(qpy, circuit, payload)
    assert payload.getvalue() == b""


@pytest.mark.parametrize("duration", [2**63 + 1, 2**65 + 1])
def test_qpy_preserves_wide_physical_delays_behind_annotations(tmp_path, duration):
    def program(value):
        circuit = QuantumCircuit(1, name="timed")
        delay = Delay(value, "ns")
        delay.label = "wrapped delay"
        circuit.append(AnnotatedOperation(delay, []), [0], copy=False)
        return circuit

    source = program(duration)
    authored = source.data[0].operation.base_op
    dataset = save_dataset(tmp_path / "dataset", [source])
    path = dataset.root / dataset.records[0].artifact
    (restored,) = load_qpy_circuits(path)

    delay = restored.data[0].operation.base_op
    assert type(delay) is Delay
    assert type(delay.duration) is type(authored.duration)
    assert (delay.duration, delay.unit, delay.label) == (
        authored.duration,
        "ns",
        "wrapped delay",
    )
    assert fingerprint_circuit(source) == fingerprint_circuit(restored)

    adjacent = program(duration + 1)
    assert (fingerprint_circuit(source) != fingerprint_circuit(adjacent)) == (
        authored.duration != adjacent.data[0].operation.base_op.duration
    )

    with path.open("rb") as stream:
        (plain,) = qpy.load(stream)
    assert plain.data[0].operation.base_op.params == [float(authored.duration), "ns"]


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "annotated"])
@pytest.mark.parametrize(
    ("duration", "unit"),
    [(20, "ns"), (2**53 + 1, "ns"), (2**63 + 1, "ps")],
    ids=["whole", "beyond-binary64", "beyond-signed-int64"],
)
def test_dataset_preserves_exact_physical_delay_integers(
    tmp_path, wrapped, duration, unit
):
    def program(value):
        circuit = QuantumCircuit(1, name="timed")
        delay = Delay(0, unit)
        # Exercise a physical integer already stored on a duration, even on
        # Qiskit versions whose Delay constructor converts it to a float.
        delay.duration = value
        delay.label = "calibrated idle"
        circuit.append(AnnotatedOperation(delay, []) if wrapped else delay, [0])
        return circuit

    source = program(duration)
    dataset = save_dataset(tmp_path / "dataset", [source])
    (restored,) = dataset.load_circuits()

    operation = restored.data[0].operation
    delay = operation.base_op if wrapped else operation
    assert type(delay) is Delay
    assert type(delay.duration) is int
    assert (delay.duration, delay.unit, delay.label) == (
        duration,
        unit,
        "calibrated idle",
    )
    assert fingerprint_circuit(restored) == fingerprint_circuit(source)
    assert fingerprint_circuit(source) != fingerprint_circuit(program(duration - 1))


def test_dataset_restores_vector_loop_in_annotated_instruction(tmp_path):
    index = ParameterVector("index", 1)[0]
    definition = QuantumCircuit(1, name="loop_body", metadata={"scope": "loop"})
    with definition.for_loop(range(1, 3), index, label="repeat"):
        definition.rx(index, 0)
    instruction = Instruction("wrapped_loop", 1, 0, [])
    instruction.definition = definition
    # An identity annotation leaves the dynamic instruction executable as-is.
    source = QuantumCircuit(1, name="annotated_loop")
    source.append(AnnotatedOperation(instruction, []), [0], copy=False)
    original = source.data[0].operation.base_op.definition
    expected_parameters = set(original.parameters)

    saved = save_dataset(tmp_path / "dataset", [source])
    (restored,) = load_dataset(saved.root).load_circuits()

    for circuit in (source, restored):
        annotation = circuit.data[0].operation
        assert isinstance(annotation, AnnotatedOperation)
        assert annotation.modifiers == []
        assert type(annotation.base_op) is Instruction
        body = annotation.base_op.definition
        loop = body.data[0].operation
        assert loop.label == "repeat"
        assert type(loop.params[1]) is type(index)
        assert loop.params[1] == index
        assert loop.blocks[0].data[0].operation.params == [index]
        assert set(body.parameters) == expected_parameters
        assert body.metadata == {"scope": "loop"}
        unrolled = PassManager(UnrollForLoops()).run(body)
        assert [entry.operation.params for entry in unrolled.data] == [[1.0], [2.0]]


def test_standalone_qpy_preserves_open_control_and_both_definition_paths(tmp_path):
    base_body = QuantumCircuit(name="base", metadata={"scope": "base"})
    ancillary_wire = AncillaQubit()
    base_body.add_bits([ancillary_wire])
    base_body.x(ancillary_wire)
    base = Gate("wrapped_x", 1, [], label="base_label")
    base.definition = base_body

    controlled_body = QuantumCircuit(
        QuantumRegister(1, "control"),
        AncillaRegister(1, "work"),
        name="closed_control",
        metadata={"scope": "stored"},
    )
    controlled_body.cx(0, 1)
    controlled = ControlledGate(
        "wrapped_control",
        2,
        [],
        num_ctrl_qubits=1,
        ctrl_state=0,
        base_gate=base,
        definition=controlled_body,
    )
    source = QuantumCircuit(2, name="open_control")
    source.append(controlled, [0, 1], copy=False)
    expected = Operator(XGate().control(ctrl_state=0))

    saved = save_dataset(tmp_path / "dataset", [source])
    (restored,) = load_qpy_circuits(saved.root / saved.records[0].artifact)

    for circuit in (source, restored):
        operation = circuit.data[0].operation
        assert type(operation) is ControlledGate
        assert operation.ctrl_state == 0
        assert operation.base_gate.label == "base_label"
        assert Operator(circuit).equiv(expected)

        stored = operation._definition
        assert type(stored.qregs[1]) is AncillaRegister
        assert stored.qregs[1].name == "work"
        assert stored.ancillas == [stored.qubits[1]]
        assert stored.data[0].operation.name == "cx"
        assert stored.data[0].qubits == tuple(stored.qubits)

        base_definition = operation.base_gate.definition
        assert not base_definition.qregs
        assert type(base_definition.qubits[0]) is AncillaQubit
        assert base_definition.ancillas == base_definition.qubits
        assert base_definition.data[0].operation.name == "x"
        assert base_definition.data[0].qubits == tuple(base_definition.qubits)
        assert stored.metadata == {"scope": "stored"}
        assert base_definition.metadata == {"scope": "base"}


@pytest.mark.parametrize("mixed", [False, True], ids=["circuit_only", "mixed"])
def test_dataset_preserves_circuit_argument_semantics(tmp_path, mixed):
    time = ParameterVector("time", 1)[0]
    argument = QuantumCircuit(1, name="duration_argument", metadata={"kind": "body"})
    delay = Delay(time, "ns")
    delay.label = "wait"
    argument.append(delay, [0])
    literal = QuantumCircuit(1, name="literal_argument", metadata={"kind": "tuple"})
    literal.x(0)
    parameters = [None, argument, (literal,)] if mixed else [None, argument]
    source = QuantumCircuit(1, 1, name="argument_source")
    source.append(Instruction("ordinary_instruction", 1, 0, parameters), [0])
    with source.if_test((source.clbits[0], True)):
        source.h(0)

    saved = save_dataset(tmp_path / "dataset", [source])
    (restored,) = saved.load_circuits()
    (standalone,) = load_qpy_circuits(saved.root / saved.records[0].artifact)
    for program in (restored, standalone):
        operation = program.data[0].operation
        assert operation.params[0] is None
        body = operation.params[1]
        assert type(body) is QuantumCircuit
        assert body.name == argument.name
        assert body.metadata == argument.metadata
        assert (body.data[0].operation.unit, body.data[0].operation.label) == (
            "ns",
            "wait",
        )
        assert set(program.parameters) == {time}
        bound = program.assign_parameters({time: 1.25})
        assert bound.data[0].operation.params[1].data[0].operation.duration == 1.25
        assert program.data[1].operation.blocks[0].data[0].operation.name == "h"
        if mixed:
            (child,) = operation.params[2]
            assert child.name == literal.name
            assert child.metadata == literal.metadata
            assert child.data[0].operation.name == "x"
    assert source.data[0].operation.params[1] is argument


def test_dataset_preserves_retained_loop_binder_in_circuit_argument(tmp_path):
    vector = ParameterVector("index", 2)
    binder = vector[1]
    vector.resize(1)
    argument = QuantumCircuit(1, name="bound_argument")
    argument.rx(2 * binder, 0)
    source = QuantumCircuit(1, name="loop_source")
    with source.for_loop(range(2), binder):
        source.append(Instruction("ordinary_argument", 1, 0, [argument]), [0])
        source.append(Instruction("opaque_tuple", 1, 0, [(argument,)]), [0])

    saved = save_dataset(tmp_path / "dataset", [source])
    (restored,) = saved.load_circuits()
    unrolled = PassManager(UnrollForLoops()).run(restored)
    assert [
        entry.operation.params[0].data[0].operation.params[0]
        for entry in unrolled.data[::2]
    ] == [0, 2]
    for entry in unrolled.data[1::2]:
        ((literal,),) = entry.operation.params
        assert set(literal.parameters) == {binder}


def test_dataset_rejects_cyclic_circuit_arguments(tmp_path):
    source = QuantumCircuit(1, name="cyclic_argument")
    instruction = Instruction("cycle", 1, 0, [(source,)])
    source.append(instruction, [0], copy=False)
    destination = tmp_path / "dataset"

    with pytest.raises(ValueError, match="cyclic QPY circuit graph"):
        save_dataset(destination, [source])
    assert not destination.exists()
