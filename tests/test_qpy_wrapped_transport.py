# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the root directory of this source tree.

from qiskit import QuantumCircuit
from qiskit.circuit import (
    AncillaQubit,
    AncillaRegister,
    AnnotatedOperation,
    ControlledGate,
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
